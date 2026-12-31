"""PubMed ingestion via NCBI E-utilities (stdlib only).

- One query per (topic, species) pair: the species' binomial query AND the topic's terms
  (see config.SPECIES and cora/topics.py). The same paper can arrive under several topics;
  it is stored once and linked to each.
- Queries by binomial / genus only (see config.SPECIES).
- Saves the raw efetch XML to a snapshot directory *before* parsing, so an eval can be
  run against exactly the records that were downloaded, never a re-fetch.
- Writes a manifest (PMIDs + query + dates) that is safe to commit.
- `update_species` fetches only PMIDs not seen before, so the weekly re-check
  (cora/recheck.py) costs a few requests, not a full re-download.
- Parses retraction / erratum / expression-of-concern links into per-document flags.
"""

from __future__ import annotations

import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from . import config, db, topics

BATCH = 200
FLAG_REF_TYPES = ("RetractionIn", "ErratumIn", "ExpressionOfConcernIn", "RetractionOf")


class PubMedUnreachable(RuntimeError):
    """No usable answer: the network, PubMed itself, or one search that keeps timing out."""


def _get(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - fixed NCBI host
                return r.read()
        except Exception as e:  # network hiccups, 429s, 5xx
            last = e
            time.sleep(1.5 * (attempt + 1))
    refused = isinstance(last, urllib.error.HTTPError) and last.code < 500 and last.code != 429
    raise (RuntimeError if refused else PubMedUnreachable)(
        f"E-utilities request failed after {retries} attempts: {last}")


def _pubmed_answers() -> bool:
    """One tiny search and one paper, with the usual retries. Either service can be down alone.
    Being refused still means it is up."""
    try:
        _get(f"{config.EUTILS_BASE}/esearch.fcgi?" + _params({"term": "aging", "retmax": "1"}))
        efetch_xml(["1"])
        return True
    except PubMedUnreachable:
        return False
    except RuntimeError:
        return True


def _params(extra: dict) -> str:
    p = {"db": "pubmed", "tool": config.NCBI_TOOL}
    if config.NCBI_API_KEY:
        p["api_key"] = config.NCBI_API_KEY
    if config.NCBI_EMAIL:
        p["email"] = config.NCBI_EMAIL
    p.update(extra)
    return urllib.parse.urlencode(p)


def build_query(species: config.Species, topic: topics.Topic | None = None) -> str:
    """The PubMed term for one (topic, species) pair."""
    topic = topic or topics.BUILTIN[topics.DEFAULT_TOPIC]
    return topic.query(species.query, species.key)


# PubMed clamps `retmax` to this however much you ask for, and refuses `retstart`
# beyond it, so one request can never see more than this many ids of a larger result set.
ESEARCH_CAP = 9999


class IncompleteList(RuntimeError):
    """PubMed listed fewer ids than it counted."""


def _esearch_once(term: str, retmax: int, lo: int | None = None, hi: int | None = None,
                  tries: int = 3) -> tuple[int, list[str]]:
    """One esearch: the size of the matching set, and up to `retmax` of its ids."""
    for left in reversed(range(tries)):
        try:
            return _esearch_reply(term, retmax, lo, hi)
        except IncompleteList:
            if not left:
                raise
    raise AssertionError("unreachable")


def _esearch_reply(term: str, retmax: int, lo: int | None, hi: int | None) -> tuple[int, list[str]]:
    params = {"term": term, "retmax": str(min(retmax, ESEARCH_CAP)), "retmode": "json",
              "datetype": "edat"}
    if lo is not None:
        params |= {"mindate": str(lo), "maxdate": str(hi)}
    raw = _get(f"{config.EUTILS_BASE}/esearch.fcgi?" + _params(params))
    time.sleep(config.EUTILS_SLEEP)
    try:
        reply = json.loads(raw)
        res = (reply.get("esearchresult") if isinstance(reply, dict) else None) or {}
    except json.JSONDecodeError as e:
        # PubMed returns its errors as JSON with a raw newline inside the string, which
        # does not parse. This RAISES rather than treating the window as empty: a silently
        # empty window would drop that slice of years from the sample universe and
        # reintroduce a date bias, which is the whole thing this code exists to avoid.
        # `ingest_all` saves the manifest after each pair, so a failure here does not lose
        # the pairs that already succeeded.
        raise RuntimeError(f"PubMed returned a malformed response for this query: {e}") from e
    if res.get("ERROR"):
        raise RuntimeError(f"PubMed rejected the query: {str(res['ERROR'])[:200]}")
    try:
        count = int(res["count"])
    except (KeyError, TypeError, ValueError):
        # "API rate limit exceeded" arrives as a 200 with no count. Read as zero, it recorded
        # the pair as fetched and empty, or dropped one span of years from the sample.
        # Only NCBI's own error text: the rest of that reply echoes the API key back, and this
        # message ends up in logs and in the browser.
        why = reply.get("error") if isinstance(reply, dict) else None
        raise RuntimeError(f"PubMed gave no result count: {str(why or 'no reason given')[:200]}") from None
    ids = list(res.get("idlist") or [])
    expected = min(count, retmax, ESEARCH_CAP)
    if len(ids) < expected:
        # Papers missing from this list are released as no longer matching, so there is no
        # tolerance: PubMed listed every id it counted in 60 of 60 live searches.
        raise IncompleteList(f"PubMed reported {count} papers but listed only {len(ids)}; try again")
    return count, ids


def esearch(term: str, retmax: int = 10000) -> list[str]:
    """PMIDs for a query, newest first, capped at one request's worth."""
    return _esearch_once(term, retmax)[1]


def esearch_all(term: str, log=lambda *a: None) -> tuple[list[str], int, int]:
    """Every PMID for a query, by splitting the date range until each part fits.

    Returns (pmids, total, unreachable).

    A comparator corpus is a random SAMPLE, so its universe has to be the whole matching
    literature. One esearch cannot provide that: PubMed caps a request at 9,999 ids and
    rejects `retstart` past it, so sampling from a single request is uniform over the
    9,999 NEWEST papers - and recency is the exact confound the sampling exists to remove.
    The mechanisms that look most depleted in the panel (senescence, inflammation) are
    also the ones whose study has grown fastest, so a recency-skewed comparator corpus
    would inflate those very findings.

    Date windows partition the set exactly - checked against PubMed, where five windows
    summed to the full 61,549 for mouse crossed with the aging terms - so the set is
    split by publication date until every part is under the cap. `unreachable` counts
    papers in a window that is still over the cap at single-year granularity; it is
    normally 0, and is reported rather than hidden.
    """
    total, ids = _esearch_once(term, ESEARCH_CAP)
    if total <= len(ids):
        return sorted(ids), total, 0

    out: set[str] = set()
    unreachable = 0
    this_year = int(db.today()[:4])
    stack: list[tuple[int, int]] = [(1800, this_year)]
    windows = 0
    while stack:
        lo, hi = stack.pop()
        count, got = _esearch_once(term, ESEARCH_CAP, lo, hi)
        windows += 1
        if not count:
            continue
        if count <= len(got):
            out |= set(got)
        elif hi > lo:
            mid = (lo + hi) // 2
            stack += [(lo, mid), (mid + 1, hi)]
        else:
            # One year, still over the cap. Months would be the next split; so far no
            # real query has reached this, so it is counted and reported instead.
            out |= set(got)
            unreachable += count - len(got)
    log(f"  collected {len(out)} of {total} PMIDs in {windows} date windows"
        + (f"; {unreachable} not reachable through the API" if unreachable else ""))
    # A few papers can be added between the first request and the last. More than that means
    # a window came back short, and a sample missing some years is a biased one.
    if total - len(out) - unreachable > max(20, total // 200):
        raise RuntimeError(f"PubMed returned {len(out)} of {total} papers across the date "
                           "windows; not sampling from an incomplete set - try again")
    return sorted(out), total, unreachable


def efetch_xml(pmids: list[str]) -> str:
    url = f"{config.EUTILS_BASE}/efetch.fcgi?" + _params(
        {"id": ",".join(pmids), "retmode": "xml", "rettype": "abstract"}
    )
    raw = _get(url)
    time.sleep(config.EUTILS_SLEEP)
    return raw.decode("utf-8", errors="replace")


def _text(el: ET.Element | None) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_pubmed_xml(xml_text: str, keep_empty: bool = False) -> list[dict]:
    """Parse efetch XML into docs. Records with no abstract are dropped unless keep_empty
    (nothing to gate against), but their retraction/erratum flags are still parsed."""
    root = ET.fromstring(xml_text)
    docs: list[dict] = []
    for art in root.iter("PubmedArticle"):
        pmid = (art.findtext("MedlineCitation/PMID") or "").strip()
        if not pmid:
            continue
        title = _text(art.find("MedlineCitation/Article/ArticleTitle"))
        parts = []
        for at in art.findall("MedlineCitation/Article/Abstract/AbstractText"):
            body = _text(at)
            if not body:
                continue
            label = at.get("Label")
            parts.append(f"{label}: {body}" if label else body)
        abstract = " ".join(parts).strip()
        flags: list[str] = []
        pub_types: list[str] = []
        for pt in art.findall("MedlineCitation/Article/PublicationTypeList/PublicationType"):
            name = (pt.text or "").strip()
            if name:
                pub_types.append(name)
            if "retract" in name.lower():
                flags.append(f"pubtype:{name}")
        for cc in art.findall("MedlineCitation/CommentsCorrectionsList/CommentsCorrections"):
            rt = cc.get("RefType")
            if rt in FLAG_REF_TYPES:
                flags.append(f"{rt}:{(cc.findtext('PMID') or '?').strip()}")
        if not abstract and not keep_empty:
            continue
        journal = art.findtext("MedlineCitation/Article/Journal/Title")
        year = art.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year")
        if not year:
            md = art.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate") or ""
            digits = "".join(ch for ch in md[:4] if ch.isdigit())
            year = digits if len(digits) == 4 else None
        entrez = None
        for d in art.findall("PubmedData/History/PubMedPubDate"):
            if d.get("PubStatus") == "entrez":
                y, m, dd = d.findtext("Year"), d.findtext("Month"), d.findtext("Day")
                if y and m and dd:
                    entrez = f"{y}-{int(m):02d}-{int(dd):02d}"
        docs.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": abstract,
                "journal": journal,
                "pub_year": int(year) if year and year.isdigit() else None,
                "entrez_date": entrez,
                "flags": flags,
                "pub_types": pub_types,
            }
        )
    return docs


def fetch_docs(pmids: list[str], tag: str, keep_empty: bool = False, log=print) -> list[dict]:
    """efetch in batches, snapshot each batch's raw XML, parse. `tag` names the snapshot files."""
    config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = db.today()
    out: list[dict] = []
    for i in range(0, len(pmids), BATCH):
        chunk = pmids[i : i + BATCH]
        xml_text = efetch_xml(chunk)
        snap = config.SNAPSHOT_DIR / f"{tag}_{stamp}_{i // BATCH:03d}.xml"
        snap.write_text(xml_text, encoding="utf-8")
        got = xml_text.count("<PubmedArticle>") + xml_text.count("<PubmedBookArticle>")
        if got < len(chunk) // 2:
            raise RuntimeError(f"PubMed returned {got} of {len(chunk)} papers asked for; try again")
        docs = parse_pubmed_xml(xml_text, keep_empty=keep_empty)
        for d in docs:
            d["retrieved_at"] = db.now_iso()
            d["snapshot_file"] = str(snap)
        out.extend(docs)
        log(f"[{tag}] batch {i // BATCH + 1}: parsed {len(docs)} of {len(chunk)}")
    return out


# --- manifest -------------------------------------------------------------

def load_manifest(path: Path | None = None) -> dict | None:
    path = path or config.MANIFEST_PATH
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(manifest: dict, path: Path | None = None) -> Path:
    path = path or config.MANIFEST_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def _empty_manifest() -> dict:
    return {
        "note": "PMID lists per topic/species pair with the exact query and dates. Raw XML lives in the (uncommitted) snapshot dir.",
        "pairs": {},
        "species": {},  # legacy, pre-topics: aging only. Read, never written.
        "runs": [],
    }


def pair_id(topic_key: str, species_key: str) -> str:
    return f"{topic_key}/{species_key}"


def _snapshot_tag(topic_key: str, species_key: str) -> str:
    return f"{topic_key}_{species_key}"


# --- full ingest ------------------------------------------------------------

def terms_changed(conn, species: config.Species, topic: topics.Topic) -> bool:
    """Whether this pair was last fetched with search terms that are not the current ones."""
    row = conn.execute("SELECT query FROM ingest_state WHERE topic_key = ? AND species_key = ?",
                       (topic.key, species.key)).fetchone()
    return (row is not None and row["query"] != build_query(species, topic)
            and not row["query"].startswith("(migrated"))


def ingest_species(
    conn,
    species: config.Species,
    topic: topics.Topic,
    retmax: int = 10000,
    log=print,
    search_fn=None,
    fetch_fn=None,
    sample: int | None = None,
    seed: int = 7,
) -> dict:
    """Fetch, snapshot, parse and store every abstract for one (topic, species) pair.

    `sample` caps how many papers are stored, and is how comparators are kept to a
    workable size: mouse crossed with the aging terms is tens of thousands of papers
    against a panel of a few hundred. The sample is drawn UNIFORMLY AT RANDOM from the
    whole matching set, with a fixed seed, rather than by taking the first N. PubMed
    returns newest first, so the first N is a sample of current research fashion - and
    research fashion is exactly the confound an enrichment number has to survive.
    """
    term = build_query(species, topic)
    tag = _snapshot_tag(topic.key, species.key)
    # A sampled corpus is drawn from the WHOLE matching literature, which takes several
    # requests; an unsampled panel species is small enough for one.
    unreachable = 0
    changed = terms_changed(conn, species, topic)
    if search_fn:
        pmids, total = list(search_fn(term)), 0
        total = len(pmids)
    elif sample is not None:
        pmids, total, unreachable = esearch_all(term, log=log)
    else:
        pmids = esearch(term, retmax=retmax)
        total = len(pmids)
    matching = set(pmids)
    if changed and sample is None and not search_fn and len(pmids) >= min(retmax, ESEARCH_CAP):
        # A capped search cannot say what the new terms exclude, so ask for the whole list.
        # Only the newest are stored either way.
        whole, _, missed = esearch_all(term, log=log)
        if missed:
            raise RuntimeError(f"{missed} matching papers cannot be listed, so there is no telling "
                               "which stored ones the new search terms exclude")
        matching |= set(whole)
    sampled_from = 0
    if sample is not None and len(pmids) > sample:
        # What the sample was actually drawn from, never the headline count: reporting
        # 87,371 for a draw that only saw 9,999 of them would overstate it.
        sampled_from = len(pmids)
        pmids = sorted(random.Random(f"{seed}:{topic.key}:{species.key}").sample(pmids, sample))
        scope = (f"{sampled_from} of {total} matching" if total > sampled_from
                 else f"all {sampled_from} matching")
        log(f"[{tag}] sampling {sample} at random from {scope} PMIDs (seed {seed})")
    log(f"[{tag}] {len(pmids)} PMIDs for: {term}")
    # Fetched BEFORE anything is removed. Deleting first and then losing the efetch leg to
    # an NCBI outage left the pair with zero papers, and since the exception propagates
    # before `record_ingest`, `setup` would report the pair already ingested and never
    # refill it - enrichment then measuring against a silently shrunken comparator corpus.
    docs = (fetch_fn or fetch_docs)(pmids, tag, log=log) if pmids else []
    for d in docs:
        db.upsert_doc(conn, d, species.key, topic_key=topic.key)
    conn.commit()
    # What the SEARCH returned decides what stays, not what was fetched: a failed search raises,
    # and a paper missing from a fetch still matches. When only the draw changed, a new sample
    # that fetched nothing does not replace a good one.
    if changed or (sample is not None and (docs or not pmids)):
        # Re-sampling REPLACES the previous sample. `recheck` sends the user here precisely
        # to stop a comparator corpus growing without bound, but an upsert-only ingest left
        # both draws in place: the seeded sample indexes into the id list, so a universe
        # that gained a single PMID yields a nearly disjoint 400 and the comparator side
        # quietly doubles, moving every rate in the published table.
        #
        # Scoped to THIS (topic, species) pair, not to the species: mouse is a comparator
        # in four topics and rat in all five, each with a different query and therefore a
        # disjoint sample, so a species-wide delete wiped the previous topic's sample while
        # `record_ingest` still marked that pair done, leaving it silently empty.
        keep = set(pmids) if sample is not None else matching
        gone = [r["pmid"] for r in conn.execute(
            "SELECT pmid FROM doc_pair WHERE topic_key = ? AND species_key = ?",
            (topic.key, species.key)).fetchall() if r["pmid"] not in keep]
        if gone:
            db.release_pair(conn, topic.key, species.key, gone, keep_text=not species.control)
            log(f"[{tag}] {len(gone)} papers from the previous "
                f"{'sample' if sample is not None else 'search terms'} no longer count here")
    db.record_ingest(conn, topic.key, species.key, term, len(pmids), len(docs))
    return {
        "topic": topic.key, "species": species.key, "query": term, "pmids": pmids,
        "stored": len(docs), "dropped_no_abstract": len(pmids) - len(docs), "date": db.today(),
        "control": species.control, "sampled_from": sampled_from, "sample": sample,
        # The size of the matching literature, kept separate from what the sample saw, so
        # a gap between the two is visible in the manifest rather than papered over.
        "matching_total": total, "unreachable": unreachable,
    }


class IngestIncomplete(RuntimeError):
    """Some pairs could not be fetched. Every other pair was, and is saved."""


def changed_terms(conn, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Pairs last fetched with search terms that are no longer the topic's."""
    registry = topics.all_topics(conn)
    return [(tk, sk) for tk, sk in pairs if terms_changed(conn, config.SPECIES[sk], registry[tk])]


def up_to_date_pairs(conn) -> set[tuple[str, str]]:
    """Pairs fetched with the search terms they have now. Everything else is for `cora setup`."""
    registry = topics.all_topics(conn)
    have = db.ingested_pairs(conn)
    known = [p for p in have if p[0] in registry and p[1] in config.SPECIES]
    return have - set(changed_terms(conn, known))


def ingest_all(
    conn,
    species_keys: list[str] | None = None,
    log=print,
    search_fn=None,
    fetch_fn=None,
    topic_keys: list[str] | None = None,
    pairs: list[tuple[str, str]] | None = None,
    controls: bool = True,
) -> list[dict]:
    """Ingest a set of (topic, species) pairs.

    `pairs` is explicit; otherwise the pairs are every species of every given topic
    (comparators included unless `controls=False`), optionally narrowed to `species_keys`.
    """
    registry = topics.all_topics(conn)
    if pairs is None:
        tks = topics.resolve(topic_keys, conn)
        pairs = topics.pairs(tks, species_keys, conn, controls=controls)
    results = []
    failed: list[str] = []
    manifest = load_manifest() or _empty_manifest()
    manifest.setdefault("pairs", {})
    down = False
    for tk, sk in pairs:
        if down:
            # Trying every remaining pair against a dead connection, each with its own
            # retries, would take hours to say the same thing.
            failed.append(f"{pair_id(tk, sk)} (not attempted)")
            continue
        sp = config.SPECIES[sk]
        try:
            r = ingest_species(conn, sp, registry[tk], log=log, search_fn=search_fn, fetch_fn=fetch_fn,
                               sample=config.CONTROL_SAMPLE if sp.control else None)
        except Exception as e:  # network, NCBI outage: the other pairs may still work
            conn.rollback()
            # A large search timing out is not an outage, so ask before giving up on the rest.
            down = isinstance(e, PubMedUnreachable) and not _pubmed_answers()
            failed.append(f"{pair_id(tk, sk)} ({e})")
            log(f"[{pair_id(tk, sk)}] failed: {e}")
            continue
        results.append(r)
        manifest["pairs"][pair_id(tk, sk)] = {
            "topic": tk, "species": sk, "query": r["query"], "date": r["date"], "updated": r["date"],
            "n_pmids": len(r["pmids"]), "stored": r["stored"], "pmids": r["pmids"],
            "control": r.get("control", False), "sampled_from": r.get("sampled_from", 0),
            # Kept separate from `sampled_from` so a gap between what the sample saw and
            # what actually matched is visible here rather than papered over: the stale
            # `sampled_from: 9999` in this file is what exposed the truncation bug.
            "matching_total": r.get("matching_total", 0),
            "unreachable": r.get("unreachable", 0),
        }
        # Saved per pair: a comparator species now costs dozens of windowed requests, and
        # one failure part-way through used to lose the manifest for every pair that had
        # already succeeded.
        save_manifest(manifest)
    stored = sum(r["stored"] for r in results)
    manifest.setdefault("runs", []).append(
        {"date": db.today(), "kind": "ingest", "pairs": [pair_id(r["topic"], r["species"]) for r in results], "stored": stored}
    )
    save_manifest(manifest)
    db.log_event(conn, "ingest", {"pairs": [pair_id(r["topic"], r["species"]) for r in results],
                                  "stored": stored, "failed": len(failed)})
    if failed:
        raise IngestIncomplete(f"{len(failed)} of {len(pairs)} topic/species pairs could not be "
                               f"fetched; the rest are saved. Run it again for: {'; '.join(failed)}")
    return results


# --- incremental update (used by the re-check) --------------------------------

def known_pmids(conn, species_key: str, manifest: dict | None, topic_key: str = topics.DEFAULT_TOPIC) -> set[str]:
    """PMIDs we already have for a (topic, species) pair: the manifest's list, else the DB.

    A manifest written before topics existed holds aging PMIDs under "species"; it is read
    for the aging topic so an existing install is not re-downloaded.
    """
    if manifest:
        entry = manifest.get("pairs", {}).get(pair_id(topic_key, species_key))
        if entry is None and topic_key == topics.DEFAULT_TOPIC:
            entry = manifest.get("species", {}).get(species_key)
        if entry is not None:
            return set(entry.get("pmids", []))
    rows = conn.execute(
        """SELECT ds.pmid FROM doc_species ds JOIN doc_topic dt ON dt.pmid = ds.pmid
           WHERE ds.species_key = ? AND dt.topic_key = ?""",
        (species_key, topic_key),
    ).fetchall()
    return {r["pmid"] for r in rows}


def update_species(
    conn,
    species: config.Species,
    manifest: dict | None,
    topic: topics.Topic | None = None,
    log=print,
    search_fn=None,
    fetch_fn=None,
) -> dict:
    """Search again for one (topic, species) pair, fetch only unseen PMIDs. Returns the diff."""
    topic = topic or topics.BUILTIN[topics.DEFAULT_TOPIC]
    term = build_query(species, topic)
    tag = _snapshot_tag(topic.key, species.key)
    old = known_pmids(conn, species.key, manifest, topic.key)
    if terms_changed(conn, species, topic):
        # Adding papers found with the new terms to a set collected with the old ones would mix
        # two searches, and editing the terms back would hide it. A full fetch replaces the set.
        log(f"[{tag}] skipped: its search terms changed since it was last fetched in full")
        recorded = conn.execute("SELECT query FROM ingest_state WHERE topic_key = ? AND species_key = ?",
                                (topic.key, species.key)).fetchone()["query"]
        return {"topic": topic.key, "species": species.key, "query": recorded, "pmids": sorted(old),
                "new": [], "gone": [], "stored": 0, "docs": [], "date": db.today()}
    current = (search_fn or esearch)(term)
    new = [p for p in current if p not in old]
    gone = sorted(old - set(current))
    docs = (fetch_fn or fetch_docs)(new, tag, log=log) if new else []
    for d in docs:
        db.upsert_doc(conn, d, species.key, topic_key=topic.key)
    conn.commit()
    if new:
        db.record_ingest(conn, topic.key, species.key, term, len(current), len(docs), accumulate=True)
    log(f"[{tag}] {len(current)} PMIDs now; {len(new)} new, {len(gone)} no longer returned; stored {len(docs)}")
    return {
        "topic": topic.key, "species": species.key, "query": term, "pmids": current, "new": new,
        "gone": gone, "stored": len(docs), "docs": docs, "date": db.today(),
    }


def fetch_flags(pmids: list[str], fetch_fn=None, log=print) -> dict[str, list[str]]:
    """Re-fetch a small set of PMIDs (the ones live cards cite) and return their flags."""
    if not pmids:
        return {}
    docs = (fetch_fn or fetch_docs)(list(pmids), "flags", keep_empty=True, log=log)
    return {d["pmid"]: d.get("flags", []) for d in docs}
