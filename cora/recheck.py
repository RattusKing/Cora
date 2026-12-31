"""The re-check: what changed since last time, for each card in the ledger.

Cadence is the evidence rate. This panel gains a handful of aging abstracts a week, so the
re-check is meant to run weekly (cron) or on demand. It never calls a model. It:

  1. searches PubMed again for every panel species and fetches only unseen PMIDs;
  2. re-fetches the PMIDs that live cards cite and records retraction / erratum /
     expression-of-concern flags on them;
  3. matches each new abstract to live cards - does it rank for the card's query within
     the card's species, or share the card's pattern terms? - and records the touches;
  4. writes a templated "what changed" report. No free prose: every line is a new PMID,
     a flag, or a count. A run that finds nothing says so in one line.
"""

from __future__ import annotations

import json

from pydantic import BaseModel

from . import config, db, ingest, ledger, topics
from .card import Card, pattern_tokens
from .retrieve import Index, tokenize

MIN_SHARED_TERMS = 3


class Touch(BaseModel):
    card_id: str
    pmid: str
    title: str
    pub_year: int | None
    species: list[str]
    reasons: list[str]


class SourceFlag(BaseModel):
    card_id: str
    pmid: str
    flags: list[str]


class Report(BaseModel):
    date: str
    species: dict[str, dict]  # "topic/species" -> {"topic", "species", "n_pmids", "new", "gone", "stored"}
    n_new: int
    n_gone: int
    touches: list[Touch]
    flags: list[SourceFlag]
    n_cards_live: int
    n_cards_touched: int
    topics: list[str] = []
    stale_terms: dict[str, list[str]] = {}  # topic -> species fetched with older search terms
    flags_error: str = ""


def match_new_docs(cards: list[Card], new_docs: list[dict], k: int = 5, corpus_docs: list[dict] | None = None) -> list[Touch]:
    """Which new abstracts touch which live cards, and why. Deterministic, no model.

    A new abstract "ranks" for a card only if it lands in the top k for the card's query
    among ALL abstracts in the card's species (`corpus_docs`), not merely among the new
    ones - with one new abstract, ranking first among the new ones means nothing."""
    touches: list[Touch] = []
    index_cache: dict[tuple, Index] = {}
    for card in cards:
        scope = tuple(sorted(card.species_scope))
        candidates = [d for d in new_docs if set(scope) & set(d.get("species", []))]
        if not candidates:
            continue
        if scope not in index_cache:
            pool = [d for d in (corpus_docs or []) if set(scope) & set(d.get("species", []))]
            by_pmid = {d["pmid"]: d for d in pool}
            for d in candidates:
                by_pmid.setdefault(d["pmid"], d)
            index_cache[scope] = Index(list(by_pmid.values()))
        ranked = {d["pmid"]: i + 1 for i, (d, _) in enumerate(index_cache[scope].search(card.query, k=k))}
        ptoks = pattern_tokens(card.draft.pattern)
        for d in candidates:
            reasons = []
            if d["pmid"] in ranked:
                reasons.append(f"ranks #{ranked[d['pmid']]} for this card's query")
            shared = ptoks & set(tokenize(f"{d.get('title', '')} {d.get('abstract', '')}"))
            if len(shared) >= MIN_SHARED_TERMS:
                reasons.append("shares pattern terms: " + ", ".join(sorted(shared)[:5]))
            if reasons:
                touches.append(Touch(card_id=card.id, pmid=d["pmid"], title=d.get("title", ""), pub_year=d.get("pub_year"), species=db.species_labels(d)["species"], reasons=reasons))
    return touches


def source_flags(conn, cards: list[Card], fetch_fn=None, log=print) -> list[SourceFlag]:
    """Re-fetch the PMIDs live cards cite; record any retraction / erratum / concern flags."""
    cited: dict[str, list[str]] = {}
    for card in cards:
        for e in card.draft.evidence:
            cited.setdefault(e.pmid, []).append(card.id)
    flags = ingest.fetch_flags(sorted(cited), fetch_fn=fetch_fn, log=log)
    out: list[SourceFlag] = []
    for pmid, fl in flags.items():
        db.set_doc_flags(conn, pmid, fl)
        if fl:
            for cid in cited.get(pmid, []):
                out.append(SourceFlag(card_id=cid, pmid=pmid, flags=fl))
    return out


def run(
    conn,
    species_keys: list[str] | None = None,
    k: int = 5,
    search_fn=None,
    fetch_fn=None,
    log=print,
    topic_keys: list[str] | None = None,
) -> Report:
    topic_keys = topics.resolve(topic_keys, conn)
    registry = topics.all_topics(conn)
    # Comparators are deliberately left out. A comparator corpus is a seeded random
    # SAMPLE of a literature far larger than the panel; topping it up with whatever is new
    # each week would grow it without bound and tilt it toward recent work - which is the
    # recency bias the sampling exists to remove. Re-sample it explicitly instead, with
    # `cora ingest --topic <t> --species <comparator>`.
    pairs = topics.pairs(topic_keys, species_keys, conn, controls=False)
    if not pairs:
        # e.g. `cora recheck --species elephant` while only aging is enabled. Silence here
        # reads as "nothing new", which is the opposite of "I looked at nothing".
        log(f"[recheck] no topic/species pairs: {', '.join(species_keys or ['(all)'])}"
            f" is not in the panel of {', '.join(topic_keys)} - nothing was checked")
    # Every species of the topic, comparators included: re-fetching only the panel would leave
    # the two sides of the comparison collected by different searches.
    stale: dict[str, list[str]] = {}
    for tk, sk in ingest.changed_terms(conn, topics.pairs(topic_keys, None, conn)):
        stale.setdefault(tk, []).append(sk)

    # Left out entirely, not recorded as "0 new": PubMed is not asked about them, so they must
    # not be counted as checked or get today's date in the manifest.
    pairs = [(tk, sk) for tk, sk in pairs if sk not in stale.get(tk, [])]
    manifest = ingest.load_manifest() or ingest._empty_manifest()
    manifest.setdefault("pairs", {})
    per_pair: dict[str, dict] = {}
    new_docs: list[dict] = []
    for tk, sk in pairs:
        r = ingest.update_species(
            conn, config.SPECIES[sk], manifest, topic=registry[tk], log=log, search_fn=search_fn, fetch_fn=fetch_fn
        )
        pid = ingest.pair_id(tk, sk)
        per_pair[pid] = {
            "topic": tk, "species": sk, "n_pmids": len(r["pmids"]),
            "new": len(r["new"]), "gone": len(r["gone"]), "stored": r["stored"],
        }
        new_docs.extend(r["docs"])
        prev = manifest["pairs"].get(pid) or manifest.get("species", {}).get(sk, {})
        manifest["pairs"][pid] = {
            "topic": tk, "species": sk, "query": r["query"], "date": prev.get("date", r["date"]),
            "updated": r["date"], "n_pmids": len(r["pmids"]),
            "stored": prev.get("stored", 0) + r["stored"], "pmids": r["pmids"],
        }
    # a doc can belong to several species; dedupe by pmid and merge species lists from the DB
    if new_docs:
        stored = db.docs_by_pmid(conn, sorted({d["pmid"] for d in new_docs}))
        new_docs = list(stored.values())

    # Only cards of the topics being re-checked: a new cancer paper must not be ranked
    # against an aging card's query, because the corpus it would be ranked in is this
    # topic's, not that card's.
    live = [r["card"] for r in ledger.list_cards(conn, include_archived=False, limit=10000, topic_keys=topic_keys)]
    # Only touches and flags not already recorded count as "changed": a flag seen last week
    # is not news this week.
    corpus = db.get_docs(conn, [s for _, s in pairs], topic_keys) if new_docs else []
    touches = [t for t in match_new_docs(live, new_docs, k=k, corpus_docs=corpus) if db.add_card_update(conn, t.card_id, t.pmid, "; ".join(t.reasons))]
    # The new papers above are already recorded as seen, so a failure here must not lose the report.
    flags_error = ""
    try:
        found = source_flags(conn, live, fetch_fn=fetch_fn, log=log)
    except Exception as e:  # network, NCBI outage
        found, flags_error = [], str(e)
    flags = [
        f for f in found
        if db.add_card_update(conn, f.card_id, f.pmid, "source flag: " + ", ".join(f.flags))
    ]

    report = Report(
        date=db.today(),
        species=per_pair,
        n_new=sum(s["new"] for s in per_pair.values()),
        n_gone=sum(s["gone"] for s in per_pair.values()),
        touches=touches,
        flags=flags,
        n_cards_live=len(live),
        n_cards_touched=len({t.card_id for t in touches} | {f.card_id for f in flags}),
        topics=topic_keys,
        stale_terms=stale,
        flags_error=flags_error,
    )
    manifest.setdefault("runs", []).append({"date": report.date, "kind": "recheck", "topics": topic_keys, "new": report.n_new, "gone": report.n_gone, "cards_touched": report.n_cards_touched})
    manifest["runs"] = manifest["runs"][-50:]
    ingest.save_manifest(manifest)
    db.log_recheck(conn, report.n_new, report.n_gone, report.n_cards_touched, len(flags), report.model_dump_json())
    db.log_event(conn, "recheck", {"new": report.n_new, "cards_touched": report.n_cards_touched, "flags": len(flags)})
    return report


def last_report(conn) -> Report | None:
    row = conn.execute("SELECT report_json FROM recheck_log ORDER BY id DESC LIMIT 1").fetchone()
    return Report.model_validate_json(row["report_json"]) if row else None


def render_report(report: Report, cards_by_id: dict[str, Card]) -> str:
    """Templated 'what changed'. Every line is a PMID, a flag, or a count."""
    changed = {k: v for k, v in report.species.items() if v.get("new")}
    per = " · ".join(f"{k} +{v['new']}" for k, v in (changed or report.species).items())
    topic_bit = f"{len(report.topics)} topic{'s' if len(report.topics) != 1 else ''} ({', '.join(report.topics)}) · " if report.topics else ""
    head = (
        f"recheck {report.date} · {topic_bit}{len(report.species)} topic/species pair{'s' if len(report.species) != 1 else ''}"
        f" · {report.n_new} new abstract{'s' if report.n_new != 1 else ''} ({per}) · {report.n_gone} no longer returned"
    )
    for tk, sks in report.stale_terms.items():
        head += (f"\n! {tk}: search terms changed since {', '.join(sks)} "
                 f"{'was' if len(sks) == 1 else 'were'} last fetched, so NOT re-checked - run `cora ingest "
                 f"--topic {tk} --species {' '.join(sks)}`, then `cora graph build`")
    if report.flags_error:
        head += f"\n! retractions and corrections were NOT checked this time: {report.flags_error}"
    if not report.touches and not report.flags:
        return head + f"\nnothing changed for the {report.n_cards_live} live cards"
    lines = [head]
    by_card: dict[str, list[Touch]] = {}
    for t in report.touches:
        by_card.setdefault(t.card_id, []).append(t)
    if by_card:
        lines.append(f"cards with new evidence: {len(by_card)}")
        for cid, ts in by_card.items():
            card = cards_by_id.get(cid)
            lines.append(f"  [{cid}] {card.draft.pattern if card else ''}")
            for t in ts:
                lines.append(f"     + PMID {t.pmid} ({t.pub_year or '?'}; {', '.join(t.species)}) {t.title[:80]}")
                for r in t.reasons:
                    lines.append(f"         {r}")
    if report.flags:
        lines.append(f"source flags: {len(report.flags)}")
        for f in report.flags:
            lines.append(f"  [{f.card_id}] PMID {f.pmid} has {', '.join(f.flags)} - re-read before citing")
    untouched = report.n_cards_live - report.n_cards_touched
    lines.append(f"unchanged: {untouched} card{'s' if untouched != 1 else ''}")
    return "\n".join(lines)


def report_as_dict(report: Report) -> dict:
    return json.loads(report.model_dump_json())
