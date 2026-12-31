"""SQLite storage: corpus docs, ledger, feedback, events, gate/pattern logs, re-check log.

One file, no server. The ledger *is* the memory at this scale.
"""

from __future__ import annotations

import datetime as _dt
import json
import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (
    pmid         TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    abstract     TEXT NOT NULL,
    journal      TEXT,
    pub_year     INTEGER,
    entrez_date  TEXT,
    retrieved_at TEXT NOT NULL,
    snapshot_file TEXT,
    license_tag  TEXT NOT NULL DEFAULT 'pubmed-abstract',
    flags        TEXT,
    pub_types    TEXT
);
CREATE TABLE IF NOT EXISTS findings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    pmid          TEXT NOT NULL,
    species_key   TEXT NOT NULL,
    mechanism     TEXT NOT NULL,
    hallmarks     TEXT NOT NULL,
    tier          TEXT NOT NULL,
    direction     TEXT,
    evidence_type TEXT NOT NULL,
    quote         TEXT NOT NULL,
    extractor     TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    UNIQUE (pmid, species_key, mechanism, quote, extractor)
);
CREATE INDEX IF NOT EXISTS findings_mechanism ON findings(mechanism);
CREATE INDEX IF NOT EXISTS findings_species ON findings(species_key);
CREATE TABLE IF NOT EXISTS doc_species (
    pmid        TEXT NOT NULL,
    species_key TEXT NOT NULL,
    PRIMARY KEY (pmid, species_key)
);
CREATE TABLE IF NOT EXISTS doc_topic (
    pmid      TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    PRIMARY KEY (pmid, topic_key)
);
CREATE INDEX IF NOT EXISTS doc_topic_topic ON doc_topic(topic_key);
-- Which (topic, species) search brought a paper in. doc_species and doc_topic cannot answer
-- that between them: a paper drawn for mouse/regeneration and rat/aging looks identical to
-- one drawn for mouse/aging, and replacing one sample needs to know exactly whose it was.
CREATE TABLE IF NOT EXISTS doc_pair (
    pmid        TEXT NOT NULL,
    topic_key   TEXT NOT NULL,
    species_key TEXT NOT NULL,
    PRIMARY KEY (pmid, topic_key, species_key)
);
CREATE INDEX IF NOT EXISTS doc_pair_pair ON doc_pair(topic_key, species_key);
-- Which papers an extractor has read, for which topic's vocabulary. Findings alone cannot
-- tell "read, and mentions nothing" from "never read", and a rate needs the difference.
CREATE TABLE IF NOT EXISTS extraction (
    pmid      TEXT NOT NULL,
    topic_key TEXT NOT NULL,
    extractor TEXT NOT NULL,
    PRIMARY KEY (pmid, topic_key, extractor)
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS custom_topics (
    key        TEXT PRIMARY KEY,
    spec_json  TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ingest_state (
    topic_key   TEXT NOT NULL,
    species_key TEXT NOT NULL,
    query       TEXT NOT NULL,
    n_pmids     INTEGER NOT NULL,
    stored      INTEGER NOT NULL,
    first_date  TEXT NOT NULL,
    updated     TEXT NOT NULL,
    PRIMARY KEY (topic_key, species_key)
);
CREATE TABLE IF NOT EXISTS ledger (
    id           TEXT PRIMARY KEY,
    created_at   TEXT NOT NULL,
    topics       TEXT,
    query        TEXT NOT NULL,
    card_json    TEXT NOT NULL,
    dedupe_key   TEXT NOT NULL,
    duplicate_of TEXT,
    state        TEXT NOT NULL,
    groundedness REAL NOT NULL,
    n_verified   INTEGER NOT NULL,
    n_species    INTEGER NOT NULL,
    expanded     INTEGER NOT NULL DEFAULT 0,
    exported     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ledger_dedupe ON ledger(dedupe_key);
CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id    TEXT NOT NULL,
    verdict    TEXT NOT NULL,
    reason     TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    kind       TEXT NOT NULL,
    payload    TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS gate_log (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id    TEXT,
    n_items    INTEGER NOT NULL,
    n_passed   INTEGER NOT NULL,
    n_failed   INTEGER NOT NULL,
    reasons    TEXT,
    source     TEXT NOT NULL DEFAULT 'cli',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS human_check (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id    TEXT NOT NULL,
    supported  TEXT NOT NULL,
    strength   TEXT NOT NULL,
    passed     INTEGER NOT NULL,
    note       TEXT,
    -- How the verdict reached Cora: typed by the person at a terminal ("cli") or relayed
    -- by their assistant ("connector"). A relayed verdict is still a model assertion, and
    -- the point of this check is that it is not one, so the difference is recorded.
    via        TEXT NOT NULL DEFAULT 'cli',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS human_check_card ON human_check(card_id);
CREATE TABLE IF NOT EXISTS pattern_log (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id      TEXT,
    judged       INTEGER NOT NULL,
    judge_model  TEXT,
    supported    TEXT,
    strength     TEXT,
    passed       INTEGER NOT NULL,
    reason       TEXT,
    retried      INTEGER NOT NULL,
    disagreement INTEGER NOT NULL,
    mechanical_flags TEXT,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recheck_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    n_new           INTEGER NOT NULL,
    n_gone          INTEGER NOT NULL,
    n_cards_touched INTEGER NOT NULL,
    n_flags         INTEGER NOT NULL,
    report_json     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS species_traits (
    hagrid            TEXT PRIMARY KEY,
    class_            TEXT,
    order_            TEXT,
    family            TEXT,
    genus             TEXT,
    species           TEXT,
    binomial          TEXT,
    common_name       TEXT,
    max_longevity_yrs REAL,
    data_quality      TEXT,
    sample_size       TEXT,
    specimen_origin   TEXT,
    adult_weight_g    REAL,
    body_mass_g       REAL,
    metabolic_rate_w  REAL,
    temperature_k     REAL,
    female_maturity_days REAL,
    growth_rate       REAL,
    source            TEXT,
    loaded_at         TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS species_traits_binomial ON species_traits(binomial);
CREATE INDEX IF NOT EXISTS species_traits_genus ON species_traits(genus);
CREATE TABLE IF NOT EXISTS fulltext (
    pmid         TEXT PRIMARY KEY,
    pmcid        TEXT NOT NULL,
    status       TEXT NOT NULL,          -- ok | no_body | not_in_pmc
    retrieved_at TEXT NOT NULL,
    licence_href TEXT,
    licence_text TEXT,
    open_licence INTEGER NOT NULL DEFAULT 0,
    n_chars      INTEGER NOT NULL DEFAULT 0,
    n_sections   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS fulltext_section (
    pmid TEXT NOT NULL,
    ord  INTEGER NOT NULL,
    kind TEXT NOT NULL,                  -- introduction | methods | results | discussion | other
    path TEXT NOT NULL,                  -- "Results > Toxicity assay"
    text TEXT NOT NULL,
    PRIMARY KEY (pmid, ord)
);
CREATE INDEX IF NOT EXISTS fulltext_section_kind ON fulltext_section(kind);
CREATE TABLE IF NOT EXISTS card_updates (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id    TEXT NOT NULL,
    pmid       TEXT NOT NULL,
    reason     TEXT NOT NULL,
    seen       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (card_id, pmid, reason)
);
"""


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


def today() -> str:
    return _dt.datetime.now(_dt.timezone.utc).date().isoformat()


def _migrate(conn: sqlite3.Connection) -> None:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(docs)").fetchall()}
    if "flags" not in cols:
        conn.execute("ALTER TABLE docs ADD COLUMN flags TEXT")
    if "pub_types" not in cols:
        conn.execute("ALTER TABLE docs ADD COLUMN pub_types TEXT")
    led = {r[1] for r in conn.execute("PRAGMA table_info(ledger)").fetchall()}
    if led and "topics" not in led:
        conn.execute("ALTER TABLE ledger ADD COLUMN topics TEXT")
    gl = {r[1] for r in conn.execute("PRAGMA table_info(gate_log)").fetchall()}
    if gl and "source" not in gl:
        conn.execute("ALTER TABLE gate_log ADD COLUMN source TEXT NOT NULL DEFAULT 'cli'")
    hc = {r[1] for r in conn.execute("PRAGMA table_info(human_check)").fetchall()}
    if hc and "via" not in hc:
        conn.execute("ALTER TABLE human_check ADD COLUMN via TEXT NOT NULL DEFAULT 'cli'")
    # A database written before topics existed holds exactly the aging corpus: label it,
    # so its abstracts, cards and findings stay reachable once topics filter everything.
    if conn.execute("SELECT COUNT(*) AS n FROM docs").fetchone()[0] and not conn.execute(
        "SELECT COUNT(*) AS n FROM doc_topic"
    ).fetchone()[0]:
        conn.execute("INSERT OR IGNORE INTO doc_topic (pmid, topic_key) SELECT pmid, 'aging' FROM docs")
        conn.execute(
            "INSERT OR IGNORE INTO settings (key, value) VALUES ('enabled_topics', '[\"aging\"]')"
        )
        # ... and record those (aging, species) pairs as ingested, so `cora setup` does not
        # re-download a corpus that is already here.
        conn.execute(
            """INSERT OR IGNORE INTO ingest_state (topic_key, species_key, query, n_pmids, stored, first_date, updated)
               SELECT 'aging', species_key, '(migrated from a pre-topics database)', COUNT(*), COUNT(*), ?, ?
               FROM doc_species GROUP BY species_key""",
            (today(), today()),
        )
    # A database from before `doc_pair`: rebuild the claims from the pairs known to have been
    # ingested. Where a paper has several species and topics this can over-claim, which is
    # the safe direction - it keeps a link too long, never drops one still in use.
    if not conn.execute("SELECT 1 FROM doc_pair LIMIT 1").fetchone():
        conn.execute(
            """INSERT OR IGNORE INTO doc_pair (pmid, topic_key, species_key)
               SELECT ds.pmid, dt.topic_key, ds.species_key
               FROM doc_species ds JOIN doc_topic dt ON dt.pmid = ds.pmid
               JOIN ingest_state i ON i.topic_key = dt.topic_key AND i.species_key = ds.species_key""")
    _migrate_card_topics(conn)


def _migrate_card_topics(conn: sqlite3.Connection) -> None:
    """Label cards written before topics existed as `aging` - the only topic there was.

    Without this they carry no topic and show under every topic's ledger, because an
    unlabelled card is shown rather than hidden.
    """
    try:
        rows = conn.execute("SELECT id, card_json FROM ledger WHERE topics IS NULL").fetchall()
    except sqlite3.OperationalError:
        return
    for r in rows:
        try:
            card = json.loads(r["card_json"])
        except (json.JSONDecodeError, TypeError):
            continue
        if not card.get("topics"):
            card["topics"] = ["aging"]
        conn.execute(
            "UPDATE ledger SET topics = ?, card_json = ? WHERE id = ?",
            (json.dumps(card["topics"]), json.dumps(card), r["id"]),
        )


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and initialise) the database. ':memory:' is allowed for tests."""
    target = str(path) if path is not None else str(config.DB_PATH)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=30.0)
    conn.row_factory = sqlite3.Row
    if target != ":memory:":
        # WAL lets the connector read while `cora setup` or `graph build` is writing, and
        # the longer busy timeout rides out the write itself instead of raising mid-turn.
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:  # a filesystem that cannot do WAL: keep the default
            pass
    conn.execute("PRAGMA busy_timeout=30000")
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


# --- docs -----------------------------------------------------------------

def species_labels(doc: dict) -> dict:
    """The species a card may claim this paper for, with comparators named apart.

    One list for both had the assistant writing "across mouse and naked mole-rat", which
    makes the animal without the trait an example of it.
    """
    out = {"species": [k for k in doc.get("species", []) if k not in config.CONTROL_SPECIES]}
    also = [k for k in doc.get("species", []) if k in config.CONTROL_SPECIES]
    if also:
        out["compared_against"] = also
    return out


def _row_to_doc(r) -> dict:
    d = dict(r)
    from . import config

    # `species`: every species this paper is linked to, comparators included. The
    # extractors MUST see those - attributing a mouse paper to `mouse` is the measurement
    # the comparator side exists to make, and filtering here once stored every comparator
    # finding under species_key '?' and silently disabled enrichment entirely.
    d["species"] = sorted((d.get("species") or "").split(",")) if d.get("species") else []
    # `panel_species`: the subset a card may claim as support. The gate, the evidence
    # band, `species_scope`, the dedupe key and `generate` read THIS, because a paper
    # linked to both sides (a naked mole-rat/mouse comparison, four of them in the aging
    # corpus) is evidence about the mole-rat alone and rendered "1 paper, 2 species".
    d["panel_species"] = [k for k in d["species"] if k not in config.CONTROL_SPECIES]
    d["comparator_species"] = [k for k in d["species"] if k in config.CONTROL_SPECIES]
    d["topics"] = sorted((d.get("topics") or "").split(",")) if d.get("topics") else []
    d["flags"] = json.loads(d["flags"]) if d.get("flags") else []
    d["pub_types"] = json.loads(d["pub_types"]) if d.get("pub_types") else None
    return d


# Species and topics come from correlated subqueries: two GROUP_CONCAT joins would
# multiply the rows against each other and inflate both lists.
_DOC_SELECT = """SELECT d.*,
       (SELECT GROUP_CONCAT(ds.species_key) FROM doc_species ds WHERE ds.pmid = d.pmid) AS species,
       (SELECT GROUP_CONCAT(dt.topic_key) FROM doc_topic dt WHERE dt.pmid = d.pmid) AS topics
  FROM docs d"""


def upsert_doc(conn: sqlite3.Connection, doc: dict, species_key: str | None, topic_key: str | None = None) -> None:
    before = conn.execute("SELECT abstract FROM docs WHERE pmid = ?", (doc["pmid"],)).fetchone()
    reread = before is not None and before["abstract"] != (doc.get("abstract") or "")
    conn.execute(
        """INSERT INTO docs (pmid, title, abstract, journal, pub_year, entrez_date, retrieved_at, snapshot_file, flags, pub_types)
           VALUES (:pmid, :title, :abstract, :journal, :pub_year, :entrez_date, :retrieved_at, :snapshot_file, :flags, :pub_types)
           ON CONFLICT(pmid) DO UPDATE SET
             title=excluded.title, abstract=excluded.abstract, journal=excluded.journal,
             pub_year=excluded.pub_year, entrez_date=excluded.entrez_date,
             retrieved_at=excluded.retrieved_at, snapshot_file=excluded.snapshot_file,
             flags=excluded.flags, pub_types=COALESCE(excluded.pub_types, docs.pub_types)""",
        {
            "pmid": doc["pmid"],
            "title": doc.get("title") or "",
            "abstract": doc.get("abstract") or "",
            "journal": doc.get("journal"),
            "pub_year": doc.get("pub_year"),
            "entrez_date": doc.get("entrez_date"),
            "retrieved_at": doc.get("retrieved_at") or now_iso(),
            "snapshot_file": doc.get("snapshot_file"),
            "flags": json.dumps(doc.get("flags") or []),
            "pub_types": json.dumps(doc["pub_types"]) if doc.get("pub_types") is not None else None,
        },
    )
    if species_key:
        reread |= conn.execute(
            "INSERT OR IGNORE INTO doc_species (pmid, species_key) VALUES (?, ?)",
            (doc["pmid"], species_key),
        ).rowcount > 0
    if reread:
        # Findings are filed per species from the text as it was. With new text or a new
        # species, the paper would count as read and mentioning nothing.
        conn.execute("DELETE FROM extraction WHERE pmid = ?", (doc["pmid"],))
    if topic_key:
        conn.execute(
            "INSERT OR IGNORE INTO doc_topic (pmid, topic_key) VALUES (?, ?)",
            (doc["pmid"], topic_key),
        )
    if species_key and topic_key:
        conn.execute(
            "INSERT OR IGNORE INTO doc_pair (pmid, topic_key, species_key) VALUES (?, ?, ?)",
            (doc["pmid"], topic_key, species_key),
        )


def set_doc_flags(conn: sqlite3.Connection, pmid: str, flags: list[str]) -> None:
    conn.execute("UPDATE docs SET flags = ? WHERE pmid = ?", (json.dumps(flags), pmid))
    conn.commit()


def get_docs(
    conn: sqlite3.Connection,
    species_keys: list[str] | None = None,
    topic_keys: list[str] | None = None,
    include_controls: bool = False,
) -> list[dict]:
    """Abstracts, optionally restricted to species and/or topics (an AND of both filters).

    Comparator papers are left out unless `include_controls`. This function feeds the
    retrieval index, so a mouse paper reaching it is a mouse paper a card can cite as
    evidence about a bowhead whale. Only the enrichment count wants them, and it asks
    for them by name.
    """
    from . import config

    where: list[str] = []
    args: list = []
    if not include_controls and config.CONTROL_SPECIES:
        ctl = sorted(config.CONTROL_SPECIES)
        if species_keys:
            species_keys = [k for k in species_keys if k not in config.CONTROL_SPECIES]
            if not species_keys:
                return []
        else:
            # Drop a paper only when EVERY species it is linked to is a comparator. A
            # paper comparing a naked mole-rat with a mouse carries both links and is one
            # of the most useful papers in the corpus; excluding it for mentioning a
            # mouse would quietly delete exactly the comparative work a card wants.
            where.append(
                "d.pmid NOT IN (SELECT pmid FROM doc_species GROUP BY pmid HAVING "
                f"SUM(CASE WHEN species_key IN ({','.join('?' * len(ctl))}) THEN 0 ELSE 1 END) = 0)"
            )
            args += ctl
    if species_keys:
        where.append(f"d.pmid IN (SELECT pmid FROM doc_species WHERE species_key IN ({','.join('?' * len(species_keys))}))")
        args += list(species_keys)
    if topic_keys:
        where.append(f"d.pmid IN (SELECT pmid FROM doc_topic WHERE topic_key IN ({','.join('?' * len(topic_keys))}))")
        args += list(topic_keys)
    q = _DOC_SELECT + ((" WHERE " + " AND ".join(where)) if where else "")
    return [_row_to_doc(r) for r in conn.execute(q, args).fetchall()]


def docs_by_pmid(conn: sqlite3.Connection, pmids: list[str], fulltext: bool = True,
                 include_controls: bool = False) -> dict[str, dict]:
    """The documents behind a set of PMIDs, with their stored full-text sections.

    Full text is attached by default because the citation gate reads this dict: leaving it
    off would silently narrow what a quote can be checked against, and a quote the gate
    cannot see is a quote the gate deletes. Pass `fulltext=False` only where the body text
    genuinely is not wanted (a listing, say) and the gate is not involved.

    Comparator-only papers are excluded by default, because the gate reads this dict: the
    gate would otherwise happily verify a quote from a mouse paper as evidence about a
    bowhead whale, which is the worst thing comparators could cause. The PMID then reads
    as absent from the corpus, which for the purpose of citing it is exactly what it is.
    """
    if not pmids:
        return {}
    marks = ",".join("?" * len(pmids))
    ctl = "" if include_controls else _not_control_only().replace("pmid IN", "d.pmid IN", 1)
    rows = conn.execute(f"{_DOC_SELECT} WHERE d.pmid IN ({marks}){ctl}", list(pmids)).fetchall()
    docs = {r["pmid"]: _row_to_doc(r) for r in rows}
    if fulltext and docs:
        for pmid, secs in sections_by_pmid(conn, list(docs)).items():
            docs[pmid]["sections"] = secs
        for r in conn.execute(
            f"SELECT * FROM fulltext WHERE pmid IN ({','.join('?' * len(docs))})", list(docs)
        ).fetchall():
            if r["pmid"] in docs:
                docs[r["pmid"]]["fulltext"] = dict(r)
    return docs


# SQLite built before 3.32 caps a statement at 999 host parameters. A passage index over
# a multi-topic corpus asks about several thousand PMIDs at once, so the binding has to be
# chunked - otherwise `search_passages` raises "too many SQL variables" on exactly the
# older interpreters `requires-python = ">=3.10"` still admits.
SQL_VARS = 900


def _in_chunks(conn, sql: str, pmids: list[str], extra: list | None = None):
    """Run `sql` once per chunk of PMIDs, so no statement exceeds the parameter cap.

    `sql` must contain a single `{marks}` placeholder for the IN list.
    """
    for i in range(0, len(pmids), SQL_VARS):
        chunk = pmids[i : i + SQL_VARS]
        marks = ",".join("?" * len(chunk))
        yield from conn.execute(sql.format(marks=marks), list(chunk) + list(extra or []))


def species_by_pmid(conn: sqlite3.Connection, pmids: list[str]) -> dict[str, list[str]]:
    if not pmids:
        return {}
    uniq = sorted(set(pmids))
    out: dict[str, list[str]] = {}
    for r in _in_chunks(conn, "SELECT pmid, species_key FROM doc_species "
                              "WHERE pmid IN ({marks}) ORDER BY pmid, species_key", uniq):
        out.setdefault(r["pmid"], []).append(r["species_key"])
    return out


def sections_by_pmid(conn: sqlite3.Connection, pmids: list[str]) -> dict[str, list[dict]]:
    if not pmids:
        return {}
    out: dict[str, list[dict]] = {}
    for r in _in_chunks(conn, "SELECT pmid, ord, kind, path, text FROM fulltext_section "
                              "WHERE pmid IN ({marks}) ORDER BY pmid, ord", list(pmids)):
        out.setdefault(r["pmid"], []).append(dict(r))
    return out


def have_fulltext(conn: sqlite3.Connection, pmids: list[str]) -> set[str]:
    """Which of these PMIDs have a stored body.

    `get_docs` (and so the BM25 index) does not carry sections, only `docs_by_pmid` does.
    A caller holding index hits therefore cannot tell whether a body exists without this,
    and reading `doc.get("sections")` off such a hit silently answers "no" for every paper.
    """
    if not pmids:
        return set()
    return {r["pmid"] for r in _in_chunks(
        conn, "SELECT DISTINCT pmid FROM fulltext_section WHERE pmid IN ({marks})", list(pmids))}


def fulltext_rows(conn: sqlite3.Connection, pmids: list[str] | None = None) -> dict[str, dict]:
    if pmids is not None:
        if not pmids:
            return {}
        marks = ",".join("?" * len(pmids))
        rows = conn.execute(f"SELECT * FROM fulltext WHERE pmid IN ({marks})", list(pmids)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM fulltext").fetchall()
    return {r["pmid"]: dict(r) for r in rows}


def not_control_only_sql(column: str = "pmid") -> str:
    """The same filter as `_not_control_only`, for a query that names its pmid column.

    Exported so every path that can hand text to a model - retrieval, the passage index,
    the gate - uses one definition of "quotable", rather than three that can drift apart.
    """
    frag = _not_control_only()
    if not frag:
        return "1"
    return frag.replace(" AND pmid IN", f"{column} IN", 1).strip()


def _not_control_only() -> str:
    """SQL fragment keeping papers that are about at least one panel species.

    Comparator papers are deliberately never fetched in full text, so counting them in a
    coverage figure halves it: the aging corpus read 20% instead of 54% the moment
    comparators arrived. Coverage is a statement about the papers Cora quotes from.
    """
    from . import config

    if not config.CONTROL_SPECIES:
        return ""
    keys = ",".join("'" + k.replace("'", "''") + "'" for k in sorted(config.CONTROL_SPECIES))
    return (" AND pmid IN (SELECT pmid FROM doc_species GROUP BY pmid HAVING "
            f"SUM(CASE WHEN species_key IN ({keys}) THEN 0 ELSE 1 END) > 0)")


def fulltext_stats(conn: sqlite3.Connection, topic_keys: list[str] | None = None,
                   include_controls: bool = False) -> dict:
    """How much of the corpus Cora actually holds the body of.

    Comparator papers are excluded by default: they are counted, never quoted, and no
    full text is fetched for them, so including them only deflates the coverage figure.
    """
    where, args = "" if include_controls else _not_control_only(), []
    if topic_keys:
        marks = ",".join("?" * len(topic_keys))
        where += f" AND pmid IN (SELECT pmid FROM doc_topic WHERE topic_key IN ({marks}))"
        args = list(topic_keys)
    docs = conn.execute(f"SELECT COUNT(*) AS n FROM docs WHERE 1{where}", args).fetchone()["n"]
    by_status = {
        r["status"]: r["n"]
        for r in conn.execute(
            f"SELECT status, COUNT(*) AS n FROM fulltext WHERE 1{where} GROUP BY status", args
        ).fetchall()
    }
    agg = conn.execute(
        "SELECT COALESCE(SUM(n_chars),0) AS chars, COALESCE(SUM(n_sections),0) AS secs, "
        f"COALESCE(SUM(open_licence),0) AS open FROM fulltext WHERE status='ok'{where}",
        args,
    ).fetchone()
    ok = by_status.get("ok", 0)
    return {
        "docs": docs,
        "tried": sum(by_status.values()),
        "with_fulltext": ok,
        "no_body": by_status.get("no_body", 0),
        "not_in_pmc": by_status.get("not_in_pmc", 0),
        "open_licence": agg["open"],
        "chars": agg["chars"],
        "sections": agg["secs"],
        "coverage": (ok / docs) if docs else 0.0,
    }


def count_docs(conn: sqlite3.Connection, topic_keys: list[str] | None = None,
               include_controls: bool = False) -> int:
    """Unique abstracts. Summing count_docs_by_species double-counts papers about two species.

    Comparator papers are excluded by default. "Cora holds 1,841 papers" would be a
    misleading thing to print when 1,172 of them exist only to be counted against the
    other 669 and can never be quoted; `count_control_docs` reports those separately.
    """
    ctl = "" if include_controls else _not_control_only()
    if topic_keys:
        marks = ",".join("?" * len(topic_keys))
        return conn.execute(
            f"SELECT COUNT(DISTINCT pmid) AS n FROM doc_topic WHERE topic_key IN ({marks})"
            + ctl,
            list(topic_keys),
        ).fetchone()["n"]
    return conn.execute(f"SELECT COUNT(*) AS n FROM docs WHERE 1{ctl}").fetchone()["n"]


def count_control_docs(conn: sqlite3.Connection, topic_keys: list[str] | None = None) -> int:
    """Comparator papers: counted for the enrichment test, never quotable as evidence."""
    from . import config

    if not config.CONTROL_SPECIES:
        return 0
    keys = sorted(config.CONTROL_SPECIES)
    marks = ",".join("?" * len(keys))
    q = (f"SELECT COUNT(DISTINCT pmid) AS n FROM doc_species WHERE species_key IN ({marks})"
         + _not_control_only().replace(" AND pmid IN (SELECT", " AND pmid NOT IN (SELECT", 1))
    args: list = list(keys)
    if topic_keys:
        tm = ",".join("?" * len(topic_keys))
        q += f" AND pmid IN (SELECT pmid FROM doc_topic WHERE topic_key IN ({tm}))"
        args += list(topic_keys)
    return conn.execute(q, args).fetchone()["n"]


def count_docs_by_species(conn: sqlite3.Connection, topic_keys: list[str] | None = None) -> dict[str, int]:
    """Papers per species. Scoped to topics, the species are also limited to their panels:
    a paper found by two topics carries both their species links, and counting an elephant
    under `aging` because a cancer-resistance query also found that paper is just wrong."""
    if topic_keys:
        from . import topics as topics_mod

        panel = topics_mod.species_for(list(topic_keys), conn)
        if not panel:
            return {}
        marks = ",".join("?" * len(topic_keys))
        sp_marks = ",".join("?" * len(panel))
        rows = conn.execute(
            f"""SELECT ds.species_key, COUNT(DISTINCT ds.pmid) AS n FROM doc_species ds
                WHERE ds.pmid IN (SELECT pmid FROM doc_topic WHERE topic_key IN ({marks}))
                  AND ds.species_key IN ({sp_marks})
                GROUP BY ds.species_key""",
            [*topic_keys, *panel],
        ).fetchall()
    else:
        rows = conn.execute("SELECT species_key, COUNT(*) AS n FROM doc_species GROUP BY species_key").fetchall()
    return {r["species_key"]: r["n"] for r in rows}


def count_docs_by_topic(conn: sqlite3.Connection, include_controls: bool = False) -> dict[str, int]:
    """Papers per topic, panel only by default - so it reconciles with `count_docs`.

    Printed side by side, "aging: 1841" next to a corpus total of 669 reads as a bug in
    one of them.
    """
    rows = conn.execute(
        f"SELECT topic_key, COUNT(*) AS n FROM doc_topic WHERE 1"
        f"{'' if include_controls else _not_control_only()} GROUP BY topic_key"
    ).fetchall()
    return {r["topic_key"]: r["n"] for r in rows}


# --- topics: enabled set, custom topics, per-pair ingest state --------------------

def get_setting(conn: sqlite3.Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row else None


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )
    conn.commit()


def enabled_topics(conn: sqlite3.Connection) -> list[str]:
    raw = get_setting(conn, "enabled_topics")
    if not raw:
        return []
    try:
        val = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [str(x) for x in val] if isinstance(val, list) else []


def set_enabled_topics(conn: sqlite3.Connection, keys: list[str]) -> None:
    set_setting(conn, "enabled_topics", json.dumps(list(keys)))


def custom_topic_rows(conn: sqlite3.Connection) -> list[str]:
    try:
        rows = conn.execute("SELECT spec_json FROM custom_topics ORDER BY created_at, key").fetchall()
    except sqlite3.OperationalError:  # database from before custom topics existed
        return []
    return [r["spec_json"] for r in rows]


def save_custom_topic(conn: sqlite3.Connection, key: str, spec_json: str) -> None:
    conn.execute(
        """INSERT INTO custom_topics (key, spec_json, created_at) VALUES (?, ?, ?)
           ON CONFLICT(key) DO UPDATE SET spec_json = excluded.spec_json""",
        (key, spec_json, now_iso()),
    )
    # The vocabulary may have changed, and a paper read for the old one says nothing about a
    # mechanism added since: it would count as "read, and does not mention it".
    conn.execute("DELETE FROM extraction WHERE topic_key = ?", (key,))
    conn.commit()


def delete_custom_topic(conn: sqlite3.Connection, key: str) -> bool:
    cur = conn.execute("DELETE FROM custom_topics WHERE key = ?", (key,))
    conn.commit()
    return cur.rowcount > 0


def record_ingest(
    conn: sqlite3.Connection,
    topic_key: str,
    species_key: str,
    query: str,
    n_pmids: int,
    stored: int,
    accumulate: bool = False,
) -> None:
    """Record that a (topic, species) pair was fetched.

    `accumulate` is for the incremental re-check, which stores only what is new. A full
    ingest replaces the count instead: adding to it made `--refresh` double every number.
    """
    stored_expr = "ingest_state.stored + excluded.stored" if accumulate else "excluded.stored"
    conn.execute(
        f"""INSERT INTO ingest_state (topic_key, species_key, query, n_pmids, stored, first_date, updated)
           VALUES (?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(topic_key, species_key) DO UPDATE SET
             query = excluded.query, n_pmids = excluded.n_pmids,
             stored = {stored_expr}, updated = excluded.updated""",
        (topic_key, species_key, query, n_pmids, stored, today(), today()),
    )
    conn.commit()


def forget_topic(conn: sqlite3.Connection, topic_key: str) -> int:
    """Unlink a topic's papers and forget it was ingested. The abstracts themselves stay.

    Deleting them would break the provenance of any card that cites one - the citation gate
    checks a quote against the stored abstract - so a removed topic releases its links and
    leaves the text alone.
    """
    n = conn.execute("DELETE FROM doc_topic WHERE topic_key = ?", (topic_key,)).rowcount
    for table in ("ingest_state", "doc_pair", "extraction"):
        conn.execute(f"DELETE FROM {table} WHERE topic_key = ?", (topic_key,))
    conn.commit()
    return n


def release_pair(conn: sqlite3.Connection, topic_key: str, species_key: str, pmids: list[str],
                 keep_text: bool = False) -> None:
    """Withdraw one (topic, species) sample's claim on some papers.

    Only that claim is deleted outright. Every other link follows from the claims left: the
    species link while any topic drew the paper for that species, the topic link while any
    species of that topic did, and the paper itself while any species is linked to it.

    `keep_text` is for panel papers: they leave the topic, but a card may cite them and the
    gate checks its quote against the stored abstract, so the paper and its species stay.
    """
    for i in range(0, len(pmids), 400):
        chunk = pmids[i:i + 400]
        marks = ",".join("?" * len(chunk))
        conn.execute(f"DELETE FROM doc_pair WHERE topic_key = ? AND species_key = ? AND pmid IN ({marks})",
                     [topic_key, species_key, *chunk])
        for table in ("doc_topic", "extraction"):
            conn.execute(
                f"""DELETE FROM {table} WHERE topic_key = ? AND pmid IN ({marks})
                    AND pmid NOT IN (SELECT pmid FROM doc_pair WHERE topic_key = ?)""",
                [topic_key, *chunk, topic_key])
        if keep_text:
            continue
        conn.execute(
            f"""DELETE FROM doc_species WHERE species_key = ? AND pmid IN ({marks})
                AND pmid NOT IN (SELECT pmid FROM doc_pair WHERE species_key = ?)""",
            [species_key, *chunk, species_key])
        # Findings are per species, so a paper that stays for another species must still
        # lose the ones filed under this one.
        conn.execute(
            f"""DELETE FROM findings WHERE species_key = ? AND pmid IN ({marks})
                AND pmid NOT IN (SELECT pmid FROM doc_species WHERE species_key = ?)""",
            [species_key, *chunk, species_key])
        for table in ("findings", "extraction", "fulltext_section", "fulltext", "docs"):
            conn.execute(f"DELETE FROM {table} WHERE pmid IN ({marks}) "
                         "AND pmid NOT IN (SELECT pmid FROM doc_species)", chunk)
    conn.commit()


def record_extraction(conn: sqlite3.Connection, pmid: str, topic_keys: list[str], extractor: str) -> None:
    conn.executemany(
        "INSERT OR IGNORE INTO extraction (pmid, topic_key, extractor) VALUES (?, ?, ?)",
        [(pmid, t, extractor) for t in topic_keys])


def forget_ingest_state(conn: sqlite3.Connection, topic_key: str) -> int:
    """Forget that a topic's pairs were fetched, so the next `cora setup` fetches them again.

    Used when a topic's query changes: the stored abstracts were collected under the old
    terms, and nothing else would ever notice.
    """
    n = conn.execute("DELETE FROM ingest_state WHERE topic_key = ?", (topic_key,)).rowcount
    conn.commit()
    return n


def ingested_pairs(conn: sqlite3.Connection) -> set[tuple[str, str]]:
    try:
        rows = conn.execute("SELECT topic_key, species_key FROM ingest_state").fetchall()
    except sqlite3.OperationalError:
        return set()
    return {(r["topic_key"], r["species_key"]) for r in rows}


# --- events & logs -----------------------------------------------------------

def log_event(conn: sqlite3.Connection, kind: str, payload: dict | None = None) -> None:
    conn.execute(
        "INSERT INTO events (kind, payload, created_at) VALUES (?, ?, ?)",
        (kind, json.dumps(payload) if payload is not None else None, now_iso()),
    )
    conn.commit()


def log_pattern(conn: sqlite3.Connection, card_id: str | None, pc) -> None:
    conn.execute(
        """INSERT INTO pattern_log (card_id, judged, judge_model, supported, strength, passed, reason, retried, disagreement, mechanical_flags, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            card_id, int(pc.judged), pc.judge_model, pc.supported, pc.strength, int(pc.passed), pc.reason,
            int(pc.retried), int(pc.disagreement), json.dumps(pc.mechanical_strong_words), now_iso(),
        ),
    )
    conn.commit()


def log_gate(conn: sqlite3.Connection, card_id: str | None, n_items: int, n_passed: int, reasons: list[str], source: str = "cli") -> None:
    """`source` separates where the draft came from: the CLI, the connector, or a connector
    retry after the gate rejected something. Retries are excluded from the headline
    fabrication rate, which would otherwise improve just because a caller tried again."""
    conn.execute(
        "INSERT INTO gate_log (card_id, n_items, n_passed, n_failed, reasons, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (card_id, n_items, n_passed, n_items - n_passed, json.dumps(reasons), source, now_iso()),
    )
    conn.commit()


def log_human_check(conn: sqlite3.Connection, card_id: str, supported: str, strength: str, passed: bool, note: str = "", via: str = "cli", commit: bool = True) -> None:
    """`commit=False` lets the caller fold this into a wider transaction, so a verdict and
    the card it changes are written together or not at all."""
    conn.execute(
        "INSERT INTO human_check (card_id, supported, strength, passed, note, via, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (card_id, supported, strength, int(passed), note, via, now_iso()),
    )
    if commit:
        conn.commit()


def human_checks(conn: sqlite3.Connection, card_id: str | None = None) -> list[dict]:
    if card_id:
        rows = conn.execute("SELECT * FROM human_check WHERE card_id = ? ORDER BY id", (card_id,)).fetchall()
    else:
        rows = conn.execute("SELECT * FROM human_check ORDER BY id").fetchall()
    return [dict(r) for r in rows]


def log_recheck(conn: sqlite3.Connection, n_new: int, n_gone: int, n_cards_touched: int, n_flags: int, report_json: str) -> None:
    conn.execute(
        "INSERT INTO recheck_log (created_at, n_new, n_gone, n_cards_touched, n_flags, report_json) VALUES (?, ?, ?, ?, ?, ?)",
        (now_iso(), n_new, n_gone, n_cards_touched, n_flags, report_json),
    )
    conn.commit()


# --- card updates (what changed for a card) --------------------------------------

def add_card_update(conn: sqlite3.Connection, card_id: str, pmid: str, reason: str) -> bool:
    """Record a touch; returns False if this exact touch was already recorded."""
    cur = conn.execute(
        "INSERT OR IGNORE INTO card_updates (card_id, pmid, reason, created_at) VALUES (?, ?, ?, ?)",
        (card_id, pmid, reason, now_iso()),
    )
    conn.commit()
    return cur.rowcount == 1


def has_card_update(conn: sqlite3.Connection, card_id: str, pmid: str, reason: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM card_updates WHERE card_id = ? AND pmid = ? AND reason = ? LIMIT 1", (card_id, pmid, reason)
    ).fetchone()
    return row is not None


def card_updates(conn: sqlite3.Connection, card_id: str) -> list[dict]:
    rows = conn.execute(
        "SELECT pmid, reason, seen, created_at FROM card_updates WHERE card_id = ? ORDER BY id", (card_id,)
    ).fetchall()
    return [dict(r) for r in rows]


def unseen_update_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute("SELECT card_id, COUNT(*) AS n FROM card_updates WHERE seen = 0 GROUP BY card_id").fetchall()
    return {r["card_id"]: r["n"] for r in rows}


def mark_updates_seen(conn: sqlite3.Connection, card_id: str) -> None:
    conn.execute("UPDATE card_updates SET seen = 1 WHERE card_id = ?", (card_id,))
    conn.commit()
