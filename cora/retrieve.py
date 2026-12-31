"""BM25 retrieval over stored abstracts. Small corpus, no vector store needed in P0.5."""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")
_STOP = {
    "the", "a", "an", "of", "in", "and", "or", "to", "is", "are", "was", "were", "for", "on",
    "with", "by", "as", "that", "this", "these", "those", "we", "our", "be", "it", "its", "at",
    "from", "which", "than", "but", "not", "has", "have", "had", "been", "their", "also", "may",
}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class Index:
    def __init__(self, docs: list[dict]):
        self.docs = docs
        self._tokens = [tokenize(f"{d.get('title', '')} {d.get('abstract', '')}") for d in docs]
        self._bm25 = BM25Okapi(self._tokens) if docs else None

    def search(self, query: str, k: int = 8, species_keys: list[str] | None = None) -> list[tuple[dict, float]]:
        """Rank by BM25, but *filter* by term overlap: on a tiny corpus BM25's IDF goes
        non-positive for terms every document contains, so `score > 0` would drop real hits."""
        if not self.docs or self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        qset = set(q)
        scores = self._bm25.get_scores(q)
        wanted = set(species_keys) if species_keys else None
        hits = []
        for d, s, toks in zip(self.docs, scores, self._tokens):
            overlap = len(qset & set(toks))
            if overlap == 0:
                continue
            if wanted is not None and not (wanted & set(d.get("species", []))):
                continue
            hits.append((d, float(s), overlap))
        hits.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return [(d, s) for d, s, _ in hits[:k]]


def build_index(conn, species_keys: list[str] | None = None, topic_keys: list[str] | None = None) -> Index:
    from . import db

    return Index(db.get_docs(conn, species_keys, topic_keys))


# --- passages: retrieval inside the papers ------------------------------------------
#
# An abstract index answers "which paper is about this?". That is the wrong question once
# the full text is here: the sentence that decides whether to believe a paper is in its
# methods, and the abstract never mentions it. A passage index answers "where in these
# papers is this actually measured?" - which is what a card needs to quote.

SNIPPET = 700


class PassageIndex:
    """BM25 over stored full-text sections, each section its own retrievable unit."""

    def __init__(self, passages: list[dict]):
        self.passages = passages
        self._tokens = [tokenize(f"{p.get('path', '')} {p.get('text', '')}") for p in passages]
        self._bm25 = BM25Okapi(self._tokens) if passages else None

    def search(self, query: str, k: int = 8, kinds: list[str] | None = None,
               pmids: list[str] | None = None, species_keys: list[str] | None = None) -> list[tuple[dict, float]]:
        if not self.passages or self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        qset = set(q)
        scores = self._bm25.get_scores(q)
        want_kind = set(kinds) if kinds else None
        want_pmid = set(str(p) for p in pmids) if pmids else None
        want_sp = set(species_keys) if species_keys else None
        hits = []
        for p, s, toks in zip(self.passages, scores, self._tokens):
            # Same rule as Index.search: on a small corpus BM25's IDF goes non-positive for
            # common terms, so filter by overlap rather than by a positive score.
            overlap = len(qset & set(toks))
            if not overlap:
                continue
            if want_kind and p.get("kind") not in want_kind:
                continue
            if want_pmid and str(p.get("pmid")) not in want_pmid:
                continue
            if want_sp and not (want_sp & set(p.get("species") or [])):
                continue
            hits.append((p, float(s), overlap))
        hits.sort(key=lambda x: (x[1], x[2]), reverse=True)
        return [(p, s) for p, s, _ in hits[:k]]


def snippet(text: str, query: str, width: int = SNIPPET) -> str:
    """The part of a section worth showing: a window around its densest match.

    Returned text is a verbatim slice, cut at sentence or paragraph boundaries where it
    can be, so a quote copied out of it still passes the citation gate.
    """
    if len(text) <= width:
        return text
    q = set(tokenize(query))
    if not q:
        return text[:width].rsplit(" ", 1)[0]
    best, best_score = 0, -1
    step = max(1, width // 4)
    for start in range(0, max(1, len(text) - width + step), step):
        window = text[start : start + width]
        score = len(q & set(tokenize(window)))
        if score > best_score:
            best, best_score = start, score
    start = max(0, best - 60)
    cut = text[start : best + width]
    # Trim to a boundary so the snippet starts and ends on whole words - but only when
    # the cut really does start mid-sentence. Trimming unconditionally threw away the
    # opening sentence even when the window began at the start of the section, which is
    # exactly where the best match often is: a search for "fibroblasts isolated naked
    # mole-rats" returned a passage containing none of those words.
    if start > 0:
        head = re.search(r"(?:\n\n|(?<=[.!?]) )", cut[:200])
        if head:
            cut = cut[head.end():]
    tail = max(cut.rfind(". "), cut.rfind("\n\n"))
    if tail > width // 2:
        cut = cut[: tail + 1]
    return cut.strip()


# Rebuilding tokenises the whole stored body - 14M characters across 6,000 sections on a
# single-topic corpus, more with several enabled. A connector calls `search_passages`
# repeatedly in one conversation, and paying that each time reads as a hang. Keyed by the
# scope and by how much text is stored, so an ingest or a `--refresh` invalidates it.
_PASSAGE_CACHE: dict[tuple, PassageIndex] = {}
_PASSAGE_CACHE_MAX = 4


def passage_cache_clear() -> None:
    _PASSAGE_CACHE.clear()


def build_passage_index(conn, topic_keys: list[str] | None = None,
                        species_keys: list[str] | None = None) -> PassageIndex:
    from . import db

    stamp = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(n_chars), 0) FROM fulltext").fetchone()
    topics = conn.execute("SELECT COUNT(*) FROM doc_topic").fetchone()[0]
    # Keyed by the database file too: two corpora agreeing on (rows, chars) - two empty
    # ones, or two freshly seeded ones - would otherwise be served each other's index.
    # `doc_topic` is counted because adding topic rows for papers whose body is already
    # stored changes what is in scope without changing either of the other numbers.
    db_id = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    key = (db_id, tuple(sorted(topic_keys or ())), tuple(sorted(species_keys or ())),
           tuple(stamp), topics)
    cached = _PASSAGE_CACHE.get(key)
    if cached is not None:
        return cached

    where, args = [], []
    if topic_keys:
        where.append(f"s.pmid IN (SELECT pmid FROM doc_topic WHERE topic_key IN ({','.join('?' * len(topic_keys))}))")
        args += list(topic_keys)
    if species_keys:
        where.append(f"s.pmid IN (SELECT pmid FROM doc_species WHERE species_key IN ({','.join('?' * len(species_keys))}))")
        args += list(species_keys)
    # A comparator paper is counted against the panel, never quoted from it. This index
    # feeds `search_passages`, which hands text straight to a model to quote, so the filter
    # has to be here as well as in `get_docs` - `build_index` goes through `get_docs` and is
    # already covered, but this query reaches `fulltext_section` directly.
    where.append(db.not_control_only_sql("s.pmid"))
    sql = ("SELECT s.pmid, s.ord, s.kind, s.path, s.text, d.title, d.pub_year, d.journal "
           "FROM fulltext_section s JOIN docs d ON d.pmid = s.pmid")
    if where:
        sql += " WHERE " + " AND ".join(where)
    rows = [dict(r) for r in conn.execute(sql, args).fetchall()]
    species = db.species_by_pmid(conn, [r["pmid"] for r in rows]) if rows else {}
    for r in rows:
        r["species"] = species.get(r["pmid"], [])
    index = PassageIndex(rows)
    if len(_PASSAGE_CACHE) >= _PASSAGE_CACHE_MAX:
        _PASSAGE_CACHE.pop(next(iter(_PASSAGE_CACHE)))
    _PASSAGE_CACHE[key] = index
    return index
