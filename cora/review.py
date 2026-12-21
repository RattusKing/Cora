"""The review page's data: a card laid out so a person can actually judge it.

The citation gate proves a quote's words appear in the paper. It cannot tell you whether
they mean what the card implies - a sentence lifted out of its paragraph can be verbatim
and still misleading. That judgement is the user's, and it is the only independent check a
connector card ever gets, so this module exists to make it quick and honest:

- every quote is shown **inside its own abstract**, with the surrounding text, so the
  context is visible without leaving the page;
- the things that change what a quote is worth are stated next to it: whether the paper is
  a review rather than a primary study, whether it has been retracted or corrected, how
  old it is, and whether the quote came from the title rather than the body;
- what the gate already deleted is shown too, because a card that needed three tries is
  different from one that did not.

Nothing here calls a model. It reformats what Cora already verified.

**The highlight is never guessed.** The gate compares text that has been NFKC-normalised,
punctuation-folded, whitespace-collapsed and casefolded, so the quote usually does not
appear literally in the stored abstract. `locate` maps the match back to real offsets and
*verifies* the mapping before using it; if anything does not line up it returns no
highlight rather than a wrong one, and the page says the quote could not be located.
"""

from __future__ import annotations

import re
import unicodedata

from . import config, db, graph, ledger, topics
from .connect import AWAITING_HUMAN, HUMAN_STRENGTH, HUMAN_SUPPORTED, PUBMED, strong_words_in
from .card import EvidenceItem
from .gate import _MAP, _WS, check_item, normalize

# A paper old enough that "has this been superseded?" is worth asking.
OLD_YEARS = 20


def _normalize_with_map(s: str) -> tuple[str, list[int]]:
    """Normalise like `gate.normalize`, tracking where each output character came from.

    Returns (normalized, source_index) where source_index[i] is the offset in `s` of the
    character that produced normalized[i]. The caller must check `_mapping_is_sound`
    before trusting it: per-character NFKC is not always identical to NFKC over the whole
    string (combining marks can compose across characters), and a wrong offset would
    highlight the wrong words.
    """
    out: list[str] = []
    src: list[int] = []
    pending_space = False
    for i, ch in enumerate(s or ""):
        ch = _MAP.get(ch, ch)
        piece = unicodedata.normalize("NFKC", ch)
        if _WS.fullmatch(piece) or (piece and piece.isspace()):
            pending_space = bool(out)  # leading whitespace is dropped, as strip() would
            continue
        if pending_space:
            out.append(" ")
            src.append(i)
            pending_space = False
        for c in piece:
            out.append(c)
            src.append(i)
    return "".join(out), src


def _mapping_is_sound(original: str, normalized: str, src: list[int]) -> bool:
    """The per-character walk must agree with the real normaliser, and stay in bounds."""
    return (
        normalized == normalize(original)
        and len(src) == len(normalized)
        and all(0 <= j < len(original) for j in src)
    )


def locate(quote: str, text: str) -> tuple[int, int] | None:
    """Offsets of `quote` within `text`, matched exactly as the gate matches.

    None when the quote is not there, or when the offsets cannot be trusted.
    """
    if not quote or not text:
        return None
    norm_text, src = _normalize_with_map(text)
    if not _mapping_is_sound(text, norm_text, src):
        return None
    needle = normalize(quote).casefold()
    if not needle:
        return None
    pos = norm_text.casefold().find(needle)
    if pos < 0:
        return None
    start = src[pos]
    last = src[pos + len(needle) - 1]
    # `last` is the first character of whatever produced the final normalised character;
    # walk to the end of that source character's contribution.
    end = last + 1
    while end < len(text) and not _normalize_with_map(text[start:end])[0].casefold().endswith(needle[-1:]):
        end += 1
    if normalize(text[start:end]).casefold() != needle:
        return None  # would highlight the wrong span: show none
    return start, end


def quote_in_context(quote: str, doc: dict) -> dict:
    """Where a quote sits in its paper, ready to render.

    Highlighting is tied to the gate: if `check_item` would not accept this quote for this
    paper, nothing is marked. A stored card's quotes have all passed, so this is a belt on
    top of braces - but it keeps the page's promise ("this is what Cora verified") true by
    construction rather than by assumption.
    """
    abstract = doc.get("abstract") or ""
    title = doc.get("title") or ""
    pmid = str(doc.get("pmid") or "")
    if check_item(EvidenceItem(pmid=pmid, quote=quote), {pmid: doc}) is not None:
        return {
            "found_in": "unverified",
            "before": "", "quote": "", "after": abstract,
            "highlighted": False,
            "note": "Cora cannot verify this quote against the stored paper, so nothing is "
                    "marked. Treat the quote itself with suspicion.",
        }
    span = locate(quote, abstract)
    if span:
        start, end = span
        return {
            "found_in": "abstract",
            "before": abstract[:start],
            "quote": abstract[start:end],
            "after": abstract[end:],
            "highlighted": True,
        }
    span = locate(quote, title)
    if span:
        start, end = span
        return {
            "found_in": "title",
            "before": title[:start],
            "quote": title[start:end],
            "after": title[end:],
            "highlighted": True,
            "note": "This quote is the paper's title, not a sentence from the abstract. "
                    "A title states a conclusion without its qualifications.",
        }
    # The gate verified this quote, so failing to place it means the normalisation could
    # not be mapped back safely. Show the whole abstract and say so, never a guessed span.
    return {
        "found_in": "unplaced",
        "before": "",
        "quote": "",
        "after": abstract,
        "highlighted": False,
        "note": "Cora verified this quote against the paper but could not mark its exact "
                "position here (unusual characters in the text). The full abstract is shown.",
    }


def _paper_warnings(doc: dict) -> list[dict]:
    """What changes what a quote is worth, stated next to it."""
    out: list[dict] = []
    flags = doc.get("flags") or []
    for f in flags:
        kind = f.split(":")[0].lower()
        if "retract" in kind:
            out.append({"level": "high", "text": f"This paper is retracted or has a retraction notice ({f}). "
                                                 "Do not rely on it."})
        elif "erratum" in kind:
            out.append({"level": "high", "text": f"This paper has a correction ({f}). Check the correction "
                                                 "before trusting the quote."})
        elif "concern" in kind:
            out.append({"level": "high", "text": f"An expression of concern has been published ({f})."})
        else:
            out.append({"level": "high", "text": f"Flagged: {f}"})
    if graph.classify_pub_types(doc.get("pub_types")) == "review":
        out.append({"level": "medium",
                    "text": "This is a review or commentary, not a primary study. It reports what other "
                            "papers found, so a quote from it is second-hand."})
    if doc.get("pub_types") is None:
        out.append({"level": "low",
                    "text": "Cora does not know this paper's publication type, so it cannot tell you "
                            "whether it is a primary study or a review."})
    year = doc.get("pub_year")
    if year and (db.today()[:4].isdigit()) and int(db.today()[:4]) - int(year) >= OLD_YEARS:
        out.append({"level": "low", "text": f"Published {int(db.today()[:4]) - int(year)} years ago ({year}); "
                                            "later work may have revised this."})
    return out


def card_for_review(conn, card_id: str) -> dict:
    """Everything a person needs to judge one card, and nothing that would nudge them."""
    card = ledger.get(conn, card_id)
    if card is None:
        raise KeyError(card_id)
    row = ledger.get_row(conn, card_id)
    docs = db.docs_by_pmid(conn, [e.pmid for e in card.draft.evidence])

    evidence = []
    for item in card.draft.evidence:
        doc = docs.get(item.pmid, {})
        evidence.append({
            "pmid": item.pmid,
            "url": PUBMED.format(item.pmid),
            "note": item.note,
            "title": doc.get("title", ""),
            "year": doc.get("pub_year"),
            "journal": doc.get("journal"),
            "species": doc.get("species", []),
            "publication_types": doc.get("pub_types") or [],
            "is_review": graph.classify_pub_types(doc.get("pub_types")) == "review",
            "warnings": _paper_warnings(doc),
            "context": quote_in_context(item.quote, doc),
        })

    strong = strong_words_in(card.draft.pattern)
    pc = card.pattern_check
    checks = db.human_checks(conn, card_id)
    return {
        "id": card.id,
        "created_at": card.created_at,
        "query": card.query,
        "topics": card.topics,
        "status": card.status,
        "state": row["state"] if row else None,
        "pattern": card.draft.pattern,
        "objection": card.draft.objection,
        "desk_check": card.draft.desk_check.step,
        "human_lever": card.draft.human_lever.model_dump(),
        "evidence_band": card.evidence_band.label,
        "species": card.species_scope,
        "evidence": evidence,
        "deleted_by_the_gate": [
            {**f, "url": PUBMED.format(f["pmid"])} for f in card.gate.failed
        ],
        "gate": {
            "submitted": card.gate.n_items,
            "verified": card.gate.n_passed,
            "deleted": card.gate.n_failed,
        },
        "strong_language": {
            "words": strong,
            "machine_checked": bool(pc and pc.judged),
            "note": _strength_note(strong, pc),
        },
        "convergence": card.convergence or [],
        "awaiting_check": AWAITING_HUMAN in card.flags,
        "previous_checks": [
            {k: c[k] for k in ("supported", "strength", "passed", "note", "via", "created_at")}
            for c in checks
        ],
        "questions": QUESTIONS,
    }


def _strength_note(strong: list[str], pc) -> str:
    if pc is not None and pc.judged:
        return ("A second model judged this pattern against its quotes. Your reading still "
                "decides: it is the only check that has read the papers as a person would.")
    if strong:
        return ("This pattern uses " + ", ".join(f'"{w}"' for w in strong) +
                ". No model checked whether the sources support language that strong - Cora "
                "only looked for those words somewhere in the quotes, which is not the same "
                "thing. Read the quotes and decide.")
    return ("No second model checked this pattern. Cora found no strong or causal words in "
            "it, which is a word-level test, not a judgement about meaning.")


QUESTIONS = [
    {
        "key": "supported",
        "question": "Do the quotes, read in their own context, support this pattern?",
        "options": [
            {"value": "yes", "label": "Yes", "help": "The sources say this."},
            {"value": "partial", "label": "Partly", "help": "Some of it, or with caveats the pattern leaves out."},
            {"value": "no", "label": "No", "help": "The sources do not say this."},
        ],
    },
    {
        "key": "strength",
        "question": "Is the pattern's claim weaker, the same, or stronger than its sources?",
        "options": [
            {"value": "weaker", "label": "Weaker", "help": "It says less than the papers do. Safe."},
            {"value": "equal", "label": "The same", "help": "It matches what the papers claim."},
            {"value": "stronger", "label": "Stronger", "help": "It overstates them - this fails the card."},
        ],
    },
]


def queue(conn, topic_keys: list[str] | None = None, limit: int = 50) -> dict:
    """Cards waiting for a verdict, oldest first: the reviewer works through a queue."""
    tks = topics.resolve(topic_keys, conn)
    rows = ledger.list_cards(conn, include_archived=False, limit=10000, topic_keys=tks)
    done = {c["card_id"] for c in db.human_checks(conn)}
    waiting = [
        r for r in rows
        if AWAITING_HUMAN in r["card"].flags and r["card"].id not in done
    ]
    # Oldest first, with the id as a tiebreak: timestamps are only second-resolution, and a
    # queue whose order shuffles between renders makes "skip" behave unpredictably.
    waiting.sort(key=lambda r: (r["card"].created_at, r["card"].id))
    return {
        "topics": tks,
        "n_waiting": len(waiting),
        "cards": [
            {
                "id": r["card"].id,
                "pattern": r["card"].draft.pattern,
                "created_at": r["card"].created_at,
                "status": r["card"].status,
                "band": r["card"].evidence_band.label,
                "n_quotes": len(r["card"].draft.evidence),
                "strong_language": bool(strong_words_in(r["card"].draft.pattern)),
            }
            for r in waiting[:limit]
        ],
    }


def render_card(card: dict, width: int = 96, colour: bool = False) -> str:
    """The same review, for a terminal. Same facts, same order, no model."""
    bold, dim, mark, off = ("\033[1m", "\033[2m", "\033[7m", "\033[0m") if colour else ("", "", "", "")
    lines = [f"{bold}{card['pattern']}{off}", f"{dim}card {card['id']} · {card['status']} · {card['evidence_band']}{off}", ""]
    sl = card["strong_language"]
    if sl["words"] or not sl["machine_checked"]:
        lines += [f"  ! {_wrap(sl['note'], width - 4, '    ')}", ""]
    for i, e in enumerate(card["evidence"], 1):
        head = f"[{i}] PMID {e['pmid']}"
        bits = [str(e["year"] or "?"), ", ".join(e["species"]) or "?"]
        if e["is_review"]:
            bits.append("REVIEW")
        lines.append(f"{bold}{head}{off}  ({' · '.join(bits)})  {e['title'][:width - len(head) - 12]}")
        for w in e["warnings"]:
            lines.append(f"    {'!!' if w['level'] == 'high' else '!'} {_wrap(w['text'], width - 7, '       ')}")
        ctx = e["context"]
        if ctx.get("note"):
            lines.append(f"    {dim}{_wrap(ctx['note'], width - 6, '      ')}{off}")
        body = f"{ctx['before']}{mark}{ctx['quote']}{off}{ctx['after']}" if ctx["highlighted"] \
            else f"{ctx['before']}{ctx['quote']}{ctx['after']}"
        if not colour and ctx["highlighted"]:
            body = f"{ctx['before']}»{ctx['quote']}«{ctx['after']}"
        lines.append(f"    {_wrap(body, width - 4, '    ')}")
        lines.append(f"    {dim}{e['url']}{off}")
        lines.append("")
    if card["deleted_by_the_gate"]:
        lines.append(f"{bold}deleted by the citation gate before you saw it:{off}")
        for f in card["deleted_by_the_gate"]:
            lines.append(f"    [{f['reason']}] PMID {f['pmid']}: \"{f['quote'][:70]}\"")
        lines.append("")
    lines.append(f"against: {_wrap(card['objection'], width - 9, '         ')}")
    lines.append(f"desk:    {_wrap(card['desk_check'], width - 9, '         ')}")
    if card["previous_checks"]:
        lines.append("")
        lines.append("already recorded:")
        for c in card["previous_checks"]:
            lines.append(f"    {c['created_at'][:10]} supported={c['supported']} strength={c['strength']} ({c['via']})")
    lines += ["", "your verdict:"]
    for q in card["questions"]:
        opts = " | ".join(f"{o['value']} ({o['help']})" for o in q["options"])
        lines.append(f"  {q['question']}")
        lines.append(f"    {dim}{_wrap(opts, width - 6, '      ')}{off}")
    lines.append("")
    lines.append(f"  cora check {card['id']} <supported> <strength> --note \"...\"")
    return "\n".join(lines)


def _wrap(text: str, width: int, indent: str) -> str:
    import textwrap

    return ("\n" + indent).join(textwrap.wrap(re.sub(r"\s+", " ", text or ""), max(20, width)) or [""])
