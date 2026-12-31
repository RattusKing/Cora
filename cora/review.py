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
    space_at = -1
    for i, ch in enumerate(s or ""):
        # Same order as gate.normalize: NFKC first, THEN the punctuation map. Reversing
        # them silently diverges on characters whose NFKC output is itself a mapped one -
        # U+207B (the minus in "10⁻⁹ M", routine in these abstracts) normalises to U+2212,
        # which _MAP folds to "-". With the order wrong the mapping failed its own
        # soundness check and the whole paper lost its highlights.
        piece = "".join(_MAP.get(c, c) for c in unicodedata.normalize("NFKC", ch))
        if _WS.fullmatch(piece) or (piece and piece.isspace()):
            if out and space_at < 0:
                space_at = i  # leading whitespace is dropped, as strip() would
            continue
        if space_at >= 0:
            # The collapsed run's own position, not the following character's: two output
            # characters sharing one source index would look like a normalisation
            # expansion to the mid-expansion checks in `locate`.
            out.append(" ")
            src.append(space_at)
            space_at = -1
        for c in piece:
            out.append(c)
            src.append(i)
    return "".join(out), src


def _casefold_with_map(s: str) -> tuple[str, list[int]]:
    """Casefold, tracking where each output character came from.

    `str.casefold()` can lengthen a string - German `ß` folds to `ss`, `İ` to `i̇` - so an
    index into the folded text is NOT an index into the original. Folding character by
    character is exact here (casefolding has no cross-character context, verified over the
    whole code point range), which gives a map back.
    """
    out: list[str] = []
    src: list[int] = []
    for i, ch in enumerate(s):
        for c in ch.casefold():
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

    # Search in casefolded text, but map every index back through BOTH transformations.
    # Casefolding can lengthen the string, so a position in the folded text is not a
    # position in the normalised one, which is not a position in the original.
    folded, fold_src = _casefold_with_map(norm_text)
    if folded != norm_text.casefold() or len(fold_src) != len(folded):
        return None
    pos = folded.find(needle)
    if pos < 0:
        return None
    last = pos + len(needle) - 1
    if last >= len(fold_src):
        return None

    # A match that begins or ends part-way through one source character's expansion
    # ("½" normalises to "1⁄2"; a quote ending at that "1") cannot be marked exactly - the
    # source character carries more text than the quote covers. Refuse rather than
    # over-reach. These checks are also what makes this O(1) instead of a walk.
    if _mid_expansion(fold_src, pos, last):
        return None
    j_start, j_end = fold_src[pos], fold_src[last]
    if j_end >= len(src) or _mid_expansion(src, j_start, j_end):
        return None

    start, end = src[j_start], src[j_end] + 1
    if not (0 <= start < end <= len(text)):
        return None
    if normalize(text[start:end]).casefold() != needle:
        return None  # would highlight the wrong span: show none
    return start, end


def _mid_expansion(index_map: list[int], first: int, last: int) -> bool:
    """True if the span [first, last] starts or ends inside one source character's output."""
    if first > 0 and index_map[first - 1] == index_map[first]:
        return True
    return last + 1 < len(index_map) and index_map[last + 1] == index_map[last]


CONTEXT_CHARS = 1200


def _window(text: str, start: int, end: int, margin: int = CONTEXT_CHARS) -> tuple[int, int]:
    """Paragraph-aligned bounds around [start, end), so the context reads as written.

    Cutting mid-sentence would make the reader reconstruct what was clipped; cutting at a
    paragraph break, or failing that at a sentence end, gives them whole sentences either
    side of the quote - which is the entire point of showing context at all.
    """
    lo, hi = max(0, start - margin), min(len(text), end + margin)
    raw_lo, raw_hi = lo, hi
    # Search outward, not inward. The boundary wanted before the quote is the FIRST one
    # at or after `start - margin` - the furthest back that still reads cleanly. Taking
    # the nearest one instead collapses the window onto the quote: in a section with no
    # paragraph break inside the margin it returned the sentence immediately before, or
    # nothing at all, under a page that says it is showing the paragraphs around it.
    if lo:
        brk = text.find("\n\n", lo, start)
        if brk == -1:
            brk = text.find(". ", lo, start)
            lo = brk + 2 if brk != -1 else lo
        else:
            lo = brk + 2
    if hi < len(text):
        brk = text.rfind("\n\n", end, hi)
        if brk == -1:
            brk = text.rfind(". ", end, hi)
            hi = brk + 1 if brk != -1 else hi
        else:
            hi = brk
    # Aligning to a boundary must not leave nothing to read. When the quote starts (or
    # ends) a paragraph, the only break inside the margin is the adjacent one, and
    # honouring it collapses the context to zero while the page goes on claiming to show
    # the paragraphs around the quote. Fall back to the plain margin.
    if lo >= start and raw_lo < start:
        lo = raw_lo
    if hi <= end and raw_hi > end:
        hi = raw_hi
    return lo, max(hi, end)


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
    if not doc:
        # The paper left the corpus (a re-ingest, a prune). The quote was verified when the
        # card was made; it is the paper that is missing, so say that rather than cast
        # doubt on the quote and show an empty box. Note the test is `not doc`, not
        # `not abstract`: a record with no abstract is still here, and the gate accepts a
        # quote taken from its title, which is then the only text there is to show.
        return {
            "found_in": "paper_missing",
            "before": "", "quote": quote, "after": "",
            "highlighted": False,
            "note": "This paper is no longer in Cora's corpus, so its abstract cannot be "
                    "shown. The quote was verified when the card was made. Open it on "
                    "PubMed to judge it, or re-run `cora setup`.",
        }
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
            # The abstract travels too: a title quote is the case most in need of context,
            # and showing only the title would leave nothing to judge it against.
            "abstract": abstract,
            "note": "This quote is the paper's title, not a sentence from the abstract. "
                    "A title states a conclusion without its qualifications - the abstract "
                    "is below.",
        }
    for sec in doc.get("sections") or []:
        span = locate(quote, sec.get("text", ""))
        if not span:
            continue
        start, end = span
        text = sec["text"]
        # A section runs to tens of thousands of characters. Show the paragraphs around
        # the quote rather than the whole of it: the point is the sentences either side,
        # and a wall of text hides them as surely as an abstract-only card did. The card
        # says how much was left out, and `/api/paper/{pmid}` serves the whole section.
        lo, hi = _window(text, start, end)
        return {
            "found_in": "fulltext",
            "section_kind": sec.get("kind", "other"),
            "section_path": sec.get("path", ""),
            "before": text[lo:start],
            "quote": text[start:end],
            "after": text[end:hi],
            "highlighted": True,
            "truncated": lo > 0 or hi < len(text),
            "section_chars": len(text),
            # The abstract travels with it: what the paper concluded is the thing a body
            # sentence is being read against.
            "abstract": abstract,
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
        kind = f.lower()  # the whole flag: "pubtype:Retracted Publication" carries the
                          # word in its second half, and is the one that means it outright
        if kind.startswith("retractionof"):
            out.append({"level": "medium", "text": f"This paper IS a retraction notice for another paper ({f}); "
                                                   "it is not itself retracted. Check which paper it retracts."})
        elif "retract" in kind:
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


_NO_FULLTEXT = {
    "not_in_pmc": "not in PubMed Central - the abstract is all Cora can hold, so an "
                  "abstract-only quote here is the only kind available",
    "no_body": "in PubMed Central as metadata only - the publisher deposited no body text, "
               "so an abstract-only quote here is the only kind available",
}


def _fulltext_note(doc: dict) -> dict:
    """Whether Cora holds this paper's body, and under what licence."""
    from . import pmc

    if not doc:
        # The paper has left the corpus. `quote_in_context` already says so; repeating
        # "not fetched yet" here would have the same payload give two different reasons.
        return {"held": False, "note": "this paper is no longer in Cora's corpus"}
    ft = doc.get("fulltext") or {}
    sections = doc.get("sections") or []
    if not sections:
        return {
            "held": False,
            "note": _NO_FULLTEXT.get(ft.get("status", ""),
                                     "not fetched yet - `cora fulltext` looks for it"),
        }
    return {
        "held": True,
        "sections": sorted({s["kind"] for s in sections}),
        "chars": sum(len(s["text"]) for s in sections),
        "licence": pmc.licence_label(bool(ft.get("open_licence")), ft.get("licence_href") or "",
                                     ft.get("licence_text") or ""),
        "open_licence": bool(ft.get("open_licence")),
    }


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
            **db.species_labels(doc),
            "publication_types": doc.get("pub_types") or [],
            "is_review": graph.classify_pub_types(doc.get("pub_types")) == "review",
            "warnings": _paper_warnings(doc),
            "context": quote_in_context(item.quote, doc),
            # What Cora holds of this paper, so the reader knows whether an abstract-only
            # quote was a choice or the only thing there was.
            "full_text": _fulltext_note(doc),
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
        # Zero surviving citations: the page must not put two verdict questions under an
        # empty evidence section, and `human_check` refuses such a card anyway.
        "nothing_to_judge": card.gate.n_passed == 0,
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
    # A card with no surviving citation is excluded: there is nothing to read, so there is
    # nothing to judge. `submit_card` no longer flags those as awaiting a check, but cards
    # written before that change carry the flag, and this is also the DB-level guarantee
    # that the queue never hands the reviewer an empty page of evidence.
    waiting = [
        r for r in rows
        if AWAITING_HUMAN in r["card"].flags
        and r["card"].id not in done
        and r["card"].gate.n_passed > 0
    ]
    # Oldest first, with the id as a tiebreak: timestamps are only second-resolution, and a
    # queue whose order shuffles between renders makes "skip" behave unpredictably.
    waiting.sort(key=lambda r: (r["card"].created_at, r["card"].id))
    limit = max(1, min(int(limit), 500))
    return {
        "topics": tks,
        "n_waiting": len(waiting),
        "n_shown": min(len(waiting), limit),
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


def _headline(card: dict) -> str:
    return f"card {card['id']} · {card['status']} · {card['evidence_band']}"


def render_card(card: dict, width: int = 96, colour: bool = False) -> str:
    """The same review, for a terminal. Same facts, same order, no model."""
    bold, dim, mark, off = ("\033[1m", "\033[2m", "\033[7m", "\033[0m") if colour else ("", "", "", "")
    lines = [f"{bold}{_wrap(card['pattern'], width, '')}{off}",
             f"{dim}{_wrap(_headline(card), width, '')}{off}", ""]
    sl = card["strong_language"]
    # The strength note describes a word search over the quotes. With no quotes it would
    # end "read the quotes and decide" under a card that has none.
    if not card.get("nothing_to_judge") and (sl["words"] or not sl["machine_checked"]):
        lines += [f"  ! {_wrap(sl['note'], width - 4, '    ')}", ""]
    for i, e in enumerate(card["evidence"], 1):
        head = f"[{i}] PMID {e['pmid']}"
        bits = [str(e["year"] or "?"), ", ".join(e["species"]) or "?"]
        if e.get("compared_against"):
            bits.append("compared against " + ", ".join(e["compared_against"]))
        if e["is_review"]:
            bits.append("REVIEW")
        meta = f"  ({' · '.join(bits)})  "
        room = max(20, width - len(head) - len(meta))
        lines.append(f"{bold}{head}{off}{meta}{e['title'][:room]}")
        for w in e["warnings"]:
            lines.append(f"    {'!!' if w['level'] == 'high' else '!'} {_wrap(w['text'], width - 7, '       ')}")
        ctx = e["context"]
        if ctx.get("found_in") == "fulltext":
            tail = (f" (paragraphs around the quote, of {ctx['section_chars']:,} characters)"
                    if ctx.get("truncated") else "")
            where = f"from the full text · {ctx.get('section_path') or ctx.get('section_kind')}{tail}"
            lines.append(f"    {dim}{_wrap(where, width - 6, '      ')}{off}")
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
            head = f"    [{f['reason']}] PMID {f['pmid']}: "
            lines.append(f'{head}"{f["quote"][:max(20, width - len(head) - 2)]}"')
        lines.append("")
    lines.append(f"against: {_wrap(card['objection'], width - 9, '         ')}")
    lines.append(f"desk:    {_wrap(card['desk_check'], width - 9, '         ')}")
    if card["previous_checks"]:
        lines.append("")
        lines.append("already recorded:")
        for c in card["previous_checks"]:
            lines.append(f"    {c['created_at'][:10]} supported={c['supported']} strength={c['strength']} ({c['via']})")
    if card.get("nothing_to_judge"):
        g = card["gate"]
        body = (f"{g['deleted']} of {g['submitted']} citations were deleted by the gate and none "
                "survived, so there is nothing here to read. The card is ungrounded and no "
                "verdict can change that - resubmit the pattern with quotes that are in the "
                "corpus.")
        lines += ["", f"{bold}no verdict to give:{off}", f"  {_wrap(body, width - 2, '  ')}"]
        return "\n".join(lines)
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
