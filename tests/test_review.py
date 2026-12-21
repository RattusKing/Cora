"""The review page: the only independent check a connector card gets.

The property that matters most is in `test_a_highlight_is_exact_or_absent`: a highlight
that silently covered the wrong words would be worse than no highlight at all, because the
whole point is to show the reader what the gate actually verified.
"""

import pytest

from cora import connect, db, ledger, review
from cora.gate import check_item, normalize
from cora.card import EvidenceItem

GOOD = "Naked mole-rats (Heterocephalus glaber) show remarkable longevity relative to body size."


def _submit(conn, **over):
    kwargs = dict(
        query="hyaluronan and cancer resistance",
        pattern="Across the panel, abstracts note hyaluronan alongside cancer resistance",
        evidence=[{"pmid": "1000001", "quote": GOOD}],
        objection="Abstract-only support.",
        desk_check="Open PMID 1000001 and check the sample size.",
    )
    kwargs.update(over)
    return connect.submit_card(conn, **kwargs)


# --- locating a quote inside its paper ----------------------------------------------

CASES = [
    ("plain", "A. Hyaluronan may contribute to resistance here.", "Hyaluronan may contribute to resistance here."),
    ("wrapped", "A.\n  Hyaluronan  may   contribute\nto resistance.", "Hyaluronan may contribute to resistance."),
    ("curly quotes", 'He said \u201cthe cells resist\u201d clearly in this paper.', 'He said "the cells resist" clearly'),
    ("en dash", "Lifespan is 20\u201330 years in captivity here.", "Lifespan is 20-30 years in captivity"),
    ("case", "Hyaluronan may contribute to resistance here.", "HYALURONAN MAY CONTRIBUTE TO RESISTANCE"),
    ("nbsp", "Hyaluronan\u00a0may contribute to resistance here.", "Hyaluronan may contribute to resistance"),
    ("ligature", "The e\ufb00ect was large and clearly reported here.", "The effect was large and clearly reported"),
    ("at start", "Hyaluronan may contribute. Other things too.", "Hyaluronan may contribute."),
    ("at end", "Other things too. Hyaluronan may contribute.", "Hyaluronan may contribute."),
]


@pytest.mark.parametrize("name,text,quote", CASES, ids=[c[0] for c in CASES])
def test_a_highlight_is_exact_or_absent(name, text, quote):
    """Whatever Cora highlights must be precisely what the gate verified - or nothing.

    The gate compares NFKC-normalised, punctuation-folded, whitespace-collapsed,
    casefolded text, so the quote rarely appears literally in the stored abstract.
    """
    doc = {"abstract": text, "title": ""}
    gate_accepts = check_item(EvidenceItem(pmid="1", quote=quote), {"1": doc}) is None
    span = review.locate(quote, text)
    assert gate_accepts, "fixture must be a quote the gate accepts"
    assert span is not None, f"{name}: the gate accepted this quote but it could not be placed"
    start, end = span
    assert normalize(text[start:end]).casefold() == normalize(quote).casefold()


def test_a_quote_that_is_not_there_is_not_highlighted():
    assert review.locate("Hyaluronan may contribute", "Something else entirely is written here.") is None
    assert review.locate("", "text") is None
    assert review.locate("quote", "") is None


def test_an_unmappable_abstract_shows_no_highlight_rather_than_a_wrong_one():
    """Per-character normalisation cannot always reproduce NFKC over a whole string
    (combining marks compose across characters). Where the mapping cannot be verified,
    the page shows the abstract unmarked and says so."""
    tricky = "The effect on me\u0301tabolism was large and clearly reported here."
    quote = normalize(tricky)[:40]
    assert check_item(EvidenceItem(pmid="1", quote=quote), {"1": {"abstract": tricky, "title": ""}}) is None
    assert review.locate(quote, tricky) is None  # verified, but not placeable: refuse

    ctx = review.quote_in_context(quote, {"abstract": tricky, "title": ""})
    assert ctx["highlighted"] is False and ctx["found_in"] == "unplaced"
    assert ctx["after"] == tricky  # the whole abstract is still shown
    assert "could not mark its exact position" in ctx["note"]


def test_a_quote_taken_from_the_title_says_so():
    doc = {"title": "Hyaluronan contributes to cancer resistance in the naked mole-rat", "abstract": "Unrelated text."}
    ctx = review.quote_in_context("Hyaluronan contributes to cancer resistance", doc)
    assert ctx["found_in"] == "title" and ctx["highlighted"]
    assert "states a conclusion without its qualifications" in ctx["note"]


def test_context_surrounds_the_quote(conn):
    doc = db.docs_by_pmid(conn, ["1000001"])["1000001"]
    ctx = review.quote_in_context(GOOD, doc)
    assert ctx["found_in"] == "abstract" and ctx["highlighted"]
    assert ctx["quote"] == GOOD
    assert ctx["after"].strip().startswith("We found that")  # the reader sees what comes next
    assert ctx["before"] + ctx["quote"] + ctx["after"] == doc["abstract"]


# --- what changes what a quote is worth ---------------------------------------------

def test_a_review_paper_is_called_out(conn):
    db.upsert_doc(conn, {"pmid": "1000050", "title": "A review", "abstract": GOOD + " More text.",
                         "retrieved_at": "x", "pub_types": ["Review"]}, "naked_mole_rat", topic_key="aging")
    conn.commit()
    card = _submit(conn, evidence=[{"pmid": "1000050", "quote": GOOD}])
    detail = review.card_for_review(conn, card["id"])
    e = detail["evidence"][0]
    assert e["is_review"] is True
    assert any("not a primary study" in w["text"] and w["level"] == "medium" for w in e["warnings"])


def test_a_retraction_or_correction_is_loud(conn):
    db.upsert_doc(conn, {"pmid": "1000051", "title": "t", "abstract": GOOD + " More.", "retrieved_at": "x",
                         "pub_types": ["Journal Article"], "flags": ["RetractionIn:999"]},
                  "naked_mole_rat", topic_key="aging")
    conn.commit()
    card = _submit(conn, evidence=[{"pmid": "1000051", "quote": GOOD}])
    w = review.card_for_review(conn, card["id"])["evidence"][0]["warnings"]
    assert any(x["level"] == "high" and "retracted" in x["text"].lower() for x in w)


def test_an_old_paper_and_an_unknown_type_are_noted(conn):
    db.upsert_doc(conn, {"pmid": "1000052", "title": "t", "abstract": GOOD + " More.", "retrieved_at": "x",
                         "pub_year": 1980}, "naked_mole_rat", topic_key="aging")
    conn.commit()
    card = _submit(conn, evidence=[{"pmid": "1000052", "quote": GOOD}])
    texts = " ".join(w["text"] for w in review.card_for_review(conn, card["id"])["evidence"][0]["warnings"])
    assert "years ago" in texts and "publication type" in texts


# --- the card as the reviewer sees it -------------------------------------------------

def test_the_review_states_what_cora_did_and_did_not_check(conn):
    card = _submit(conn, pattern="Hyaluronan proves that naked mole-rats cannot develop cancer")
    detail = review.card_for_review(conn, card["id"])
    sl = detail["strong_language"]
    assert sl["words"] == ["proves"] and sl["machine_checked"] is False
    assert "not the same thing" in sl["note"]
    assert detail["awaiting_check"] is True
    assert [q["key"] for q in detail["questions"]] == ["supported", "strength"]
    assert detail["pattern"] and detail["objection"] and detail["desk_check"]


def test_deleted_citations_are_shown_to_the_reviewer(conn):
    """A card that needed a correction is not the same as one that did not."""
    card = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD},
                                   {"pmid": "9999999", "quote": "Not in the corpus, but long enough to try."}])
    detail = review.card_for_review(conn, card["id"])
    assert detail["gate"] == {"submitted": 2, "verified": 1, "deleted": 1}
    assert detail["deleted_by_the_gate"][0]["pmid"] == "9999999"
    assert detail["deleted_by_the_gate"][0]["url"].endswith("/9999999/")


def test_a_missing_card_raises(conn):
    with pytest.raises(KeyError):
        review.card_for_review(conn, "nosuchcard")


# --- the queue -------------------------------------------------------------------------

def test_the_queue_holds_only_cards_awaiting_a_verdict(conn):
    from cora.llm import MockLLM
    from cora import generate

    generate.ask(conn, "longevity lifespan", llm=MockLLM())   # a CLI card: already judged
    a = _submit(conn, query="first")
    b = _submit(conn, query="second")
    q = review.queue(conn)
    assert q["n_waiting"] == 2 and {c["id"] for c in q["cards"]} == {a["id"], b["id"]}

    connect.human_check(conn, a["id"], "yes", "equal")
    q2 = review.queue(conn)
    assert q2["n_waiting"] == 1 and q2["cards"][0]["id"] == b["id"]


def test_the_queue_flags_strong_language(conn):
    strong = _submit(conn, pattern="Hyaluronan proves that naked mole-rats cannot develop cancer")
    calm = _submit(conn, query="calm", pattern="Abstracts note hyaluronan alongside cancer resistance")
    flags = {c["id"]: c["strong_language"] for c in review.queue(conn)["cards"]}
    assert flags[strong["id"]] is True and flags[calm["id"]] is False


def test_the_queue_order_is_stable(conn):
    """Cards made in the same second must not shuffle between renders, or "skip" would
    send the reviewer somewhere different each time."""
    for i in range(5):
        _submit(conn, query=f"card {i}")
    first = [c["id"] for c in review.queue(conn)["cards"]]
    assert first == [c["id"] for c in review.queue(conn)["cards"]]
    assert first == sorted(first, key=lambda i: i) or len(set(first)) == 5


def test_the_queue_follows_the_topics(conn):
    _submit(conn)
    assert review.queue(conn, topic_keys=["aging"])["n_waiting"] == 1
    assert review.queue(conn, topic_keys=["hibernation"])["n_waiting"] == 0


# --- the terminal view -----------------------------------------------------------------

def test_the_terminal_view_shows_the_quote_in_context(conn):
    card = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD},
                                   {"pmid": "9999999", "quote": "Not in the corpus, but long enough to try."}])
    text = review.render_card(review.card_for_review(conn, card["id"]), colour=False)
    assert "»" in text and "«" in text                    # the quote is marked
    assert "PMID 1000001" in text and "pubmed.ncbi.nlm.nih.gov" in text
    assert "deleted by the citation gate" in text and "9999999" in text
    assert "cora check" in text and card["id"] in text
    assert "Do the quotes, read in their own context" in text
    # the surrounding sentence is present, not just the quote
    assert "We found that" in text.replace("\n", " ").replace("    ", "")


def test_the_terminal_view_can_colour(conn):
    card = _submit(conn)
    plain = review.render_card(review.card_for_review(conn, card["id"]), colour=False)
    coloured = review.render_card(review.card_for_review(conn, card["id"]), colour=True)
    assert "\033[" in coloured and "\033[" not in plain


def test_review_cli_is_wired():
    from cora.cli import build_parser

    p = build_parser()
    assert p.parse_args(["review"]).cmd == "review"
    assert p.parse_args(["review", "abc123"]).id == "abc123"
    assert p.parse_args(["review", "--topic", "aging"]).topic == ["aging"]


def test_nothing_is_highlighted_that_the_gate_would_not_accept(conn):
    """The page's promise is "this is what Cora verified", so highlighting is tied to the
    gate itself rather than to a separate search that could drift from it."""
    doc = {"pmid": "1000001", "abstract": "Group \u2460 received it. More text here to be long enough.",
           "title": ""}
    # NFKC makes "\u2460" into "1", so the text IS findable - but the quote is under the
    # gate's minimum length, so the gate rejects it and the page marks nothing.
    ctx = review.quote_in_context("Group 1 received it.", doc)
    assert ctx["highlighted"] is False and ctx["found_in"] == "unverified"
    assert "cannot verify this quote" in ctx["note"]
    assert ctx["after"] == doc["abstract"]


def test_odd_but_legitimate_text_still_highlights(conn):
    """Emoji, bidi marks and astral characters shift offsets; the span must still be right."""
    base = "Hyaluronan may contribute to resistance in this species of rodent."
    for prefix in ("\U0001f9ec\U0001f52c ", "\u202eRTL\u202c ", "\U0001d49c\U0001d4b7 "):
        doc = {"pmid": "1", "abstract": prefix + base, "title": ""}
        ctx = review.quote_in_context(base, doc)
        assert ctx["highlighted"], f"failed for {prefix!r}"
        assert ctx["quote"] == base
        assert ctx["before"] + ctx["quote"] + ctx["after"] == doc["abstract"]


def test_a_repeated_quote_highlights_the_first_occurrence(conn):
    base = "Hyaluronan may contribute to resistance in this species of rodent."
    doc = {"pmid": "1", "abstract": base + " " + base, "title": ""}
    ctx = review.quote_in_context(base, doc)
    assert ctx["highlighted"] and ctx["before"] == "" and ctx["quote"] == base
    assert ctx["after"] == " " + base  # the second copy stays visible as context


def test_a_very_long_abstract_is_handled(conn):
    base = "Hyaluronan may contribute to resistance in this species of rodent."
    doc = {"pmid": "1", "abstract": ("filler sentence number one. " * 2000) + base, "title": ""}
    ctx = review.quote_in_context(base, doc)
    assert ctx["highlighted"] and ctx["quote"] == base and len(ctx["before"]) > 50000
