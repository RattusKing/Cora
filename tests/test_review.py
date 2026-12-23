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


# --- what a review of this page found, kept from coming back -------------------------

def test_casefold_expansion_does_not_break_the_offsets(conn):
    """`str.casefold()` LENGTHENS some text - German ß folds to ss, Turkish İ to i̇ - so a
    position in the folded text is not a position in the original. Indexing one by the
    other raised IndexError, and a single ß in an abstract took the whole review queue
    offline: the page always opens the first card and could not skip past it."""
    cases = [
        ("\u00df at the start",
         "Institut fur Zoologie, Stra\u00dfe 14. We conclude that torpor depth is set by temperature.",
         "We conclude that torpor depth is set by temperature."),
        ("minimal", "\u00df " + "x" * 30, "x" * 30),
        ("Turkish dotted I",
         "\u0130STANBUL study. We conclude that torpor depth is set by temperature.",
         "We conclude that torpor depth is set by temperature."),
        ("\u00df inside the quote",
         "Intro here. The Stra\u00dfe cohort showed reduced torpor depth across the season.",
         "The Stra\u00dfe cohort showed reduced torpor depth across the season."),
        ("\u00df in the quote, upper-cased",
         "Intro here. The Stra\u00dfe cohort showed reduced torpor depth across the season.",
         "THE STRASSE COHORT SHOWED REDUCED TORPOR DEPTH ACROSS THE SEASON."),
    ]
    for name, text, quote in cases:
        assert check_item(EvidenceItem(pmid="1", quote=quote), {"1": {"abstract": text, "title": ""}}) is None, name
        span = review.locate(quote, text)   # must not raise
        assert span is not None, f"{name}: lost the highlight"
        assert normalize(text[span[0]:span[1]]).casefold() == normalize(quote).casefold(), name


def test_a_quote_ending_mid_expansion_is_refused_quickly(conn):
    """"½" normalises to "1⁄2"; a quote ending at that "1" cannot be marked exactly. The
    first version walked the rest of the abstract re-normalising a growing prefix - 20
    seconds on a 12k abstract, and the drafting model chooses the quote."""
    import time

    for size in (3000, 50000):
        text = "The response rate in this cohort was \u00bd and more. " + ("filler words here. " * (size // 19))
        quote = "The response rate in this cohort was 1"
        start = time.perf_counter()
        assert review.locate(quote, text) is None      # refused, not guessed
        assert time.perf_counter() - start < 1.0, f"{size} chars took too long"


def test_normalisation_follows_the_gate_step_for_step(conn):
    """The gate applies NFKC and THEN the punctuation map. Doing it the other way round
    diverged on characters whose NFKC output is itself mapped - U+207B, the minus in
    "10⁻⁹ M" - and the mismatch cost that paper every highlight it had."""
    for text, quote in [
        ("Concentrations of 10\u207b\u2079 M were used throughout the experiment here.",
         "Concentrations of 10-9 M were used throughout the experiment here."),
        ("Lifespan was 20\u201330 years in captivity for these animals overall.",
         "Lifespan was 20-30 years in captivity for these animals overall."),
    ]:
        assert check_item(EvidenceItem(pmid="1", quote=quote), {"1": {"abstract": text, "title": ""}}) is None
        span = review.locate(quote, text)
        assert span and normalize(text[span[0]:span[1]]).casefold() == normalize(quote).casefold()


def test_a_missing_paper_is_not_blamed_on_the_quote(conn):
    """When a paper leaves the corpus the quote is still the one Cora verified. Saying
    "treat the quote with suspicion" beside an empty box points at the wrong culprit."""
    ctx = review.quote_in_context(GOOD, {})
    assert ctx["found_in"] == "paper_missing" and ctx["highlighted"] is False
    assert ctx["quote"] == GOOD                       # the reviewer can still read it
    assert "no longer in Cora's corpus" in ctx["note"] and "verified when the card was made" in ctx["note"]


def test_a_title_quote_still_shows_the_abstract(conn):
    """The case most in need of context was the one shown without any."""
    doc = {"pmid": "1", "title": "Hyaluronan contributes to cancer resistance in the naked mole-rat",
           "abstract": "A long abstract body that the reviewer needs in order to judge the title."}
    ctx = review.quote_in_context("Hyaluronan contributes to cancer resistance", doc)
    assert ctx["found_in"] == "title" and ctx["highlighted"]
    assert ctx["abstract"] == doc["abstract"]
    assert "the abstract is below" in ctx["note"]


def test_a_retraction_is_named_however_it_is_flagged(conn):
    """"pubtype:Retracted Publication" is the flag that means it outright, and it was
    getting the generic wording because only the part before the colon was matched."""
    db.upsert_doc(conn, {"pmid": "1000060", "title": "t", "abstract": GOOD + " More.", "retrieved_at": "x",
                         "pub_types": ["Journal Article"], "flags": ["pubtype:Retracted Publication"]},
                  "naked_mole_rat", topic_key="aging")
    conn.commit()
    card = _submit(conn, evidence=[{"pmid": "1000060", "quote": GOOD}])
    w = review.card_for_review(conn, card["id"])["evidence"][0]["warnings"]
    assert any(x["level"] == "high" and "Do not rely on it" in x["text"] for x in w)


def test_a_retraction_notice_is_not_called_a_retracted_paper(conn):
    """RetractionOf means this paper retracts ANOTHER - the opposite relationship."""
    db.upsert_doc(conn, {"pmid": "1000061", "title": "t", "abstract": GOOD + " More.", "retrieved_at": "x",
                         "pub_types": ["Journal Article"], "flags": ["RetractionOf:123"]},
                  "naked_mole_rat", topic_key="aging")
    conn.commit()
    card = _submit(conn, evidence=[{"pmid": "1000061", "quote": GOOD}])
    texts = [x["text"] for x in review.card_for_review(conn, card["id"])["evidence"][0]["warnings"]]
    assert any("IS a retraction notice for another" in t for t in texts)
    assert not any("Do not rely on it" in t for t in texts)


def test_the_queue_limit_cannot_hide_waiting_cards(conn):
    """`?limit=0` reported cards waiting and returned none, so the page said the queue
    was empty while the home page said it was not."""
    for i in range(3):
        _submit(conn, query=f"card {i}")
    for bad in (0, -1):
        q = review.queue(conn, limit=bad)
        assert q["n_waiting"] == 3 and len(q["cards"]) >= 1
    q = review.queue(conn, limit=2)
    assert q["n_waiting"] == 3 and q["n_shown"] == 2 and len(q["cards"]) == 2


def test_a_verdict_records_which_path_it_came_from(conn):
    card = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}])
    connect.human_check(conn, card["id"], "yes", "equal", via="web")
    assert db.human_checks(conn, card["id"])[0]["via"] == "web"
    assert any("recorded in the review page" in f for f in ledger.get(conn, card["id"]).flags)
    with pytest.raises(connect.ConnectorError):
        connect.human_check(conn, card["id"], "yes", "equal", via="telepathy")


def test_a_paper_with_no_abstract_is_not_reported_as_missing(conn):
    """The gate accepts a quote found in the TITLE, which is all an abstract-less record
    has. Conflating "no abstract" with "no paper" printed a falsehood and threw away the
    one highlight such a paper can offer."""
    doc = {"pmid": "1000070", "title": "Hyaluronan contributes to cancer resistance in the naked mole-rat",
           "abstract": "", "pub_types": ["Journal Article"]}
    assert check_item(EvidenceItem(pmid="1000070", quote="Hyaluronan contributes to cancer resistance"),
                      {"1000070": doc}) is None
    ctx = review.quote_in_context("Hyaluronan contributes to cancer resistance", doc)
    assert ctx["found_in"] == "title" and ctx["highlighted"] is True
    # ... and a genuinely absent paper still says so
    assert review.quote_in_context(GOOD, {})["found_in"] == "paper_missing"


def test_the_export_does_not_round_a_page_verdict_up_to_a_typed_one(conn):
    """The export is what leaves Cora, so it must carry the weaker provenance rather than
    let a `web` verdict pass for a `cli` one."""
    card = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD},
                                   {"pmid": "1000002", "quote": "Hypoxia tolerance in the naked mole-rat is associated with altered fructose metabolism in the brain."}])
    connect.human_check(conn, card["id"], "yes", "equal", via="web")
    warnings = connect.export_card(conn, card["id"])["warnings"]
    assert any("no authentication" in w for w in warnings)
    assert not any("relayed by the assistant" in w for w in warnings)

    # a terminal verdict clears it; a connector-only one gets its own wording
    connect.human_check(conn, card["id"], "yes", "equal", via="cli")
    assert connect.export_card(conn, card["id"])["warnings"] == []

    other = _submit(conn, query="other", evidence=[{"pmid": "1000001", "quote": GOOD}])
    connect.human_check(conn, other["id"], "yes", "equal", via="connector")
    assert any("relayed by the assistant" in w for w in connect.export_card(conn, other["id"])["warnings"])


def test_the_returned_note_does_not_overclaim_for_a_page_verdict(conn):
    card = _submit(conn)
    web = connect.human_check(conn, card["id"], "yes", "equal", via="web")
    assert "no authentication" in web["note"] and "cannot tell who entered it" in web["note"]
    cli = connect.human_check(conn, card["id"], "yes", "equal", via="cli")
    assert "no authentication" not in cli["note"]


# --- a card with nothing to judge ---------------------------------------------------
#
# A card whose every citation was deleted by the gate carries no quotes at all. Asking a
# person "do the quotes support this pattern?" over an empty evidence section invites a
# verdict on nothing, and a recorded `passed` on a card that cites nothing is precisely the
# false assurance the independent check exists to prevent.


def _ungrounded(conn, **over):
    card = _submit(conn, evidence=[{"pmid": "9999999", "quote": "Not in the corpus, but long enough to pass."}], **over)
    assert card["status"] == "ungrounded" and card["evidence"] == []
    return card


def test_an_ungrounded_card_is_not_marked_as_awaiting_a_check(conn):
    card = _ungrounded(conn)
    flags = ledger.get(conn, card["id"]).flags
    assert connect.AWAITING_HUMAN not in flags
    assert any("nothing for a person to check" in f for f in flags)
    assert card["awaiting_human_check"] is False


def test_a_verdict_on_a_card_with_no_quotes_is_refused(conn):
    """On every path: the terminal, the review page and the connector all go through here."""
    card = _ungrounded(conn)
    for via in connect.VIA:
        with pytest.raises(connect.ConnectorError) as e:
            connect.human_check(conn, card["id"], "yes", "equal", via=via)
        assert "ungrounded" in str(e.value) and "nothing to read" in str(e.value)
    assert db.human_checks(conn, card["id"]) == []
    assert ledger.get(conn, card["id"]).status == "ungrounded"


def test_the_queue_never_offers_a_card_with_no_quotes(conn):
    """Including one stored before `submit_card` stopped flagging them: the queue is the
    guarantee, not the flag."""
    legacy = _ungrounded(conn)
    stored = ledger.get(conn, legacy["id"])
    stored.flags = [f for f in stored.flags if "nothing for a person" not in f] + [connect.AWAITING_HUMAN]
    ledger.update_card(conn, stored)
    assert connect.AWAITING_HUMAN in ledger.get(conn, legacy["id"]).flags

    real = _submit(conn, query="has a quote")
    q = review.queue(conn)
    assert [c["id"] for c in q["cards"]] == [real["id"]]
    assert q["n_waiting"] == 1


def test_the_review_says_there_is_nothing_to_judge(conn):
    card = review.card_for_review(conn, _ungrounded(conn)["id"])
    assert card["nothing_to_judge"] is True and card["evidence"] == []
    assert card["gate"] == {"submitted": 1, "verified": 0, "deleted": 1}

    text = review.render_card(card)
    assert "no verdict to give" in text and "none survived" in text
    assert "your verdict:" not in text and "cora check" not in text

    # and a card that does have a quote still asks the questions
    ok = review.card_for_review(conn, _submit(conn, query="ok")["id"])
    assert ok["nothing_to_judge"] is False
    assert "your verdict:" in review.render_card(ok)


def test_the_export_of_an_ungrounded_card_says_no_check_is_possible(conn):
    warnings = connect.export_card(conn, _ungrounded(conn)["id"])["warnings"]
    assert any("not clean to cite" in w for w in warnings)
    assert any("no independent check is possible" in w for w in warnings)
    # not the "run human_check" wording: running it is refused
    assert not any("run human_check" in w for w in warnings)


def test_the_page_builds_no_javascript_out_of_values(conn):
    """An HTML attribute is decoded before its body is parsed as JavaScript, so escaping a
    quote inside onclick="..." protects nothing. The page carries no inline handler at all."""
    import re
    from pathlib import Path

    page = (Path(review.__file__).parent / "static" / "review.html").read_text(encoding="utf-8")
    code = "\n".join(l for l in page.splitlines() if not l.lstrip().startswith("//"))
    assert not re.search(r"\bon[a-z]+\s*=", code), "an inline event-handler attribute is back"
    assert "data-act=" in page and "addEventListener('click'" in page
