"""PubMed Central full text: the parser, the store, and what the gate does with a body.

The parser is the part worth testing hardest. JATS is not prose - it is prose with tables,
formulas, reference lists and figure captions embedded in it, and the naive reading
(`itertext()`) silently produces text that no one wrote: a section title welded to the
first sentence, a table's cells as a run of bare numbers. A card that quoted that text
would pass the citation gate while quoting nothing a human could find in the paper, which
is precisely the failure the gate exists to prevent. So most of these tests feed the
parser hostile XML and check what comes out.
"""

import pathlib
import xml.etree.ElementTree as ET

import pytest

import conftest
from cora import card, config, db, gate, pmc, retrieve, review


def _article(body: str, front: str = "") -> ET.Element:
    return ET.fromstring(f"""<article xmlns:xlink="http://www.w3.org/1999/xlink">
      <front><article-meta>
        <article-id pub-id-type="pmid">1000001</article-id>
        <article-id pub-id-type="pmc">PMC7</article-id>
        {front}
      </article-meta></front>
      <body>{body}</body></article>""")


# --- what counts as prose ---------------------------------------------------------

def test_a_table_does_not_become_a_wall_of_numbers():
    """The failure that motivated a hand-written walk instead of itertext().

    A quote taken from a flattened table reads as a sentence to the gate and as gibberish
    to a person. Dropping the table means the quote is never available to take.
    """
    art = _article("""<sec sec-type="results"><title>Results</title>
      <p>Lifespan differed between groups.</p>
      <table-wrap><label>Table 1</label><caption><p>Lifespan by group.</p></caption>
        <table><tbody>
          <tr><td>12</td><td>31</td><td>0.004</td></tr>
          <tr><td>14</td><td>28</td><td>0.910</td></tr>
        </tbody></table>
      </table-wrap></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "Lifespan differed between groups." in text
    assert "Lifespan by group." in text          # the caption is real prose, and is kept
    assert "12" not in text and "0.910" not in text   # the cells are not
    assert "Table 1" not in text                  # nor the bare label


def test_a_section_title_does_not_weld_onto_the_first_sentence():
    art = _article("<sec sec-type=\"methods\"><title>Methods</title>"
                   "<p>Animals were housed in pairs.</p></sec>")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "MethodsAnimals" not in text
    assert text.startswith("Animals were housed")


def test_reference_lists_and_formulas_are_dropped():
    art = _article("""<sec><title>Discussion</title>
      <p>Telomerase activity was higher <xref ref-type="bibr" rid="b1">[1]</xref>.</p>
      <disp-formula><tex-math>\\alpha = \\beta^2</tex-math></disp-formula>
      <ref-list><ref id="b1"><mixed-citation>Smith J. Nature. 2011;1:2.</mixed-citation></ref></ref-list>
      </sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "Telomerase activity was higher" in text
    assert "Smith J" not in text
    assert "beta" not in text


def test_text_inside_an_xref_is_kept_because_it_is_mid_sentence():
    """A dropped child must not take the sentence's own words with it."""
    art = _article("<sec><title>Results</title><p>Both <italic>Sebastes</italic> species "
                   "lived longer than <xref rid='b1'>previously reported</xref> values.</p></sec>")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "Both Sebastes species lived longer than previously reported values." in text


# --- which part of the paper a sentence is in --------------------------------------

@pytest.mark.parametrize("sec_type,title,expect", [
    ("methods", "Methods", "methods"),
    ("", "Materials and Methods", "methods"),
    ("", "Experimental procedures", "methods"),
    ("", "Statistical analysis", "methods"),
    ("results", "Results", "results"),
    ("", "RESULTS AND DISCUSSION", "results"),
    ("", "Conclusions", "discussion"),
    ("intro", "Background", "introduction"),
    ("", "Acknowledgements", "other"),
    ("", "Data availability", "other"),
    ("", "Something unlabelled", "other"),
])
def test_section_kinds(sec_type, title, expect):
    assert pmc.section_kind(sec_type, title) == expect


def test_supporting_information_is_not_filed_as_methods():
    """'Supplementary material' contains the word 'material'. It is not the methods."""
    assert pmc.section_kind("supplementary-material", "Supporting information") == "other"


def test_a_subsection_inherits_its_parent_except_when_it_plainly_does_not():
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <sec><title>Animals</title><p>Twelve animals were used.</p></sec>
      <sec><title>Data availability</title><p>Data are in the repository.</p></sec>
      </sec>""")
    secs = {s["path"]: s["kind"] for s in pmc.parse_article(art)["sections"]}
    assert secs["Methods > Animals"] == "methods"
    assert secs["Methods > Data availability"] == "other"


# --- licence ----------------------------------------------------------------------

def test_an_open_licence_is_recognised_and_a_reserved_one_is_not():
    cc = _article("<p>x</p>", front="""<permissions><license
        xmlns:xlink="http://www.w3.org/1999/xlink"
        xlink:href="https://creativecommons.org/licenses/by/4.0/">
        <license-p>Open Access.</license-p></license></permissions>""")
    assert pmc.parse_article(cc)["open_licence"] is True

    reserved = _article("<p>x</p>", front="<permissions><copyright-statement>"
                                          "All rights reserved.</copyright-statement></permissions>")
    out = pmc.parse_article(reserved)
    assert out["open_licence"] is False
    assert out["licence_text"] == "All rights reserved."
    assert "do not redistribute" in pmc.licence_label(False, "", out["licence_text"])


def test_a_pmcid_is_canonical_however_it_arrives():
    assert pmc._pmcid("PMC12345") == pmc._pmcid("12345") == pmc._pmcid("pmc12345") == "PMC12345"
    assert pmc._pmcid("") == ""


def test_an_article_with_no_body_is_recorded_as_tried():
    """A miss must be stored, or every re-run re-fetches the same 250 papers."""
    art = ET.fromstring("""<article><front><article-meta>
        <article-id pub-id-type="pmid">9</article-id>
        <article-id pub-id-type="pmc">PMC9</article-id>
        </article-meta></front></article>""")
    assert pmc.parse_article(art)["sections"] == []


def test_store_records_a_miss_and_fetch_then_skips_it(conn):
    pmc.store(conn, "1000002", "", {"sections": []}, "not_in_pmc")
    conn.commit()
    out = pmc.fetch(conn, ["1000002"])
    assert out["asked"] == 0          # nothing re-fetched
    out = pmc.fetch(conn, ["1000002"], refresh=True)
    assert out["asked"] == 1          # unless asked explicitly


# --- the gate reads the body -------------------------------------------------------

METHODS_QUOTE = ("Cells were group housed (n = 5 per cage) and cultured at 32 degrees C.")


def test_a_methods_sentence_verifies_and_is_stamped_with_its_section(conn_ft):
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    found = gate.find_in_doc(METHODS_QUOTE, docs["1000001"])
    assert found["where"] == "fulltext"
    assert found["kind"] == "methods"
    assert found["path"] == "Materials and methods"


def test_a_fabricated_sentence_is_still_deleted(conn_ft):
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    item = card.EvidenceItem(pmid="1000001",
                             quote="Cells were group housed (n = 400 per cage) and frozen.")
    assert gate.check_item(item, docs) == "quote_not_in_paper"


def test_the_reason_says_abstract_when_that_is_all_cora_holds(conn_ft):
    """Cora may only claim a sentence is absent from a paper whose body it has."""
    docs = db.docs_by_pmid(conn_ft, ["3000001"])        # seeded as not_in_pmc
    item = card.EvidenceItem(pmid="3000001", quote="A sentence that is nowhere in the abstract.")
    assert gate.check_item(item, docs) == "quote_not_in_abstract"


def test_the_gate_overwrites_a_claimed_section(conn_ft):
    """found_in is evidence about the paper, so the caller does not get to set it."""
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    draft = card.CardDraft(
        pattern="Hyaluronan is reported alongside cancer resistance in the naked mole-rat",
        evidence=[card.EvidenceItem(pmid="1000001", quote=METHODS_QUOTE,
                                    found_in="results", found_in_path="Invented")],
        objection="One species only.",
        desk_check={"step": "Read the methods.", "why": "the sample size is there"},
        human_lever={"note": "matrix biology"},
        species_support=[{"species_key": "naked_mole_rat", "pmids": ["1000001"]}],
    )
    cleaned, summary = gate.gate_draft(draft, docs)
    assert summary.n_failed == 0
    assert cleaned.evidence[0].found_in == "methods"
    assert cleaned.evidence[0].found_in_path == "Materials and methods"


def test_the_evidence_band_stops_saying_abstract_only_when_it_is_not(conn_ft):
    items = [card.EvidenceItem(pmid="1000001", quote=METHODS_QUOTE, found_in="methods")]
    band = card.evidence_band(items, {"1000001": {"species": ["naked_mole_rat"]}})
    assert "abstract-only" not in band.label
    assert "methods" in band.label


# --- reading and searching the body -------------------------------------------------

def test_read_paper_returns_sections_and_says_so_when_there_are_none(conn_ft):
    from cora import connect

    out = connect.read_paper(conn_ft, "1000001")
    assert out["has_fulltext"] is True
    assert out["sections_available"] == ["discussion", "introduction", "methods", "results"]
    assert any(METHODS_QUOTE in s["text"] for s in out["sections"])

    out = connect.read_paper(conn_ft, "3000001")
    assert out["has_fulltext"] is False
    assert "not in PubMed Central" in out["why_not"]
    assert out["abstract"]                      # the abstract is still there to quote


def test_read_paper_can_narrow_to_one_kind_and_refuses_a_bad_one(conn_ft):
    from cora import connect

    out = connect.read_paper(conn_ft, "1000001", kind="methods")
    assert [s["kind"] for s in out["sections"]] == ["methods"]
    with pytest.raises(connect.ConnectorError, match="no introduction section"):
        connect.read_paper(conn_ft, "2000001", kind="introduction")
    with pytest.raises(connect.ConnectorError, match="kind must be"):
        connect.read_paper(conn_ft, "1000001", kind="appendix")


def test_a_trimmed_section_is_still_quotable(conn_ft):
    """Trimming must cut at boundaries, or a quote copied from it fails the gate."""
    from cora import connect

    out = connect.read_paper(conn_ft, "1000001", query="housed per cage", max_chars=2000)
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    for s in out["sections"]:
        tail = s["text"][-200:]
        if len(tail) >= config.MIN_QUOTE_CHARS:
            assert gate.find_in_doc(tail, docs["1000001"]) is not None, s["path"]


def test_passage_search_finds_what_an_abstract_index_cannot(conn_ft):
    index = retrieve.build_passage_index(conn_ft, ["aging"], ["naked_mole_rat"])
    hits = index.search("how many animals per cage were housed", k=3, kinds=["methods"])
    assert hits, "a methods search returned nothing"
    assert "per cage" in hits[0][0]["text"]
    # The same words are absent from every abstract, which is the point.
    assert "per cage" not in " ".join(d["abstract"] for d in db.get_docs(conn_ft))


def test_a_snippet_is_a_verbatim_slice(conn_ft):
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    section = next(s for s in docs["1000001"]["sections"] if s["kind"] == "methods")
    snip = retrieve.snippet(section["text"], "hyaluronan ELISA triplicate", width=120)
    assert snip in section["text"]


# --- the review page ----------------------------------------------------------------

def test_the_review_page_shows_a_body_quote_in_its_own_section(conn_ft):
    docs = db.docs_by_pmid(conn_ft, ["1000001"])
    ctx = review.quote_in_context(METHODS_QUOTE, docs["1000001"])
    assert ctx["found_in"] == "fulltext"
    assert ctx["section_kind"] == "methods"
    assert ctx["highlighted"] is True
    assert ctx["quote"] == METHODS_QUOTE
    # The surrounding sentences are what makes the quote judgeable.
    assert "Fibroblasts were isolated" in ctx["before"]
    assert ctx["abstract"], "the paper's own conclusion must be shown alongside"


def test_the_review_page_says_when_an_abstract_was_all_there_was(conn_ft):
    docs = db.docs_by_pmid(conn_ft, ["3000001"])
    note = review._fulltext_note(docs["3000001"])
    assert note["held"] is False
    assert "not in PubMed Central" in note["note"]


# --- coverage numbers ------------------------------------------------------------

def test_coverage_counts_only_what_was_actually_stored(conn_ft):
    stats = db.fulltext_stats(conn_ft, ["aging"])
    assert stats["docs"] == 6
    assert stats["with_fulltext"] == 2
    assert stats["not_in_pmc"] == 4
    assert stats["open_licence"] == 1           # the second body is all-rights-reserved
    assert round(stats["coverage"], 3) == round(2 / 6, 3)


# --- the read budget ---------------------------------------------------------------

def test_the_read_budget_is_a_ceiling_not_a_target(conn_ft):
    """A floor under each snippet must not be spent once the ceiling is reached.

    The bug this covers: with a per-section minimum applied after the budget was gone, a
    57-section paper returned 31,000 characters against a 6,000-character request - five
    times what the caller asked to put in its context.
    """
    from cora import connect

    out = connect.read_paper(conn_ft, "1000001", query="hyaluronan", max_chars=400)
    body = sum(len(s["text"]) for s in out["sections"])
    # 400 is below the floor, so it is raised to the documented minimum, not ignored.
    assert out["chars_budget"] == 2000
    assert body <= out["chars_budget"] + 300      # at most a sentence of overshoot
    assert out["chars_returned"] == body


def test_every_section_is_either_returned_or_counted_as_omitted(conn_ft):
    """The counts must reconcile: a reader has to know what they are not seeing."""
    from cora import connect

    for max_chars in (400, 2000, 100_000):
        out = connect.read_paper(conn_ft, "1000001", query="hyaluronan", max_chars=max_chars)
        assert len(out["sections"]) + out["sections_omitted"] == out["n_sections"], max_chars


def test_a_figure_inside_a_paragraph_does_not_weld_onto_its_sentence():
    """JATS puts <fig> inside <p>. Recursing through it fabricates a sentence.

    Found on real data: "...performed using Geneious software.a Genomic organization of
    killifish orthologues of klotho." The first half is the methods, the second is a
    figure caption, the join is a sentence no one wrote - and the gate would verify a
    quote spanning it, because the characters really are adjacent in the stored text.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>Sequence analysis was performed using Geneious software.<fig id="F1">
        <label>Fig. 1</label><caption><p><bold>a</bold> Genomic organization of the
        orthologues. Boxes represent exons.</p></caption></fig></p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "software.a Genomic" not in text
    assert "softwareGenomic" not in text
    assert text.split("\n\n")[0].endswith("Geneious software.")
    # The caption is still kept - it is real prose about the data - as its own block,
    # with the panel letter stripped so it reads as a sentence.
    assert "Genomic organization of the orthologues." in text
    assert "a Genomic organization" not in text


def test_a_figure_caption_is_kept_once_not_twice():
    art = _article("""<sec><title>Results</title>
      <p>Growth slowed.</p>
      <fig id="F2"><label>Fig. 2</label><caption><p>Growth curves by group.</p></caption></fig>
      </sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert text.count("Growth curves by group.") == 1


# --- citation markers ---------------------------------------------------------------

def test_a_numeric_citation_marker_is_dropped_but_an_isotope_is_not():
    """Superscript reference numbers weld onto the word before them.

    Seen on the review page: "The Petersen method of population size estimate by
    Capture-Mark-Recapture (CMR) was used58." - verbatim, and it reads as a typo to the
    person being asked to judge the quote. The number is a marker a reader's eye skips,
    not a word. But a superscript number followed by a letter IS part of the word, and
    dropping it turns carbon-14 into "C".
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>The method was used<sup><xref ref-type="bibr" rid="b58">58</xref></sup>.
      Shown previously<sup>12,13</sup> in mice. Tracing used <sup>14</sup>C-glucose.
      See <xref ref-type="fig" rid="f1">previously reported</xref> values.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "was used." in text and "used58" not in text
    assert "previously in mice." in text and "previously12,13" not in text
    assert "14C-glucose" in text            # the isotope survives
    assert "previously reported values." in text   # an xref of words is prose


def test_a_table_or_figure_cross_reference_keeps_its_number():
    """The second regression the first fix caused: "(Table 2)" became "(Table )".

    A bibliographic marker is noise. A cross-reference to a table or figure is not - its
    number is the content, and a methods sentence that points at "Table 2" is pointing
    somewhere a reader can go.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>Populations at 9 sites (Table<xref ref-type="table" rid="t2"> 2</xref>) were
      sampled, as shown in <xref ref-type="fig" rid="f3">Fig. 3</xref>.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "(Table 2)" in text
    assert "Fig. 3" in text


def test_a_refresh_that_changes_the_text_is_reported_not_silent(conn_ft, capsys):
    """A card verified against the old text must not quietly become unverifiable."""
    from cora import cli, connect

    quote = METHODS_QUOTE
    connect.submit_card(
        conn_ft, query="housing", pattern="Housing density is reported in the methods",
        evidence=[{"pmid": "1000001", "quote": quote}],
        objection="One paper only.", desk_check="Open the methods.")

    # The publisher deposits a revised version: one word changes.
    changed = [dict(s) for s in db.sections_by_pmid(conn_ft, ["1000001"])["1000001"]]
    for sec in changed:
        sec["text"] = sec["text"].replace("group housed", "singly housed")
    pmc.store(conn_ft, "1000001", "PMC1000001", {"sections": changed, "licence_href": "",
                                                 "licence_text": "", "open_licence": True}, "ok")
    conn_ft.commit()

    cli._warn_about_stale_quotes(conn_ft)
    out = capsys.readouterr().out
    assert "no longer match" in out
    assert "1 of 1 quotes" in out


def test_the_brackets_that_held_a_marker_go_with_it():
    """Dropping the marker alone leaves its punctuation: "Migrate v. 3.5.1 []".

    Where several references were cited at once it is worse - "(; ; ; ; )" - and on the
    real corpus this appeared 15,751 times across 258 papers. A bracket pair holding only
    separators held only markers. One holding words or digits is content and stays.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>We used Migrate v. 3.5.1 [<xref ref-type="bibr" rid="b30">30</xref>].
      Of interest to gerontology (<xref ref-type="bibr" rid="b1">1</xref>;
      <xref ref-type="bibr" rid="b2">2</xref>). Sites are listed (Table<xref
      ref-type="table" rid="t2"> 2</xref>) and in (Methods).</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "Migrate v. 3.5.1." in text and "[]" not in text
    assert "gerontology." in text and "(;" not in text
    assert "(Table 2)" in text and "(Methods)" in text


def test_the_section_line_respects_the_terminal_width(conn_ft):
    """A long section path must wrap like every other line on the card."""
    long_path = "Materials and methods > " + "Analysis of population genetic structure " * 3
    sections = [{"kind": "methods", "path": long_path.strip(), "text": conftest.SECTIONS["1000001"][1][2]}]
    pmc.store(conn_ft, "1000001", "PMC1", {"sections": sections, "licence_href": "",
                                           "licence_text": "", "open_licence": True}, "ok")
    conn_ft.commit()
    from cora import connect

    out = connect.submit_card(conn_ft, query="housing",
                              pattern="Housing density is reported in the methods",
                              evidence=[{"pmid": "1000001", "quote": METHODS_QUOTE}],
                              objection="One paper.", desk_check="Open the methods.")
    for width in (80, 96, 120):
        text = review.render_card(review.card_for_review(conn_ft, out["id"]),
                                  width=width, colour=False)
        over = [ln for ln in text.split("\n") if len(ln) > width]
        assert not over, f"at {width}: {over[:1]}"


# --- a failed request is not evidence ------------------------------------------------

def test_a_failed_fetch_is_left_untried_not_recorded_as_empty(conn, monkeypatch):
    """The dangerous conflation: "the request failed" stored as "PMC has no body".

    Because `fetch` skips any PMID already in `fulltext`, that record is never revisited.
    The CLI would report the paper as metadata-only and `read_paper` would tell the model
    "the publisher deposited no body text" - a false statement about a paper whose body
    PMC does serve, recoverable only by re-fetching all 669.
    """
    monkeypatch.setattr(pmc, "pmcids_for", lambda pmids: {p: f"PMC{p}" for p in pmids})

    def boom(pmcids):
        raise pmc.PMCError("503 from eutils")

    monkeypatch.setattr(pmc, "efetch_pmc", boom)
    out = pmc.fetch(conn, ["1000001", "1000002"])
    assert out["failed"] == 2
    assert out["no_body"] == 0
    assert conn.execute("SELECT COUNT(*) FROM fulltext").fetchone()[0] == 0, \
        "a failed request must leave the paper untried, so the next run retries it"


def test_a_refresh_does_not_destroy_a_body_when_the_converter_misses_it(conn_ft, monkeypatch):
    """`store` deletes the old sections first, so a transient miss is data loss.

    The paper keeps the text Cora already has; the id converter failing to return an id
    is not evidence that PubMed Central lacks the paper.
    """
    before = db.sections_by_pmid(conn_ft, ["1000001"])["1000001"]
    assert before

    monkeypatch.setattr(pmc, "pmcids_for", lambda pmids: {})   # converter returns nothing
    out = pmc.fetch(conn_ft, ["1000001"], refresh=True)

    after = db.sections_by_pmid(conn_ft, ["1000001"]).get("1000001", [])
    assert len(after) == len(before), "the stored body was destroyed by a failed refresh"
    assert out["kept_on_failure"] == 1
    assert out["not_in_pmc"] == 0
    assert db.fulltext_rows(conn_ft, ["1000001"])["1000001"]["status"] == "ok"


def test_search_says_which_results_have_a_body(conn_ft):
    """The connector told callers to use `read_paper` where `has_fulltext` is true, and
    then reported false for every paper, because the BM25 index carries no sections."""
    from cora import connect

    got = {r["pmid"]: r["has_fulltext"]
           for r in connect.search(conn_ft, "hyaluronan longevity cancer", k=6)["results"]}
    assert got.get("1000001") is True      # four sections stored
    assert got.get("3000001") is False     # seeded as not_in_pmc


def test_the_readme_lists_exactly_the_tools_that_exist():
    """The count and the list drifted apart once already: "Fifteen tools" above thirteen."""
    import re

    from cora import connect

    text = (pathlib.Path(__file__).resolve().parent.parent / "README.md").read_text()
    i = text.find("Fifteen tools")
    assert i > 0, "the README no longer says how many tools there are"
    listed = set(re.findall(r"`([a-z_]+)`", text[i : i + 400]))
    exposed = (set(connect.HANDLERS) - {"search"}) | {"search_corpus"}
    assert listed == exposed, f"missing {exposed - listed}, stale {listed - exposed}"


def test_a_deleted_full_text_quote_is_explained_in_words(conn_ft):
    """Every gate reason must reach the caller as a sentence, not a slug."""
    from cora import connect

    out = connect.submit_card(
        conn_ft, query="housing", pattern="Housing density is reported in these papers",
        evidence=[{"pmid": "1000001",
                   "quote": "Cells were group housed (n = 4000 per cage) in titanium."}],
        objection="One paper.", desk_check="Open the methods.")
    said = " ".join(d["why"] for d in out["deleted_by_the_gate"])
    assert "quote_not_in_paper" not in said, "the caller got the raw slug"
    assert "appears nowhere in the paper" in said


# --- the second review's findings ----------------------------------------------------

def test_the_context_window_reaches_out_not_in():
    """The window collapsed onto the quote, under a page claiming to show the paragraphs
    around it.

    Searching backwards from the quote finds the boundary NEAREST it, so in a section
    with no paragraph break inside the margin the "context" was the sentence immediately
    before - or, when the quote followed a sentence end, nothing at all. Measured: 0
    characters of before-context where 1,200 were asked for.
    """
    body = ("Lead in sentence. " + "Filler sentence about methods. " * 100
            + "THE QUOTE ITSELF IS HERE. " + "More filler afterwards here. " * 100
            + "Trailing sentence.")
    start = body.find("THE QUOTE")
    end = start + len("THE QUOTE ITSELF IS HERE.")
    lo, hi = review._window(body, start, end)
    assert len(body[lo:start]) > review.CONTEXT_CHARS * 0.8, "before-context collapsed"
    assert len(body[end:hi]) > review.CONTEXT_CHARS * 0.8, "after-context collapsed"
    assert body[lo:hi] in body, "the window is not a verbatim slice"


def test_a_short_section_is_shown_whole_without_overrunning():
    body = "Short lead. THE QUOTE IS HERE. Short tail."
    start = body.find("THE QUOTE")
    lo, hi = review._window(body, start, start + len("THE QUOTE IS HERE."))
    assert 0 <= lo <= start and hi <= len(body)


def test_prose_that_is_not_a_paragraph_is_kept():
    """A methods section written as numbered steps stored as its lead-in sentence only.

    Worse than losing text: a caller quoting a real step was told "that exact text
    appears nowhere in the paper" - a false statement about a paper whose body is held.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>Cells were cultured.</p>
      <list list-type="order">
        <list-item><p>Step one: wash twice in PBS.</p></list-item>
        <list-item><p>Step two: incubate for 30 min at 37 degrees.</p></list-item>
      </list>
      <disp-quote><p>Protocols followed the published method exactly.</p></disp-quote>
      </sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "Step one: wash twice in PBS." in text
    assert "Step two: incubate for 30 min at 37 degrees." in text
    assert "Protocols followed the published method exactly." in text


def test_a_numbered_results_heading_is_still_results():
    """Publishers deposit "2 Results" with no sec-type; it was filed as `other`, so
    `read_paper(kind="results")` refused it and a real results quote was mis-stamped."""
    for title in ("Results", "2 Results", "3. Results", "IV. Results", "Findings"):
        assert pmc.section_kind("", title) == "results", title
    # Still anchored: a discussion that mentions results is not the results section.
    assert pmc.section_kind("", "Interpretation of results") == "discussion"
    assert pmc.section_kind("", "Statistical analysis of results") == "methods"


def test_captions_come_back_in_document_order_whatever_the_hash_seed():
    """`_captions_under` iterated a set of tag names, so order varied per process.

    The same paper could then store its blocks in a different order after `--refresh`,
    and a quote spanning the join would verify in one process and be deleted as
    fabricated in another.
    """
    art = _article("""<sec><title>Results</title><p>Growth slowed.
      <table-wrap><caption><p>FIRST the table caption.</p></caption></table-wrap>
      <fig><caption><p>SECOND the figure caption.</p></caption></fig></p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert text.index("FIRST") < text.index("SECOND")


def test_a_leftover_ascii_range_dash_goes_with_its_brackets():
    assert pmc._clean("used [-] in prior work.") == "used in prior work."
    assert pmc._clean("(-)-EGCG stays.") == "(-)-EGCG stays."


def test_doubly_bracketed_references_are_cleaned_in_full():
    """Seen once on the real corpus: "([48, 59-61,72])" leaves "()" after one pass."""
    art = _article("""<sec><title>Discussion</title><p>and olfactory structures
      ([<xref ref-type="bibr" rid="r48">48</xref>,
        <xref ref-type="bibr" rid="r59">59</xref>-<xref ref-type="bibr" rid="r61">61</xref>]).
      Accordingly, the volume increased.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "olfactory structures. Accordingly" in text
    assert "()" not in text and "[]" not in text


def test_a_paper_that_left_the_corpus_is_not_called_a_changed_quote(conn_ft, capsys):
    """Two different problems with two different causes."""
    from cora import cli, connect

    connect.submit_card(conn_ft, query="housing",
                        pattern="Housing density is reported in the methods",
                        evidence=[{"pmid": "1000001", "quote": METHODS_QUOTE}],
                        objection="One paper.", desk_check="Open the methods.")
    conn_ft.execute("DELETE FROM fulltext_section WHERE pmid = '1000001'")
    conn_ft.execute("DELETE FROM docs WHERE pmid = '1000001'")
    conn_ft.commit()
    cli._warn_about_stale_quotes(conn_ft)
    assert "no longer match" not in capsys.readouterr().out


# --- the third review's findings -----------------------------------------------------

def test_an_exponent_is_not_a_citation_marker():
    """The worst defect in this feature: measurements silently rewritten.

    "Seeded at 2 x 10^6 cells per ml in 25 cm^2 flasks" stored as "2 x 10 cells per ml
    in 25 cm flasks" - a methods sentence a million-fold wrong, gate-verified as
    verbatim and offered to a person as the exact sample size to judge. A citation
    marker is structurally a <sup> WRAPPING an <xref>; a bare numeric <sup> is an
    exponent, a unit power or an isotope.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>Seeded at 2 x 10<sup>6</sup> cells per ml in 25 cm<sup>2</sup> flasks.
      Treated with 10<sup>-6</sup> M rapamycin and <sup>14</sup>C-glucose.
      The method was used<sup><xref ref-type="bibr" rid="b58">58</xref></sup>.
      Shown previously<sup>12,13</sup> in mice.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "2 x 10^6 cells per ml in 25 cm^2 flasks" in text
    assert "10^-6 M rapamycin" in text
    assert "14C-glucose" in text          # an isotope prefix takes no caret
    assert "was used." in text and "used58" not in text
    assert "previously in mice" in text   # a comma-separated run is references


def test_an_author_year_citation_keeps_its_words():
    """Dropping every bibr xref turned "As Austad (2010) noted" into "As noted"."""
    art = _article("""<sec><title>Discussion</title><p>As <xref ref-type="bibr"
      rid="b1">Austad (2010)</xref> noted, lifespan varies.</p></sec>""")
    assert "As Austad (2010) noted, lifespan varies." in pmc.parse_article(art)["sections"][0]["text"]


def test_a_snippet_keeps_the_sentence_that_matched(conn_ft):
    """The head trim ran even when the window started at the section's own beginning,
    deleting the very sentence the search found."""
    text = ("Fibroblasts were isolated from 12 naked mole-rats. "
            + "Unrelated filler sentence here. " * 60)
    snip = retrieve.snippet(text, "fibroblasts isolated naked mole-rats", 300)
    assert snip.startswith("Fibroblasts were isolated")
    assert snip in text

    mid = "Lead sentence. " * 40 + "The RARE MATCH appears here. " + "Tail sentence. " * 40
    s2 = retrieve.snippet(mid, "RARE MATCH", 300)
    assert "RARE MATCH" in s2 and s2 in mid
    assert not s2.startswith("sentence"), "a mid-section cut must still start cleanly"


def test_an_article_returning_no_body_does_not_erase_the_one_held(conn_ft, monkeypatch):
    """The third path into `store`, which deletes the sections before writing.

    PMC serving front matter only for one request (an embargo flip, a partial deposit)
    would otherwise destroy a stored body and mark the paper metadata-only - and an
    already-tried paper is never revisited.
    """
    before = db.sections_by_pmid(conn_ft, ["1000001"])["1000001"]
    monkeypatch.setattr(pmc, "pmcids_for", lambda pmids: {"1000001": "PMC1000001"})
    monkeypatch.setattr(pmc, "efetch_pmc", lambda ids: "<x/>")
    monkeypatch.setattr(pmc, "parse_pmc_xml", lambda xml: [
        {"pmid": "1000001", "pmcid": "PMC1000001", "sections": [],
         "licence_href": "", "licence_text": "", "open_licence": False}])

    out = pmc.fetch(conn_ft, ["1000001"], refresh=True)
    after = db.sections_by_pmid(conn_ft, ["1000001"]).get("1000001", [])
    assert len(after) == len(before), "a body-less response destroyed the stored body"
    assert out["kept_on_failure"] == 1 and out["no_body"] == 0


def test_a_floated_figure_still_contributes_its_caption():
    """Many publishers put figures in <floats-group>, a sibling of <body>."""
    art = ET.fromstring("""<article><front><article-meta>
        <article-id pub-id-type="pmid">1</article-id></article-meta></front>
      <body><sec><title>Results</title><p>Lifespan rose.</p></sec></body>
      <floats-group><fig id="f1"><label>Fig 1</label>
        <caption><p>Survival curves by species.</p></caption></fig></floats-group></article>""")
    text = " ".join(s["text"] for s in pmc.parse_article(art)["sections"])
    assert "Survival curves by species." in text


def test_a_caption_sentence_may_begin_with_the_word_a():
    """The panel marker is <bold> in the markup; guessing from the letters ate real words."""
    art = _article("""<sec><title>Results</title><p>Counted.
      <fig><caption><p>a Student t-test was used throughout.</p></caption></fig></p></sec>""")
    assert "a Student t-test was used throughout." in pmc.parse_article(art)["sections"][0]["text"]

    panel = _article("""<sec><title>Results</title><p>Counted.
      <fig><caption><p><bold>a</bold> Genomic organization here.</p></caption></fig></p></sec>""")
    text = pmc.parse_article(panel)["sections"][0]["text"]
    assert "Genomic organization here." in text and "a Genomic" not in text


# --- the fourth review's findings ----------------------------------------------------

def test_a_caption_gets_the_same_rules_as_a_paragraph():
    """Captions had their own walker, which never learned the rules.

    So the measurement bug fixed for <p> text was still live in caption prose - and
    captions are stored and quotable exactly like any other block. One walker now, with
    panel-label stripping as a flag rather than a second implementation.
    """
    inner = ("Cells were seeded at 2 x 10<sup>6</sup> per ml in 25 cm<sup>2</sup> flasks, "
             'as reported<sup><xref ref-type="bibr" rid="b12">12</xref></sup> previously.')
    para = _article(f"<sec><title>Methods</title><p>{inner}</p></sec>")
    cap = _article(f"""<sec><title>Methods</title><p>Lead.<fig><caption><p><bold>a</bold>
          {inner}</p></caption></fig></p></sec>""")
    para_text = pmc.parse_article(para)["sections"][0]["text"]
    cap_text = pmc.parse_article(cap)["sections"][0]["text"]
    assert "2 x 10^6 per ml in 25 cm^2 flasks" in para_text
    assert "2 x 10^6 per ml in 25 cm^2 flasks" in cap_text, "caption text bypassed the rules"
    assert "reported12" not in cap_text
    assert "a Cells were seeded" not in cap_text      # the panel marker still goes


def test_a_trailing_afterword_stays_at_the_end():
    """The flag was tripped by a leading <fig> that contributes no prose, so an
    acknowledgement at the end of the body still jumped ahead of the Introduction."""
    art = ET.fromstring("""<article><front><article-meta>
        <article-id pub-id-type="pmid">1</article-id></article-meta></front>
      <body><fig><graphic/></fig>
        <sec><title>Introduction</title><p>Background here.</p></sec>
        <sec><title>Results</title><p>Lifespan rose.</p></sec>
        <p>Acknowledgements: we thank the funders.</p></body></article>""")
    assert [s["path"] for s in pmc.parse_article(art)["sections"]] == [
        "Introduction", "Results", "Full text (end)"]


def test_a_letter_that_opens_with_prose_keeps_it_first():
    art = ET.fromstring("""<article><front><article-meta>
        <article-id pub-id-type="pmid">1</article-id></article-meta></front>
      <body><p>This letter reports a finding.</p>
        <sec><title>Results</title><p>Lifespan rose.</p></sec></body></article>""")
    assert [s["path"] for s in pmc.parse_article(art)["sections"]] == ["Full text", "Results"]


def test_pmid_lookups_survive_more_rows_than_sqlite_takes_parameters(conn_ft):
    """SQLite before 3.32 caps a statement at 999 host parameters, and a passage index
    over a multi-topic corpus asks about several thousand PMIDs at once."""
    pmids = [r["pmid"] for r in conn_ft.execute("SELECT DISTINCT pmid FROM fulltext_section")]
    assert pmids
    full = db.species_by_pmid(conn_ft, pmids)
    original = db.SQL_VARS
    try:
        db.SQL_VARS = 2                       # force many chunks
        assert db.species_by_pmid(conn_ft, pmids) == full
        assert db.have_fulltext(conn_ft, pmids) == set(pmids)
        assert set(db.sections_by_pmid(conn_ft, pmids)) == set(pmids)
    finally:
        db.SQL_VARS = original


def test_the_passage_index_is_reused_until_the_text_changes(conn_ft):
    """Rebuilding tokenises the whole stored body on every `search_passages` call."""
    retrieve.passage_cache_clear()
    first = retrieve.build_passage_index(conn_ft, ["aging"], None)
    assert retrieve.build_passage_index(conn_ft, ["aging"], None) is first

    sections = [dict(s) for s in db.sections_by_pmid(conn_ft, ["1000001"])["1000001"]]
    sections[0]["text"] += " One more stored sentence to change the character count."
    pmc.store(conn_ft, "1000001", "PMC1", {"sections": sections, "licence_href": "",
                                           "licence_text": "", "open_licence": True}, "ok")
    conn_ft.commit()
    assert retrieve.build_passage_index(conn_ft, ["aging"], None) is not first


def test_the_page_preserves_the_paragraphs_it_promises():
    """`_window` cuts at paragraph breaks; HTML folds them unless told not to."""
    page = (pathlib.Path(__file__).resolve().parent.parent
            / "cora" / "static" / "review.html").read_text()
    block = page[page.index(".abstract {") : page.index(".abstract {") + 700]
    assert "white-space:pre-wrap" in block.replace(" ", "")


def test_a_paper_that_left_the_corpus_gets_one_consistent_reason(conn_ft):
    note = review._fulltext_note({})
    assert "no longer in Cora's corpus" in note["note"]
    assert "not fetched yet" not in note["note"]


# --- the fifth review's findings -----------------------------------------------------

def test_a_dropped_block_still_separates_the_prose_around_it():
    """A table or formula is not kept, but it stood BETWEEN two sentences.

    Publisher JATS is often not pretty-printed, so the tail carries no leading space:
    "given by<disp-formula/>where k is" stored as "given bywhere k is" - text nobody
    wrote, which the gate then verifies as a verbatim sentence.
    """
    art = _article("""<sec sec-type="methods"><title>Methods</title>
      <p>The rate is given by<disp-formula>E=mc2</disp-formula>where k is the constant.
      Results are in<table-wrap><table><tr><td>1</td></tr></table></table-wrap>and show
      no change.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "given by where k is the constant." in text
    assert "bywhere" not in text and "inand" not in text


def test_a_single_reference_marker_is_not_read_as_an_exponent():
    """The caret was applied after any letter, so in a superscript-numbered journal -
    a large slice of this corpus - "method<sup>5</sup>" stored as "method^5"."""
    art = _article("""<sec><title>Methods</title><p>The Petersen method<sup>5</sup> was
      used. Seeded in 25 cm<sup>2</sup> flasks at 2 x 10<sup>6</sup> per ml, with
      <sup>14</sup>C-glucose, at 1 x 10<sup>10</sup> M<sup>-1</sup> s<sup>-1</sup>.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "The Petersen method was used." in text and "method^5" not in text
    assert "25 cm^2 flasks at 2 x 10^6 per ml" in text    # units and digits keep theirs
    assert "14C-glucose" in text
    assert "1 x 10^10 M^-1 s^-1" in text


def test_a_removed_marker_leaves_no_punctuation_behind():
    art = _article("""<sec><title>Discussion</title><p>See <xref ref-type="table"
      rid="t2">Table 2</xref> and refs <xref ref-type="bibr" rid="b1">48</xref>,
      <xref ref-type="bibr" rid="b2">59-61</xref>.</p></sec>""")
    assert "See Table 2 and refs." in pmc.parse_article(art)["sections"][0]["text"]


def test_a_reply_carrying_no_article_is_not_read_as_no_body(conn_ft, monkeypatch):
    """An <ERROR> body or an empty set recorded every paper in the batch as body-less,
    permanently - a non-refresh run skips any paper already in `fulltext`."""
    monkeypatch.setattr(pmc, "pmcids_for", lambda pmids: {"9000001": "PMC9000001",
                                                          "9000002": "PMC9000002"})
    monkeypatch.setattr(pmc, "efetch_pmc",
                        lambda ids: "<pmc-articleset><Reply><ERROR>nope</ERROR></Reply></pmc-articleset>")
    for pmid in ("9000001", "9000002"):
        db.upsert_doc(conn_ft, {"pmid": pmid, "title": "t", "abstract": "a" * 60,
                                "journal": "J", "pub_year": 2020, "pub_types": [],
                                "mesh": [], "doi": "", "entrez_date": "", "flags": [],
                                "retrieved_at": "", "snapshot_file": ""},
                      "naked_mole_rat", "aging")
    conn_ft.commit()
    out = pmc.fetch(conn_ft, ["9000001", "9000002"])
    assert out["no_body"] == 0 and out["failed"] == 2
    assert db.fulltext_rows(conn_ft, ["9000001", "9000002"]) == {}, "a retry is still open"


def test_an_opening_and_an_afterword_are_kept_apart():
    art = ET.fromstring("""<article><front><article-meta>
        <article-id pub-id-type="pmid">1</article-id></article-meta></front>
      <body><p>This letter reports a finding.</p>
        <sec><title>Results</title><p>Lifespan rose.</p></sec>
        <p>We thank the staff.</p></body></article>""")
    secs = pmc.parse_article(art)["sections"]
    assert [s["path"] for s in secs] == ["Full text", "Results", "Full text (end)"]
    assert "We thank" not in secs[0]["text"]


def test_the_context_window_never_collapses_to_nothing(conn_ft):
    """When the quote starts or ends a paragraph and its neighbour is longer than the
    margin, the only break in range is the adjacent one - and honouring it left the page
    claiming to show paragraphs around a quote with no context at all."""
    text = "A" * 2040 + "\n\n" + "The quote begins this paragraph." + " tail." * 20
    i = text.index("The quote begins")
    lo, hi = review._window(text, i, i + 32, review.CONTEXT_CHARS)
    assert i - lo > 1000, "no context before a quote that opens a paragraph"

    text2 = "Lead sentence here. The quote ends this paragraph." + "\n\n" + "B" * 2340
    j = text2.index("The quote ends")
    lo2, hi2 = review._window(text2, j, j + 30, review.CONTEXT_CHARS)
    assert hi2 - (j + 30) > 1000, "no context after a quote that closes a paragraph"


def test_the_passage_cache_does_not_serve_one_corpus_to_another(tmp_path):
    """The key had no database identity, so two corpora agreeing on (rows, chars) -
    two empty ones, say - could be served each other's index."""
    retrieve.passage_cache_clear()
    a, b = db.connect(str(tmp_path / "a.db")), db.connect(str(tmp_path / "b.db"))
    try:
        assert retrieve.build_passage_index(a) is not retrieve.build_passage_index(b)
    finally:
        a.close(); b.close()


def test_a_footnote_marker_is_dropped_like_a_reference():
    """It arrives as <xref ref-type="fn"><sup>2</sup></xref> - the superscript's own
    parent, so the superscript rule cannot see it, and "selection<sup>2</sup>" was
    marked as an exponent of a word."""
    art = _article("""<sec><title>Discussion</title><p>cannot be involved in natural
      selection<xref ref-type="fn" rid="fn2"><sup>2</sup></xref>. A factor follows.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "in natural selection. A factor follows." in text
    assert "selection^2" not in text


def test_a_superscript_in_nested_markup_still_sees_the_word_before_it():
    """A nested walk started blind, so a superscript opening an <italic> or <bold> read
    the empty context as "no word here" and marked a reference as an exponent."""
    art = _article("""<sec><title>Methods</title><p>involved in natural
      selection<bold><sup>2</sup></bold>. Size (pixel<sup>2</sup>) = 1 to infinity.</p></sec>""")
    text = pmc.parse_article(art)["sections"][0]["text"]
    assert "natural selection." in text and "selection^2" not in text
    assert "(pixel^2)" in text, "a real unit power must survive"
