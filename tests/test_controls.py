"""Comparator panels and the enrichment test.

The experiment that motivated this: run Cora's own pipeline over ordinary-lifespan
species and fourteen of eighteen mechanisms turn up in every one of them. Breadth across
a panel therefore says more about what biologists study than about what makes an animal
unusual, which is why the lineage permutation test returns p near 0.5 for everything -
its null is saturated. What carries signal is the RATE difference, and that needs
something to compare against.

Two things are being protected here. The statistic has to be right, and a comparator
paper must never become evidence for a card: a mouse paper cited as evidence about a
bowhead whale is the worst failure this feature could produce.
"""

from __future__ import annotations

import pathlib

import pytest

from cora import config, db, graph, stats, topics


# --- the registries ------------------------------------------------------------------

def test_a_comparator_is_never_a_panel_species():
    """The invariant the whole design rests on. If a species were both, the enrichment
    test would compare a panel against itself and report 1.0x as a finding."""
    for key, topic in topics.BUILTIN.items():
        both = set(topic.species) & set(topic.controls)
        assert not both, f"{key}: {both} is both panel and comparator"
        assert not (set(topic.species) & config.CONTROL_SPECIES), \
            f"{key}: a comparator species is in the panel"
        assert all(c in config.CONTROL_SPECIES for c in topic.controls), \
            f"{key}: a panel species is being used as a comparator"


def test_every_built_in_topic_has_comparators_and_says_what_they_cannot_settle():
    for key, topic in topics.BUILTIN.items():
        assert topic.controls, f"{key} has nothing to compare its panel against"
        assert topic.control_note.strip(), f"{key} does not say what its comparison cannot settle"


def test_every_comparator_records_why_it_is_a_fair_comparison():
    """An enrichment number is only as honest as the comparator choice, and the reader
    has to be able to disagree with it."""
    for key in sorted(config.CONTROL_SPECIES):
        sp = config.SPECIES[key]
        assert sp.control and len(sp.control_reason) > 40, f"{key} has no stated reason"


def test_a_custom_topic_cannot_confuse_the_two_sets():
    with pytest.raises(topics.TopicError, match="not comparator species"):
        topics.custom_topic("t_a", "A", "Q?", "terms*", ["hydra"], ["dna_repair"],
                            controls=["naked_mole_rat"])
    with pytest.raises(topics.TopicError, match="cannot be in a panel"):
        topics.custom_topic("t_b", "B", "Q?", "terms*", ["mouse"], ["dna_repair"])
    t = topics.custom_topic("t_c", "C", "Q?", "terms*", ["hydra"], ["dna_repair"],
                            controls=["mouse"], control_note="why")
    assert topics.from_json(topics.to_json(t)).controls == ("mouse",)


# --- the statistics ------------------------------------------------------------------

def test_fisher_matches_published_values():
    """Checked against worked examples rather than another implementation, because the
    point of writing it out was not to depend on one."""
    assert round(stats.fisher_exact(3, 1, 1, 3), 4) == 0.4857        # Fisher's tea tasting
    assert round(stats.fisher_exact(10, 2, 3, 15), 6) == 0.000537    # R fisher.test
    assert round(stats.fisher_exact(1, 9, 11, 3), 4) == 0.0028
    assert stats.fisher_exact(5, 5, 5, 5) == 1.0                     # no association
    for degenerate in [(0, 0, 0, 0), (0, 0, 5, 5), (5, 5, 0, 0), (0, 5, 0, 5)]:
        assert stats.fisher_exact(*degenerate) == 1.0
    with pytest.raises(ValueError):
        stats.fisher_exact(-1, 2, 3, 4)


def test_benjamini_hochberg_is_monotone_and_matches_the_worked_example():
    q = stats.benjamini_hochberg({"a": 0.001, "b": 0.008, "c": 0.039, "d": 0.041,
                                  "e": 0.042, "f": 0.06, "g": 0.074, "h": 0.205})
    assert q["a"] == 0.008 and q["b"] == 0.032 and q["h"] == 0.205
    ordered = [q[k] for k in "abcdefgh"]
    assert ordered == sorted(ordered), "a q-value must never beat a more significant one"
    assert all(v <= 1.0 for v in q.values())
    assert stats.benjamini_hochberg({}) == {}


def test_correction_is_applied_across_the_whole_vocabulary():
    """Eighteen mechanisms tested at once; an unadjusted 0.05 would be expected to turn
    up a finding by chance about once a run."""
    alone = stats.benjamini_hochberg({"m0": 0.01})["m0"]
    among = stats.benjamini_hochberg({"m0": 0.01, **{f"m{i}": 0.9 for i in range(1, 18)}})["m0"]
    assert alone == 0.01
    assert among == pytest.approx(0.18, abs=0.01), "the same p must cost more among 18 tests"


# --- the enrichment result -----------------------------------------------------------

@pytest.fixture
def fresh():
    """An empty database. The shared `conn` fixture arrives with a corpus already in it,
    which would make every absolute count in this file off by its size."""
    c = db.connect(":memory:")
    yield c
    c.close()


def _mark_read(conn, topic: str = "aging", extractor: str = "lexicon-v1"):
    """What `graph.build` records: these papers were read, whatever was found in them."""
    conn.execute("INSERT OR IGNORE INTO extraction SELECT pmid, topic_key, ? FROM doc_topic "
                 "WHERE topic_key = ?", (extractor, topic))
    conn.commit()


def _seed(conn, panel_hits: int, control_hits: int, n_panel: int = 50, n_ctl: int = 100):
    """A corpus where `dna_repair` appears in a known number of papers on each side."""
    def add(pmid, species, mech):
        db.upsert_doc(conn, {"pmid": pmid, "title": "t", "abstract": "a" * 80, "journal": "J",
                             "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                             "entrez_date": "", "flags": [], "retrieved_at": "",
                             "snapshot_file": ""}, species, "aging")
        if mech:
            conn.execute(
                """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks,
                   tier, direction, evidence_type, quote, extractor, created_at)
                   VALUES (?,?,?,'[]','association','up','primary','q','lexicon-v1',?)""",
                (pmid, species, mech, db.now_iso()),
            )
    for i in range(n_panel):
        add(f"p{i}", "naked_mole_rat", "dna_repair" if i < panel_hits else None)
    for i in range(n_ctl):
        add(f"c{i}", "mouse", "dna_repair" if i < control_hits else None)
    conn.commit()
    _mark_read(conn)


def test_enrichment_counts_papers_and_reports_both_directions(fresh):
    _seed(fresh, panel_hits=25, control_hits=10)        # 50% vs 10%
    e = graph.enrichment(fresh, ["aging"])
    row = e["rows"]["dna_repair"]
    assert e["panel_papers"] == 50 and e["control_papers"] == 100
    assert row["panel_rate"] == 50.0 and row["control_rate"] == 10.0
    assert row["direction"] == "over" and row["enrichment"] > 3
    assert row["q"] < 0.001

    # A mechanism nobody mentions has no rate ratio at all. Smoothing one into existence
    # reported 1.96x for a mechanism absent from the whole corpus - the ratio of the two
    # corpus SIZES, dressed as biology.
    quiet = e["rows"]["telomere"]
    assert quiet["enrichment"] is None and quiet["direction"] == "absent" and quiet["q"] == 1.0



def test_a_mechanism_commoner_in_ordinary_animals_is_reported_as_depleted(fresh):
    _seed(fresh, panel_hits=5, control_hits=50)         # 10% vs 50%
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["direction"] == "under" and row["enrichment"] < 1
    assert row["q"] < 0.001, "a real depletion should survive the correction"


def test_one_paper_cannot_inflate_a_rate(fresh):
    """The unit is the paper. Ten findings in one paper is one paper's worth of evidence,
    and counting findings would let a single heavily-annotated paper move the number."""
    _seed(fresh, panel_hits=1, control_hits=1)
    for i in range(9):
        fresh.execute(
            """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
               direction, evidence_type, quote, extractor, created_at)
               VALUES ('p0','naked_mole_rat','dna_repair','[]','association','up','primary',?,'lexicon-v1',?)""",
            (f"quote {i}", db.now_iso()),
        )
    fresh.commit()
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["panel_papers_with"] == 1


def test_a_comparative_paper_counts_for_the_panel_not_the_background(fresh):
    """A naked mole-rat / mouse comparison is about the animal with the trait. Counting it
    as background would subtract the comparative literature from the signal."""
    _seed(fresh, panel_hits=5, control_hits=5)
    for sp in ("naked_mole_rat", "mouse"):
        db.upsert_doc(fresh, {"pmid": "both1", "title": "t", "abstract": "a" * 80, "journal": "J",
                             "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                             "entrez_date": "", "flags": [], "retrieved_at": "",
                             "snapshot_file": ""}, sp, "aging")
    fresh.commit()
    _mark_read(fresh)
    e = graph.enrichment(fresh, ["aging"])
    assert e["panel_papers"] == 51 and e["control_papers"] == 100


# --- refusing to report rather than reporting something false -------------------------

def test_no_comparator_papers_means_no_number_at_all(fresh):
    """An enrichment number with no comparison is not a weaker number, it is not a number."""
    _seed(fresh, panel_hits=10, control_hits=0, n_ctl=0)
    e = graph.enrichment(fresh, ["aging"])
    assert e["rows"] == {} and "no comparator papers" in e["unavailable"]


def test_comparators_present_but_unextracted_is_a_failure_not_a_discovery(fresh):
    """Every comparator rate reading zero means the graph was built before the comparators
    arrived. Reporting that would have been 100x enrichment on every mechanism at once -
    exactly how a spectacular false result would ship."""
    _seed(fresh, panel_hits=10, control_hits=0)
    fresh.execute("DELETE FROM extraction WHERE pmid LIKE 'c%'")
    e = graph.enrichment(fresh, ["aging"])
    assert e["rows"] == {}
    assert "100 comparator papers" in e["unavailable"] and "graph build" in e["unavailable"]


def test_converge_still_works_and_says_when_it_has_not_compared(fresh):
    _seed(fresh, panel_hits=10, control_hits=0, n_ctl=0)
    rows = graph.converge(fresh, topic_keys=["aging"])
    assert rows, "convergence must still compute without comparators"
    assert all(r["enrichment"] is None for r in rows)
    assert all(r["enrichment_unavailable"] for r in rows)
    assert "not compared against anything" in graph.render_enrichment(rows)


def test_one_instrument_on_both_sides(fresh):
    """If the panel were read by the model extractor and the comparators by the lexicon,
    every mechanism the model catches and the lexicon misses would look like enrichment."""
    _seed(fresh, panel_hits=25, control_hits=10)
    fresh.execute(
        """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
           direction, evidence_type, quote, extractor, created_at)
           VALUES ('p40','naked_mole_rat','telomere','[]','association','up','primary','q','model-x',?)""",
        (db.now_iso(),),
    )
    fresh.commit()
    e = graph.enrichment(fresh, ["aging"])
    assert e["extractor"] == "lexicon-v1"
    assert e["rows"]["telomere"]["panel_papers_with"] == 0, "a model finding leaked into a rate"


# --- the thing that must never happen ------------------------------------------------

def test_a_comparator_paper_is_never_retrievable_as_evidence(fresh):
    """The worst failure this feature could produce: a mouse paper cited as evidence
    about a bowhead whale."""
    _seed(fresh, panel_hits=5, control_hits=5)
    pmids = {d["pmid"] for d in db.get_docs(fresh)}
    assert not any(p.startswith("c") for p in pmids), "comparator papers reached retrieval"
    assert len(db.get_docs(fresh, species_keys=["mouse"])) == 0
    assert len(db.get_docs(fresh, species_keys=["mouse"], include_controls=True)) == 100


def test_a_comparator_is_never_a_species_supporting_a_mechanism(fresh):
    _seed(fresh, panel_hits=5, control_hits=50)
    row = next(r for r in graph.converge(fresh, topic_keys=["aging"])
               if r["mechanism"] == "dna_repair")
    assert row["supporting_species"] == ["naked_mole_rat"]
    assert "mouse" not in row["species"], "a comparator became panel support"
    assert row["n_lineages"] == 1, "a comparator was counted as an independent lineage"


def test_comparators_do_not_deflate_the_corpus_or_coverage(fresh):
    """They are counted, never quoted, and carry no full text, so including them in a
    coverage figure halves it - the aging corpus read 20% instead of 54%."""
    _seed(fresh, panel_hits=5, control_hits=5)
    assert db.count_docs(fresh) == 50
    assert db.count_control_docs(fresh) == 100
    assert db.count_docs(fresh, include_controls=True) == 150
    assert db.count_docs_by_topic(fresh) == {"aging": 50}
    assert db.fulltext_stats(fresh)["docs"] == 50


def test_a_recheck_does_not_top_up_a_sampled_comparator_corpus():
    """A comparator corpus is a seeded random sample of a far larger literature. Adding
    whatever is new each week would grow it without bound and tilt it toward recent work,
    which is the bias the sampling exists to remove."""
    assert all(sp not in config.CONTROL_SPECIES
               for _, sp in topics.pairs(["aging"], controls=False))
    assert any(sp in config.CONTROL_SPECIES for _, sp in topics.pairs(["aging"]))


def test_comparators_are_sampled_uniformly_not_by_recency(monkeypatch):
    """PubMed returns newest first, so the first N is a sample of current research
    fashion - and research fashion is the confound this number has to survive."""
    from cora import ingest

    universe = [str(900000 + i) for i in range(5000)]
    monkeypatch.setattr(ingest, "esearch_all",
                        lambda term, log=None: (list(universe), len(universe), 0))
    seen: list[list[str]] = []
    monkeypatch.setattr(ingest, "fetch_docs",
                        lambda pmids, tag, log=None: seen.append(list(pmids)) or [])
    conn = db.connect(":memory:")
    out = ingest.ingest_species(conn, config.SPECIES["mouse"], topics.BUILTIN["aging"],
                                sample=400, log=lambda *a: None)
    got = seen[0]
    assert len(got) == 400 and out["sampled_from"] == 5000
    newest = set(universe[-400:])
    assert len(newest & set(got)) < 120, "the sample is clustered at the recent end"

    again: list[list[str]] = []
    monkeypatch.setattr(ingest, "fetch_docs",
                        lambda pmids, tag, log=None: again.append(list(pmids)) or [])
    ingest.ingest_species(conn, config.SPECIES["mouse"], topics.BUILTIN["aging"],
                          sample=400, log=lambda *a: None)
    assert again[0] == got, "the sample must be reproducible from its seed"


# --- what a reader is shown ----------------------------------------------------------

def test_the_report_flags_a_single_species_result(fresh):
    """The naked mole-rat's hyaluronan is a famous single-species finding. Printing 20x
    beside it without a flag would read as a cross-species pattern."""
    _seed(fresh, panel_hits=25, control_hits=2)
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert "one species only" in text
    assert "dna_repair" in text and "comparator papers" in text


def test_the_report_states_what_the_comparison_cannot_settle(fresh):
    _seed(fresh, panel_hits=25, control_hits=10)
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert "caveat:" in text and "killifish" in text


def test_the_breadth_table_admits_it_is_not_the_headline(fresh):
    _seed(fresh, panel_hits=25, control_hits=10)
    rows = graph.converge(fresh, topic_keys=["aging"])
    text = graph.render_convergence(rows, min_lineages=1)
    assert "saturated" in text and "enrichment table" in text


def test_absent_from_the_comparators_only_is_reported_as_a_lower_bound(fresh):
    """The ratio is unbounded, so the number is a floor and has to read as one.

    The comparators do carry findings here, for a different mechanism: comparators with
    no findings AT ALL is a pipeline failure and is refused outright, which is a
    different case and has its own test.
    """
    _seed(fresh, panel_hits=20, control_hits=0)
    fresh.execute(
        """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
           direction, evidence_type, quote, extractor, created_at)
           VALUES ('c0','mouse','senescence','[]','association','up','primary','q','lexicon-v1',?)""",
        (db.now_iso(),),
    )
    fresh.commit()
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["bound"] == "at least" and row["direction"] == "over"
    assert row["enrichment"] > 50 and row["q"] < 0.001
    assert ">=" in graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))


def test_a_mechanism_absent_from_both_sides_has_no_ratio(fresh):
    """`enrichment` reports every mechanism in the vocabulary, so the ones nobody has
    mentioned are visible as absent rather than as a ratio of the two corpus sizes."""
    _seed(fresh, panel_hits=10, control_hits=5)
    rows = graph.enrichment(fresh, ["aging"])["rows"]
    absent = [m for m, r in rows.items() if r["enrichment"] is None]
    assert "telomere" in absent and "dna_repair" not in absent
    assert all(rows[m]["direction"] == "absent" and rows[m]["q"] == 1.0 for m in absent)


def test_the_comparator_universe_is_not_truncated_at_one_request(monkeypatch):
    """Verified against the live API: PubMed clamps `retmax` to 9,999 however much you
    ask for, and rejects `retstart` past it with a body that is not even valid JSON. So
    paging cannot reach a large result set, and sampling from one request would be
    uniform over the 9,999 NEWEST papers. Date windows partition the set exactly (checked
    live: five windows summed to the full 61,549 for mouse crossed with aging terms), so
    the range is split until every part fits.
    """
    from cora import ingest

    # 61,549 papers spread over the years, as the real mouse corpus is.
    corpus = {1980 + (i % 45): None for i in range(45)}
    by_year = {y: [f"{y}{i:05d}" for i in range(1400)] for y in corpus}
    asked: list[tuple] = []

    def fake_once(term, retmax, lo=None, hi=None):
        asked.append((lo, hi))
        years = [y for y in by_year if lo is None or lo <= y <= hi]
        ids = [p for y in years for p in by_year[y]]
        return len(ids), ids[:min(retmax, ingest.ESEARCH_CAP)]

    monkeypatch.setattr(ingest, "_esearch_once", fake_once)
    got, total, unreachable = ingest.esearch_all("term")
    every = {p for ids in by_year.values() for p in ids}
    assert total == len(every) == 63000
    assert set(got) == every, "the universe was truncated instead of split"
    assert unreachable == 0
    assert len(asked) > 1 and any(lo is not None for lo, _ in asked), "it never split"
    assert all(hi is None or lo <= hi for lo, hi in asked)


def test_a_malformed_pubmed_response_does_not_abort_the_whole_ingest(monkeypatch):
    """`retstart` past the cap returns JSON with a raw newline inside a string, so
    `json.loads` raises and would otherwise kill an entire `cora ingest` run."""
    from cora import ingest

    monkeypatch.setattr(ingest, "_get", lambda url: b'{"esearchresult":{"ERROR":"bad\nthing"')
    monkeypatch.setattr(ingest.time, "sleep", lambda *a: None)
    with pytest.raises(RuntimeError, match="malformed"):
        ingest.esearch("term")


def test_pubmed_rejecting_a_query_is_reported_not_silently_empty(monkeypatch):
    from cora import ingest
    import json as _json

    monkeypatch.setattr(ingest, "_get", lambda url: _json.dumps(
        {"esearchresult": {"ERROR": "'retstart' cannot be larger than 9998"}}).encode())
    monkeypatch.setattr(ingest.time, "sleep", lambda *a: None)
    with pytest.raises(RuntimeError, match="rejected the query"):
        ingest.esearch("term")


# --- the leak paths an independent review found, each tested at its own entry point ----

def test_the_connector_cannot_quote_a_comparator_paper_onto_a_card(fresh):
    """Found by review: `submit_card` resolved PMIDs through a path with no comparator
    filter, so the gate verified a mouse quote as evidence about a bowhead whale and
    returned `gated` with `quotes_verified: 1`. Testing `db.get_docs` alone missed it.
    """
    from cora import connect

    _seed(fresh, panel_hits=5, control_hits=5)
    fresh.execute("UPDATE docs SET abstract = ? WHERE pmid = 'c0'",
                  ("Telomere maintenance in this mouse strain was unchanged with age. " * 3,))
    fresh.commit()
    out = connect.submit_card(
        fresh, query="telomere maintenance",
        pattern="Telomere maintenance recurs across the panel",
        evidence=[{"pmid": "c0", "quote": "Telomere maintenance in this mouse strain was unchanged with age."}],
        objection="Could be an artefact of the panel.",
        desk_check="Check the qPCR protocol and the age of the animals.",
    )
    assert out["status"] == "ungrounded", "a comparator quote was accepted onto a card"
    assert out["gate"]["quotes_verified"] == 0 and out["gate"]["quotes_deleted"] == 1


def test_passage_search_cannot_return_a_comparator_passage(fresh):
    """Also found by review: `search_passages` went to `fulltext_section` directly, so it
    returned comparator body text ready to quote while `search` was safe."""
    from cora import retrieve

    _seed(fresh, panel_hits=5, control_hits=5)
    for pmid in ("p0", "c0"):
        fresh.execute(
            """INSERT INTO fulltext_section (pmid, ord, kind, path, text)
               VALUES (?, 0, 'methods', 'Methods', ?)""",
            (pmid, "Telomere length was measured by qPCR in group housed animals."),
        )
    fresh.commit()
    idx = retrieve.build_passage_index(fresh, topic_keys=["aging"])
    assert {p["pmid"] for p in idx.passages} == {"p0"}, "a comparator passage was indexed"
    hits = idx.search("telomere qPCR", k=10)
    assert hits and {h["pmid"] for h, _ in hits} == {"p0"}, \
        "a comparator passage reached retrieval"
    assert not retrieve.build_passage_index(
        fresh, topic_keys=["aging"], species_keys=["mouse"]).passages


def test_a_card_actually_shows_the_enrichment(fresh):
    """The number has to survive `card_convergence`, which copies a whitelist of keys: it
    omitted enrichment, so the card printed species and lineage counts with no
    statistical qualification at all - weaker than the p_perm line it replaced."""
    from cora.card import render_tight

    _seed(fresh, panel_hits=25, control_hits=2)
    rows = graph.card_convergence(fresh, "DNA repair recurs across the panel",
                                  topic_keys=["aging"])
    assert rows and rows[0]["enrichment"], "card_convergence dropped the enrichment"

    # Built through the real submission path, so the card is shaped as the code shapes it.
    from cora import connect
    fresh.execute("UPDATE docs SET abstract = ? WHERE pmid = 'p0'",
                  ("Enhanced DNA repair capacity was observed in this species. " * 3,))
    fresh.commit()
    out = connect.submit_card(
        fresh, query="dna repair",
        pattern="DNA repair recurs across the panel",
        evidence=[{"pmid": "p0", "quote": "Enhanced DNA repair capacity was observed in this species."}],
        objection="Could reflect what is studied rather than what is true.",
        desk_check="Check the assay and the comparison group.",
    )
    assert out["status"] != "ungrounded", f"the panel quote did not verify: {out}"
    from cora import ledger
    card = ledger.get(fresh, out["id"])
    pmids = [i.pmid for i in card.draft.evidence]
    text = render_tight(card, db.docs_by_pmid(fresh, pmids))
    assert "vs ctl" in text, f"the card shows no enrichment: {text[:400]}"
    assert "p_perm" not in text, "the saturated breadth p is back on the card"


def test_full_text_is_not_fetched_for_comparator_papers(fresh):
    """They are counted, never quoted, so fetching ~1,172 PMC bodies for them would be
    wasted requests whose text can never appear on a card."""
    _seed(fresh, panel_hits=5, control_hits=5)
    marks = ",".join("?" * 1)
    pmids = [r["pmid"] for r in fresh.execute(
        f"""SELECT DISTINCT pmid FROM doc_topic WHERE topic_key IN ({marks})
            AND {db.not_control_only_sql('pmid')} ORDER BY pmid""", ["aging"]).fetchall()]
    assert len(pmids) == 50 and all(p.startswith("p") for p in pmids)


def test_a_mechanism_studied_only_in_ordinary_animals_still_appears(fresh):
    """The largest depletion the corpus can show has no panel findings, so nothing emitted
    a row for it and every report dropped it silently."""
    _seed(fresh, panel_hits=10, control_hits=0)
    for i in range(40):
        fresh.execute(
            """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
               direction, evidence_type, quote, extractor, created_at)
               VALUES (?,'mouse','senescence','[]','association','up','primary','q','lexicon-v1',?)""",
            (f"c{i}", db.now_iso()),
        )
    fresh.commit()
    rows = graph.converge(fresh, topic_keys=["aging"])
    row = next((r for r in rows if r["mechanism"] == "senescence"), None)
    assert row is not None and row["panel_absent"] and row["n_species"] == 0
    assert row["enrichment"]["control_rate"] > 30 and row["enrichment"]["q"] < 0.001
    assert "senescence" in graph.render_enrichment(rows)


def test_a_ratio_resting_on_almost_no_comparator_papers_says_so(fresh):
    """At 400 papers a species the binomial error on a 1% rate is ~0.5 points, so a 38x
    built on one comparator paper is a real difference measured coarsely."""
    _seed(fresh, panel_hits=25, control_hits=1)
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["imprecise"] and row["control_papers_with"] == 1
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert "~" in text and "fewer than 5 papers on one side" in text


# --- what a second review pass found -------------------------------------------------

def test_the_mechanism_endpoint_does_not_serve_comparator_quotes(fresh):
    """`mechanism_detail` applies the panel filter only on its topic-scoped branch, and
    the API called it without topics. Before comparators existed that was safe; now
    `graph.build` writes findings for mouse papers, so it served their verbatim quotes."""
    _seed(fresh, panel_hits=5, control_hits=5)
    unscoped = graph.mechanism_detail(fresh, "dna_repair")
    scoped = graph.mechanism_detail(fresh, "dna_repair", topic_keys=["aging"])
    assert any(r["species_key"] == "mouse" for r in unscoped), "test no longer covers the bug"
    assert not any(r["species_key"] == "mouse" for r in scoped), "comparator quotes served"
    assert {r["species_key"] for r in scoped} == {"naked_mole_rat"}


def test_a_part_ingested_topic_never_reports_more_pairs_than_it_has(fresh):
    """`ingested_pairs` counted comparator pairs against a panel-only total, so a topic
    read "11 of 8" - and the web badge that warns about missing panel species, guarded by
    `ingested < total`, then stopped firing while 3 panel species had no papers at all."""
    from cora import connect, ingest

    _seed(fresh, panel_hits=5, control_hits=5)
    for tk, sp in topics.pairs(["aging"], None, fresh):
        db.record_ingest(fresh, tk, sp, ingest.build_query(config.SPECIES[sp], topics.BUILTIN[tk]), 1, 1)
    fresh.commit()
    db.set_enabled_topics(fresh, ["aging"])
    row = next(t for t in connect.corpus_status(fresh)["topics"] if t["key"] == "aging")
    assert row["ingested_pairs"] <= row["total_pairs"], \
        f"{row['ingested_pairs']} of {row['total_pairs']}"
    assert row["ingested_comparator_pairs"] == 3


def test_setup_counts_the_comparator_abstracts_it_just_stored(fresh):
    """The migration path - an existing install re-running setup after comparators were
    added - has exactly the comparator pairs to do, and a panel-only delta reported
    "0 new unique abstracts" after storing about 1,200."""
    _seed(fresh, panel_hits=0, control_hits=0, n_panel=0, n_ctl=20)
    assert db.count_docs(fresh) == 0, "comparators are not panel papers"
    assert db.count_docs(fresh, include_controls=True) == 20, \
        "setup would report 0 new abstracts after a successful comparator fetch"


def test_a_weak_single_species_result_carries_both_warnings(fresh):
    """The row most in need of each warning was the one that lost the significance one."""
    _seed(fresh, panel_hits=3, control_hits=2, n_panel=40, n_ctl=40)
    fresh.execute("UPDATE findings SET species_key = 'hydra' WHERE pmid LIKE 'p%'")
    fresh.execute("UPDATE doc_species SET species_key = 'hydra' WHERE pmid LIKE 'p%'")
    fresh.commit()
    line = next(l for l in graph.render_enrichment(
        graph.converge(fresh, topic_keys=["aging"])).splitlines() if "dna_repair" in l)
    assert "n.s." in line and "one species only" in line


def test_two_identical_rates_are_not_called_depletion(fresh):
    """`direction == "equal"` fell through to the depletion branch, so a card read
    "1x LESS common than in house mouse (2.0% vs 2.0% of papers)". Asserting on the source
    text missed the follow-on bug, where the fix then rendered "1x as common THAN in house
    mouse" - so this renders a real card and reads the line.
    """
    from cora import connect, ledger
    from cora.card import render_tight

    _seed(fresh, panel_hits=1, control_hits=2)  # 1/50 vs 2/100: the same rate
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["direction"] == "equal" and row["enrichment"] == 1.0

    fresh.execute("UPDATE docs SET abstract = ? WHERE pmid = 'p0'",
                  ("Enhanced DNA repair capacity was observed in this species. " * 3,))
    fresh.commit()
    out = connect.submit_card(
        fresh, query="dna repair", pattern="DNA repair recurs across the panel",
        evidence=[{"pmid": "p0", "quote": "Enhanced DNA repair capacity was observed in this species."}],
        objection="Could reflect what is studied rather than what is true.",
        desk_check="Check the assay and the comparison group.",
    )
    card = ledger.get(fresh, out["id"])
    line = next(l for l in render_tight(card, {}).splitlines() if "vs ctl" in l)
    assert "LESS" not in line, line
    assert "as common as in" in line and "common than" not in line, line


def test_the_fetch_hint_names_a_topic_that_actually_has_that_species(fresh):
    """`--topic aging --species pig` yields no pairs and exits having done nothing, which
    reads as success. `missing` spans the comparators of every enabled topic."""
    owner = {}
    for tk in ("aging", "hibernation"):
        for c in topics.BUILTIN[tk].controls:
            owner.setdefault(c, tk)
    assert owner["pig"] == "hibernation" and owner["fruit_fly"] == "aging"
    for species, topic in owner.items():
        assert species in topics.BUILTIN[topic].all_species, \
            f"the hint would print a no-op for {species}"


# --- what a third review pass found ---------------------------------------------------

def test_a_comparative_paper_does_not_count_as_two_species_on_a_card(fresh):
    """`docs_by_pmid` deliberately keeps a naked-mole-rat/mouse comparison, and the gate,
    the evidence band, `species_scope`, the dedupe key and `generate` all read the paper's
    species list. With the comparator in it, a card citing that one paper rendered
    "1 paper · 2 species" - a comparator counted as panel support, which `converge`
    forbids and the gate did not."""
    from cora import connect, ledger

    _seed(fresh, panel_hits=5, control_hits=5)
    text = "Enhanced DNA repair capacity was observed relative to the mouse. " * 3
    for sp in ("naked_mole_rat", "mouse"):
        db.upsert_doc(fresh, {"pmid": "both1", "title": "t", "abstract": text, "journal": "J",
                              "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                              "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, sp, "aging")
    fresh.commit()

    doc = db.docs_by_pmid(fresh, ["both1"], fulltext=False)["both1"]
    # `species` keeps every link, because the extractors must attribute a comparator
    # paper to its comparator species - filtering it there stored every comparator
    # finding under species_key '?' and silently disabled enrichment altogether.
    assert doc["species"] == ["mouse", "naked_mole_rat"]
    assert doc["panel_species"] == ["naked_mole_rat"], "a comparator can be card support"
    assert doc["comparator_species"] == ["mouse"]

    out = connect.submit_card(
        fresh, query="dna repair", pattern="DNA repair recurs across the panel",
        evidence=[{"pmid": "both1", "quote": "Enhanced DNA repair capacity was observed relative to the mouse."}],
        objection="Could reflect what is studied.", desk_check="Check the assay.",
    )
    card = ledger.get(fresh, out["id"])
    assert "mouse" not in (card.species_scope or []), "a comparator reached species_scope"
    assert "2 species" not in (card.evidence_band or ""), card.evidence_band


def test_the_mechanism_endpoint_is_scoped_even_with_no_topic_set(fresh):
    """`enabled_topics` returns [] on a database where the setting was never written - a
    DB built by `setup.run(conn)` with no topics - and `or None` turned that into the one
    branch with no panel filter."""
    from cora import topics as topics_mod

    _seed(fresh, panel_hits=5, control_hits=5)
    assert db.enabled_topics(fresh) == [], "the fixture no longer covers the bug"
    rows = graph.mechanism_detail(fresh, "dna_repair",
                                  topic_keys=topics_mod.resolve(None, fresh))
    assert rows and not any(r["species_key"] == "mouse" for r in rows)


def test_re_sampling_a_comparator_replaces_the_previous_sample(monkeypatch, fresh):
    """`recheck` sends the user to `cora ingest` precisely to stop a comparator corpus
    growing without bound, but an upsert-only ingest left both draws in place: the seeded
    sample indexes into the id list, so a universe that gained one PMID gives a nearly
    disjoint 400 and the comparator side quietly doubles."""
    from cora import ingest

    universe = [str(700000 + i) for i in range(900)]

    def run(extra: int):
        ids = universe + [str(800000 + i) for i in range(extra)]
        monkeypatch.setattr(ingest, "esearch_all",
                            lambda term, log=None: (list(ids), len(ids), 0))
        monkeypatch.setattr(ingest, "fetch_docs", lambda pmids, tag, log=None: [
            {"pmid": p, "title": "t", "abstract": "a" * 80, "journal": "J", "pub_year": 2020,
             "pub_types": [], "mesh": [], "doi": "", "entrez_date": "", "flags": [],
             "retrieved_at": "", "snapshot_file": ""} for p in pmids])
        return ingest.ingest_species(fresh, config.SPECIES["mouse"], topics.BUILTIN["aging"],
                                     sample=200, log=lambda *a: None)

    run(0)
    first = db.count_control_docs(fresh)
    assert first == 200
    run(1)  # the universe gained one paper, so the seeded draw moves
    assert db.count_control_docs(fresh) == 200, \
        f"the comparator corpus grew to {db.count_control_docs(fresh)} instead of being replaced"


def test_the_extractors_still_see_comparator_species(fresh):
    """The regression this PR nearly shipped: filtering comparators out of a paper's
    species list broke the feature end to end. Both extractors build findings from that
    list, so every comparator finding was stored under species_key '?' and `enrichment`
    returned its "none carries a finding - run `cora graph build`" refusal, telling the
    user to run the command that had just produced the broken state. The full suite
    passed throughout.
    """
    for i in range(10):
        db.upsert_doc(fresh, {"pmid": f"c{i}", "title": "t",
                              "abstract": "Enhanced DNA repair capacity was observed. " * 3,
                              "journal": "J", "pub_year": 2020, "pub_types": [], "mesh": [],
                              "doi": "", "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "mouse", "aging")
        db.upsert_doc(fresh, {"pmid": f"p{i}", "title": "t",
                              "abstract": "Enhanced DNA repair capacity was observed. " * 3,
                              "journal": "J", "pub_year": 2020, "pub_types": [], "mesh": [],
                              "doi": "", "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "naked_mole_rat", "aging")
    fresh.commit()
    graph.build(fresh, graph.LexiconExtractor(), topic_keys=["aging"], log=lambda *a: None)
    by_species = {r["species_key"] for r in fresh.execute(
        "SELECT DISTINCT species_key FROM findings")}
    assert by_species == {"mouse", "naked_mole_rat"}, f"findings attributed to {by_species}"
    e = graph.enrichment(fresh, ["aging"])
    assert e["rows"], e.get("unavailable")
    assert e["control_papers"] == 10 and e["panel_papers"] == 10


def test_re_sampling_one_topic_does_not_wipe_another_topics_sample(monkeypatch, fresh):
    """Mouse is a comparator in four topics and rat in all five, each with a different
    query and so a disjoint sample. A species-wide delete wiped the previous topic's
    sample while `record_ingest` still marked that pair done, leaving it silently empty.
    """
    from cora import ingest

    def ingest_pair(topic_key: str, base: int):
        monkeypatch.setattr(ingest, "esearch_all", lambda term, log=None: (
            [str(base + i) for i in range(500)], 500, 0))
        monkeypatch.setattr(ingest, "fetch_docs", lambda pmids, tag, log=None: [
            {"pmid": p, "title": "t", "abstract": "a" * 80, "journal": "J", "pub_year": 2020,
             "pub_types": [], "mesh": [], "doi": "", "entrez_date": "", "flags": [],
             "retrieved_at": "", "snapshot_file": ""} for p in pmids])
        ingest.ingest_species(fresh, config.SPECIES["mouse"], topics.BUILTIN[topic_key],
                              sample=100, log=lambda *a: None)

    def held(topic_key: str) -> int:
        return fresh.execute(
            """SELECT COUNT(*) FROM doc_species s JOIN doc_topic t ON t.pmid = s.pmid
               WHERE s.species_key = 'mouse' AND t.topic_key = ?""", (topic_key,)).fetchone()[0]

    ingest_pair("aging", 100000)
    assert held("aging") == 100
    ingest_pair("regeneration", 900000)
    assert held("aging") == 100, "ingesting another topic wiped this topic's sample"
    assert held("regeneration") == 100


# --- what a fifth review pass found ---------------------------------------------------

def test_re_sampling_does_not_evict_a_comparative_panel_paper(monkeypatch, fresh):
    """The topic-link delete was unguarded, so redrawing the mouse sample dropped the
    `aging` row of a naked-mole-rat/mouse comparison - four of which exist in the real
    corpus. The paper survived in `docs` but was invisible to every topic-scoped path."""
    from cora import ingest

    doc = {"pmid": "both1", "title": "t", "abstract": "a" * 80, "journal": "J",
           "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "", "entrez_date": "",
           "flags": [], "retrieved_at": "", "snapshot_file": ""}
    for sp in ("naked_mole_rat", "mouse"):
        db.upsert_doc(fresh, dict(doc), sp, "aging")
    fresh.commit()

    monkeypatch.setattr(ingest, "esearch_all",
                        lambda term, log=None: ([str(500000 + i) for i in range(50)], 50, 0))
    monkeypatch.setattr(ingest, "fetch_docs", lambda pmids, tag, log=None: [
        {**doc, "pmid": p} for p in pmids])
    ingest.ingest_species(fresh, config.SPECIES["mouse"], topics.BUILTIN["aging"],
                          sample=20, log=lambda *a: None)

    assert "both1" in {d["pmid"] for d in db.get_docs(fresh, topic_keys=["aging"])}, \
        "a comparative panel paper left the corpus when the comparator was redrawn"


def test_a_failed_fetch_does_not_empty_the_previous_sample(monkeypatch, fresh):
    """The delete used to run and commit before the efetch leg. Losing that leg to an
    outage left the pair at zero papers while `ingest_state` still called it done, so
    `setup` reported "already ingested" and never refilled it."""
    from cora import ingest

    _seed(fresh, panel_hits=0, control_hits=0, n_panel=0, n_ctl=30)
    before = db.count_control_docs(fresh)
    monkeypatch.setattr(ingest, "esearch_all",
                        lambda term, log=None: ([str(600000 + i) for i in range(50)], 50, 0))

    def boom(pmids, tag, log=None):
        raise RuntimeError("NCBI outage")

    monkeypatch.setattr(ingest, "fetch_docs", boom)
    with pytest.raises(RuntimeError, match="outage"):
        ingest.ingest_species(fresh, config.SPECIES["mouse"], topics.BUILTIN["aging"],
                              sample=20, log=lambda *a: None)
    assert db.count_control_docs(fresh) == before, "the old sample was destroyed"


def test_the_report_names_only_comparators_that_contributed_papers(fresh):
    """It named every declared comparator with any paper anywhere in the database, so a
    comparison could be credited to an animal that contributed nothing to it."""
    _seed(fresh, panel_hits=5, control_hits=5)  # mouse only, under aging
    for i in range(5):  # rat papers, but under a different topic entirely
        db.upsert_doc(fresh, {"pmid": f"r{i}", "title": "t", "abstract": "a" * 80,
                              "journal": "J", "pub_year": 2020, "pub_types": [], "mesh": [],
                              "doi": "", "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "rat", "hibernation")
    fresh.commit()
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["controls"] == ["mouse"], row["controls"]
    assert "brown rat" not in row["control_names"]
    assert "rat" in row["controls_declared"], "the declared list is still reported"


def test_a_bounded_ratio_does_not_stack_two_markers(fresh):
    """`~>=58.1x` - and the bounded rows are exactly the ones the README highlights."""
    _seed(fresh, panel_hits=20, control_hits=0)
    fresh.execute(
        """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
           direction, evidence_type, quote, extractor, created_at)
           VALUES ('c0','mouse','senescence','[]','association','up','primary','q','lexicon-v1',?)""",
        (db.now_iso(),),
    )
    fresh.commit()
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert "~>=" not in text, [l for l in text.splitlines() if ">=" in l]
    assert ">=" in text


def test_a_card_stored_before_comparators_keeps_its_only_statistic(fresh):
    """`Card.convergence` is persisted verbatim, so a card written before this change has
    no `enrichment` key at all. Dropping the p_perm line unconditionally left those cards
    with no statistical qualification whatsoever."""
    from cora.card import render_tight
    from cora import connect, ledger

    _seed(fresh, panel_hits=25, control_hits=5)
    fresh.execute("UPDATE docs SET abstract = ? WHERE pmid = 'p0'",
                  ("Enhanced DNA repair capacity was observed in this species. " * 3,))
    fresh.commit()
    out = connect.submit_card(
        fresh, query="dna repair", pattern="DNA repair recurs across the panel",
        evidence=[{"pmid": "p0", "quote": "Enhanced DNA repair capacity was observed in this species."}],
        objection="o", desk_check="d")
    card = ledger.get(fresh, out["id"])
    # Strip it back to what a pre-comparator card held.
    old = [{k: v for k, v in cv.items()
            if k not in ("enrichment", "enrichment_unavailable", "panel_species")}
           for cv in card.convergence]
    card.convergence = [{**cv, "p_perm": 0.42} for cv in old]
    line = next((l for l in render_tight(card, {}).splitlines() if "conv p" in l), "")
    assert "p_perm 0.42" in line and "predates" in line, render_tight(card, {})


# --- what a sixth review pass found ---------------------------------------------------

def test_enrichment_is_never_pooled_across_topics(fresh):
    """Each topic has its own panel, comparators and PubMed query, so its panel:comparator
    ratio differs; pooling the denominators manufactures findings. Demonstrated by review:
    a mechanism at 10/20 against 10/20 reports 1.0x and q 1.0 on its own topic, and 5.5x
    at q 0.0036 once a corpus with a different ratio is also in scope - the very class of
    artifact this statistic exists to remove."""
    _seed(fresh, panel_hits=10, control_hits=10, n_panel=20, n_ctl=20)
    alone = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert alone["enrichment"] == 1.0 and alone["q"] == 1.0

    both = graph.enrichment(fresh, ["aging", "hibernation"])
    assert both["rows"] == {}, "a pooled number was reported across topics"
    assert "not pooled across topics" in both["unavailable"]
    assert set(both["by_topic"]) == {"aging", "hibernation"}
    assert both["by_topic"]["aging"]["rows"]["dna_repair"]["enrichment"] == 1.0, \
        "the per-topic number must be unchanged by another topic being in scope"


def test_a_multi_topic_run_shows_each_topics_own_comparison(fresh):
    """Refusing to pool is right; printing only the refusal is not. And a per-topic block
    must come from a single-topic `converge`: built from POOLED rows it showed that
    topic's rates beside pooled species and lineage counts, dropped the "one species only"
    warning, and could not emit the panel-absent rows at all.
    """
    _seed(fresh, panel_hits=10, control_hits=2, n_panel=20, n_ctl=20)
    text = graph.render_enrichment_by_topic(fresh, ["aging", "hibernation"])
    assert "--- aging ---" in text and "dna_repair" in text
    assert "never pooled" in text
    # hibernation has nothing ingested here, and its OWN reason is given - the one that
    # carries the fix - not the cross-topic placeholder.
    assert "hibernation:" in text and "not pooled across topics" not in text

    # The aging block is identical to running aging alone: same species column, same flag.
    alone = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    for line in alone.splitlines():
        if line.startswith("dna_repair"):
            assert line in text, f"the per-topic block differs from the single-topic run:\n{line}"


def test_a_pure_depletion_survives_a_multi_topic_run(fresh):
    """The panel-absent rows were only built when exactly one topic was in scope, so the
    largest depletion the corpus can show vanished from a multi-topic run."""
    _seed(fresh, panel_hits=10, control_hits=0)
    for i in range(12):
        fresh.execute(
            """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
               direction, evidence_type, quote, extractor, created_at)
               VALUES (?,'mouse','senescence','[]','association','up','primary','q','lexicon-v1',?)""",
            (f"c{i}", db.now_iso()),
        )
    fresh.commit()
    rows = graph.converge(fresh, topic_keys=["aging", "hibernation"])
    row = next((r for r in rows if r["mechanism"] == "senescence"), None)
    assert row is not None and row["panel_absent"], "the depletion was dropped"
    assert row["enrichment_by_topic"]["aging"]["control_rate"] > 10


def test_every_row_carries_the_panel_absent_key(fresh):
    """The blank rows had it and the real ones did not, so a consumer reading it hit a
    KeyError on exactly the rows that matter most."""
    _seed(fresh, panel_hits=10, control_hits=5)
    assert all("panel_absent" in r for r in graph.converge(fresh, topic_keys=["aging"]))


def test_the_imprecise_legend_only_appears_with_an_imprecise_row(fresh):
    """A lower bound always has `imprecise` set (zero comparator papers) but renders as
    ">=Nx", so a table of only bounded rows printed a legend for a marker never shown."""
    _seed(fresh, panel_hits=20, control_hits=0)
    fresh.execute(
        """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
           direction, evidence_type, quote, extractor, created_at)
           VALUES ('c0','mouse','senescence','[]','association','up','primary','q','lexicon-v1',?)""",
        (db.now_iso(),),
    )
    fresh.commit()
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert ">=" in text
    if "~" not in text.replace("fewer than 5", ""):
        assert "fewer than 5 papers on one side" not in text


def test_asking_retrieval_for_a_comparator_explains_itself(fresh):
    """Comparator keys are in `config.SPECIES`, so they passed the existence guard and
    then matched nothing: "0 results" on a corpus of 1,144 mouse papers, or advice to run
    `cora setup`, which cannot help."""
    from cora import connect

    _seed(fresh, panel_hits=5, control_hits=5)
    for call in (lambda: connect.search(fresh, "dna repair", species_keys=["mouse"]),
                 lambda: connect.search_passages(fresh, "dna repair", species_keys=["mouse"])):
        with pytest.raises(connect.ConnectorError, match="comparator"):
            call()
    # But ingest must still accept one: it is how a comparator is re-sampled.
    assert "mouse" in config.SPECIES


def test_a_mechanism_absent_from_both_sides_reaches_the_report(fresh):
    """The synthetic-row filter required a comparator finding, so a mechanism mentioned
    nowhere vanished and `render_enrichment`'s "no positive mention on either side" branch was
    unreachable - contradicting `enrichment`'s documented contract."""
    _seed(fresh, panel_hits=10, control_hits=5)
    rows = graph.converge(fresh, topic_keys=["aging"])
    text = graph.render_enrichment(rows)
    assert "no positive mention on either side" in text
    assert "telomere" in text


# --- what a seventh review pass found -------------------------------------------------

def test_a_card_spanning_topics_still_gets_a_number(fresh):
    """Refusing to pool across topics made `card_convergence` store the refusal, so with
    two topics enabled every new card said "not compared: ... the per-topic tables are
    below" - on a card, which has no tables - and lost the number permanently."""
    from cora.card import _enrichment_phrase

    _seed(fresh, panel_hits=25, control_hits=5)
    rows = graph.card_convergence(fresh, "DNA repair recurs across the panel",
                                  topic_keys=["aging", "hibernation"])
    assert rows, "no convergence rows at all"
    per = rows[0].get("enrichment_by_topic") or {}
    assert "aging" in per, rows[0].get("enrichment_unavailable")
    assert "as common as in house mouse" in _enrichment_phrase(per["aging"])


def test_the_card_keeps_the_imprecise_marker(fresh):
    """`render_enrichment` and both web views mark a coarse ratio; the card printed it
    bare, contradicting the stated contract that such a ratio is never shown unqualified."""
    from cora.card import _enrichment_phrase

    _seed(fresh, panel_hits=25, control_hits=2)
    e = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert e["imprecise"]
    phrase = _enrichment_phrase(e)
    assert phrase.startswith("about ") and "under 5 papers on one side" in phrase


def test_q_is_not_rounded_before_it_is_compared(fresh):
    """Every caller tests `q < 0.05`, and rounding to 4dp first turned a true 0.04996 into
    exactly 0.05 - flipping a significant row to "not significant"."""
    q = stats.benjamini_hochberg({"a": 0.04996})["a"]
    assert q < 0.05, f"q was rounded up to {q} and the row would read n.s."
    assert f"{q:.3f}" == "0.050", "renderers still round for display"


def test_cora_ask_explains_a_comparator_too(fresh):
    """`ask` is a retrieval path as much as `search` is, and gave the one misleading
    message this PR had already fixed for the connector."""
    from cora import generate

    _seed(fresh, panel_hits=5, control_hits=5)
    with pytest.raises(generate.NoEvidence, match="comparator"):
        generate.ask(fresh, "dna repair", species_keys=["mouse"])


def test_the_blank_row_template_is_complete_without_any_panel_findings(fresh):
    """The template was derived from `rows[0]`, so a topic with no panel findings at all
    started from {} and produced rows missing three keys - while the comment promised
    every row has the same shape."""
    _seed(fresh, panel_hits=0, control_hits=20, n_panel=50, n_ctl=100)
    rows = graph.converge(fresh, topic_keys=["aging"])
    assert rows, "the depletion rows vanished"
    for key in ("mechanism", "label", "p_perm", "lineage_proxy", "panel_absent",
                "n_species", "n_lineages", "enrichment"):
        assert key in rows[0], f"{key} missing from a blank row"
    # And nothing a real row lacks: a consumer that learns the shape from one of these
    # and reads it on a real row would get a KeyError.
    _seed(fresh, panel_hits=5, control_hits=5)
    real = next(r for r in graph.converge(fresh, topic_keys=["aging"])
                if not r["panel_absent"])
    blank = next((r for r in graph.converge(fresh, topic_keys=["aging"])
                  if r["panel_absent"]), None)
    if blank:
        assert not (set(blank) - set(real)), f"blank rows carry extra keys: {set(blank) - set(real)}"


# --- what a ninth review pass found ---------------------------------------------------

def test_a_panel_absent_row_does_not_leak_one_topics_ratio_onto_a_card(fresh):
    """The blank rows set `enrichment` from whichever topic came first in the map, so a
    card on a multi-topic install took the single-topic branch and printed an unlabelled
    ratio - the thing the per-topic branch was added to prevent."""
    _seed(fresh, panel_hits=0, control_hits=12, n_panel=20, n_ctl=30)
    rows = graph.converge(fresh, topic_keys=["aging", "hibernation"])
    blank = next(r for r in rows if r["panel_absent"])
    assert blank["enrichment"] is None, "an unlabelled single-topic ratio reached the row"
    assert "aging" in blank["enrichment_by_topic"]

    one = graph.converge(fresh, topic_keys=["aging"])
    assert next(r for r in one if r["panel_absent"])["enrichment"] is not None


def test_a_model_build_does_not_pay_to_read_comparator_papers(fresh):
    """`enrichment` pins the lexicon on both sides and nothing else reads comparator
    findings, so sending them to a paid model was ~1,148 discarded calls against 669
    useful ones on the aging corpus."""
    # Real text, so the lexicon genuinely has something to find on the comparator side.
    text = "Enhanced DNA repair capacity was observed in these animals. " * 3
    for i in range(4):
        db.upsert_doc(fresh, {"pmid": f"p{i}", "title": "t", "abstract": text, "journal": "J",
                              "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                              "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "naked_mole_rat", "aging")
    for i in range(6):
        db.upsert_doc(fresh, {"pmid": f"c{i}", "title": "t", "abstract": text, "journal": "J",
                              "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                              "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "mouse", "aging")
    fresh.commit()
    seen: list[str] = []

    class FakeModel:
        name = "model-test"

        def extract(self, doc, vocab):
            seen.append(doc["pmid"])
            return []

    out = graph.build(fresh, FakeModel(), topic_keys=["aging"], log=lambda *a: None)
    assert out["docs"] == 10
    assert not [p for p in seen if p.startswith("c")], "paid calls on comparator papers"
    assert len(seen) == 4
    # And they are still read, by the lexicon, so the comparison can be made at all.
    assert {r[0] for r in fresh.execute("SELECT DISTINCT species_key FROM findings")} == {"mouse"}


def test_absent_from_the_panel_is_an_upper_bound_not_zero(fresh):
    """A plain ratio gives exactly 0.0, and "0x LESS common" is a degenerate multiplier
    for the class of result the README leads with."""
    _seed(fresh, panel_hits=0, control_hits=20, n_panel=50, n_ctl=50)
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["bound"] == "at most" and 0 < row["enrichment"] < 0.1
    assert row["direction"] == "under"
    text = graph.render_enrichment(graph.converge(fresh, topic_keys=["aging"]))
    assert "0.00x" not in text and "<=" in text

    from cora.card import _enrichment_phrase
    assert _enrichment_phrase(row).startswith("at most ")


# --- what a tenth review pass found ---------------------------------------------------

def test_one_topics_findings_do_not_vouch_for_another_topics_corpus(fresh):
    """The staleness guard asked whether the comparators carry a finding ANYWHERE, while
    the rates are topic-scoped - and mouse and rat are comparators in four topics, so a
    single aging finding vouched for an unextracted hibernation corpus and fabricated its
    enrichment outright: the exact false result the guard exists to stop."""
    _seed(fresh, panel_hits=5, control_hits=5)  # aging, extracted on both sides
    # One rat finding under aging - rat is a comparator of aging AND of hibernation.
    fresh.execute(
        """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
           direction, evidence_type, quote, extractor, created_at)
           VALUES ('c0','rat','dna_repair','[]','association','up','primary','q','lexicon-v1',?)""",
        (db.now_iso(),),
    )
    # A hibernation corpus that was ingested but never extracted.
    for i in range(20):
        db.upsert_doc(fresh, {"pmid": f"h{i}", "title": "t", "abstract": "a" * 80,
                              "journal": "J", "pub_year": 2020, "pub_types": [], "mesh": [],
                              "doi": "", "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "arctic_ground_squirrel", "hibernation")
    for i in range(30):
        db.upsert_doc(fresh, {"pmid": f"hc{i}", "title": "t", "abstract": "a" * 80,
                              "journal": "J", "pub_year": 2020, "pub_types": [], "mesh": [],
                              "doi": "", "entrez_date": "", "flags": [], "retrieved_at": "",
                              "snapshot_file": ""}, "rat", "hibernation")
    for i in range(8):  # panel findings exist, comparator findings do not
        fresh.execute(
            """INSERT OR IGNORE INTO findings (pmid, species_key, mechanism, hallmarks, tier,
               direction, evidence_type, quote, extractor, created_at)
               VALUES (?,'arctic_ground_squirrel','torpor','[]','association','up','primary',
                       'q','lexicon-v1',?)""",
            (f"h{i}", db.now_iso()),
        )
    fresh.commit()
    out = graph.enrichment(fresh, ["hibernation"])
    assert out["rows"] == {}, f"fabricated: {out['rows'].get('torpor')}"
    assert "graph build" in out["unavailable"]


def test_every_row_has_a_usable_direction_and_perms(fresh):
    """Coercing rows[0] flattened `direction` to {} and, with no rows at all, dropped both
    keys - so `r["direction"]["up"]` raised on the rows promised to be uniform."""
    _seed(fresh, panel_hits=0, control_hits=20, n_panel=50, n_ctl=100)
    for row in graph.converge(fresh, topic_keys=["aging"]):
        assert isinstance(row["direction"], dict) and "up" in row["direction"]
        assert isinstance(row["perms"], int)


# --- facts recorded instead of inferred ------------------------------------------------
# Three guards in a row tried to infer "was this read?" and "whose sample is this?" from
# findings and links, and each was wrong in a new way. Both are now stored. These tests go
# through `graph.build` and `ingest_species`, not through a copy of their SQL.

REPAIR = "Enhanced DNA repair capacity was observed in these animals. " * 3
NOTHING = "The animals were housed in groups and weighed every week. " * 3


def _paper(conn, pmid, species, topic="aging", text=NOTHING):
    db.upsert_doc(conn, {"pmid": pmid, "title": "t", "abstract": text, "journal": "J",
                         "pub_year": 2020, "pub_types": [], "mesh": [], "doi": "",
                         "entrez_date": "", "flags": [], "retrieved_at": "",
                         "snapshot_file": ""}, species, topic)


class _Model:
    """A stand-in for the paid extractor: reports DNA repair in every paper it is given."""
    name = "model-x"

    def extract(self, doc, vocab):
        return [graph.Finding(pmid=doc["pmid"], species_key=doc["species"][0],
                              mechanism="dna_repair", hallmarks=[], tier="association",
                              direction="up", evidence_type="primary",
                              quote=doc["abstract"][:58], extractor=self.name)]


def _redraw(monkeypatch, conn, species, topic, pmids):
    from cora import ingest

    monkeypatch.setattr(ingest, "esearch_all", lambda term, log=None: (list(pmids), len(pmids), 0))
    monkeypatch.setattr(ingest, "fetch_docs", lambda ids, tag, log=None: [
        {"pmid": x, "title": "t", "abstract": NOTHING, "journal": "J", "pub_year": 2020,
         "pub_types": [], "mesh": [], "doi": "", "entrez_date": "", "flags": [],
         "retrieved_at": "", "snapshot_file": ""} for x in ids])
    ingest.ingest_species(conn, config.SPECIES[species], topics.BUILTIN[topic],
                          sample=20, log=lambda *a: None)


def _col(conn, sql, *args):
    return sorted(r[0] for r in conn.execute(sql, args))


def test_a_topic_whose_comparators_never_mention_its_mechanism_reports_a_bound(fresh):
    """What `cora topics --add` produces: one mechanism, and comparators that were read and
    do not mention it. Refusing sent the user to re-run a build that had already run."""
    spec = topics.custom_topic(key="repair_only", name="R", question="Q?", terms="t*",
                               species=["naked_mole_rat"], mechanisms=["dna_repair"],
                               controls=["mouse"])
    db.save_custom_topic(fresh, spec.key, topics.to_json(spec))
    for i in range(40):
        _paper(fresh, f"p{i}", "naked_mole_rat", "repair_only", REPAIR if i < 15 else NOTHING)
    for i in range(100):
        _paper(fresh, f"c{i}", "mouse", "repair_only")
    fresh.commit()
    assert "not read" in graph.enrichment(fresh, ["repair_only"])["unavailable"]

    graph.build(fresh, topic_keys=["repair_only"], log=lambda *a: None)
    row = graph.enrichment(fresh, ["repair_only"])["rows"]["dna_repair"]
    assert row["bound"] == "at least" and row["panel_papers_with"] == 15 and row["q"] < 0.001


def test_editing_a_topics_vocabulary_forgets_what_was_read_for_it(fresh):
    """Read for the old vocabulary says nothing about a mechanism added since."""
    def spec(mechs):
        return topics.custom_topic(key="mine_two", name="R", question="Q?", terms="t*",
                                   species=["naked_mole_rat"], mechanisms=mechs, controls=["mouse"])
    db.save_custom_topic(fresh, "mine_two", topics.to_json(spec(["dna_repair"])))
    _paper(fresh, "p1", "naked_mole_rat", "mine_two", REPAIR)
    _paper(fresh, "c1", "mouse", "mine_two")
    fresh.commit()
    graph.build(fresh, topic_keys=["mine_two"], log=lambda *a: None)
    assert graph.enrichment(fresh, ["mine_two"])["rows"]
    db.save_custom_topic(fresh, "mine_two", topics.to_json(spec(["dna_repair", "telomere"])))
    assert "not read" in graph.enrichment(fresh, ["mine_two"])["unavailable"]


def test_a_panel_read_only_by_a_model_is_refused_not_reported_as_depletion(fresh):
    for i in range(10):
        _paper(fresh, f"p{i}", "naked_mole_rat", text=REPAIR)
        _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit()
    graph.build(fresh, _Model(), topic_keys=["aging"], log=lambda *a: None)
    out = graph.enrichment(fresh, ["aging"])
    assert out["rows"] == {} and "10 panel papers" in out["unavailable"]


def test_papers_stored_since_the_last_build_are_left_out_and_reported(fresh):
    for i in range(10):
        _paper(fresh, f"p{i}", "naked_mole_rat", text=REPAIR)
        _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit()
    graph.build(fresh, topic_keys=["aging"], log=lambda *a: None)
    for i in range(10, 40):
        _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit()
    e = graph.enrichment(fresh, ["aging"])
    assert e["control_papers"] == 10 and e["rows"]["dna_repair"]["enrichment"] == 1.0
    assert "0 panel and 30 comparator papers" in graph.render_enrichment_by_topic(fresh, ["aging"])


def test_the_species_count_comes_from_the_same_reading_as_the_rate(fresh):
    """A model finding DNA repair in four species must not remove the warning from a
    lexicon rate that rests on one."""
    panel = ["naked_mole_rat", "bowhead_whale", "greenland_shark", "ocean_quahog"]
    for i, sp in enumerate(panel):
        _paper(fresh, f"p{i}", sp, text=REPAIR if i == 0 else NOTHING)
    for i in range(10):
        _paper(fresh, f"c{i}", "mouse")
    fresh.commit()
    graph.build(fresh, topic_keys=["aging"], log=lambda *a: None)
    graph.build(fresh, _Model(), topic_keys=["aging"], log=lambda *a: None)
    rows = graph.converge(fresh, topic_keys=["aging"], extractor="model-x")
    assert next(r for r in rows if r["mechanism"] == "dna_repair")["n_species"] == 4
    line = next(x for x in graph.render_enrichment_by_topic(fresh, ["aging"]).splitlines()
                if x.startswith("dna_repair"))
    assert "1/8" in line and "one species only" in line

    from cora.card import _enrichment_phrase
    assert "one species only, so not convergence" in _enrichment_phrase(graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"])


def test_a_model_build_replaces_its_own_comparator_rows(fresh):
    _paper(fresh, "p0", "naked_mole_rat", text=REPAIR)
    _paper(fresh, "c0", "mouse", text=REPAIR)
    fresh.execute("""INSERT INTO findings (pmid, species_key, mechanism, hallmarks, tier, direction,
                     evidence_type, quote, extractor, created_at)
                     VALUES ('c0','mouse','telomere','[]','association','up','primary','old',
                             'lexicon-v1','')""")
    fresh.commit()
    graph.build(fresh, _Model(), topic_keys=["aging"], log=lambda *a: None)
    assert _col(fresh, "SELECT mechanism FROM findings WHERE pmid = 'c0'") == ["dna_repair"]


def test_a_redraw_releases_only_its_own_claim(monkeypatch, fresh):
    """One paper per way a claim can be shared. Every redraw bug so far was one of these."""
    _paper(fresh, "alone", "mouse")
    _paper(fresh, "two_comparators", "mouse"); _paper(fresh, "two_comparators", "rat")
    _paper(fresh, "comparative", "mouse"); _paper(fresh, "comparative", "naked_mole_rat")
    _paper(fresh, "two_topics", "mouse"); _paper(fresh, "two_topics", "mouse", "regeneration")
    _paper(fresh, "crossed", "mouse", "regeneration"); _paper(fresh, "crossed", "rat")
    fresh.commit()
    new = [f"new{i}" for i in range(10)]
    _redraw(monkeypatch, fresh, "mouse", "aging", new)

    links = "SELECT species_key FROM doc_species WHERE pmid = ?"
    held = "SELECT topic_key FROM doc_topic WHERE pmid = ?"
    assert _col(fresh, "SELECT pmid FROM docs WHERE pmid = 'alone'") == []
    assert (_col(fresh, links, "two_comparators"), _col(fresh, held, "two_comparators")) == (["rat"], ["aging"])
    assert (_col(fresh, links, "comparative"), _col(fresh, held, "comparative")) == (["naked_mole_rat"], ["aging"])
    # Regeneration's mouse sample still owns this paper: it must not lose it.
    assert (_col(fresh, links, "two_topics"), _col(fresh, held, "two_topics")) == (["mouse"], ["regeneration"])
    # Never in the mouse/aging sample at all, so nothing about it changes.
    assert (_col(fresh, links, "crossed"), _col(fresh, held, "crossed")) == (["mouse", "rat"], ["aging", "regeneration"])
    assert _col(fresh, "SELECT pmid FROM doc_pair WHERE topic_key='aging' AND species_key='mouse'") == sorted(new)


def test_an_older_database_gets_its_claims_back(monkeypatch, tmp_path):
    """Without the backfill a redraw on an existing database would release nothing."""
    path = tmp_path / "old.db"
    conn = db.connect(path)
    _paper(conn, "old", "mouse"); _paper(conn, "old", "naked_mole_rat"); _paper(conn, "stale", "mouse")
    for sp in ("mouse", "naked_mole_rat"):
        db.record_ingest(conn, "aging", sp, "q", 1, 1)
    conn.execute("DROP TABLE doc_pair"); conn.commit(); conn.close()
    conn = db.connect(path)
    assert len(_col(conn, "SELECT pmid FROM doc_pair")) == 3
    _redraw(monkeypatch, conn, "mouse", "aging", ["n1", "n2"])
    assert _col(conn, "SELECT pmid FROM docs") == ["n1", "n2", "old"]


def test_blank_and_real_rows_have_identical_keys(fresh):
    """Asserted as set equality: three rounds of comparing hand-picked keys missed three."""
    for i in range(5):
        _paper(fresh, f"p{i}", "naked_mole_rat", text=REPAIR)
        _paper(fresh, f"c{i}", "mouse", text="Telomere length was increased in these animals. " * 3)
    fresh.commit()
    graph.build(fresh, topic_keys=["aging"], log=lambda *a: None)
    rows = graph.converge(fresh, topic_keys=["aging"])
    real = next(r for r in rows if not r["panel_absent"])
    blank = next(r for r in rows if r["panel_absent"])
    assert set(real) == set(blank)
    assert {k: type(v) for k, v in real["direction"].items()} == {k: type(v) for k, v in blank["direction"].items()}


# --- the comparison itself: who is in it, and what each number may claim ----------------

def _build(conn, topic="aging", extractor=None):
    return graph.build(conn, extractor, topic_keys=[topic], log=lambda *a: None)


def test_comparator_searches_exclude_animals_that_have_the_trait():
    """`rats` finds mole-rats and `dogs` finds prairie dogs, which hibernate."""
    for key, name in (("rat", "mole rats"), ("dog", "prairie dogs"), ("dog", "raccoon dogs"),
                      ("pig", "guinea pigs"), ("mouse", "spiny mice")):
        kept, _, excluded = config.SPECIES[key].query.partition(" NOT ")
        assert f'"{name}"' in excluded and f'"{name}"' not in kept


def test_the_hibernation_search_excludes_hibernating_heart_muscle_on_both_sides():
    from cora import ingest

    for sp in ("pig", "dog", "rat", "ground_squirrel"):
        q = ingest.build_query(config.SPECIES[sp], topics.BUILTIN["hibernation"])
        assert '"hibernating myocardium"' in q.split(" NOT ")[-1]


def test_a_minimum_tier_applies_to_reviews_too(fresh):
    _seed(fresh, panel_hits=0, control_hits=0, n_panel=20, n_ctl=20)
    for i in range(10):
        fresh.execute("""INSERT INTO findings (pmid, species_key, mechanism, hallmarks, tier, direction,
                         evidence_type, quote, extractor, created_at)
                         VALUES (?,'naked_mole_rat','telomere','[]','mention',NULL,'review','q','lexicon-v1','')""",
                      (f"p{i}",))
    fresh.commit()
    def hits(tier): return graph.enrichment(fresh, ["aging"], min_tier=tier)["rows"]["telomere"]["panel_papers_with"]
    assert (hits("mention"), hits("intervention")) == (10, 0)


def test_a_bound_on_the_wrong_side_of_one_is_not_given_as_a_ratio(fresh):
    """One hit in 400 panel papers against none in 80 read "at least 0.4x more common"."""
    _seed(fresh, panel_hits=1, control_hits=0, n_panel=400, n_ctl=80)
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["enrichment"] is None and row["direction"] == "too_few"
    text = graph.render_enrichment_by_topic(fresh, ["aging"])
    assert "too few papers for a ratio: dna_repair" in text and "under-represented" not in text

    from cora.card import _enrichment_phrase
    assert "too few papers" in _enrichment_phrase(row)


@pytest.mark.parametrize("reply", ['{"error":"API rate limit exceeded"}', '{"esearchresult":{"count":"?"}}'])
def test_a_reply_without_a_count_is_an_error_not_an_empty_result(monkeypatch, reply):
    from cora import ingest

    monkeypatch.setattr(ingest, "_get", lambda *a, **k: reply.encode())
    monkeypatch.setattr(config, "EUTILS_SLEEP", 0)
    with pytest.raises(RuntimeError, match="no result count"):
        ingest.esearch_all("x")


def test_a_sample_is_not_drawn_from_a_short_set(monkeypatch):
    from cora import ingest

    def once(term, retmax, lo=None, hi=None):
        if lo is None:
            return 20000, [str(i) for i in range(9999)]
        return (0, []) if hi < 2000 else (5000, [str(i) for i in range(5000)])
    monkeypatch.setattr(ingest, "_esearch_once", once)
    with pytest.raises(RuntimeError, match="incomplete set"):
        ingest.esearch_all("x")


def test_a_drafter_is_never_told_a_paper_shows_the_pattern_in_a_comparator(fresh):
    from cora import generate
    from cora.llm import MockLLM

    for sp in ("mouse", "naked_mole_rat"):
        _paper(fresh, "both", sp, text="Telomere length was maintained across the lifespan. " * 3)
    fresh.commit()
    seen = []

    class Spy(MockLLM):
        def draft(self, query, passages, *a, **k):
            seen.extend(passages)
            return super().draft(query, passages, *a, **k)
    generate.ask(fresh, "telomere length", llm=Spy(), topic_keys=["aging"])
    assert [p["species"] for p in seen] == [["naked_mole_rat"]]
    assert db.species_labels({"species": ["mouse", "naked_mole_rat"]}) == {
        "species": ["naked_mole_rat"], "compared_against": ["mouse"]}


def test_a_paper_that_gains_a_species_after_being_read_must_be_read_again(fresh):
    text = "Telomere length was increased in these animals. " * 3
    _paper(fresh, "c0", "mouse", text=text); _paper(fresh, "p0", "naked_mole_rat", text=text)
    _paper(fresh, "c1", "mouse", text=text)
    fresh.commit()
    _build(fresh)
    _paper(fresh, "c1", "mouse", text=text)  # the same paper fetched again changes nothing
    assert graph.enrichment(fresh, ["aging"])["unread"] == {"panel": 0, "control": 0}
    _paper(fresh, "c0", "naked_mole_rat", text=text)
    e = graph.enrichment(fresh, ["aging"])
    assert e["unread"] == {"panel": 1, "control": 0} and e["rows"]["telomere"]["panel_rate"] == 100.0


def test_new_search_terms_release_what_only_the_old_ones_matched(fresh):
    """For panel species too. The text stays, because a card may already quote it."""
    from dataclasses import replace

    from cora import ingest

    def run(terms, ids):
        ingest.ingest_species(
            fresh, config.SPECIES["naked_mole_rat"], replace(topics.BUILTIN["aging"], terms=terms),
            search_fn=lambda q: list(ids), log=lambda *a: None,
            fetch_fn=lambda pmids, tag, log=None: [
                {"pmid": x, "title": "t", "abstract": NOTHING, "journal": "J", "pub_year": 2020,
                 "pub_types": [], "flags": [], "retrieved_at": ""} for x in pmids])
    in_topic = "SELECT pmid FROM doc_topic WHERE topic_key = 'aging'"
    run("broad", ["a", "b", "c"])
    run("broad", ["a", "b"])       # same terms: a paper PubMed stops returning is kept
    assert _col(fresh, in_topic) == ["a", "b", "c"]
    run("narrow", ["a"])
    assert _col(fresh, in_topic) == ["a"] and _col(fresh, "SELECT pmid FROM docs") == ["a", "b", "c"]


def test_the_mechanism_endpoint_can_be_asked_about_the_topic_converge_showed(tmp_path):
    from fastapi.testclient import TestClient

    from cora.api import create_app
    conn = db.connect(tmp_path / "x.db")
    _paper(conn, "r1", "axolotl", "regeneration", "A blastema was formed at the amputation plane. " * 3)
    conn.commit(); _build(conn, "regeneration"); conn.close()
    client = TestClient(create_app(tmp_path / "x.db"))
    assert client.get("/api/graph/mechanism/blastema").status_code == 404
    assert client.get("/api/graph/mechanism/blastema?topic=regeneration").json()["findings"]
    assert client.get("/api/graph/mechanism/blastema?topic=nope").status_code == 400


def test_a_build_that_fails_part_way_leaves_the_previous_one_intact(fresh):
    for i in range(10):
        _paper(fresh, f"p{i}", "naked_mole_rat", text=REPAIR); _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit()
    _build(fresh)
    before = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]

    class Dies(graph.LexiconExtractor):
        n = 0
        def extract(self, doc, vocab):
            self.n += 1
            if self.n > 8:
                raise RuntimeError("disk full")
            return super().extract(doc, vocab)
    with pytest.raises(RuntimeError, match="disk full"):
        _build(fresh, extractor=Dies())
    db.log_event(fresh, "setup", {})  # commits whatever is pending, as setup does
    assert graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"] == before


def test_a_rate_limit_reply_never_puts_the_api_key_in_the_message(monkeypatch):
    """NCBI echoes the key in that reply, and the message reaches logs and the browser."""
    from cora import ingest

    monkeypatch.setattr(ingest, "_get", lambda *a, **k:
                        b'{"error":"API rate limit exceeded","api-key":"SECRET123","count":"11"}')
    monkeypatch.setattr(config, "EUTILS_SLEEP", 0)
    with pytest.raises(RuntimeError) as e:
        ingest.esearch("x")
    assert "rate limit" in str(e.value) and "SECRET123" not in str(e.value)


def _fetch(pmids, tag, log=None, **k):
    return [{"pmid": x, "title": "t", "abstract": NOTHING, "journal": "J", "pub_year": 2020,
             "pub_types": [], "flags": [], "retrieved_at": ""} for x in pmids]


def _held(conn, species="naked_mole_rat", topic="aging"):
    return _col(conn, "SELECT pmid FROM doc_pair WHERE topic_key = ? AND species_key = ?", topic, species)


@pytest.mark.parametrize("whole, kept", [(["old"], ["old"]), ([], [])])
def test_a_capped_search_asks_for_the_whole_list_before_releasing(monkeypatch, fresh, whole, kept):
    """The newest 9,999 cannot say whether an older stored paper still matches."""
    from cora import ingest

    newest = [f"n{i}" for i in range(ingest.ESEARCH_CAP)]
    monkeypatch.setattr(ingest, "esearch", lambda term, retmax=0: newest)
    monkeypatch.setattr(ingest, "esearch_all", lambda term, log=None: (newest + whole, 20000, 0))
    _paper(fresh, "old", "naked_mole_rat")
    db.record_ingest(fresh, "aging", "naked_mole_rat", "old terms", 1, 1)
    ingest.ingest_species(fresh, config.SPECIES["naked_mole_rat"], topics.BUILTIN["aging"],
                          fetch_fn=_fetch, log=lambda *a: None)
    held = _held(fresh)
    assert [x for x in held if x == "old"] == kept and len(held) == len(newest) + len(kept)


@pytest.mark.parametrize("found, fetch", [([], None), (["n1"], lambda *a, **k: [])])
def test_changed_terms_release_papers_even_when_nothing_new_is_stored(fresh, found, fetch):
    """Otherwise the new terms are recorded and nothing ever notices the old papers again."""
    from cora import ingest

    _paper(fresh, "old", "naked_mole_rat")
    db.record_ingest(fresh, "aging", "naked_mole_rat", "old terms", 1, 1)
    ingest.ingest_species(fresh, config.SPECIES["naked_mole_rat"], topics.BUILTIN["aging"],
                          search_fn=lambda q: found, fetch_fn=fetch or _fetch, log=lambda *a: None)
    assert _held(fresh) == []


def test_a_recheck_never_mixes_two_searches(fresh):
    """Papers found with new terms, added to a set collected with the old ones, stayed for good
    once the terms were edited back: the recorded search matched again."""
    from dataclasses import replace

    from cora import ingest

    sp, old = config.SPECIES["naked_mole_rat"], topics.BUILTIN["aging"]
    new = replace(old, terms="narrow")
    quiet = dict(fetch_fn=_fetch, log=lambda *a: None)
    ingest.ingest_species(fresh, sp, old, search_fn=lambda q: ["a", "b"], **quiet)
    r = ingest.update_species(fresh, sp, None, new, search_fn=lambda q: ["a", "c"], **quiet)
    assert r["new"] == [] and r["pmids"] == ["a", "b"] and r["query"] == ingest.build_query(sp, old)
    assert _held(fresh) == ["a", "b"] and ingest.terms_changed(fresh, sp, new)
    ingest.update_species(fresh, sp, None, old, search_fn=lambda q: ["a", "b", "d"], **quiet)
    assert _held(fresh) == ["a", "b", "d"]
    ingest.ingest_species(fresh, sp, new, search_fn=lambda q: ["a", "c"], **quiet)
    assert _held(fresh) == ["a", "c"]


def test_every_listing_says_a_pair_with_old_terms_is_not_ingested(fresh):
    """They said everything was ingested, so nothing sent the user to `cora setup`."""
    from cora import connect, ingest

    for tk, sk in topics.pairs(["aging"], None, fresh):
        db.record_ingest(fresh, tk, sk, ingest.build_query(config.SPECIES[sk], topics.BUILTIN[tk]), 1, 1)
    assert connect.set_topics(fresh, ["aging"])["not_ingested"] == []
    fresh.execute("UPDATE ingest_state SET query = 'old terms' WHERE species_key = 'hydra'"); fresh.commit()
    assert connect.set_topics(fresh, ["aging"])["not_ingested"] == ["aging/hydra"]
    db.record_ingest(fresh, "a_removed_topic", "hydra", "x", 1, 1)
    assert ("aging", "hydra") not in ingest.up_to_date_pairs(fresh)


def test_one_failing_pair_does_not_stop_the_others(monkeypatch, tmp_path, fresh):
    from cora import ingest

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")

    def search(term):
        if "Heterocephalus" in term:
            raise RuntimeError("PubMed is down")
        return ["x1"]
    with pytest.raises(ingest.IngestIncomplete, match="1 of 2.*naked_mole_rat.*PubMed is down"):
        ingest.ingest_all(fresh, search_fn=search, fetch_fn=_fetch, log=lambda *a: None,
                          pairs=[("aging", "naked_mole_rat"), ("aging", "hydra")])
    assert db.ingested_pairs(fresh) == {("aging", "hydra")}


def test_the_ratio_is_worded_as_a_ratio(fresh):
    """"At most 0.04x LESS common" reads as a sliver less common. It means 25 times rarer."""
    from cora.card import _enrichment_phrase

    _seed(fresh, panel_hits=0, control_hits=40)
    text = _enrichment_phrase(graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"])
    assert text.startswith("at most 0.0") and "as common as in" in text and "LESS" not in text


def test_a_species_with_a_narrower_search_supplies_evidence_but_no_rate(fresh):
    """Zebrafish regeneration papers must have the word in the title; mouse papers need not."""
    cut = "The amputated fin regenerated and stem cells contributed to regeneration. " * 3
    for i in range(20):
        _paper(fresh, f"z{i}", "zebrafish", "regeneration", cut)
        _paper(fresh, f"a{i}", "axolotl", "regeneration")
        _paper(fresh, f"c{i}", "mouse", "regeneration")
    _paper(fresh, "zc", "zebrafish", "regeneration", cut); _paper(fresh, "zc", "mouse", "regeneration", cut)
    fresh.commit(); _build(fresh, "regeneration")
    e = graph.enrichment(fresh, ["regeneration"])
    assert (e["panel_papers"], e["control_papers"]) == (20, 20)
    assert e["rows"]["stem_cells"]["panel_papers_with"] == 0
    assert "left out of the rates: zebrafish" in graph.render_enrichment_by_topic(fresh, ["regeneration"])
    assert "zebrafish" in next(r for r in graph.converge(fresh, topic_keys=["regeneration"])
                               if r["mechanism"] == "stem_cells")["supporting_species"]


def test_null_results_are_reported_beside_the_rates(fresh):
    for i in range(10):
        _paper(fresh, f"p{i}", "naked_mole_rat", text="DNA repair capacity did not differ between the groups. " * 3)
        _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit(); _build(fresh)
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert row["panel_papers_with"] == 0 and row["null_results"] == {"panel": 10, "control": 0}
    assert "dna_repair 10/0" in graph.render_enrichment_by_topic(fresh, ["aging"])


def test_a_ratio_resting_on_few_panel_papers_is_coarse_too(fresh):
    _seed(fresh, panel_hits=1, control_hits=60, n_panel=50, n_ctl=100)
    assert graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]["imprecise"]


def test_support_from_reviews_alone_is_flagged(fresh):
    from cora.card import _enrichment_phrase

    _seed(fresh, panel_hits=20, control_hits=5)
    fresh.execute("UPDATE findings SET evidence_type = 'review' WHERE pmid LIKE 'p%'"); fresh.commit()
    assert "reviews only" in graph.render_enrichment_by_topic(fresh, ["aging"])
    assert "reviews only" in _enrichment_phrase(graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"])


def test_a_comparison_missing_some_comparators_says_so(fresh):
    _seed(fresh, panel_hits=20, control_hits=5)  # mouse only: no rat, no fruit fly
    text = graph.render_enrichment_by_topic(fresh, ["aging"])
    assert "INCOMPLETE: no papers from fruit_fly, rat" in text and "--species fruit_fly rat" in text
    _paper(fresh, "r1", "rat"); _paper(fresh, "f1", "fruit_fly"); fresh.commit(); _mark_read(fresh)
    assert "INCOMPLETE" not in graph.render_enrichment_by_topic(fresh, ["aging"])


def test_a_paper_missing_from_a_fetch_is_not_released(fresh):
    """The search still returned it, so it still matches."""
    from cora import ingest

    sp, t = config.SPECIES["mouse"], topics.BUILTIN["aging"]
    ids = [f"m{i}" for i in range(6)]
    for fetch in (_fetch, lambda pmids, tag, log=None: _fetch(pmids[:2], tag)):
        ingest.ingest_species(fresh, sp, t, search_fn=lambda q: ids, fetch_fn=fetch, sample=20, log=lambda *a: None)
    assert _held(fresh, "mouse") == ids


def test_a_fetch_that_comes_back_mostly_empty_is_an_error(monkeypatch, tmp_path):
    from cora import ingest

    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(ingest, "efetch_xml", lambda pmids: "<PubmedArticleSet></PubmedArticleSet>")
    with pytest.raises(RuntimeError, match="0 of 40 papers"):
        ingest.fetch_docs([str(i) for i in range(40)], "t", log=lambda *a: None)


def test_changed_terms_are_refetched_by_setup_and_named_by_the_recheck(monkeypatch, tmp_path, fresh):
    from cora import ingest, recheck

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    pairs = [("aging", "naked_mole_rat"), ("aging", "hydra")]
    ingest.ingest_all(fresh, search_fn=lambda q: ["a"], fetch_fn=_fetch, log=lambda *a: None, pairs=pairs)
    assert ingest.changed_terms(fresh, pairs) == []
    fresh.execute("UPDATE ingest_state SET query = 'old terms' WHERE species_key = 'hydra'"); fresh.commit()
    assert ingest.changed_terms(fresh, pairs) == [("aging", "hydra")]
    report = recheck.run(fresh, species_keys=["naked_mole_rat", "hydra"], topic_keys=["aging"],
                         search_fn=lambda q: ["a"], fetch_fn=lambda *a, **k: [], log=lambda *a: None)
    text = recheck.render_report(report, {})
    assert "! aging: search terms changed since hydra was last" in text


def test_a_count_without_its_ids_is_an_error_not_an_empty_result(monkeypatch):
    """Read as nothing found, it released every paper the pair had."""
    from cora import ingest

    monkeypatch.setattr(config, "EUTILS_SLEEP", 0)
    almost = ', "idlist": %s' % str([str(i) for i in range(299)]).replace("'", '"')
    for ids in ("", ', "idlist": []', ', "idlist": ["1", "2"]', almost):
        reply = '{"esearchresult": {"count": "300"%s}}' % ids
        monkeypatch.setattr(ingest, "_get", lambda *a, **k: reply.encode())
        with pytest.raises(RuntimeError, match="300 papers but listed only"):
            ingest.esearch("x")
    monkeypatch.setattr(ingest, "_get", lambda *a, **k: b'{"esearchresult": {"count": "0", "idlist": []}}')
    assert ingest.esearch("x") == []
    replies = [b'{"esearchresult": {"count": "2", "idlist": ["1"]}}', b'{"esearchresult": {"count": "2", "idlist": ["1", "2"]}}']
    monkeypatch.setattr(ingest, "_get", lambda *a, **k: replies.pop(0))
    assert ingest.esearch("x") == ["1", "2"], "one short reply is asked for again"


def test_stored_but_unread_comparators_are_not_called_missing(fresh):
    _seed(fresh, panel_hits=20, control_hits=5)  # mouse only, all read
    _paper(fresh, "r1", "rat"); _paper(fresh, "f1", "fruit_fly"); fresh.commit()
    text = graph.render_enrichment_by_topic(fresh, ["aging"])
    assert "no papers from" not in text and "2 comparator papers stored but not read yet" in text
    assert "INCOMPLETE: fruit_fly, rat not in this comparison" in text
    from cora.card import _enrichment_phrase
    e = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert "incomplete: fruit_fly, rat not compared; 2 stored papers not read yet" in _enrichment_phrase(e)


def test_a_paper_shared_with_another_topic_does_not_count_its_animal_as_compared(fresh):
    """Seen on the real corpus: with nearly every rat paper unread, two papers that mouse had
    also drawn kept rat in the header, and DNA repair moved from 2.97x to 2.18x in silence."""
    from cora.card import _enrichment_phrase

    _seed(fresh, panel_hits=20, control_hits=5)
    db.upsert_doc(fresh, {"pmid": "c0", "title": "t", "abstract": NOTHING, "journal": "J", "pub_year": 2020,
                          "pub_types": [], "flags": [], "retrieved_at": ""}, "rat", topic_key="regeneration")
    fresh.commit(); _mark_read(fresh)
    e = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert e["controls"] == ["mouse"] and "rat not compared" in _enrichment_phrase(e)


def test_a_comparator_whose_search_found_nothing_is_still_named(fresh):
    _seed(fresh, panel_hits=20, control_hits=5)
    for sp in ("rat", "fruit_fly"):
        db.record_ingest(fresh, "aging", sp, "(migrated)", 0, 0)
    text = graph.render_enrichment_by_topic(fresh, ["aging"])
    assert "INCOMPLETE: fruit_fly, rat not in this comparison" in text and "no papers from" not in text


def test_an_edited_topic_fetched_only_in_part_says_its_searches_are_mixed(fresh):
    from cora import ingest

    _seed(fresh, panel_hits=20, control_hits=5)
    assert "MIXED SEARCHES" not in graph.render_enrichment_by_topic(fresh, ["aging"])
    sp = config.SPECIES["naked_mole_rat"]
    db.record_ingest(fresh, "aging", sp.key, ingest.build_query(sp, topics.BUILTIN["aging"]), 60, 60)
    db.record_ingest(fresh, "aging", "mouse", "old terms", 100, 100)
    assert "MIXED SEARCHES: mouse" in graph.render_enrichment_by_topic(fresh, ["aging"])


def test_a_paper_counted_in_the_rate_is_not_listed_as_left_out(fresh):
    both = "DNA repair capacity did not differ between the groups. " + REPAIR
    for i in range(10):
        _paper(fresh, f"p{i}", "naked_mole_rat", text=both if i < 4 else
               "DNA repair capacity did not differ between the groups. " * 3)
        _paper(fresh, f"c{i}", "mouse", text=REPAIR)
    fresh.commit(); _build(fresh)
    row = graph.enrichment(fresh, ["aging"])["rows"]["dna_repair"]
    assert (row["panel_papers_with"], row["null_results"]["panel"]) == (4, 6)


def test_a_failed_flag_check_does_not_lose_the_report(monkeypatch, tmp_path, fresh):
    from cora import recheck

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")

    def broken(*a, **k):
        raise RuntimeError("PubMed returned 3 of 40")
    monkeypatch.setattr(recheck, "source_flags", broken)
    report = recheck.run(fresh, species_keys=["hydra"], topic_keys=["aging"], search_fn=lambda q: ["a"],
                         fetch_fn=_fetch, log=lambda *a: None)
    text = recheck.render_report(recheck.last_report(fresh), {})
    assert report.n_new == 1 and "NOT checked this time: PubMed returned 3 of 40" in text


def test_changed_terms_name_the_comparators_too(monkeypatch, tmp_path, fresh):
    """Re-fetching only the panel would compare two different searches."""
    from cora import ingest, recheck

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    ingest.ingest_all(fresh, search_fn=lambda q: [str(len(q))], fetch_fn=_fetch, log=lambda *a: None,
                      pairs=[("aging", "hydra"), ("aging", "mouse")])
    _build(fresh)
    assert "MIXED SEARCHES" not in graph.render_enrichment_by_topic(fresh, ["aging"])
    fresh.execute("UPDATE ingest_state SET query = 'old terms' WHERE species_key = 'mouse'"); fresh.commit()
    report = recheck.run(fresh, species_keys=["hydra"], topic_keys=["aging"], search_fn=lambda q: [],
                         fetch_fn=_fetch, log=lambda *a: None)
    assert "--topic aging --species mouse`" in recheck.render_report(report, {})
    assert "MIXED SEARCHES: mouse" in graph.render_enrichment_by_topic(fresh, ["aging"])


def test_an_outage_stops_the_fetch_but_one_bad_pair_does_not(monkeypatch, tmp_path, fresh):
    from cora import ingest

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    pairs = topics.pairs(["aging"], None, fresh, controls=False)[:5]
    for error, up, tried in ((ingest.PubMedUnreachable("offline"), False, 1),
                             (ingest.PubMedUnreachable("this search timed out"), True, 5),
                             (RuntimeError("bad query"), False, 5)):
        monkeypatch.setattr(ingest, "_pubmed_answers", lambda: up)
        calls = []

        def search(term):
            calls.append(term)
            raise error
        with pytest.raises(ingest.IngestIncomplete, match="5 of 5") as e:
            ingest.ingest_all(fresh, search_fn=search, fetch_fn=_fetch, log=lambda *a: None, pairs=pairs)
        assert len(calls) == tried and str(e.value).count("not attempted") == 5 - tried


def test_being_refused_still_means_pubmed_is_up(monkeypatch):
    from cora import ingest

    for error, up in ((None, True), (RuntimeError("HTTP 400"), True), (ingest.PubMedUnreachable("no route"), False)):
        def get(*a, **k):
            if error:
                raise error
            return b""
        monkeypatch.setattr(ingest, "_get", get)
        assert ingest._pubmed_answers() is up

    def only_search_works(url, **k):
        if "efetch" in url:
            raise ingest.PubMedUnreachable("500")
        return b""
    monkeypatch.setattr(ingest, "_get", only_search_works)
    assert not ingest._pubmed_answers(), "abstracts cannot be fetched, so every pair would fail"


def test_only_an_outage_counts_as_unreachable(monkeypatch):
    import urllib.error

    from cora import ingest

    monkeypatch.setattr(ingest.time, "sleep", lambda s: None)
    for error, outage in ((OSError("no route"), True), (urllib.error.HTTPError("u", 503, "down", {}, None), True),
                          (urllib.error.HTTPError("u", 400, "bad", {}, None), False)):
        def fail(*a, **k):
            raise error
        monkeypatch.setattr(ingest.urllib.request, "urlopen", fail)
        with pytest.raises(RuntimeError) as e:
            ingest._get("https://example.org")
        assert isinstance(e.value, ingest.PubMedUnreachable) is outage


def test_setup_refetches_a_pair_whose_terms_changed(monkeypatch, tmp_path, fresh):
    from cora import ingest
    from cora.setup import run

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    asked = []

    def search(term):
        asked.append(term)
        return ["a"]
    go = dict(topic_keys=["aging"], species_keys=["hydra", "mouse"], skip={"anage", "graph"},
              search_fn=search, fetch_fn=_fetch, log=lambda *a: None)
    run(fresh, **go); run(fresh, **go)
    assert len(asked) == 2, "a second run has nothing to do"
    fresh.execute("UPDATE ingest_state SET query = 'old terms' WHERE species_key = 'mouse'"); fresh.commit()
    run(fresh, **go)
    assert asked[2:] == [ingest.build_query(config.SPECIES["mouse"], topics.BUILTIN["aging"])]


def test_a_pair_the_recheck_skipped_is_not_reported_or_dated_as_checked(monkeypatch, tmp_path, fresh):
    from cora import ingest, recheck

    monkeypatch.setattr(config, "MANIFEST_PATH", tmp_path / "manifest.json")
    quiet = dict(search_fn=lambda q: ["a"], fetch_fn=_fetch, log=lambda *a: None)
    ingest.ingest_all(fresh, pairs=[("aging", "hydra"), ("aging", "naked_mole_rat")], **quiet)
    fresh.execute("UPDATE ingest_state SET query = 'old terms' WHERE species_key = 'hydra'"); fresh.commit()
    monkeypatch.setattr(db, "today", lambda: "2099-01-01")
    report = recheck.run(fresh, species_keys=["hydra", "naked_mole_rat"], topic_keys=["aging"], **quiet)
    assert list(report.species) == ["aging/naked_mole_rat"] and report.stale_terms == {"aging": ["hydra"]}
    text = recheck.render_report(report, {})
    assert "1 topic/species pair " in text and "hydra was last fetched, so NOT re-checked" in text
    dated = {k: v["updated"] for k, v in ingest.load_manifest()["pairs"].items()}
    assert dated["aging/naked_mole_rat"] == "2099-01-01" != dated["aging/hydra"]
