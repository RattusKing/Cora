"""The connector: what another AI can and cannot make Cora say.

Every test here goes through the same entry points the MCP tools call, so they cover the
real path a user's assistant takes. The protocol adapter is tested separately.
"""

import pytest

from cora import connect, db, ledger, metrics

GOOD = ("Naked mole-rats (Heterocephalus glaber) show remarkable longevity relative to body size.")
GOOD2 = ("Hypoxia tolerance in the naked mole-rat is associated with altered fructose metabolism in the brain.")


def _submit(conn, **over):
    kwargs = dict(
        query="hyaluronan and cancer resistance",
        pattern="Across the panel, abstracts report hyaluronan alongside cancer resistance",
        evidence=[{"pmid": "1000001", "quote": GOOD, "note": "first sentence"}],
        objection="Abstract-only support; no functional evidence is visible.",
        desk_check="Open PMID 1000001 and check the sample size.",
    )
    kwargs.update(over)
    return connect.submit_card(conn, **kwargs)


# --- the gate still decides -------------------------------------------------------

def test_a_fabricated_pmid_is_deleted_and_counted(conn):
    out = _submit(conn, evidence=[
        {"pmid": "1000001", "quote": GOOD},
        {"pmid": "9999999", "quote": "This paper does not exist in the corpus at all, and says so."},
    ])
    assert [e["pmid"] for e in out["evidence"]] == ["1000001"]
    assert len(out["deleted_by_the_gate"]) == 1
    dropped = out["deleted_by_the_gate"][0]
    assert dropped["pmid"] == "9999999" and dropped["reason"] == "pmid_not_in_corpus"
    assert "not in Cora's corpus" in dropped["why"]
    assert out["gate"]["quotes_deleted"] == 1 and out["gate"]["fabrication_rate"] == 0.5
    assert "DELETED" in out["verdict"]
    # and the stored card carries the same truth
    stored = ledger.get(conn, out["id"])
    assert [e.pmid for e in stored.draft.evidence] == ["1000001"]


def test_an_altered_quote_is_deleted(conn):
    altered = GOOD.replace("remarkable", "unprecedented")
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": altered}])
    assert out["evidence"] == []
    assert out["deleted_by_the_gate"][0]["reason"] == "quote_not_in_abstract"
    assert out["status"] == "ungrounded"
    assert "cites nothing" in out["next_step_for_you"]


def test_a_paraphrase_is_deleted(conn):
    out = _submit(conn, evidence=[
        {"pmid": "1000001", "quote": "Naked mole-rats live a very long time for their size."},
    ])
    assert out["evidence"] == [] and out["gate"]["fabrication_rate"] == 1.0


def test_a_too_short_quote_is_deleted(conn):
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": "Naked mole-rats"}])
    assert out["deleted_by_the_gate"][0]["reason"] == "quote_too_short"


def test_species_support_comes_from_the_corpus_not_the_caller(conn):
    """A caller cannot widen a card's species claim by asserting it."""
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}])
    assert out["species"] == ["naked_mole_rat"]
    stored = ledger.get(conn, out["id"])
    assert [s.species_key for s in stored.draft.species_support] == ["naked_mole_rat"]


def test_the_caller_cannot_set_status_or_band(conn):
    out = _submit(conn, pattern="Hyaluronan proves that naked mole-rats cannot get cancer")
    # strong language with no judge: fails closed, whatever the caller wanted
    assert out["status"] == "overclaim"
    assert out["pattern_check"]["independently_judged"] is False
    assert "proves" in out["pattern_check"]["strong_words_not_in_the_quotes"]
    assert out["evidence_band"].startswith("1 verified quote")


def test_two_verified_quotes_make_a_gated_card(conn):
    out = _submit(conn, evidence=[
        {"pmid": "1000001", "quote": GOOD},
        {"pmid": "1000002", "quote": GOOD2},
    ])
    assert out["status"] == "gated" and out["gate"]["quotes_verified"] == 2
    assert out["gate"]["fabrication_rate"] == 0.0
    assert all(e["url"].startswith("https://pubmed.ncbi.nlm.nih.gov/") for e in out["evidence"])


# --- the independent check --------------------------------------------------------

def test_every_connector_card_awaits_a_human_check(conn):
    """There is no second model here, so the card must say its check is outstanding."""
    out = _submit(conn)
    assert out["awaiting_human_check"] is True
    assert connect.AWAITING_HUMAN in out["flags"]
    assert "no independent check" in out["next_step_for_you"]
    exported = connect.export_card(conn, out["id"])
    assert any("no independent check" in w for w in exported["warnings"])


def test_a_human_verdict_clears_the_flag_and_can_fail_a_card(conn):
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}, {"pmid": "1000002", "quote": GOOD2}])
    assert out["status"] == "gated"

    res = connect.human_check(conn, out["id"], "no", "stronger", note="the quotes are about size, not cancer")
    assert res["recorded"]["passed"] is False and res["status"] == "overclaim"
    card = ledger.get(conn, out["id"])
    assert connect.AWAITING_HUMAN not in card.flags
    assert any("human check: supported=no" in f for f in card.flags)
    assert db.human_checks(conn, out["id"])[0]["note"].startswith("the quotes are about size")
    # the export now warns about the status rather than the missing check
    warnings = connect.export_card(conn, out["id"])["warnings"]
    assert any("not clean to cite" in w for w in warnings)
    assert not any("no independent check" in w for w in warnings)


def test_a_passing_human_verdict_keeps_the_card(conn):
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}, {"pmid": "1000002", "quote": GOOD2}])
    res = connect.human_check(conn, out["id"], "yes", "equal")
    assert res["recorded"]["passed"] is True and res["status"] == "gated"
    assert connect.export_card(conn, out["id"])["warnings"] == []


def test_human_check_rejects_a_verdict_it_does_not_understand(conn):
    out = _submit(conn)
    for bad in [("maybe", "equal"), ("yes", "much stronger"), ("", "")]:
        with pytest.raises(connect.ConnectorError):
            connect.human_check(conn, out["id"], bad[0], bad[1])
    with pytest.raises(connect.ConnectorError):
        connect.human_check(conn, "nosuchcard", "yes", "equal")


# --- honest accounting ------------------------------------------------------------

def test_a_retry_does_not_flatter_the_fabrication_rate(conn):
    """A caller whose citation is rejected will fix it and resubmit. If retries counted,
    the headline rate would improve the more often the gate had to catch something."""
    _submit(conn, evidence=[{"pmid": "9999999", "quote": "A fabricated citation, long enough to pass length."}])
    _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}], is_retry=True)

    g = metrics.compute(conn)["gate"]
    assert g["by_source"]["connector"]["failed"] == 1
    assert g["by_source"]["connector"]["fabrication_rate"] == 1.0
    assert g["by_source"]["connector_retry"]["failed"] == 0
    assert g["fabrication_rate"] == 1.0           # first attempts only
    assert g["fabrication_rate_all_attempts"] == 0.5  # diluted, and labelled as such


def test_metrics_report_cards_awaiting_a_check(conn):
    a = _submit(conn)
    _submit(conn, query="another question")
    assert metrics.compute(conn)["human_check"]["cards_awaiting"] == 2
    connect.human_check(conn, a["id"], "yes", "equal")
    m = metrics.compute(conn)["human_check"]
    assert m["cards_awaiting"] == 1 and m["recorded"] == 1 and m["passed"] == 1


# --- input the caller gets wrong ---------------------------------------------------

def test_malformed_submissions_are_readable_errors_not_tracebacks(conn):
    bad = [
        dict(pattern=""),
        dict(evidence=[]),
        dict(evidence="not a list"),
        dict(evidence=[{"pmid": "1000001"}]),
        dict(evidence=[{"quote": GOOD}]),
        dict(evidence=["just a string"]),
        dict(objection="  "),
        dict(desk_check=""),
    ]
    for over in bad:
        with pytest.raises(connect.ConnectorError):
            _submit(conn, **over)


def test_search_returns_quotable_abstracts(conn):
    out = connect.search(conn, "longevity lifespan")
    assert out["n_results"] > 0 and out["topics"] == ["aging"]
    first = out["results"][0]
    assert first["abstract"] and first["url"].endswith(f"/{first['pmid']}/")
    # the abstract is returned verbatim, so a quote copied from it passes the gate
    quote = first["abstract"][:120]
    res = _submit(conn, evidence=[{"pmid": first["pmid"], "quote": quote}])
    assert res["gate"]["quotes_verified"] == 1
    with pytest.raises(connect.ConnectorError):
        connect.search(conn, "   ")
    with pytest.raises(connect.ConnectorError):
        connect.search(conn, "longevity", species_keys=["platypuss"])


def test_search_is_scoped_to_topics(conn):
    assert connect.search(conn, "longevity lifespan", topic_keys=["hibernation"])["n_results"] == 0
    with pytest.raises(Exception):
        connect.search(conn, "longevity", topic_keys=["nope"])


# --- the rest of the surface -------------------------------------------------------

def test_status_ledger_and_feedback_round_trip(conn):
    status = connect.corpus_status(conn)
    assert status["enabled_topics"] == ["aging"] and status["abstracts_in_scope"] == 6

    out = _submit(conn)
    rows = connect.list_cards(conn)
    assert rows["n"] == 1 and rows["cards"][0]["id"] == out["id"]
    assert rows["cards"][0]["awaiting_human_check"] is True

    detail = connect.show_card(conn, out["id"])
    assert detail["id"] == out["id"] and "what_changed_since" in detail

    fb = connect.record_feedback(conn, out["id"], "dig_deeper")
    assert fb["counts"]["dig_deeper"] == 1
    with pytest.raises(connect.ConnectorError):
        connect.record_feedback(conn, out["id"], "not a verdict")
    with pytest.raises(connect.ConnectorError):
        connect.record_feedback(conn, "nosuch", "accept")
    with pytest.raises(connect.ConnectorError):
        connect.show_card(conn, "nosuch")


def test_export_marks_the_card_as_having_left_cora(conn):
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}, {"pmid": "1000002", "quote": GOOD2}])
    connect.human_check(conn, out["id"], "yes", "equal")
    exported = connect.export_card(conn, out["id"])
    assert "PMID 1000001" in exported["draft"] and exported["warnings"] == []
    assert metrics.compute(conn)["user"]["cards_left_cora"] == 1
    with pytest.raises(connect.ConnectorError):
        connect.export_card(conn, "nosuch")


def test_topics_can_be_listed_and_changed(conn):
    t = connect.list_topics(conn)
    assert t["enabled"] == ["aging"] and len(t["topics"]) >= 5
    res = connect.set_topics(conn, ["hibernation"])
    assert res["enabled"] == ["hibernation"] and res["not_ingested"]
    assert connect.corpus_status(conn)["enabled_topics"] == ["hibernation"]


def test_convergence_and_metrics_are_safe_on_an_empty_graph(conn):
    out = connect.convergence(conn)
    assert out["rows"] == [] and "cora graph build" in out["text"]
    m = connect.metrics_summary(conn)
    assert m["corpus"]["total_docs"] == 6 and "by_source" in m["gate"]


def test_every_handler_is_exposed(conn):
    """The adapter registers one tool per handler; a new handler must not be forgotten."""
    from cora import mcp_server

    src = (mcp_server.__file__ and open(mcp_server.__file__, encoding="utf-8").read()) or ""
    for name in connect.HANDLERS:
        assert f"connect.{name}" in src, f"{name} is not wired into the MCP adapter"


# --- padding the card ---------------------------------------------------------------

def test_the_same_quote_twice_is_not_two_pieces_of_evidence(conn):
    """Repeating one verified quote would otherwise buy a card an evidence band it has
    not earned, and clear the two-quote steering rule on a single sentence."""
    out = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD} for _ in range(5)])
    assert out["gate"]["quotes_verified"] == 1
    assert out["evidence_band"].startswith("1 verified quote")
    assert out["duplicates_dropped"] == 4
    assert "does not strengthen the band" in out["duplicates_note"]
    # and a duplicate dressed up with different spacing is still a duplicate
    spaced = "  ".join(GOOD.split())
    out2 = _submit(conn, query="q2", evidence=[{"pmid": "1000001", "quote": GOOD},
                                               {"pmid": "1000001", "quote": spaced}])
    assert out2["gate"]["quotes_verified"] == 1 and out2["duplicates_dropped"] == 1
    # two DIFFERENT quotes are still two
    out3 = _submit(conn, query="q3", evidence=[{"pmid": "1000001", "quote": GOOD},
                                               {"pmid": "1000002", "quote": GOOD2}])
    assert out3["gate"]["quotes_verified"] == 2 and "duplicates_dropped" not in out3


def test_oversized_fields_are_refused(conn):
    """A caller should not be able to put a megabyte of text into the ledger."""
    for over, where in [
        (dict(pattern="x" * (connect.MAX_TEXT + 1)), "pattern"),
        (dict(objection="x" * (connect.MAX_TEXT + 1)), "objection"),
        (dict(desk_check="x" * (connect.MAX_TEXT + 1)), "desk_check"),
        (dict(evidence=[{"pmid": "1000001", "quote": "x" * (connect.MAX_QUOTE + 1)}]), "quote"),
        (dict(evidence=[{"pmid": "1000001", "quote": GOOD, "note": "x" * 501}]), "note"),
        (dict(evidence=[{"pmid": "1000001", "quote": GOOD}] * (connect.MAX_EVIDENCE + 1)), "evidence items"),
    ]:
        with pytest.raises(connect.ConnectorError) as e:
            _submit(conn, **over)
        assert where in str(e.value)


def test_the_human_lever_note_cannot_be_overwritten(conn):
    """"animal data only - no human application" is Cora's line, not the model's."""
    out = _submit(conn, human_gene="HAS2", human_direction="gain", human_lever_type="expression")
    card = ledger.get(conn, out["id"])
    assert card.draft.human_lever.note == "animal data only - no human application"
    assert card.draft.human_lever.gene == "HAS2"


def test_a_nearest_prior_pmid_outside_the_corpus_is_dropped(conn):
    out = _submit(conn, nearest_prior_pmid="7777777")
    assert ledger.get(conn, out["id"]).draft.nearest_prior_pmid is None


def test_a_relayed_verdict_is_recorded_as_relayed(conn):
    """A verdict the model passes on is still the model's assertion. Cora does not forbid
    that path - the check would simply not happen - but it records which it was."""
    typed = _submit(conn, query="typed", evidence=[{"pmid": "1000001", "quote": GOOD},
                                                   {"pmid": "1000002", "quote": GOOD2}])
    relayed = _submit(conn, query="relayed", evidence=[{"pmid": "1000001", "quote": GOOD},
                                                       {"pmid": "1000002", "quote": GOOD2}])

    connect.human_check(conn, typed["id"], "yes", "equal")                      # CLI default
    connect.human_check(conn, relayed["id"], "yes", "equal", via="connector")

    assert db.human_checks(conn, typed["id"])[0]["via"] == "cli"
    assert db.human_checks(conn, relayed["id"])[0]["via"] == "connector"
    assert any("typed by you" in f for f in ledger.get(conn, typed["id"]).flags)
    assert any("relayed by the assistant" in f for f in ledger.get(conn, relayed["id"]).flags)

    assert connect.export_card(conn, typed["id"])["warnings"] == []
    warnings = connect.export_card(conn, relayed["id"])["warnings"]
    assert any("relayed by the assistant rather than typed" in w for w in warnings)

    with pytest.raises(connect.ConnectorError):
        connect.human_check(conn, typed["id"], "yes", "equal", via="somewhere else")


def test_a_typed_verdict_after_a_relayed_one_clears_the_warning(conn):
    """The person can always override: a later verdict typed at a terminal is theirs."""
    card = _submit(conn, evidence=[{"pmid": "1000001", "quote": GOOD}, {"pmid": "1000002", "quote": GOOD2}])
    connect.human_check(conn, card["id"], "yes", "equal", via="connector")
    assert connect.export_card(conn, card["id"])["warnings"]
    connect.human_check(conn, card["id"], "no", "stronger", via="cli")
    assert len(db.human_checks(conn, card["id"])) == 2  # both verdicts kept, never overwritten
    assert ledger.get(conn, card["id"]).status == "overclaim"


def test_a_database_without_the_new_columns_upgrades(tmp_path):
    """gate_log.source and human_check.via arrive by migration, not only in a fresh schema."""
    import sqlite3

    path = tmp_path / "older.db"
    c = db.connect(path)
    c.close()
    raw = sqlite3.connect(path)  # strip the new columns to mimic an older database
    raw.executescript(
        """
        ALTER TABLE gate_log DROP COLUMN source;
        ALTER TABLE human_check DROP COLUMN via;
        INSERT INTO gate_log (card_id, n_items, n_passed, n_failed, reasons, created_at)
            VALUES ('c1', 2, 1, 1, '["quote_not_in_abstract"]', 'x');
        INSERT INTO human_check (card_id, supported, strength, passed, note, created_at)
            VALUES ('c1', 'yes', 'equal', 1, '', 'x');
        """
    )
    raw.commit()
    raw.close()

    c2 = db.connect(path)  # the migration runs here
    assert "source" in {r[1] for r in c2.execute("PRAGMA table_info(gate_log)")}
    assert "via" in {r[1] for r in c2.execute("PRAGMA table_info(human_check)")}
    rows = db.human_checks(c2)
    assert len(rows) == 1 and rows[0]["via"] == "cli"  # the only path that existed before
    g = metrics.compute(c2)["gate"]
    assert g["by_source"]["cli"]["failed"] == 1 and g["fabrication_rate"] == 0.5
    c2.close()
