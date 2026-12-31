import json

import pytest

from cora import config, db, graph, ingest, topics


def test_every_builtin_topic_is_internally_consistent():
    for key, t in topics.BUILTIN.items():
        assert t.key == key and t.name and t.question and t.terms
        assert t.species, f"{key} has no species"
        assert t.mechanisms, f"{key} has no mechanisms"
        assert t.lineage_rank in topics.LINEAGE_RANKS
        assert t.status in ("ready", "beta")
        unknown_species = [s for s in t.species if s not in config.SPECIES]
        assert unknown_species == [], f"{key}: unknown species {unknown_species}"
        unknown_mechs = [m for m in t.mechanisms if m not in graph.MECHANISMS]
        assert unknown_mechs == [], f"{key}: unknown mechanisms {unknown_mechs}"
        for s in t.species:
            assert config.SPECIES[s].class_ and config.SPECIES[s].phylum, f"{s} has no lineage"


def test_queries_pair_species_with_topic_terms():
    nmr = config.SPECIES["naked_mole_rat"]
    aging = ingest.build_query(nmr, topics.BUILTIN["aging"])
    cancer = ingest.build_query(nmr, topics.BUILTIN["cancer_resistance"])
    assert "Heterocephalus glaber" in aging and "longevity" in aging
    assert "Heterocephalus glaber" in cancer and "neoplas*" in cancer
    assert aging != cancer  # the same species, two different corpora
    # binomials, never bare ambiguous common names
    assert "quahog" not in ingest.build_query(config.SPECIES["ocean_quahog"], topics.BUILTIN["aging"]).lower()
    bats = config.SPECIES["bats"].query
    assert "Chiroptera[MeSH Terms]" in bats and '"bats"' not in bats  # "bats" maps to BAT


def test_a_species_in_two_topics_is_queried_once_per_topic():
    assert "naked_mole_rat" in topics.BUILTIN["aging"].species
    assert "naked_mole_rat" in topics.BUILTIN["hypoxia"].species
    pairs = topics.pairs(["aging", "hypoxia"])
    assert ("aging", "naked_mole_rat") in pairs and ("hypoxia", "naked_mole_rat") in pairs
    # species_for de-duplicates, pairs do not
    assert topics.species_for(["aging", "hypoxia"]).count("naked_mole_rat") == 1


def test_narrowing_applies_to_one_species_only():
    regen = topics.BUILTIN["regeneration"]
    zf = ingest.build_query(config.SPECIES["zebrafish"], regen)
    ax = ingest.build_query(config.SPECIES["axolotl"], regen)
    assert "regenerat*[Title]" in zf and "regenerat*[Title]" not in ax


def test_lineage_rank_of_a_mixed_run_is_the_coarsest(conn):
    """Combining topics must never report MORE independent lineages than one alone."""
    assert topics.lineage_rank_for(["aging"], conn) == "class"
    coarse = topics.custom_topic(
        key="phylum_topic", name="n", question="q", terms="x[Title/Abstract]",
        species=["hydra"], mechanisms=["stem_cells"], lineage_rank="phylum",
    )
    db.save_custom_topic(conn, coarse.key, topics.to_json(coarse))
    assert topics.lineage_rank_for(["phylum_topic"], conn) == "phylum"
    assert topics.lineage_rank_for(["aging", "phylum_topic"], conn) == "phylum"  # coarsest wins
    # and the coarser rank really does collapse lineages
    assert graph._lineage("rockfish", "class") != graph._lineage("greenland_shark", "class")
    assert graph._lineage("rockfish", "phylum") == graph._lineage("greenland_shark", "phylum")


def test_resolve_falls_back_to_enabled_then_default(conn):
    assert topics.resolve(None, conn) == ["aging"]  # seeded by the fixture via doc_topic
    db.set_enabled_topics(conn, ["hypoxia", "hibernation"])
    assert topics.resolve(None, conn) == ["hypoxia", "hibernation"]
    assert topics.resolve(["aging"], conn) == ["aging"]  # an explicit request wins
    assert topics.resolve(["aging", "aging"], conn) == ["aging"]  # de-duplicated
    with pytest.raises(topics.TopicError):
        topics.resolve(["nope"], conn)


def test_enabled_topics_survive_a_reopen(db_file):
    c = db.connect(db_file)
    db.set_enabled_topics(c, ["regeneration"])
    c.close()
    c2 = db.connect(db_file)
    assert db.enabled_topics(c2) == ["regeneration"]
    c2.close()


def test_a_pre_topics_database_is_migrated_to_aging(tmp_path):
    """An existing install must keep its corpus, its cards and its ingest state."""
    path = tmp_path / "legacy.db"
    c = db.connect(path)
    # simulate the pre-topics state: docs and doc_species, no doc_topic rows
    c.execute("DELETE FROM doc_topic")
    c.execute("DELETE FROM settings")
    c.execute("DELETE FROM ingest_state")
    db.upsert_doc(c, {"pmid": "9000001", "title": "t", "abstract": "a" * 40, "retrieved_at": "x"}, "naked_mole_rat")
    c.execute("DELETE FROM doc_topic")
    c.commit()
    c.close()

    c2 = db.connect(path)  # the migration runs here
    assert db.count_docs_by_topic(c2) == {"aging": 1}
    assert db.enabled_topics(c2) == ["aging"]
    assert ("aging", "naked_mole_rat") in db.ingested_pairs(c2)  # not re-downloaded
    assert db.get_docs(c2, topic_keys=["aging"])[0]["pmid"] == "9000001"
    c2.close()


def test_custom_topic_roundtrip_and_validation(conn):
    t = topics.custom_topic(
        key="venom_analgesia", name="Venom-derived painkillers",
        question="Which venom peptides block pain without opioids?",
        terms='(venom[Title/Abstract] OR analgesi*[Title/Abstract])',
        species=["bats"], mechanisms=["ion_channel_arrest", "neuroprotection"],
    )
    assert t.builtin is False and t.status == "beta" and t.trait_source is None
    blob = topics.to_json(t)
    assert topics.from_json(blob) == t

    db.save_custom_topic(conn, t.key, blob)
    registry = topics.all_topics(conn)
    assert registry["venom_analgesia"].name == t.name
    assert topics.resolve(["venom_analgesia"], conn) == ["venom_analgesia"]
    assert topics.get("venom_analgesia", conn).terms == t.terms
    assert db.delete_custom_topic(conn, "venom_analgesia") is True
    assert "venom_analgesia" not in topics.all_topics(conn)


def test_custom_topic_rejects_bad_input():
    bad = [
        {"key": "Aging"},                      # uppercase
        {"key": "a"},                          # too short
        {"key": "aging"},                      # collides with a built-in
        {"key": "ok_key", "name": ""},         # no name
        {"key": "ok_key", "terms": ""},        # no terms
        {"key": "ok_key", "species": []},      # no species
        {"key": "ok_key", "lineage_rank": "order"},  # unknown rank
    ]
    for override in bad:
        kwargs = dict(
            key="ok_key", name="n", question="q", terms="x[Title/Abstract]",
            species=["hydra"], mechanisms=["stem_cells"],
        )
        kwargs.update(override)
        with pytest.raises(topics.TopicError):
            topics.custom_topic(**kwargs)
    with pytest.raises(topics.TopicError):
        topics.from_json(json.dumps({"key": "ok_key", "name": "n"}))  # missing fields


def test_a_malformed_stored_topic_does_not_break_the_registry(conn):
    db.save_custom_topic(conn, "broken", '{"key": "broken"}')
    registry = topics.all_topics(conn)
    assert "broken" not in registry and "aging" in registry


def test_picker_rendering_and_selection():
    registry = topics.BUILTIN
    text = topics.render_picker(registry, enabled=["aging"], counts={"aging": 654})
    assert "1. Aging & longevity" in text and "654 abstracts" in text
    assert "[x] 1." in text and "[ ] 2." in text  # enabled is marked
    assert "beta lexicon" in text  # the four new topics are honest about it
    keys = list(registry)
    assert topics.parse_selection("1", registry) == [keys[0]]
    assert topics.parse_selection("1,3", registry) == [keys[0], keys[2]]
    assert topics.parse_selection(" 2 4 ", registry) == [keys[1], keys[3]]
    assert topics.parse_selection("all", registry) == keys
    assert topics.parse_selection("regeneration", registry) == ["regeneration"]
    assert topics.parse_selection("1,1", registry) == [keys[0]]
    for bad in ("", "0", "99", "nope", "   "):
        with pytest.raises(topics.TopicError):
            topics.parse_selection(bad, registry)


def test_topics_cli_is_wired():
    from cora.cli import build_parser

    p = build_parser()
    a = p.parse_args(["topics"])
    assert a.cmd == "topics" and a.set is None and not a.add
    assert p.parse_args(["topics", "--set", "aging", "hypoxia"]).set == ["aging", "hypoxia"]
    assert p.parse_args(["topics", "--remove", "mine"]).remove == ["mine"]
    assert p.parse_args(["topics", "--export", "aging"]).export == "aging"
    assert p.parse_args(["topics", "-i"]).interactive is True


def test_cards_from_before_topics_are_labelled_aging(tmp_path):
    """An unlabelled card would otherwise show under every topic's ledger."""
    import json as _json

    from cora import ledger

    path = tmp_path / "legacy_cards.db"
    c = db.connect(path)
    card = {
        "id": "old1", "created_at": "2026-10-01T00:00:00+00:00", "query": "telomeres",
        "species_scope": ["naked_mole_rat"],
        "draft": {"pattern": "An old card", "evidence": [], "objection": "-",
                  "human_lever": {}, "desk_check": {"step": "-"}, "species_support": []},
        "gate": {"n_items": 0, "n_passed": 0, "n_failed": 0, "failed": [], "fabrication_rate": 0.0, "groundedness": 0.0},
        "evidence_band": {"n_verified_quotes": 0, "n_pmids": 0, "n_species": 0, "label": "-"},
        "why_seeing_this": [], "flags": [], "dedupe_key": "k",
    }  # note: no "topics" key, as written before topics existed
    c.execute(
        """INSERT INTO ledger (id, created_at, topics, query, card_json, dedupe_key, duplicate_of,
                               state, groundedness, n_verified, n_species)
           VALUES ('old1', '2026-10-01T00:00:00+00:00', NULL, 'telomeres', ?, 'k', NULL, 'gated', 0.0, 0, 0)""",
        (_json.dumps(card),),
    )
    c.commit()
    c.close()

    c2 = db.connect(path)  # the migration runs here
    rows = ledger.list_cards(c2)
    assert [r["card"].id for r in rows] == ["old1"] and rows[0]["card"].topics == ["aging"]
    assert [r["card"].id for r in ledger.list_cards(c2, topic_keys=["aging"])] == ["old1"]
    assert ledger.list_cards(c2, topic_keys=["hibernation"]) == []  # no longer shown everywhere
    c2.close()


def test_a_custom_topic_that_finds_nothing_is_not_stored_silently(tmp_path, monkeypatch, capsys):
    """Without a terminal to ask at, a topic whose species return no abstracts must not be
    stored: it would look like it worked and then return no cards."""
    import pytest as _pytest

    from cora import cli, ingest

    spec = {
        "key": "empty_topic", "name": "Empty", "question": "q?",
        "terms": "(zzzznothing[Title/Abstract])",
        "species": ["hydra"], "mechanisms": ["stem_cells"],
    }
    f = tmp_path / "t.json"
    f.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(ingest, "esearch", lambda term, retmax=1000: [])
    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    conn = db.connect(":memory:")

    args = cli.build_parser().parse_args(["topics", "--add", "--file", str(f)])
    with _pytest.raises(SystemExit) as e:
        cli._add_topic(conn, args)
    assert "--force" in str(e.value)
    assert "empty_topic" not in topics.all_topics(conn)

    forced = cli.build_parser().parse_args(["topics", "--add", "--file", str(f), "--force"])
    cli._add_topic(conn, forced)
    assert "empty_topic" in topics.all_topics(conn)


def test_first_run_picker_paths(conn, monkeypatch, capsys):
    """The question `cora setup` asks on a fresh install, and both ways it can go wrong."""
    import builtins

    from cora import cli

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: False, raising=False)
    assert cli._ask_topics(conn) == ["aging"]  # no terminal: default, and say so
    assert "not a terminal" in capsys.readouterr().out

    monkeypatch.setattr(cli.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(builtins, "input", lambda *a: "2,4")
    assert cli._ask_topics(conn) == ["regeneration", "hypoxia"]

    answers = iter(["", "99", "nonsense"])
    monkeypatch.setattr(builtins, "input", lambda *a: next(answers))
    assert cli._ask_topics(conn) == ["aging"]  # three bad answers: fall back, do not loop
    out = capsys.readouterr().out
    assert "is not on the list (1-5)" in out and "no selection" in out

    def interrupted(*a):
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", interrupted)
    assert cli._ask_topics(conn) == ["aging"]  # ctrl-c at the prompt is not a crash


def test_a_shared_topic_file_is_validated_against_the_registries():
    """A topic arriving as JSON must fail here, not as a KeyError inside `cora species`."""
    base = dict(key="ok_key", name="n", question="q", terms="x[Title/Abstract]",
                species=["bats"], mechanisms=["telomere"])
    topics.custom_topic(**base)  # the good case

    with pytest.raises(topics.TopicError) as e:
        topics.custom_topic(**dict(base, species=["bats", "platypuss"]))
    assert "platypuss" in str(e.value) and "Known keys" in str(e.value)

    with pytest.raises(topics.TopicError) as e:
        topics.custom_topic(**dict(base, mechanisms=["telomere", "warp_drive"]))
    assert "warp_drive" in str(e.value)

    # an empty vocabulary is not "every mechanism"
    with pytest.raises(topics.TopicError):
        topics.custom_topic(**dict(base, mechanisms=[]))
    with pytest.raises(topics.TopicError):
        topics.from_json(json.dumps(dict(base, mechanisms=[], lineage_rank="class", note="")))


def test_an_empty_mechanism_list_means_none_not_all():
    from cora import graph

    ex = graph.LexiconExtractor()
    doc = {"pmid": "1", "species": ["hydra"], "pub_types": ["Journal Article"],
           "abstract": "Telomere length is associated with lifespan and stem cells are involved."}
    assert ex.extract(doc, []) == []                      # explicit empty vocabulary
    assert {f.mechanism for f in ex.extract(doc, None)}   # None means the whole vocabulary
    assert {f.mechanism for f in ex.extract(doc, ["telomere"])} == {"telomere"}
    assert graph.mechanisms_in_text("telomere length", []) == []
    assert graph.mechanisms_in_text("telomere length", None) == ["telomere"]


def test_removing_a_custom_topic_releases_links_but_keeps_abstracts(conn):
    """A card citing one of those abstracts must keep working: the gate checks the quote
    against the stored text."""
    t = topics.custom_topic(key="mine", name="Mine", question="q?", terms="x[Title/Abstract]",
                            species=["hydra"], mechanisms=["stem_cells"])
    db.save_custom_topic(conn, t.key, topics.to_json(t))
    db.upsert_doc(conn, {"pmid": "7777", "title": "t", "abstract": "a" * 60, "retrieved_at": "x"},
                  "hydra", topic_key="mine")
    db.record_ingest(conn, "mine", "hydra", "q", 1, 1)
    conn.commit()
    assert db.count_docs_by_topic(conn)["mine"] == 1 and ("mine", "hydra") in db.ingested_pairs(conn)

    released = db.forget_topic(conn, "mine")
    assert released == 1
    assert "mine" not in db.count_docs_by_topic(conn)
    assert ("mine", "hydra") not in db.ingested_pairs(conn)
    assert db.docs_by_pmid(conn, ["7777"])["7777"]["abstract"]  # the abstract is still there


def test_editing_a_topic_refetches_only_the_pairs_whose_search_changed(monkeypatch, tmp_path, capsys):
    """Run through the real command. Adding a species changes no existing search."""
    from cora import cli, ingest

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "cora.db")
    monkeypatch.setattr(ingest, "esearch", lambda term, retmax=0: ["1"])

    def add(terms, species):
        t = topics.custom_topic(key="mine", name="Mine", question="q?", terms=terms,
                                species=species, mechanisms=["stem_cells"])
        f = tmp_path / "t.json"; f.write_text(topics.to_json(t))
        monkeypatch.setattr("sys.argv", ["cora", "topics", "--add", "--file", str(f)])
        cli.main()
        return capsys.readouterr().out
    add("narrow[Title/Abstract]", ["hydra"])
    conn = db.connect(tmp_path / "cora.db")
    t = topics.all_topics(conn)["mine"]
    db.record_ingest(conn, "mine", "hydra", ingest.build_query(config.SPECIES["hydra"], t), 40, 40)
    assert "will be fetched again" not in add("narrow[Title/Abstract]", ["hydra", "axolotl"])
    pairs = [("mine", "hydra"), ("mine", "axolotl")]
    assert ingest.changed_terms(conn, pairs) == []
    assert "1 topic/species pair(s) will be fetched again" in add("wide[Title/Abstract]", ["hydra", "axolotl"])
    assert ingest.changed_terms(conn, pairs) == [("mine", "hydra")]


def test_scoped_species_counts_stay_inside_the_panel(conn):
    """A paper two topics both found carries both their species links."""
    shared = {"pmid": "7778", "title": "t", "abstract": "a" * 60, "retrieved_at": "x"}
    db.upsert_doc(conn, shared, "naked_mole_rat", topic_key="aging")
    db.upsert_doc(conn, shared, "elephant", topic_key="cancer_resistance")
    conn.commit()
    aging = db.count_docs_by_species(conn, ["aging"])
    assert "elephant" not in aging and aging["naked_mole_rat"] >= 1
    cancer = db.count_docs_by_species(conn, ["cancer_resistance"])
    assert cancer == {"naked_mole_rat": 1, "elephant": 1}  # both ARE in that panel


def test_a_full_ingest_replaces_the_stored_count_and_a_recheck_adds(conn):
    db.record_ingest(conn, "aging", "hydra", "q", 100, 100)
    db.record_ingest(conn, "aging", "hydra", "q", 100, 100)  # e.g. `cora setup --refresh`
    row = conn.execute("SELECT n_pmids, stored FROM ingest_state WHERE species_key='hydra'").fetchone()
    assert (row["n_pmids"], row["stored"]) == (100, 100)
    db.record_ingest(conn, "aging", "hydra", "q", 103, 3, accumulate=True)  # a re-check
    row = conn.execute("SELECT n_pmids, stored FROM ingest_state WHERE species_key='hydra'").fetchone()
    assert (row["n_pmids"], row["stored"]) == (103, 103)
