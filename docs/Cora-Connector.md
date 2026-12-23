# Cora — the connector (v1)

*Written when the connector was built, 2026-12-20. The red-team report
(`docs/Cora-Red-Team.md`) still wins on any conflict.*

## Why

Cora had been built for four months and used for none of them. The binding constraint was
never a missing feature: drafting a card needs a model, a model needs an API key, and the
key never arrived. Meanwhile the whole design rests on one real user using it weekly.

A connector removes the key from the path. Through MCP, the assistant the user already pays
for does the drafting on their existing plan, and Cora keeps the parts that must not be
delegated to the thing being checked.

It also fixes a second problem nobody had named: a cloud container gets wiped, and with it
the ledger, the feedback and the usage metrics. The connector runs on the user's own
machine against their own `data/cora.db`, so their cards survive.

## The split

| Who | Does what |
|---|---|
| The user's AI | Reads abstracts, writes the pattern, the objection, the desk check |
| Cora | Decides what survives: the citation gate, the status, the evidence band, the species support, the convergence numbers |
| The user | The independent check — the one verdict neither model may give |

The rule is unchanged from the CLI: **nothing a model asserts is believed**. The connector
only widens *which* model drafts.

## What a caller cannot do

Tested in `tests/test_connect.py` and, over a real stdio connection, in
`tests/test_mcp_server.py`:

- **Cite a paper Cora does not hold.** The PMID must be in the local corpus.
- **Paraphrase, stitch two sentences, alter a word, or strip a hedge.** The quote must be an
  exact substring of the stored abstract after whitespace normalisation. Whitespace is
  normalised deliberately, so a quote that survived line wrapping still matches; running the
  words together does not.
- **Claim a species.** Species support is read from the corpus for each cited PMID.
- **Pad the card.** The same quote submitted twice is one piece of evidence; repeating it
  would otherwise buy an evidence band the card has not earned and clear the two-quote
  steering rule on a single sentence. Field sizes are bounded, and the human-lever note
  ("animal data only - no human application") is Cora's line, not the model's.
- **Set a card's status, band or groundedness.** All computed from what survived.
- **Pad the card.** The same quote twice is one piece of evidence, in any casing, and an
  overlapping span of a sentence already cited is not a second piece either.

A caller that tries anyway gets the card back with the offending citation deleted, the
reason in plain words, and a `next_step_for_you` telling it to re-read the abstract — and to
say so to the user, because Cora counted it.

## What it does NOT check

**Meaning.** The strength check without a judge is lexical: it asks whether each strong word
appears anywhere in the union of the quotes, with no relation to the claim. A caller that
cites one unrelated quote containing "confirms" passes it. Reproduced on the real corpus
during review — *"Hyaluronan confirms cancer resistance in the naked mole-rat"* went from
`overclaim` to `gated` purely by adding an unrelated naked mole-rat sentence that happens to
contain the word.

This cannot be fixed without a second model, which is the thing the connector exists to do
without. So Cora does not pretend: the card is flagged `strong language … with no semantic
check`, and the human verdict is what that flag is waiting for. `cora ask` with credentials
is still the path with a real independent judge.

## Two things this design had to get right

**A relayed verdict is labelled, not forbidden.** The connector's `human_check` lets the
assistant record the person's verdict, which is convenient and also, strictly, a model
assertion — the one thing Cora never takes on trust. Forbidding it would push the check out
of the conversation, where it would simply not happen; so Cora records *how* the verdict
arrived (`via`: `cli` or `connector`), says so on the card, and warns on export when the
only check was relayed. Every verdict is kept, so a later `cora check` at a terminal
overrides without erasing.

**The independent check cannot be the same model.** A connector has no second model to judge
the pattern, and asking the drafting model to grade its own work is worth nothing. So a
connector card is flagged `awaiting independent human check`, `export_card` warns while that
flag stands, and `human_check` (or `cora check <id> <supported> <strength>`) records the
person's verdict. A "no" or a "stronger" demotes the card.

One card never gets that flag: an `ungrounded` one, whose every citation the gate deleted.
It has no quotes, so there is nothing for a reader to read, and a recorded `passed` on a
card that cites nothing would be exactly the false assurance the check exists to prevent.
`human_check` refuses it on all three paths, the review queue never offers it, and the
export says no independent check is *possible* rather than falling silent. `ungrounded` is
already the strongest thing that can be said about such a card.

**A retry must not flatter the fabrication rate.** When the gate rejects a quote, the caller
fixes it and resubmits — so counting every submission would make the rate *improve* the more
often the gate had to catch something.

The first answer was to count only the first submission per query. Review killed it: the
query is a caller-supplied string, so the caller chose which of its submissions counted —
and a call that failed validation and stored nothing still burned the slot, so every real
submission after it was logged as a retry. A rate the measured party controls measures
nothing.

So the headline is every attempt. The retry split is still recorded (`source` on
`gate_log`, `gate.by_source` in metrics) because it is genuinely interesting and impossible
to reconstruct later, and `fabrication_rate_first_attempts` is derived from it — but it is
labelled indicative, and it is not the headline.

## Shape

`cora/connect.py` holds every rule and has **no MCP dependency**, so the rules are tested
without a server. `cora/mcp_server.py` is a thin adapter that declares the tools and hands
arguments over; the SDK is imported lazily, so `import cora` never needs it.

That split earned itself twice while being built: the MCP SDK renamed `FastMCP` to
`MCPServer` and `serverInfo` to `server_info` between versions, and both breaks landed in
the adapter and its wire test, not in the rules.

Fifteen tools: `corpus_status`, `search_corpus`, `read_paper`, `search_passages`,
`submit_card`, `list_cards`, `show_card`, `human_check`, `record_feedback`, `export_card`,
`list_topics`, `set_topics`, `convergence`, `run_recheck`, `metrics_summary`. A test
asserts the exposed set *equals* the handler set, so a handler added without being exposed
fails, and exposing one properly needs no count edited.

### Reading the papers, not just their abstracts

`read_paper` and `search_passages` exist because an abstract states a conclusion and the
methods and results say whether to believe it. A caller that can read the methods can quote
a sample size, a control, or the group where the effect did not appear - and Cora records
which section each quote came from, so the card says whether its evidence is a measurement
or a summary of one.

Two things this had to get right:

- **A trimmed passage must stay quotable.** `read_paper` trims to a budget, because a
  41,000-character paper will not fit in a conversation. If it cut mid-sentence, a quote
  copied from what it returned would fail the gate - Cora would be handing out text and
  then rejecting it. So trims land on sentence and paragraph boundaries, and the budget is
  allowed to run one sentence over rather than cut one short. A test copies the edges of
  every trimmed section back through the gate.
- **The budget is a ceiling, not a target.** The first version applied a 600-character
  minimum per snippet *after* the budget was spent; on a 57-section paper that returned
  31,000 characters against a 6,000-character request. Sections that no longer fit are now
  reported as omitted, and the counts reconcile: returned + omitted = the paper's sections.

## Checked, beyond the tests

- An adversarial pass on the real 662-abstract aging corpus: paraphrase, stitched halves,
  one swapped word, a stripped hedge, real text under the wrong PMID and an invented PMID
  were all rejected; a verbatim quote passed.
- Eight connector writers in parallel against one database: all eight cards and all eight
  human checks stored, no lock errors. Each tool call takes its own short-lived connection.
- Driven end to end as a real MCP client over stdio, which is the only way the two SDK
  renames would have been caught before a user hit them.

## What this does not do

- **No drafting quality guarantee.** Different assistants will write different cards. The
  gate is identical for all of them; the prose is not.
- **Only what passes through Cora is checked.** An assistant can still say unchecked things
  in chat. The stored card is the copy to trust, not the conversation.
- **No autonomy.** The connector acts when called. The weekly re-check still needs no model
  and can run from cron; drafting overnight would still need a key.
- **The review page exists now** (`/review`, or `cora review` in a terminal): each quote is
  highlighted inside its own abstract so the context is visible, with the paper's type,
  flags and age beside it. See the note below on why the highlight is tied to the gate.

## The review page

The gate proves a quote's words are in the paper. It cannot tell whether they mean what the
card implies, and a sentence lifted out of its paragraph can be word-perfect and still
misleading - the first card built while testing this page claimed DNA repair underlies
extreme lifespan, quoting a sentence whose *next* sentence said measurements "have not
substantiated such a relationship". Only a reader sees that.

So the page shows each quote **inside its own text** - the abstract it came from, or, for a
full-text quote, the paragraphs around it in its own section, with the section named and
the paper's own abstract alongside - plus what changes a quote's worth: review versus
primary study, retraction and erratum flags, the paper's age, whether the quote came from
the title, and what the gate deleted before the card was shown. A quote taken from the
abstract of a paper whose full text Cora *does* hold is marked as such, so the reader can
see that reading further was a choice rather than a limit.

**The highlight is tied to the gate, not to a second search.** The gate compares text that
has been NFKC-normalised, punctuation-folded, whitespace-collapsed and casefolded, so a
quote rarely appears literally in the stored abstract. `review.locate` maps the match back
to real offsets, *verifies* the mapping, and refuses rather than guess: per-character
normalisation cannot always reproduce NFKC over a whole string (combining marks compose
across characters), and a wrong highlight would be worse than none - it would show the
reader something Cora never checked. Where it cannot be placed, the whole abstract is shown
with a note. Measured on the real 662-abstract corpus: 1,730 of 1,730 quotes highlighted
exactly, none wrong.

**The page builds no JavaScript out of values.** An HTML attribute is decoded *before* its
body is parsed as JavaScript, so entity-escaping a quote inside `onclick="..."` protects
nothing. The page carries no inline handler at all: one delegated click listener reads
`data-` attributes, and a test fails the build if an `on*=` attribute reappears.

**A card with nothing to judge is not offered.** Where one is reached by name
(`/review?card=<id>`, or `cora review <id>`), the page names it *a claim Cora could not
check*, says why, and shows no verdict buttons — rather than putting two questions under an
empty evidence section.

## Standing rule

Unchanged: **no new spec until the previous phase has been used.** The connector exists to
make that use possible, not to add to what is waiting to be used.
