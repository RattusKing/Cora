# Cora

[![tests](https://github.com/RattusKing/Cora/actions/workflows/tests.yml/badge.svg)](https://github.com/RattusKing/Cora/actions/workflows/tests.yml)

**A citation-gated hypothesis-card tool for comparative biology and human medicine.**
*Use it from the command line, from a web page, or as a connector inside the AI assistant
you already have — the citation gate is the same in all three.*

**Early release.** The aging topic is ready and the other four are beta. Its author is its
first user, so expect rough edges, and please open an issue for anything Cora gets wrong.

Cora points at one research question at a time — a **topic** — and drafts one *hypothesis
card* at a time from real papers about the animals that solved it, then checks the card
twice before it can be believed:

1. **Every quote goes through a mechanical citation gate.** The PMID must exist in the local
   corpus and the quote must be an exact (normalized) substring of what Cora holds of that
   paper — its abstract, and its **full text** where PubMed Central serves it (about half
   the corpus). Whatever fails is deleted *and counted*. Each surviving quote is stamped
   with the section it was found in, by the gate, not by the model: a sentence from the
   methods is a measurement, the same words in a discussion are a comment on someone
   else's measurement, and the card says which it is.
2. **The pattern line goes through a strength check.** Strong or causal words that none of
   the verified quotes use are flagged mechanically, then an independent judge on a
   *different model* than the drafter decides whether the pattern is supported and whether
   it claims more than its sources. "Stronger" fails.

The card's evidence band, species support, groundedness and status are computed by Cora
from what survived, never asserted by the model. Cora is a personal discovery copilot
first: the design trail in `docs/` explains why it starts small, and what it is meant to grow into.

## Topics

A topic is the question Cora is pointed at: its PubMed search terms, its species panel, its
mechanism vocabulary, and the lineage rank used for convergence. You pick one or more on
first run, change them any time with `cora topics`, and add your own.

| Topic | Species | Question |
|---|---|---|
| `aging` — Aging & longevity **(ready)** | naked mole-rat, ocean quahog, rockfish, bowhead whale, Greenland shark, hydra, *Turritopsis*, killifish | Which mechanisms let some animals live far longer than their body size predicts? |
| `regeneration` — Regeneration & wound repair | axolotl, newt, zebrafish, planarian, spiny mouse, hydra, *Hofstenia*, deer antler | How do animals regrow tissue without scarring? |
| `cancer_resistance` — Cancer resistance | naked mole-rat, blind mole-rat, elephant, bowhead whale, bats | Why do some large or long-lived animals almost never get cancer (Peto's paradox)? |
| `hypoxia` — Low-oxygen tolerance | naked mole-rat, painted turtle, red-eared slider, crucian carp, Weddell seal, bar-headed goose, epaulette shark | How do animals survive hours to months without oxygen? |
| `hibernation` — Hibernation & metabolism | 13-lined and arctic ground squirrel, bear, dwarf lemur, bats, wood frog | How do hibernators drop their metabolism for months without losing muscle or bone? |

Only `aging` is marked **ready**: its mechanism lexicon has been checked against hundreds of
real abstracts. The other four are labelled **beta** until the same check is done, and
`cora topics` says so. A species can belong to several topics; the same paper is stored once
and linked to each topic that found it, and every count is per topic.

```bash
cora topics                      # what exists, what is enabled, what is ingested
cora topics --set 1 3            # enable topics by number (or by key)
cora topics --add                # add your own topic; checks each species against PubMed first
cora topics --export aging > aging.json     # share or edit a topic as JSON
cora setup                       # fetch whatever the enabled topics still need
```

**Adding your own topic.** `cora topics --add` asks for a key, a name, a one-line question,
species keys, mechanism keys and the PubMed terms, then runs one search per species and
prints the hit count *before* storing anything — a zero usually means a misspelled binomial.
Custom topics live in your database and export as JSON. The scope is animal traits → human
health; Cora is not a tool for making anything more dangerous.

## Status

| Piece | State |
|---|---|
| Design trail (`docs/`) | Feasibility study, architecture, Phase 1–4 specs, a four-angle red-team whose corrections are folded into every spec (marked `[RT]`), `Cora-Topics.md` for the topic-pack design and `Cora-Connector.md` for the connector |
| P0.5 build | Done and merged: ingest, mechanical gate, cards, ledger, metrics, CLI, web UI, eval harness |
| Phase 1, first item | Done and merged: the pattern-line gate (mechanical check + independent judge + one rewrite) and `cora label` |
| Weekly re-check | Done: `cora recheck` fetches only new abstracts, flags retracted or corrected sources that live cards cite, and reports what changed per card. No model calls |
| Full panel + AnAge | Done: all eight aging species are that topic's panel; `cora anage` loads the AnAge table (4,645 species) and `cora species` shows each panel species' maximum longevity with its data quality, sample size and specimen origin, body mass, and a naive longevity quotient. AnAge covers lifespan only, so it backs the `aging` topic; the other topics have no trait table yet and say so |
| Topic packs | Done: five built-in topics (aging, regeneration, cancer resistance, low-oxygen tolerance, hibernation) plus custom topics. One PubMed query per (topic, species) pair; abstracts, cards, findings and convergence are all scoped to the topics you enable; `cora topics` picks them; a pre-topics database is migrated to `aging` without re-downloading anything |
| Graph-lite convergence | Done: `cora graph build` turns every abstract into gate-verified **findings** (species × mechanism × tier × direction, verbatim quote, primary vs review); `cora graph converge` reports them. Breadth across lineages is kept but is **no longer the headline** — see the row below |
| Comparator panels | Done: every topic carries **comparator species** — animals *without* the trait, asked the same question (aging → mouse, rat, fruit fly). The reason this exists: running Cora's own pipeline over ordinary-lifespan species showed that **14 of 18 mechanisms appear in every one of them**, so breadth across a panel says more about what biologists study than about what makes an animal unusual — which is why the lineage permutation test returned p ≈ 0.5 for everything. `cora graph converge` now leads with **enrichment**: the rate in the panel against the rate in the comparators, Fisher's exact test, Benjamini-Hochberg adjusted across the topic's whole vocabulary. Comparator papers are **counted, never quotable** — they cannot reach retrieval, cannot support a mechanism, and cannot be cited by a card |
| Connector (MCP) | Done: `cora connect` exposes Cora as an MCP server, so the assistant you already pay for drafts the cards and Cora still decides what survives. 15 tools, including `read_paper` and `search_passages` so the caller can read the methods and results rather than only the abstract; runs on your machine against your own database. Every connector card is flagged until *you* record an independent verdict (`cora check`), because the drafting model cannot grade its own work. Retried submissions are counted separately so a rejected citation cannot flatter the fabrication rate. Design note: `docs/Cora-Connector.md` |
| Review page | Done: `/review` in the web UI and `cora review` in the terminal. Each quote is highlighted **inside its own abstract**, with the paper's type, retraction flags, age and what the gate deleted. The highlight is tied to the citation gate itself, so it marks exactly what Cora verified or nothing at all — never a guessed span. Verdicts recorded here are the user's own |
| Full text (PMC) | Done: `cora fulltext` fetches the body of every paper PubMed Central serves and stores it by section. On the aging corpus that is **360 of 669 papers (54%), 14.8M characters across 6,102 sections** — about 25× the text of an abstract per paper. The gate reads it, so a card can quote a sample size or a control instead of a conclusion, and `quote_not_in_paper` is only ever said of a paper whose body Cora actually holds. `read_paper` and `search_passages` let a connector caller read the methods and search inside the papers. Full text is stored **locally only**: most of these papers carry no open licence |
| Tests | 494 passing on Python 3.10–3.13; no network, no credentials. GitHub Actions runs them on every pull request and every push to `main` |
| One-command setup | `cora setup` picks topics on first run, then runs PubMed ingest, AnAge, graph build and a canary check, reports each step, and is safe to re-run. Re-run: about 1 second |
| Real-data checks | Clean installs against live PubMed, 31 December 2026 and 1 January 2027, comparators included. **Aging**, installed from GitHub the way a stranger would: 670 panel abstracts (1,817 with comparators), 4,070 findings, **0 dropped by the gate**, canaries 95 of 95 known-bad caught and 20 of 20 known-good passed, setup in 75 seconds. **The four beta topics**: 9,828 abstracts (6,119 in the panels), 43,683 findings, 0 dropped, canaries 93 of 93 and 20 of 20; about 30 seconds for hibernation and 6 minutes for the other three together. A re-run takes about 1 second. What the comparison shows is under [What the comparison found](#what-the-comparison-found). AnAge 4,645 rows. Mock cards gate cleanly in every topic |
| Lexicon review (the new topics) | Sampling real findings for all 19 new mechanism keys found two defects, both fixed: (1) a negation in **one clause** marked the whole sentence negative — "AMPK increased in adipose tissue, *but* not in liver" was recorded as a negative result for adipose tissue; tier and direction are now read from the clauses that name the mechanism, which cut mixed-sentence negatives from 45% to 27% of all negatives, the remainder being genuine; (2) a bare "nitrogen balance" pattern matched brain glutamine metabolism, not muscle sparing. The four new lexicons stay **beta** until they have been used |
| Independent review | A second pass over the diff found 11 further defects, all fixed and tested: a `graph build` whose scope was empty wiped every finding; the clause rule could turn a reported null into positive support ("driven by enhanced DNA repair, *but* … did not differ"); a topic loaded from JSON was never checked against the species and mechanism registries; an empty mechanism list meant *every* mechanism; two display paths ignored the enabled topics; `ledger --topic` applied its limit before the filter; scoped counts reported species outside the panel; an edited topic never re-fetched; `--remove a b` deleted `a` before failing on `b`; `setup --topic` silently changed the remembered default; and `ingest_state.stored` doubled on `--refresh` |
| Connector, end to end | 1 January 2027, on that fresh install: an AI assistant connected over MCP, searched the corpus and submitted one card with four real quotes and one invented on purpose. The gate verified the four and deleted the fifth, and the card was left flagged for a human check. Started from an unrelated folder, the way an app starts it, the connector read the same database (670 abstracts); before this fix it opened a new, empty one there |
| **Not yet verified** | **`cora ask` with an API key.** The built-in drafter, the second-model judge and the rewrite have never been run against the API; they follow the documented structured-output call shape and fail with a clear message when credentials are missing. **The connector inside the Claude desktop app** has not been tried either: the test above spoke the same protocol from a script |

**What's next**, in order, per `docs/Cora-Red-Team.md` §5. Everything on the v0.3 build list
through graph-lite now exists, plus topics; what remains needs either a model key or use.
With a key: run real cards, run `cora graph build --model` so findings come from a model
extractor instead of the lexicon, and label the eval pairs. Then: use the new topics enough
to promote their lexicons out of beta, a species tree (TimeTree) to replace the taxonomic-rank
lineage proxy with phylogenetic weighting, and cross-topic convergence — a mechanism that
recurs in *both* hibernators and anoxia-tolerant animals is a signal Cora does not yet
compute (`docs/Cora-Topics.md` explains why not). The standing rule: **no new spec until the
previous phase has been used.**

## Quickstart

```bash
git clone https://github.com/RattusKing/Cora
cd Cora
pip install -e ".[dev]"          # on a restricted network add --no-build-isolation
cora setup                       # everything a fresh install needs, in one step; safe to re-run
```

The first `cora setup` downloads the papers and takes about a minute and a half. After that
it takes about a second.

That's the whole install. Then:

```bash
cora connect                     # use Cora from your own AI assistant - no API key (see below)
cora ask "DNA repair and extreme lifespan"          # needs model credentials (see below)
cora ask "DNA repair and extreme lifespan" --mock   # no credentials: deterministic drafter + judge
cora serve                       # web UI at http://127.0.0.1:8000
```

## Use it from your own assistant (no API key)

Drafting a card needs a model, and a model needs credentials. `cora connect` turns that
around: Cora becomes an **MCP connector**, your own assistant does the drafting on the plan
you already pay for, and Cora keeps the parts that must not be delegated to the thing being
checked — the citation gate, the status, the evidence band, the species support.

It runs on your machine against your own `data/cora.db`, so your cards persist.

```bash
pip install -e ".[dev]"   # the connector's SDK is included; `.[mcp]` installs just it
cora setup                # pick your topics and fetch the abstracts
cora fulltext             # the methods and results too, for the ~half of papers PMC serves
cora connect              # speaks MCP over stdio - your assistant starts this for you
```

Fifteen tools: `search_corpus`, `read_paper`, `search_passages`, `submit_card`,
`list_cards`, `show_card`, `human_check`, `record_feedback`, `export_card`, `list_topics`,
`set_topics`, `convergence`, `run_recheck`, `corpus_status`, `metrics_summary`.

**What your assistant cannot do**, however it is asked:

| It tries to | Cora does |
|---|---|
| Cite a paper not in the corpus | Deletes the citation, counts it |
| Paraphrase, stitch, alter a word, strip a hedge | Deletes it — the quote must be exact |
| Claim a species | Reads species from the corpus for each cited PMID |
| Set the card's status or evidence band | Computes both from what survived |
| Pad the card by repeating one quote | Counts it once, in any casing or overlap — the band must be earned |
| Claim a nearest prior paper that doesn't exist | Drops it and tells you it did |

**What it only half-does.** Causal language is checked *lexically*: Cora asks whether each
strong word ("proves", "confirms", "causes") appears anywhere in the quotes. That is word
matching, not meaning — cite one unrelated quote containing the word and the check passes.
The card is flagged `strong language … with no semantic check` when this applies, and the
CLI path (`cora ask`) remains the one with a real second model judging the claim.

**The independent check is yours**, and there is a page for doing it. A connector has no
second model, and the drafting model cannot grade its own work — so a card is flagged
`awaiting independent human check` until you read the sources and judge it:

```bash
cora serve        # then open http://127.0.0.1:8000/review
cora review       # or in the terminal: what is waiting
cora review <id>  # one card, every quote shown inside its own abstract
cora check <id> yes equal --note "read the methods; n=6"
#               supported: yes|partial|no   strength: weaker|equal|stronger
```

The review page shows **each quote highlighted inside the text it came from** — the
abstract, or the surrounding paragraphs of its own section when the quote is from the full
text — so you can see what the sentences before and after it say. That is the failure the citation gate
cannot catch: a quote can be word-perfect and still misleading. It also tells you, next to
each paper, the things that change what a quote is worth — whether it is a review rather
than a primary study, whether it has been retracted or corrected, how old it is, whether
the quote was taken from the title, which section of the paper it came from, and whether a
quote from the abstract was a choice or all the text there was — and what the gate deleted
before you saw the card.

Two questions, keyboard shortcuts `1`–`6`, `s` to skip, `Enter` to record.

`stronger` means the pattern claims more than its sources do, and demotes the card.
`export_card` warns while no verdict has been recorded.

One card is never put in front of you: an `ungrounded` one, whose every citation the gate
deleted. There are no quotes to read, so there is nothing to judge — asking anyway would
invite a verdict on nothing. Cora refuses the verdict instead, and the card stays
`ungrounded`, which already says more than any verdict could.

Your assistant can also record the verdict for you, but Cora labels it as **relayed by the
assistant** rather than typed by you — a verdict passed on by a model is still a model's
assertion, which is the one thing Cora never takes on trust. Both are kept; a later `cora
check` at a terminal is recorded as yours.

**Honest counting.** `cora metrics` reports the fabrication rate over **every** quote ever
submitted. A first-attempts-only figure sounded better and was worse: the key was a string
the caller chose, so the caller decided which of its submissions counted. It is still shown,
beside the headline and labelled as indicative, along with the per-source split
(`gate.by_source`) — but the number that cannot be gamed is the headline one.

### Wiring it up

First find the absolute path to the installed script — **this is the step that usually goes
wrong**, because activating a virtualenv in your terminal does not carry into a GUI app, and
a bare `cora` may not resolve:

```bash
which cora          # macOS / Linux, e.g. /home/you/Cora/.venv/bin/cora
where cora          # Windows, e.g. C:\Users\you\Cora\.venv\Scripts\cora.exe
```

**Claude Code:**

```bash
claude mcp add --transport stdio cora -- /absolute/path/to/cora connect
claude mcp add --transport stdio --scope user cora -- /absolute/path/to/cora connect   # all projects
claude mcp list        # check it registered
claude mcp remove cora
```

**Claude Desktop** — Settings → Developer → Edit Config, which opens
`claude_desktop_config.json` (macOS `~/Library/Application Support/Claude/`, Windows
`%APPDATA%\Claude\`, Linux `~/.config/Claude/`):

```json
{
  "mcpServers": {
    "cora": {
      "command": "/absolute/path/to/cora",
      "args": ["connect"]
    }
  }
}
```

Quit and reopen the app afterwards; on Windows escape the backslashes
(`"C:\\Users\\you\\...\\cora.exe"`). Then ask it something like *"ask Cora what it has
on DNA repair and extreme lifespan, then draft a card"*.

Cora reads the `data/` folder inside the Cora folder wherever the app starts it from, so
the connector sees the papers `cora setup` fetched without any further setting. To keep the
data somewhere else, set `CORA_DATA_DIR` for both: in your terminal before `cora setup`,
and in the app's config as `"env": {"CORA_DATA_DIR": "/absolute/path/to/folder"}` beside
`"args"` (Claude Code: `claude mcp add -e CORA_DATA_DIR=/absolute/path/to/folder ...`).

Troubleshooting: run `/absolute/path/to/cora connect` in a terminal first — it should start
and sit waiting on stdin, which is correct for a stdio server. If the app still will not
connect, its logs carry the server's stderr (macOS `~/Library/Logs/Claude/mcp*.log`,
Windows `%APPDATA%\Claude\logs`). Moving or recreating the virtualenv breaks the path.
If it connects but says Cora has no papers, ask it for Cora's corpus status: the answer
names the database file Cora is reading, and `cora setup` prints the one it filled.

Every command:

```bash
cora setup --refresh             # re-fetch everything; --skip anage graph ... to skip steps; --species to limit
cora init                        # creates data/cora.db, prints the drafter/judge config
cora ingest                      # PubMed abstracts for every (topic, species) pair of the enabled topics
cora ingest --topic regeneration # one topic only
cora ingest --species naked_mole_rat ocean_quahog rockfish   # or a subset of species
cora fulltext                    # PubMed Central full text for the stored papers, by section
cora fulltext --status           # what is stored, and what PMC has nothing for
cora fulltext --refresh          # re-fetch, including the papers PMC had nothing for last time
cora anage                       # download AnAge (HAGR) lifespan records and print the panel table
cora species                     # the panel: docs, AnAge max longevity + quality/sample/origin, body mass, naive LQ
cora canary                      # prove the gate catches known-bad citations on the real corpus
cora recheck                     # weekly: fetch only new abstracts, flag corrected sources, report what changed
cora recheck --report            # print the last report without fetching
cora graph build                 # gate-verified findings from every abstract (lexicon; --model for the model extractor)
cora graph converge              # each mechanism against the comparator animals, then its breadth across lineages
cora graph converge --min-tier association --min-lineages 3
cora graph show dna_repair       # every finding for one mechanism, per species, with its verbatim quote
cora graph converge --topic hibernation      # any command that reads the corpus takes --topic
cora ask "DNA repair and extreme lifespan"          # needs model credentials (see below)
cora ask "DNA repair and extreme lifespan" --mock   # no credentials: deterministic drafter + judge
cora ask "..." --no-judge        # mechanical pattern check only (no judge call)
cora ledger                      # ranked cards (--all includes archived)
cora show <id>                   # full evidence, what the gate dropped, the judge's rationale
cora feedback <id> accept        # accept | reject:wrong | reject:uninteresting | dig_deeper
cora export <id>                 # citation-complete paragraph  ->  "a card that left Cora"
cora metrics                     # corpus, gate, pattern-check and user metrics
cora checkin yes                 # weekly: did Cora tell you something you used?
cora serve                       # web UI at http://127.0.0.1:8000
cora connect                     # run as an MCP connector for your own assistant (no API key)
cora review                      # cards waiting for your verdict
cora review <id>                 # one card, every quote inside its own abstract
cora check <id> yes equal        # YOUR independent verdict on a card: supported, strength
cora evalset --n 150             # unlabeled verifier-gold candidates (hard negatives included)
cora label                       # blind-label them; saves after every answer; resumable
cora label --score-judge         # the judge's precision / recall / false-negative rate
```

**Model credentials.** Drafting uses the Anthropic SDK with `claude-opus-5` by default. The
pattern judge is a *different* model, `claude-sonnet-5` by default (a Sonnet drafter gets
an Opus judge; a same-model pairing is rejected). Set `ANTHROPIC_API_KEY`, or run
`ant auth login`. Without credentials, `--mock` uses a deterministic drafter and judge that
quote the first sentence of the top abstracts. That exercises the gate, ledger and UI; it
is not science.

**Configuration** (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `CORA_MODEL` | `claude-opus-5` | drafter model |
| `CORA_JUDGE_MODEL` | `claude-sonnet-5` | judge model; must differ from the drafter |
| `CORA_PATTERN_RETRIES` | `1` | rewrites allowed when the judge says "stronger" (0 = fail immediately) |
| `CORA_LLM` | unset | `mock` forces the mock drafter everywhere |
| `CORA_DATA_DIR` | `data/` in the Cora folder | where the SQLite database and XML snapshots live; the same folder wherever Cora is started from (`~/.cora` if Cora was installed as a copy rather than with `pip install -e`) |
| `NCBI_API_KEY` | unset | raises the E-utilities rate limit from 3 to 10 requests/s |
| `NCBI_EMAIL` | unset | passed to E-utilities if set; never defaulted |

**Data.** Abstracts, full text and raw XML snapshots live in `data/` and are git-ignored,
because PubMed abstracts carry no per-record reuse license.

**Full text and licensing.** Most PubMed Central articles that serve a body carry *no* open
licence — they are deposited under publisher or funder agreements, readable in PMC but all
rights reserved (on the aging corpus, 289 of 360 are open-licensed, 71 are not). So full
text is fetched to your machine and never committed or redistributed; each paper's licence
is stored and shown wherever its text is read. What leaves Cora is what always left it: a
short verified quote with its citation, now with the section it came from. `data/manifest.json` records the PMIDs, the exact
query and the download date per topic/species pair. The committed copy is the `aging`
corpus; your own `cora setup` runs extend it locally with the topics you enable. A manifest
written before topics existed is still read for `aging`, so an existing install
re-downloads nothing.
Species are queried by binomial or genus name only; common names pull the wrong organisms
("quahog" finds *Mercenaria*, "rockfish" finds striped bass). Generated eval files that
contain abstract text are git-ignored too. The AnAge table (CC BY 3.0, from
`genomics.senescence.info`) is kept locally at `data/anage/anage_data.txt`; a genus-level
panel entry such as *Sebastes* takes the longest-lived species in the genus and says so.

## What a card is

```
[id]  pattern (one line: a pattern the abstracts support, not a finding)
  quote   "verbatim span"  - PMID · section · title <- what the citation gate verifies
  against strongest objection
  vs      nearest existing paper
  band    N verified quotes · N papers · N species · full text (methods)  <- computed, ordinal
  check   pass (judge): supported=yes strength=equal   |   FAIL [stronger]: rationale
  why     which steering rule surfaced it
  flags   sparse species, too few quotes, pattern check failed, ...
  desk    one step doable at a laptop today
  next    desk_check | export_draft | share_page | none
```

- **Status** is one of `gated` (both checks passed), `ungrounded` (no quote survived),
  `overclaim` (pattern stronger than its sources, or strong language with no judge), or
  `unsupported` (the judge found the sources do not support the pattern). Only `gated`
  cards get a next action; the others stay in the ledger, ranked below, and export with a
  warning.
- **Feedback** takes a reason code. `accept` and `dig_deeper` set the state; either
  `reject` archives the card. Archived cards are hidden from the default ledger, never
  deleted.
- **Duplicates** are detected by a key built from the pattern's salient tokens and the
  supporting species; a duplicate is linked to the original and demoted, not dropped.
- **Human-lever fields** are annotated *"animal data only, no human application"*.

## The weekly re-check

Cadence follows the evidence rate: this panel gains a handful of aging abstracts a week, so
a daily briefing would have nothing to say. `cora recheck` runs weekly (cron) or on demand,
never calls a model, and does four things:

1. Searches PubMed again for each panel species and fetches **only unseen PMIDs** (a few
   requests, not a re-download). PMIDs that a search no longer returns are counted, never
   deleted.
2. Re-fetches the PMIDs that live cards cite and records **retraction, erratum and
   expression-of-concern** links as flags on those sources.
3. Matches each new abstract to live cards: does it rank in the top *k* for the card's query
   among **all** abstracts in the card's species (not just the new ones), or share at least
   three of the card's pattern terms? Each match is recorded as an update on the card, and
   the ledger shows `new +N` until you open the card.
4. Prints a templated **"what changed"** report. Every line is a new PMID, a source flag, or
   a count; a run that finds nothing says so in one line. A flag or touch reported last week
   is not repeated this week.

```
# crontab: every Monday at 09:00, from the project directory
0 9 * * 1  cd /path/to/Cora && cora recheck >> data/recheck.log 2>&1
```

## What the comparison found

On the aging corpus — 669 panel papers against 1,153 comparator papers (mouse, rat, fruit
fly), each mechanism counted once per paper, q Benjamini-Hochberg adjusted across all 18.
The comparator corpus is a seeded random sample drawn from the **whole** matching
literature (61,533 mouse papers, 40,222 rat, 7,399 fly), not from the most recent slice —
see the warning below about what happens otherwise.

| Mechanism | Panel | Comparators | Enrichment | q | Earlier sample |
|---|---|---|---|---|---|
| diapause | 2.5% | 0.0% | ≥59× *(one species)* | 0.000 | ≥58× |
| cancer resistance | 13.6% | 0.5% | **26×** | 0.000 | 22× |
| hyaluronan | 3.3% | 0.2% | ~19× *(one species)* | 0.000 | ~13× |
| telomere | 4.8% | 1.0% | 4.6× | 0.000 | 5.5× |
| low-oxygen tolerance | 7.3% | 1.7% | 4.2× | 0.000 | 4.4× |
| metabolic rate | 2.5% | 0.7% | 3.7× | 0.005 | 4.9× |
| DNA repair | 9.3% | 3.1% | 3.0× | 0.000 | 4.8× |
| epigenetics | 5.4% | 2.6% | 2.1× | 0.005 | 2.1× |
| stem cells | 10.2% | 5.7% | 1.8× | 0.002 | 2.0× |

**Trust the ranking of what is and is not enriched; do not quote the sizes.** The last column
is the same measurement on a different random sample: the mouse and rat papers were redrawn
almost completely (11 and 33 in common out of roughly 390 each), which was not planned as a
replication but works as one. The same nine mechanisms were significant both times and none
crossed over. The sizes moved by as much as half.

A third draw, from a fresh install on 1 January 2027, agrees: the same nine again, with
cancer resistance at 31× and DNA repair at 3.2×.

For the other nine no difference survives correction, **including the four most-cited
hallmarks of aging**: oxidative stress (0.93×), mitochondria (1.11×), proteostasis (1.23×)
and inflammation (0.75×, q 0.069). **No mechanism is significantly depleted.**

Cancer resistance is the one strong, broad result: across four species in three lineages.
Diapause and hyaluronan come from **one species each** (killifish, naked mole-rat), so the
report flags them — enrichment is not convergence, and the two are shown side by side.

Papers whose only word on a mechanism is that it had **no effect** are left out of the rates
and listed under the table (six comparator papers and two panel papers for oxidative stress,
for example). A paper that reports both counts as a mention.

A rate is the share of papers the extractor has **read**. A database from before this feature
needs `cora setup` once, which fetches the comparators and reads everything again; until then
the report says there is nothing to compare against.

### A worked example of why the comparator sample matters

An earlier version of this table reported five mechanisms as *significantly depleted* in
long-lived animals — senescence at 0.38×, inflammation 0.43×, apoptosis 0.45×, nutrient
sensing 0.54×, extracellular matrix 0.56×, every one at q < 0.001. **All five were
artifacts, and none survives.** The cause: PubMed caps one query at 9,999 ids and refuses
to page past it, so the comparator sample had been drawn from the 9,999 *newest* mouse and
rat papers rather than from all 61,549. Senescence and inflammation are exactly the topics
whose study has grown fastest, so the recent slice overrepresented them — and
overrepresenting a mechanism among the comparators manufactures an apparent depletion in
the panel. Sampling from the full date-partitioned universe erases all five:

| Mechanism | Recent-slice comparators | Full-universe comparators |
|---|---|---|
| senescence | 0.38×, q 0.000 | 0.91×, q 0.796 |
| inflammation | 0.43×, q 0.000 | 0.78×, q 0.130 |
| apoptosis | 0.45×, q 0.000 | 0.72×, q 0.260 |
| nutrient sensing | 0.54×, q 0.000 | 0.80×, q 0.260 |
| extracellular matrix | 0.56×, q 0.000 | 0.92×, q 0.796 |

The enrichments held. (The right-hand column is from the first full-universe sample; the
table above is from the second.)

**Who is in the comparator corpus matters as much as how it is sampled.** Searching `rats`
also finds mole-rats, `dogs` finds prairie dogs, and `hibernat*` finds "hibernating
myocardium", a heart condition that made up 134 of the 194 pig papers in the hibernation
topic. Those are now excluded. Hibernation is still the weakest of the five comparisons,
because few people write about hibernation in animals that do not hibernate: only 28 pig
papers remain, and the report says to read that topic's ratios as a lead, not a result.
On a clean run it reports neuroprotection as strongly depleted in hibernators (0.18×, q 0.000).
That is not biology: 37 of the 42 comparator papers behind it are about injuries such as stroke,
or about a hibernation-like state induced to treat them.

**The other four topics are beta, and two things about their tables mislead.** Each has been
run once, cleanly, against live PubMed.

- *Some rows are the topic itself.* "Cancer resistance" at 16× in the cancer-resistance topic,
  "blastema" at 31× in regeneration and "hypoxia" in low-oxygen tolerance mostly say that the
  search worked. The informative rows are the others: DNA repair (6.0×) and tumor suppressors
  (4.7×) in cancer resistance, metabolic rate (22×) and ion-channel arrest (4.6×) in
  low-oxygen tolerance.
- *Their depletions are probably the comparator literature.* Unlike aging, these topics do show
  significant ones: apoptosis at 0.28× in low-oxygen tolerance, inflammation at 0.33× in
  regeneration. Rats and mice are where stroke, wounds and tumors are studied, which is what
  produced the hibernation result above. Only that one has been traced paper by paper.

What this still cannot settle: the comparator corpus is a sample of 400 per species, so a
rate near 0.5% rests on a handful of papers and the report marks those ratios as coarse;
the lexicon counts mentions, not measured effects; and the killifish in the panel is
itself short-lived. Each topic states its own caveat in the report.

## Graph-lite convergence

The graph is a table of **findings**, not a graph database: one row per (species,
mechanism, tier, direction, evidence type, verbatim quote, PMID). Every quote passes the same
citation gate as a card, whichever extractor produced it. Convergence is computed over
findings only, at the **mechanism level**, because gene-level orthology exists for only four
of the eight species.

- **Mechanism vocabulary.** Eighteen mechanisms, each mapped to the hallmarks of aging where
  one applies (DNA repair → genomic instability, telomeres, proteostasis, nutrient sensing,
  senescence, stem cells, epigenetics, mitochondria, inflammation) plus panel-specific
  mechanisms with no hallmark (hyaluronan, cancer resistance, hypoxia tolerance, metabolic
  depression, cold adaptation, diapause).
- **Extractors.** The default is a **lexicon**: each sentence matching a mechanism becomes a
  finding at tier *mention*, upgraded to *association* or *intervention* by cue words and
  downgraded to *tested_negative* by negation cues. A **model extractor** with the same schema
  exists for when credentials are available. Both go through the gate.
- **Primary vs review.** PubMed publication types separate primary studies from reviews.
  Reviews are recorded as pointers and never count as support. Negative statements are
  recorded and reported, never hidden.
- **Lineages, not species.** Support is counted in independent lineages using a coarse
  proxy, taxonomic class: a bowhead whale and a naked mole-rat are one lineage. A species
  tree replaces this later; the column is named `lineages` so it is never mistaken for a
  species count.
- **A permutation null on every mechanism.** Mechanism labels are shuffled across primary
  findings (preserving each species' finding count) and the number of lineages a label
  reaches by chance is compared with the observed number. The broad mechanisms reach all
  five lineages and **none beats this null**, because breadth is saturated: most mechanisms
  appear in ordinary animals too. That is why breadth is no longer the headline. The
  comparison against comparator animals is, and it is described under
  [What the comparison found](#what-the-comparison-found).
- **Cards carry it.** When a card's pattern names a mechanism, the card shows how much more
  often that mechanism is mentioned than in the comparator animals, with its lineages,
  species and negatives, all computed from the findings, never asserted by the drafter.

## Evaluation

The red-team's most convergent finding was that a verifier has to be measured against
human labels before it is trusted. `eval/` holds the tooling:

- `cora evalset` builds (claim, passage) candidates from the real corpus, including hard
  negatives: hedge stripped, strength inflated, one word altered, right quote on the wrong
  PMID. Kinds are hidden during labeling.
- `cora label` is the blind labeling loop; `--stats` gives counts, a kind × label crosstab
  and the mechanical-gate baseline; `--score-judge` scores the model judge against the
  labels. The judge's false-negative rate is the Phase 1 gate.
- `cora canary` builds known-good and known-bad citations from real documents and asserts
  the gate catches every bad one.
- `eval/closed_book.py` asks the gold questions with **no** corpus, the contamination control
  behind any future "Cora rediscovered X" claim. `eval/gold_questions.jsonl` keeps the four
  classic discoveries as positive controls, because a frontier model will name them from
  memory.

## Layout

```
cora/           config · topics · db · ingest · pmc · anage · retrieve · card · gate · verify · llm · generate · ledger · recheck · graph · stats · connect · mcp_server · review · setup · metrics · label · evalset · cli · api
cora/static/    the web UI (ask, what changed, convergence, ranked cards, expand, feedback, export, check-in) and the review page
tests/          pytest, no network, no credentials
eval/           labeling and scoring tools, closed-book control, gold questions
docs/           the design trail (below)
legacy/         the original prototype; it never ran and is kept for reference only
```

## The design trail (`docs/`)

| Document | What it settles |
|---|---|
| `Cora-Feasibility-Research.md` | Whether to build it at all: yes, but narrow, grounded, and honest |
| `Cora-Architecture.md` | The whole system: corpus and graph, reasoning core, self-propelling loop, memory, governance; decisions and the re-sequenced roadmap |
| `Cora-Phase1-Build-Spec.md` | The trustworthy card and its gates |
| `Cora-Phase2-Knowledge-Graph.md` | Convergence done honestly: a `Finding` node, phylogenetic weighting, null models |
| `Cora-Phase3-Curiosity-Loop.md` | The scheduled sweep, steering rules, critics, circuit breaker |
| `Cora-Phase4-Memory-Autonomy.md` | Consolidation without laundering, the briefing as the unit of verification |
| `Cora-Red-Team.md` | Four adversarial reviews, ranked by how many agreed, with every correction and the v0.3 roadmap |

Specs carry an "Amended by red-team" banner; where a spec and the red-team report
disagree, the report wins.
