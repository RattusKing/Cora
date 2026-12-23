"""The MCP adapter: Cora as a tool in whichever AI the user already pays for.

Thin on purpose. Every rule lives in `cora/connect.py`, which has no MCP dependency and is
tested without a server; this file only declares the tools and hands arguments over.

Why a connector at all: drafting a card needs a model, and a model costs money. Through
MCP the user's own assistant does the drafting on their existing plan, while the parts that
must not be delegated - the citation gate, what a card may claim, what counts as verified -
stay here in code.

Run it with `cora connect`. It speaks stdio, so it runs on the user's machine against their
own data/cora.db, which also means their cards survive (a cloud container does not).
"""

from __future__ import annotations

import sqlite3
import sys
from typing import Any

from . import __version__, connect, db, topics

MISSING_SDK = (
    "the `mcp` package is not installed, so the connector cannot start.\n"
    'Install it with:  pip install -e ".[mcp]"   (or: pip install mcp)'
)


def _conn(db_path: str | None = None):
    return db.connect(db_path)


def build_server(db_path: str | None = None, name: str = "cora"):
    """Build the MCP server. Imports the SDK lazily so `import cora` never needs it."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ModuleNotFoundError as e:  # pragma: no cover - exercised by hand, not in CI
        raise RuntimeError(MISSING_SDK) from e

    server = MCPServer(
        name=name,
        title="Cora",
        version=__version__,
        instructions=connect.INSTRUCTIONS,
    )

    def run(fn, **kwargs) -> Any:
        """One connection per call: short-lived, and safe if the client calls in parallel.

        A caller mistake comes back as a readable `error` the model can act on. An
        unexpected exception is NOT caught: a genuine bug should surface as a tool error
        rather than be dressed up as a result.
        """
        conn = _conn(db_path)
        try:
            return fn(conn, **kwargs)
        except (connect.ConnectorError, topics.TopicError) as e:
            return {"error": str(e)}
        except sqlite3.OperationalError as e:
            # Another process holds the write lock - `cora setup` or `cora graph build`
            # can hold it for a while. Say so; do not fail the caller's turn.
            return {"error": f"Cora's database is busy ({e}). Something else is writing to "
                             "it - wait for that to finish and try again."}
        finally:
            conn.close()

    # Retry detection, so a resubmission after the gate rejected a quote is logged as a
    # retry rather than quietly improving the headline fabrication rate.
    #
    # Keying on the query alone was too easy to slip: a caller that reworded its query
    # between attempts looked like a first attempt every time. So a submission also counts
    # as a retry when it re-cites a paper whose quote the gate has already thrown out in
    # this session, which is what "fix the quote and send it again" actually looks like.
    #
    # Still a heuristic, and scoped to one connector session - `gate.by_source` in the
    # metrics shows the split rather than asking anyone to take the headline on faith.
    submitted: set[str] = set()
    rejected_pmids: set[str] = set()

    @server.tool(
        description="What this Cora install holds: enabled topics, species panels and how "
                    "many abstracts. Call this first if you do not know what is here."
    )
    def corpus_status() -> dict:
        return run(connect.corpus_status)

    @server.tool(
        description="Search Cora's stored PubMed abstracts. Returns each abstract in full "
                    "so you can copy a quote exactly. Scoped to the enabled topics unless "
                    "you name others."
    )
    def search_corpus(query: str, topics: list[str] | None = None,
                      species: list[str] | None = None, k: int = 8) -> dict:
        return run(connect.search, query=query, topic_keys=topics, species_keys=species, k=k)

    @server.tool(
        description="Read one paper's stored full text, by section. An abstract states a "
                    "conclusion; the methods and results are where the sample size, the "
                    "controls and the unreported group are. Use `kind` for one part "
                    "(introduction, methods, results, discussion) and `query` to order "
                    "sections by relevance and trim them when the paper is long. Quotes "
                    "copied from here pass the citation gate and are recorded with the "
                    "section they came from. About half the corpus has full text; for the "
                    "rest the result says so and gives you the abstract."
    )
    def read_paper(pmid: str, kind: str | None = None, query: str | None = None,
                   max_chars: int = 24000) -> dict:
        return run(connect.read_paper, pmid=pmid, kind=kind, query=query, max_chars=max_chars)

    @server.tool(
        description="Search INSIDE the papers, not just their abstracts: returns the "
                    "matching passage with the section it came from. This answers 'where "
                    "was this actually measured?', which an abstract index cannot. Narrow "
                    "to one `kind` of section (methods, results, ...) to find how something "
                    "was done rather than what was concluded."
    )
    def search_passages(query: str, topics: list[str] | None = None,
                        species: list[str] | None = None, kind: str | None = None,
                        k: int = 8) -> dict:
        return run(connect.search_passages, query=query, topic_keys=topics,
                   species_keys=species, kind=kind, k=k)

    @server.tool(
        description="Submit ONE hypothesis card you drafted from what you read. Every quote "
                    "is checked against the stored text - the abstract, and the full text "
                    "where Cora holds it: anything that is not an exact substring is deleted "
                    "and counted, and what survives is stamped with the section it came "
                    "from. Returns the stored card, what was deleted and why, and what to do "
                    "next. Cora computes the status and evidence band - you cannot set them."
    )
    def submit_card(
        query: str,
        pattern: str,
        evidence: list[dict],
        objection: str,
        desk_check: str,
        topics: list[str] | None = None,
        nearest_prior_pmid: str | None = None,
        nearest_prior_note: str = "",
        human_gene: str | None = None,
        human_direction: str | None = None,
        human_lever_type: str | None = None,
    ) -> dict:
        key = (query or pattern or "").strip().lower()
        cited = {str(e.get("pmid", "")).strip() for e in evidence if isinstance(e, dict)}
        is_retry = key in submitted or bool(cited & rejected_pmids)
        result = run(
            connect.submit_card, query=query, pattern=pattern, evidence=evidence,
            objection=objection, desk_check=desk_check, topic_keys=topics,
            nearest_prior_pmid=nearest_prior_pmid, nearest_prior_note=nearest_prior_note,
            human_gene=human_gene, human_direction=human_direction,
            human_lever_type=human_lever_type, is_retry=is_retry,
        )
        # Only a submission that actually stored a card consumes the key. Otherwise a
        # call that failed validation and stored nothing would burn the slot, and every
        # real submission after it would be logged as a retry.
        if "error" not in result:
            submitted.add(key)
        for dropped in (result.get("deleted_by_the_gate") or []):
            rejected_pmids.add(dropped["pmid"])
        return result

    @server.tool(description="The ranked card ledger. Archived cards are hidden by default.")
    def list_cards(topics: list[str] | None = None, limit: int = 20,
                   include_archived: bool = False) -> dict:
        return run(connect.list_cards, topic_keys=topics, limit=limit, include_archived=include_archived)

    @server.tool(description="One card in full: every verified quote with its PubMed link, "
                             "what the gate dropped, and what changed since it was made.")
    def show_card(card_id: str) -> dict:
        return run(connect.show_card, card_id=card_id)

    @server.tool(
        description="Record the HUMAN's independent verdict on a card after they have read "
                    "the sources. Ask the person - do not answer from your own reading, "
                    "which is what the card is already based on. supported: yes|partial|no. "
                    "strength: weaker|equal|stronger (stronger means the pattern overclaims). "
                    "A verdict sent this way is recorded as relayed by you, not typed by "
                    "them; tell them `cora check` at a terminal records it as theirs."
    )
    def human_check(card_id: str, supported: str, strength: str, note: str = "") -> dict:
        # via="connector" is not optional here: a verdict arriving through this tool was
        # relayed by a model, and recording it as the person's own would be a false
        # attestation - worse than having no provenance at all.
        return run(connect.human_check, card_id=card_id, supported=supported,
                   strength=strength, note=note, via="connector")

    @server.tool(description="Record the user's verdict: accept, reject:wrong, "
                             "reject:uninteresting or dig_deeper.")
    def record_feedback(card_id: str, verdict: str, reason: str | None = None) -> dict:
        return run(connect.record_feedback, card_id=card_id, verdict=verdict, reason=reason)

    @server.tool(description="A citation-complete paragraph for a card, every sentence "
                             "carrying a verified PMID. Marks the card as having left Cora.")
    def export_card(card_id: str) -> dict:
        return run(connect.export_card, card_id=card_id)

    @server.tool(description="The research topics Cora knows and which are enabled.")
    def list_topics() -> dict:
        return run(connect.list_topics)

    @server.tool(description="Change which topics are enabled. Ask the user first - it "
                             "changes what every later search and card sees.")
    def set_topics(topics: list[str]) -> dict:
        return run(connect.set_topics, topic_keys=topics)

    @server.tool(description="Mechanisms ranked by how many independent lineages support "
                             "them, with a permutation p-value. Computed from gate-verified "
                             "findings, never asserted by a model.")
    def convergence(topics: list[str] | None = None, min_lineages: int = 2) -> dict:
        return run(connect.convergence, topic_keys=topics, min_lineages=min_lineages)

    @server.tool(description="Fetch only new abstracts from PubMed and report what changed "
                             "for each live card. Slow (it makes network calls) and needs "
                             "no model. Ask the user before running it.")
    def run_recheck() -> dict:
        return run(connect.run_recheck)

    @server.tool(description="Corpus, gate and usage metrics, including the fabrication "
                             "rate split by first submissions versus retries.")
    def metrics_summary() -> dict:
        return run(connect.metrics_summary)

    return server


def main(db_path: str | None = None) -> None:
    try:
        server = build_server(db_path)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        raise SystemExit(1) from None
    server.run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
