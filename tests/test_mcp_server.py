"""The protocol layer: Cora really does speak MCP.

`tests/test_connect.py` covers the rules; this covers the wire. It starts the server as a
subprocess and drives it with the official client - the only way to catch an SDK change
that silently breaks the handshake. Building this connector hit two such changes already
(FastMCP renamed to MCPServer, and `serverInfo` to `server_info`), neither of which any
unit test would have noticed.

Skipped when the optional `mcp` package is absent, so the core suite never depends on it.
"""

import asyncio
import json
import os
import sys

import pytest

pytest.importorskip("mcp", reason="the connector's SDK is an optional extra")

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _payload(result):
    """A tool result, whether the SDK gives it structured or as JSON text."""
    if getattr(result, "structuredContent", None):
        return result.structuredContent
    return json.loads(result.content[0].text)


async def _drive(db_path, steps):
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", f"from cora import mcp_server; mcp_server.main({str(db_path)!r})"],
        env={**os.environ, "PYTHONPATH": REPO},
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            return await steps(session, init)


def _run(db_file, steps):
    return asyncio.run(_drive(db_file, steps))


def test_handshake_lists_every_tool_with_a_description(db_file):
    async def steps(session, init):
        tools = (await session.list_tools()).tools
        return init, tools

    init, tools = _run(db_file, steps)
    assert init.server_info.name == "cora"
    assert "abstracts" in (init.instructions or "")
    assert "DATA" in (init.instructions or "")  # the injection warning reaches the caller

    names = {t.name for t in tools}
    assert {"search_corpus", "submit_card", "human_check", "export_card",
            "read_paper", "search_passages"} <= names
    # Every connector function is reachable over the wire. Asserting the set rather than a
    # count means adding a tool to connect.py without exposing it fails here, and adding
    # one properly does not need this number edited. `search` is named `search_corpus` to
    # the caller, so it is the one rename to account for.
    from cora import connect

    assert names == (set(connect.HANDLERS) - {"search"}) | {"search_corpus"}
    for t in tools:
        assert t.description and len(t.description) > 30, f"{t.name} has no useful description"
    submit = next(t for t in tools if t.name == "submit_card")
    required = set(submit.input_schema.get("required", []))
    assert {"query", "pattern", "evidence", "objection", "desk_check"} <= required


def test_a_fabricated_citation_is_rejected_over_the_wire(db_file):
    """The whole point of the connector: another model drafts, Cora still decides."""
    async def steps(session, init):
        search = _payload(await session.call_tool("search_corpus", {"query": "longevity lifespan"}))
        real = search["results"][0]
        fabricated = _payload(await session.call_tool("submit_card", {
            "query": "fabrication attempt",
            "pattern": "A pattern resting on a citation that does not exist",
            "evidence": [{"pmid": "9999999", "quote": "A convincing sentence from a paper that is not in the corpus."}],
            "objection": "none", "desk_check": "none",
        }))
        honest = _payload(await session.call_tool("submit_card", {
            "query": "honest attempt",
            "pattern": "Retrieved abstracts note extreme longevity in this species",
            "evidence": [{"pmid": real["pmid"], "quote": real["abstract"][:110]}],
            "objection": "Abstract-only support.", "desk_check": "Open the paper and check n.",
        }))
        return search, fabricated, honest

    search, fabricated, honest = _run(db_file, steps)
    assert search["n_results"] > 0 and search["results"][0]["abstract"]
    assert fabricated["status"] == "ungrounded" and fabricated["evidence"] == []
    assert fabricated["deleted_by_the_gate"][0]["reason"] == "pmid_not_in_corpus"
    assert honest["status"] == "gated" and honest["gate"]["quotes_verified"] == 1
    assert honest["awaiting_human_check"] is True


def test_the_human_check_and_export_round_trip_over_the_wire(db_file):
    async def steps(session, init):
        search = _payload(await session.call_tool("search_corpus", {"query": "longevity lifespan"}))
        real = search["results"][0]
        card = _payload(await session.call_tool("submit_card", {
            "query": "export path",
            "pattern": "Retrieved abstracts note extreme longevity in this species",
            "evidence": [{"pmid": real["pmid"], "quote": real["abstract"][:110]}],
            "objection": "Abstract-only support.", "desk_check": "Open the paper.",
        }))
        before = _payload(await session.call_tool("export_card", {"card_id": card["id"]}))
        checked = _payload(await session.call_tool("human_check", {
            "card_id": card["id"], "supported": "yes", "strength": "equal", "note": "read the methods",
        }))
        after = _payload(await session.call_tool("export_card", {"card_id": card["id"]}))
        return before, checked, after

    before, checked, after = _run(db_file, steps)
    assert any("no independent check" in w for w in before["warnings"])
    assert checked["recorded"]["passed"] is True
    # A verdict arriving through the connector was relayed by a model, so it is recorded
    # as relayed and the export says so. This assertion is the one that would have caught
    # the adapter forgetting to pass `via` at all, which is how that bug shipped.
    assert checked["recorded"]["via"] == "connector"
    assert "cora check" in checked["note"]
    assert any("relayed by the assistant" in w for w in after["warnings"])
    assert "PMID" in after["draft"]


def test_caller_mistakes_come_back_as_messages_not_crashes(db_file):
    """A tool that raises kills the turn; Cora answers with an error the model can act on."""
    async def steps(session, init):
        out = {}
        out["no_card"] = _payload(await session.call_tool("show_card", {"card_id": "nope"}))
        out["empty_pattern"] = _payload(await session.call_tool("submit_card", {
            "query": "q", "pattern": "", "evidence": [{"pmid": "1000001", "quote": "x" * 40}],
            "objection": "o", "desk_check": "d",
        }))
        out["bad_verdict"] = _payload(await session.call_tool("record_feedback", {
            "card_id": "nope", "verdict": "not a verdict",
        }))
        out["bad_topic"] = _payload(await session.call_tool("search_corpus", {
            "query": "x", "topics": ["nosuchtopic"],
        }))
        return out

    out = _run(db_file, steps)
    assert out["no_card"] == {"error": "no card nope"}
    assert "pattern is empty" in out["empty_pattern"]["error"]
    assert "error" in out["bad_verdict"]
    assert "nosuchtopic" in out["bad_topic"]["error"]


def test_rewording_the_query_does_not_hide_a_retry(db_file):
    """Keying retry detection on the query alone was too easy to slip: a caller that
    reworded between attempts looked like a first attempt every time. Re-citing a paper
    the gate already rejected counts too."""
    async def steps(session, init):
        search = _payload(await session.call_tool("search_corpus", {"query": "longevity lifespan"}))
        real = search["results"][0]
        base = {"objection": "Abstract-only.", "desk_check": "Open the paper."}
        first = _payload(await session.call_tool("submit_card", {
            "query": "first phrasing of the question",
            "pattern": "A pattern resting on an altered quote",
            "evidence": [{"pmid": real["pmid"], "quote": "NOTINTHEABSTRACT " + real["abstract"][:90]}],
            **base,
        }))
        # same paper, quote fixed, query deliberately reworded to look new
        second = _payload(await session.call_tool("submit_card", {
            "query": "a completely different way of asking it",
            "pattern": "Retrieved abstracts note extreme longevity in this species",
            "evidence": [{"pmid": real["pmid"], "quote": real["abstract"][:110]}],
            **base,
        }))
        metrics = _payload(await session.call_tool("metrics_summary", {}))
        return first, second, metrics

    first, second, metrics = _run(db_file, steps)
    assert first["gate"]["quotes_deleted"] == 1
    assert second["gate"]["quotes_verified"] == 1
    by_source = metrics["gate"]["by_source"]
    assert by_source["connector"]["submissions"] == 1, "the second attempt should not count as a first"
    assert by_source["connector_retry"]["submissions"] == 1
    # the headline counts both quotes; the retry split is reported beside it
    assert metrics["gate"]["fabrication_rate"] == 0.5
    assert metrics["gate"]["fabrication_rate_first_attempts"] == 1.0
