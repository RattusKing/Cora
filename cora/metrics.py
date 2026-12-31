"""Metrics. System metrics AND user metrics - the latter are the ones that decide whether
Cora is worth continuing (days opened, cards that left Cora, the weekly check-in)."""

from __future__ import annotations

import json

from . import db, ledger


def record_open(conn) -> None:
    db.log_event(conn, "opened", None)


def record_checkin(conn, useful: bool, note: str | None = None) -> None:
    db.log_event(conn, "checkin", {"useful": useful, "note": note})


def compute(conn, topic_keys: list[str] | None = None) -> dict:
    """System and user metrics. The *corpus* section follows the topics in play; the gate,
    pattern-check and user sections are about Cora's behaviour and stay global."""
    from . import topics as topics_mod

    tks = topics_mod.resolve(topic_keys, conn)
    n_cards = conn.execute("SELECT COUNT(*) AS n FROM ledger").fetchone()["n"]
    n_grounded = conn.execute("SELECT COUNT(*) AS n FROM ledger WHERE n_verified > 0").fetchone()["n"]
    n_dupes = conn.execute("SELECT COUNT(*) AS n FROM ledger WHERE duplicate_of IS NOT NULL").fetchone()["n"]
    g = conn.execute("SELECT COALESCE(SUM(n_items),0) AS items, COALESCE(SUM(n_passed),0) AS passed, COALESCE(SUM(n_failed),0) AS failed FROM gate_log").fetchone()
    # Split by source. A connector caller whose quote is rejected fixes it and resubmits,
    # so counting retries in the headline would make the fabrication rate look better the
    # more often the gate had to catch something.
    by_source: dict[str, dict] = {}
    for r in conn.execute(
        """SELECT COALESCE(source, 'cli') AS source, COALESCE(SUM(n_items),0) AS items,
                  COALESCE(SUM(n_failed),0) AS failed, COUNT(*) AS submissions
           FROM gate_log GROUP BY COALESCE(source, 'cli')"""
    ).fetchall():
        by_source[r["source"]] = {
            "submissions": r["submissions"], "items": r["items"], "failed": r["failed"],
            "fabrication_rate": (r["failed"] / r["items"]) if r["items"] else 0.0,
        }
    first_items = sum(v["items"] for k, v in by_source.items() if k != "connector_retry")
    first_failed = sum(v["failed"] for k, v in by_source.items() if k != "connector_retry")
    # The headline is every attempt. "First attempt per query" sounded better and was
    # worse: the query is a string the caller chooses, so the caller decided which of its
    # submissions counted. A rate the measured party controls measures nothing.
    reasons: dict[str, int] = {}
    for r in conn.execute("SELECT reasons FROM gate_log").fetchall():
        for reason in json.loads(r["reasons"] or "[]"):
            reasons[reason] = reasons.get(reason, 0) + 1
    days_opened = conn.execute("SELECT COUNT(DISTINCT substr(created_at,1,10)) AS n FROM events WHERE kind='opened'").fetchone()["n"]
    exported = conn.execute("SELECT COUNT(*) AS n FROM ledger WHERE exported = 1").fetchone()["n"]
    expanded = conn.execute("SELECT COUNT(*) AS n FROM ledger WHERE expanded = 1").fetchone()["n"]
    checkins = [json.loads(r["payload"]) | {"at": r["created_at"][:10]} for r in conn.execute("SELECT payload, created_at FROM events WHERE kind='checkin' ORDER BY created_at").fetchall()]
    docs = db.count_docs_by_species(conn, tks)
    p = conn.execute(
        """SELECT COUNT(*) AS n, COALESCE(SUM(judged),0) AS judged, COALESCE(SUM(passed),0) AS passed,
                  COALESCE(SUM(retried),0) AS retried, COALESCE(SUM(disagreement),0) AS disagreement
           FROM pattern_log"""
    ).fetchone()
    p_reasons: dict[str, int] = {}
    for r in conn.execute("SELECT reason FROM pattern_log WHERE passed = 0 AND reason IS NOT NULL").fetchall():
        p_reasons[r["reason"]] = p_reasons.get(r["reason"], 0) + 1
    pattern_stats = {
        "checked": p["n"], "judged": p["judged"], "passed": p["passed"], "failed": p["n"] - p["passed"],
        "retried": p["retried"],
        "mechanical_vs_judge_disagreement_rate": (p["disagreement"] / p["judged"]) if p["judged"] else 0.0,
        "failure_reasons": p_reasons,
    }
    rc = conn.execute(
        """SELECT COUNT(*) AS runs, MAX(created_at) AS last_run, COALESCE(SUM(n_new),0) AS new_abstracts,
                  COALESCE(SUM(n_cards_touched),0) AS cards_touched, COALESCE(SUM(n_flags),0) AS flags
           FROM recheck_log"""
    ).fetchone()
    unseen = sum(db.unseen_update_counts(conn).values())
    recheck_stats = {
        "runs": rc["runs"], "last_run": rc["last_run"], "new_abstracts": rc["new_abstracts"],
        "cards_touched": rc["cards_touched"], "source_flags": rc["flags"], "unseen_updates": unseen,
    }
    hc = conn.execute("SELECT COUNT(*) AS n, COALESCE(SUM(passed),0) AS passed FROM human_check").fetchone()
    # Only cards that ASKED for a human check: a CLI card was judged by an independent
    # model and never carried the flag, so counting it here made the number useless on any
    # database with history.
    awaiting = conn.execute(
        """SELECT COUNT(*) AS n FROM ledger
           WHERE card_json LIKE '%awaiting independent human check%'
             AND id NOT IN (SELECT card_id FROM human_check)"""
    ).fetchone()["n"]
    g_rows = conn.execute("SELECT extractor, COUNT(*) AS n FROM findings GROUP BY extractor").fetchall()
    graph_stats = {"findings": sum(r["n"] for r in g_rows), "by_extractor": {r["extractor"]: r["n"] for r in g_rows}}
    return {
        "pattern_check": pattern_stats,
        "human_check": {"recorded": hc["n"], "passed": hc["passed"], "cards_awaiting": awaiting},
        "recheck": recheck_stats,
        "graph": graph_stats,
        "corpus": {
            "topics": tks,
            "docs_by_species": docs,
            "docs_by_topic": db.count_docs_by_topic(conn),
            "total_docs": db.count_docs(conn, tks),
            "total_docs_all_topics": db.count_docs(conn),
            # Counted against the panel, never quotable. Kept as its own number so the
            # corpus total cannot quietly absorb them.
            "comparator_docs": db.count_control_docs(conn, tks),
            "full_text": db.fulltext_stats(conn, tks),
        },
        # Where the quotes on stored cards actually came from. A card quoting a methods
        # section is a different claim from one quoting a conclusion, and this is the only
        # number that says whether the full text is being used or merely held.
        "evidence_depth": _evidence_depth(conn),
        "cards": {"total": n_cards, "grounded": n_grounded, "duplicates": n_dupes},
        "gate": {
            "items": g["items"], "passed": g["passed"], "failed": g["failed"],
            "fabrication_rate": (g["failed"] / g["items"]) if g["items"] else 0.0,
            # Kept beside it, clearly labelled as the caller-influenced figure it is.
            "fabrication_rate_first_attempts": (first_failed / first_items) if first_items else 0.0,
            "deletion_rate": (g["failed"] / g["items"]) if g["items"] else 0.0,
            "by_source": by_source,
            "failure_reasons": reasons,
        },
        "user": {
            "days_opened": days_opened,
            "cards_left_cora": exported,  # the primary product metric
            "cards_expanded": expanded,
            "feedback": ledger.feedback_counts(conn),
            "checkins": checkins,
        },
    }


def _evidence_depth(conn) -> dict:
    """Where the quotes on stored cards were found, counted over every card.

    Cards written before full text existed carry no `found_in`; they are counted as
    `unrecorded` rather than silently folded into `abstract`, because Cora does not know
    which they were and guessing would overstate how much of the corpus has been read in
    depth.
    """
    from . import ledger

    counts: dict[str, int] = {}
    cards_with_body = 0
    for row in ledger.list_cards(conn, include_archived=True, limit=100000):
        body = False
        for e in row["card"].draft.evidence:
            key = e.found_in or "unrecorded"
            counts[key] = counts.get(key, 0) + 1
            body = body or key not in ("abstract", "title", "unrecorded")
        cards_with_body += body
    total = sum(counts.values())
    return {
        "quotes_by_section": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "quotes": total,
        "cards_quoting_full_text": cards_with_body,
        "share_from_full_text": (
            sum(v for k, v in counts.items() if k not in ("abstract", "title", "unrecorded")) / total
        ) if total else 0.0,
    }
