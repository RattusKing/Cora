"""Thin web API + the single-page UI. The card is the unit; the gates decide what it says."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from . import config, connect, db, generate, ingest, ledger, metrics, recheck, topics
from .card import export_draft, render_tight
from .llm import get_llm

STATIC = Path(__file__).parent / "static"


class AskBody(BaseModel):
    query: str
    species: list[str] | None = None
    topics: list[str] | None = None
    mock: bool = False
    judge: bool = True  # False = mechanical pattern check only
    k: int | None = None


class FeedbackBody(BaseModel):
    verdict: str
    reason: str | None = None


class CheckinBody(BaseModel):
    useful: bool
    note: str | None = None


class TopicsBody(BaseModel):
    topics: list[str]


class CheckBody(BaseModel):
    supported: str
    strength: str
    note: str | None = None


def _doc_meta(conn, card) -> dict[str, dict]:
    docs = db.docs_by_pmid(conn, [e.pmid for e in card.draft.evidence], fulltext=False)
    return {
        p: {"title": d.get("title"), "pub_year": d.get("pub_year"), **db.species_labels(d), "journal": d.get("journal"), "flags": d.get("flags", [])}
        for p, d in docs.items()
    }


def _live_cards(conn) -> dict:
    return {r["card"].id: r["card"] for r in ledger.list_cards(conn, include_archived=False, limit=10000)}


def create_app(db_path: str | None = None, recheck_runner=None) -> FastAPI:
    from . import __version__

    app = FastAPI(title="Cora", version=__version__)

    def conn():
        return db.connect(db_path)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/species")
    def species(topic: list[str] | None = Query(default=None)):
        from . import anage

        c = conn()
        try:
            tks = topics.resolve(topic, c)
        except topics.TopicError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        rows = anage.panel_summary(c, topic_keys=tks)
        c.close()
        return {"default": [r["key"] for r in rows], "topics": tks, "species": rows}

    @app.get("/api/fulltext")
    def fulltext(topic: list[str] | None = Query(default=None)):
        """What Cora holds of the papers themselves, not just their abstracts."""
        c = conn()
        try:
            tks = topics.resolve(topic, c)
        except topics.TopicError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        stats = db.fulltext_stats(c, tks)
        c.close()
        return {"topics": tks, **stats}

    @app.get("/api/paper/{pmid}")
    def paper(pmid: str, kind: str | None = None, query: str | None = None,
              max_chars: int = connect.MAX_READ_CHARS):
        """One paper's stored sections, for reading a quote in the context of the section.

        The default budget is the maximum rather than `read_paper`'s conversational one:
        nothing here is being put in a model's context, and the review page points a
        reader at this endpoint for the whole section.
        """
        c = conn()
        try:
            out = connect.read_paper(c, pmid, kind=kind, query=query, max_chars=max_chars)
        except connect.ConnectorError as e:
            # A missing paper is 404; a bad `kind` is the caller's mistake, and saying
            # "not found" about a paper that is present would be a lie about the corpus.
            missing = "not in Cora's corpus" in str(e)
            raise HTTPException(status_code=404 if missing else 400, detail=str(e))
        finally:
            c.close()
        return out

    @app.get("/api/topics")
    def get_topics():
        c = conn()
        registry = topics.all_topics(c)
        enabled = topics.resolve(None, c)
        counts = db.count_docs_by_topic(c)
        have = ingest.up_to_date_pairs(c)
        out = [
            {
                "key": k, "name": t.name, "question": t.question, "status": t.status,
                "builtin": t.builtin, "note": t.note, "species": list(t.species),
                "mechanisms": list(t.mechanisms), "lineage_rank": t.lineage_rank,
                "trait_source": t.trait_source, "docs": counts.get(k, 0),
                # Panel pairs only, on both sides: counting comparator pairs in the
                # numerator made a part-ingested topic read 11 of 8, and the web badge
                # that warns about missing panel species then stopped firing.
                "ingested_pairs": sum(1 for p in topics.pairs([k], None, c, controls=False) if p in have),
                "n_pairs": len(t.species),
                "ingested_comparator_pairs": sum(
                    1 for p in topics.pairs([k], None, c) if p in have and p[1] in config.CONTROL_SPECIES),
                "n_comparator_pairs": len(t.controls), "enabled": k in enabled,
            }
            for k, t in registry.items()
        ]
        c.close()
        return {"enabled": enabled, "topics": out}

    @app.post("/api/topics")
    def post_topics(body: TopicsBody):
        c = conn()
        try:
            keys = topics.resolve(body.topics, c)
        except topics.TopicError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        db.set_enabled_topics(c, keys)
        have = ingest.up_to_date_pairs(c)
        missing = [f"{t}/{s}" for t, s in topics.pairs(keys, None, c) if (t, s) not in have]
        c.close()
        return {"enabled": keys, "not_ingested": missing}

    @app.post("/api/ask")
    def ask(body: AskBody):
        c = conn()
        metrics.record_open(c)
        try:
            llm = get_llm(mock=body.mock)
        except Exception as e:
            c.close()
            raise HTTPException(status_code=503, detail=f"could not create model client: {e}")
        try:
            card = generate.ask(c, body.query, species_keys=body.species, llm=llm, k=body.k, use_judge=body.judge, topic_keys=body.topics)
        except generate.NoEvidence as e:
            c.close()
            raise HTTPException(status_code=404, detail=str(e))
        except Exception as e:
            c.close()
            name = type(e).__name__
            status = 401 if ("Authentication" in name or "PermissionDenied" in name) else 502
            raise HTTPException(status_code=status, detail=f"model call failed: {e}")
        docs = db.docs_by_pmid(c, [e.pmid for e in card.draft.evidence], fulltext=False)
        out = {"card": card.model_dump(), "tight": render_tight(card, docs), "docs": _doc_meta(c, card)}
        c.close()
        return out

    @app.get("/api/ledger")
    def get_ledger(include_archived: bool = False, limit: int = 50, topic: list[str] | None = Query(default=None)):
        c = conn()
        metrics.record_open(c)
        rows = ledger.list_cards(c, include_archived=include_archived, limit=limit, topic_keys=topic)
        out = []
        for r in rows:
            card = r["card"]
            # A listing: titles and years only. `render_tight` reads the stamped
            # section off the card itself, so it needs no body text here.
            docs = db.docs_by_pmid(c, [e.pmid for e in card.draft.evidence], fulltext=False)
            out.append(
                {
                    "card": card.model_dump(), "state": r["state"], "duplicate_of": r["duplicate_of"], "expanded": r["expanded"],
                    "exported": r["exported"], "new_evidence": r["new_evidence"], "tight": render_tight(card, docs), "docs": _doc_meta(c, card),
                }
            )
        c.close()
        return out

    @app.get("/api/card/{card_id}")
    def get_card(card_id: str):
        c = conn()
        card = ledger.get(c, card_id)
        if card is None:
            c.close()
            raise HTTPException(status_code=404, detail="no such card")
        updates = db.card_updates(c, card_id)
        ledger.mark_expanded(c, card_id)
        out = {"card": card.model_dump(), "docs": _doc_meta(c, card), "updates": updates}
        c.close()
        return out

    @app.post("/api/card/{card_id}/feedback")
    def post_feedback(card_id: str, body: FeedbackBody):
        c = conn()
        try:
            ledger.feedback(c, card_id, body.verdict, body.reason)
        except KeyError:
            c.close()
            raise HTTPException(status_code=404, detail="no such card")
        except ValueError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        c.close()
        return {"ok": True}

    @app.post("/api/card/{card_id}/export")
    def post_export(card_id: str):
        c = conn()
        card = ledger.get(c, card_id)
        if card is None:
            c.close()
            raise HTTPException(status_code=404, detail="no such card")
        docs = db.docs_by_pmid(c, [e.pmid for e in card.draft.evidence])
        ledger.mark_exported(c, card_id)
        text = export_draft(card, docs)
        c.close()
        return {"draft": text, "status": card.status}

    @app.get("/review", response_class=HTMLResponse)
    def review_page():
        return (STATIC / "review.html").read_text(encoding="utf-8")

    @app.get("/api/review/queue")
    def review_queue(topic: list[str] | None = Query(default=None), limit: int = 50):
        from . import review

        c = conn()
        try:
            out = review.queue(c, topic_keys=topic, limit=limit)
        except topics.TopicError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        finally:
            c.close()
        return out

    @app.get("/api/review/{card_id}")
    def review_card(card_id: str):
        from . import review

        c = conn()
        try:
            return review.card_for_review(c, card_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"no card {card_id}") from None
        finally:
            c.close()

    @app.post("/api/review/{card_id}")
    def review_verdict(card_id: str, body: CheckBody):
        """A verdict from the review page.

        Recorded as `web`, not `cli`: this endpoint has no authentication, so anything
        running on the machine could post one - including the assistant that drafted the
        card, which is the entity the provenance field exists to distinguish. `cora check`
        at a terminal is the one that records a verdict as typed by the person.
        """
        from . import connect

        c = conn()
        try:
            return connect.human_check(c, card_id, body.supported, body.strength, body.note or "", via="web")
        except connect.ConnectorError as e:
            raise HTTPException(status_code=400, detail=str(e)) from None
        finally:
            c.close()

    @app.get("/api/metrics")
    def get_metrics(topic: list[str] | None = Query(default=None)):
        c = conn()
        out = metrics.compute(c, topic_keys=topic)
        c.close()
        return out

    @app.post("/api/checkin")
    def post_checkin(body: CheckinBody):
        c = conn()
        metrics.record_checkin(c, body.useful, body.note)
        c.close()
        return {"ok": True}

    @app.get("/api/graph/converge")
    def get_converge(min_tier: str = "mention", min_lineages: int = 2, perms: int | None = None, topic: list[str] | None = Query(default=None)):
        from . import graph

        c = conn()
        if graph.findings_count(c) == 0:
            c.close()
            return {"rows": [], "text": "no findings yet - run `cora graph build`", "findings": 0}
        try:
            tks = topics.resolve(topic, c)
            rows = graph.converge(c, min_tier=min_tier, perms=perms, topic_keys=tks)
        except topics.TopicError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        out = {"rows": [r for r in rows if r["n_lineages"] >= min_lineages],
               "enrichment_text": graph.render_enrichment_by_topic(c, tks, min_tier=min_tier),
               "text": graph.render_convergence(rows, min_lineages=min_lineages),
               "findings": graph.findings_count(c)}
        c.close()
        return out

    @app.get("/api/graph/mechanism/{mechanism}")
    def get_mechanism(mechanism: str, topic: list[str] | None = Query(default=None)):
        from . import graph

        c = conn()
        # Topic-scoped deliberately: that is the only branch that limits findings to the
        # panel, and without it this endpoint serves comparator findings - with their
        # verbatim quotes - to a caller that may put them on a card.
        # `topics.resolve`, not `enabled_topics() or None`: the setting is absent on a
        # database built by `setup.run(conn)` with no topics, and None selects the one
        # branch with no panel filter - which serves comparator findings with their quotes.
        try:
            tks = topics.resolve(topic, c)
        except topics.TopicError as e:
            c.close()
            raise HTTPException(status_code=400, detail=str(e))
        rows = graph.mechanism_detail(c, mechanism, topic_keys=tks)
        c.close()
        if not rows:
            raise HTTPException(status_code=404, detail=f"no findings for {mechanism} in {', '.join(tks)}")
        return {"mechanism": mechanism, "label": graph.MECHANISMS.get(mechanism, {}).get("label", mechanism), "findings": rows}

    @app.post("/api/recheck")
    def post_recheck():
        c = conn()
        metrics.record_open(c)
        runner = recheck_runner or (lambda cc: recheck.run(cc, log=lambda *a, **k: None))
        try:
            report = runner(c)
        except Exception as e:
            c.close()
            raise HTTPException(status_code=502, detail=f"re-check failed: {e}")
        out = {"report": recheck.report_as_dict(report), "text": recheck.render_report(report, _live_cards(c))}
        c.close()
        return out

    @app.get("/api/recheck/last")
    def get_last_recheck():
        c = conn()
        report = recheck.last_report(c)
        if report is None:
            c.close()
            return {"report": None, "text": "no re-check has run yet"}
        out = {"report": recheck.report_as_dict(report), "text": recheck.render_report(report, _live_cards(c))}
        c.close()
        return out

    return app
