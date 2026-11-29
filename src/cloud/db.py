"""Neon Postgres access.

One short-lived connection per call through Neon's pooled endpoint: serverless
functions should not hold long-lived connection pools of their own.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


def database_url() -> Optional[str]:
    return os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL")


def is_configured() -> bool:
    return bool(database_url())


@contextmanager
def connect() -> Iterator[Any]:
    import psycopg
    from psycopg.rows import dict_row

    url = database_url()
    if not url:
        raise RuntimeError("DATABASE_URL is not set")
    with psycopg.connect(url, row_factory=dict_row, connect_timeout=10) as conn:
        yield conn


def migrate() -> list[str]:
    applied = []
    with connect() as conn:
        # Serialise concurrent cold starts running migrations at the same time.
        conn.execute("SELECT pg_advisory_xact_lock(727274)")
        for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
            conn.execute(path.read_text(encoding="utf-8"))
            applied.append(path.name)
    return applied


_schema_ready = False


def ensure_schema() -> None:
    """Apply migrations once per process (they are idempotent)."""
    global _schema_ready
    if _schema_ready:
        return
    migrate()
    _schema_ready = True


def ping() -> bool:
    try:
        with connect() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


# --------------------------------------------------------------- documents
def create_document(filename: str, blob_url: str, content_type: str | None, size: int | None) -> dict:
    with connect() as conn:
        return conn.execute(
            """INSERT INTO documents (filename, blob_url, content_type, size_bytes)
               VALUES (%s, %s, %s, %s) RETURNING *""",
            (filename, blob_url, content_type, size),
        ).fetchone()


def list_documents(limit: int = 50) -> list[dict]:
    with connect() as conn:
        return conn.execute(
            """SELECT d.*, r.id AS latest_run_id, r.status AS latest_status
               FROM documents d
               LEFT JOIN LATERAL (
                   SELECT id, status FROM analysis_runs
                   WHERE document_id = d.id ORDER BY created_at DESC LIMIT 1
               ) r ON true
               ORDER BY d.created_at DESC LIMIT %s""",
            (limit,),
        ).fetchall()


# -------------------------------------------------------------------- runs
def create_run(document_id: str, model: str, request_id: str | None) -> dict:
    with connect() as conn:
        return conn.execute(
            """INSERT INTO analysis_runs (document_id, model, request_id)
               VALUES (%s, %s, %s) RETURNING *""",
            (document_id, model, request_id),
        ).fetchone()


def claim_run(run_id: str) -> Optional[dict]:
    """Move a run to 'running'. Returns None if it is already finished.

    The queue may deliver a message more than once; this makes the worker
    idempotent (a completed run is never processed twice).
    """
    with connect() as conn:
        return conn.execute(
            """UPDATE analysis_runs r
               SET status = 'running', started_at = now(), attempts = attempts + 1
               FROM documents d
               WHERE r.id = %s AND d.id = r.document_id AND r.status IN ('queued', 'running', 'failed')
               RETURNING r.*, d.filename, d.blob_url""",
            (run_id,),
        ).fetchone()


def fail_run(run_id: str, error: str) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE analysis_runs SET status='failed', error=%s, finished_at=now() WHERE id=%s",
            (error[:2000], run_id),
        )


def complete_run(run_id: str, result: dict, report_url: str | None) -> None:
    """Persist an AnalysisResult.to_dict() payload in one transaction."""
    with connect() as conn:
        with conn.transaction():
            conn.execute("DELETE FROM findings WHERE run_id = %s", (run_id,))
            conn.execute("DELETE FROM agent_metrics WHERE run_id = %s", (run_id,))

            for d in result.get("duplications", []):
                conn.execute(
                    """INSERT INTO findings (run_id, kind, finding_type, confidence, description, evidence)
                       VALUES (%s, 'duplication', %s, %s, %s, %s)""",
                    (
                        run_id,
                        d.get("duplication_type"),
                        d.get("similarity_score"),
                        f"{d.get('duplication_type', 'duplicate')} content "
                        f"({d.get('similarity_score', 0):.0%} similar)",
                        json.dumps({"a": d.get("source"), "b": d.get("similar")}),
                    ),
                )
            for c in result.get("conflicts", []):
                conn.execute(
                    """INSERT INTO findings (run_id, kind, finding_type, severity, confidence,
                                             description, recommendation, evidence)
                       VALUES (%s, 'conflict', %s, %s, %s, %s, %s, %s)""",
                    (
                        run_id,
                        c.get("conflict_type"),
                        c.get("severity"),
                        c.get("confidence"),
                        c.get("description"),
                        c.get("recommendation"),
                        json.dumps({"a": c.get("chunk_a"), "b": c.get("chunk_b"), "scope": c.get("scope")}),
                    ),
                )
            for i in result.get("inconsistencies", []):
                conn.execute(
                    """INSERT INTO findings (run_id, kind, finding_type, confidence,
                                             description, recommendation, evidence)
                       VALUES (%s, 'inconsistency', %s, %s, %s, %s, %s)""",
                    (
                        run_id,
                        i.get("inconsistency_type") or i.get("type"),
                        i.get("confidence"),
                        i.get("description"),
                        i.get("suggestion"),
                        json.dumps(i),
                    ),
                )
            for a in result.get("agents_used", []):
                m = a.get("metrics", {})
                t = m.get("token_usage", {})
                conn.execute(
                    """INSERT INTO agent_metrics (run_id, agent_name, items_found, one_liner,
                           network_ms, calculation_ms, prompt_tokens, completion_tokens, total_tokens)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    (
                        run_id,
                        a.get("agent_name"),
                        a.get("items_found"),
                        a.get("one_liner"),
                        m.get("network_time_ms"),
                        m.get("calculation_time_ms"),
                        t.get("prompt_tokens"),
                        t.get("completion_tokens"),
                        t.get("total_tokens"),
                    ),
                )
            conn.execute(
                """UPDATE analysis_runs SET status='completed', summary=%s, report_url=%s,
                          error=NULL, finished_at=now() WHERE id=%s""",
                (json.dumps(result.get("summary", {}), default=str), report_url, run_id),
            )


def get_run(run_id: str) -> Optional[dict]:
    with connect() as conn:
        run = conn.execute(
            """SELECT r.*, d.filename, d.blob_url FROM analysis_runs r
               JOIN documents d ON d.id = r.document_id WHERE r.id = %s""",
            (run_id,),
        ).fetchone()
        if not run:
            return None
        run["findings"] = conn.execute(
            """SELECT * FROM findings WHERE run_id = %s
               ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1
                        WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END,
                        confidence DESC NULLS LAST""",
            (run_id,),
        ).fetchall()
        run["agents"] = conn.execute(
            "SELECT * FROM agent_metrics WHERE run_id = %s ORDER BY id", (run_id,)
        ).fetchall()
        return run


# ---------------------------------------------------------------- reviews
def review_finding(finding_id: str, decision: str, note: str | None, reviewer: str | None) -> Optional[dict]:
    with connect() as conn:
        with conn.transaction():
            row = conn.execute(
                "UPDATE findings SET review_status=%s WHERE id=%s RETURNING *",
                (decision, finding_id),
            ).fetchone()
            if row:
                conn.execute(
                    "INSERT INTO reviews (finding_id, decision, note, reviewer) VALUES (%s,%s,%s,%s)",
                    (finding_id, decision, note, reviewer),
                )
            return row


def stats() -> dict:
    with connect() as conn:
        return conn.execute(
            """SELECT
                 (SELECT count(*) FROM documents) AS documents,
                 (SELECT count(*) FROM analysis_runs) AS runs,
                 (SELECT count(*) FROM findings) AS findings,
                 (SELECT count(*) FROM findings WHERE review_status='accepted') AS accepted,
                 (SELECT count(*) FROM findings WHERE review_status='dismissed') AS dismissed,
                 (SELECT coalesce(sum(total_tokens),0) FROM agent_metrics) AS total_tokens"""
        ).fetchone()
