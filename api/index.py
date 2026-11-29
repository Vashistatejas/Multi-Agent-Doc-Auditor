"""HTTP API for the Multi-Agent Document Auditor (Vercel Python function).

Stateless: every request reads and writes managed services (Blob, Neon,
Qdrant, Upstash), so any number of function instances can run in parallel.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Literal, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from fastapi import Depends, FastAPI, Header, HTTPException, Request  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src.cloud import blob, cache, db, queue  # noqa: E402
from src.knowledge.embeddings import hf_token, provider_name  # noqa: E402
from src.llm import get_model  # noqa: E402

load_dotenv()


# ------------------------------------------------------------------ logging
class JsonFormatter(logging.Formatter):
    """One JSON object per line: searchable in Vercel logs / log drains."""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "time": round(record.created, 3),
        }
        for key in ("request_id", "path", "method", "status", "duration_ms", "run_id"):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data)


_handler = logging.StreamHandler()
_handler.setFormatter(JsonFormatter())
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), handlers=[_handler], force=True)
log = logging.getLogger("auditor.api")

app = FastAPI(title="Multi-Agent Document Auditor", version="1.0.0")

allowed_origins = [o for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o]
if allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["content-type", "x-api-key"],
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("x-vercel-id") or uuid.uuid4().hex
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled error", extra={"request_id": request_id, "path": request.url.path})
        response = JSONResponse({"error": "internal error", "request_id": request_id}, status_code=500)
    duration = round((time.perf_counter() - start) * 1000, 1)
    response.headers["x-request-id"] = request_id
    log.info(
        "request",
        extra={
            "request_id": request_id,
            "path": request.url.path,
            "method": request.method,
            "status": response.status_code,
            "duration_ms": duration,
        },
    )
    return response


# ------------------------------------------------------------- dependencies
def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.getenv("APP_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid or missing x-api-key")


def rate_limited(limit: int, window: int):
    def dep(request: Request) -> None:
        ip = (request.headers.get("x-forwarded-for") or request.client.host or "anon").split(",")[0]
        allowed, _ = cache.rate_limit(f"{request.url.path}:{ip}", limit, window)
        if not allowed:
            raise HTTPException(status_code=429, detail="rate limit exceeded, try again shortly")

    return dep


def require_db() -> None:
    if not db.is_configured():
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured")
    # Idempotent migrations, applied once per function instance: a fresh
    # database needs no manual setup step.
    db.ensure_schema()


def embeddings_status() -> str:
    provider = provider_name()
    if provider == "huggingface":
        return "configured" if hf_token() else "not_configured"
    if provider == "hash":
        return "test-only (hash)"
    return "configured"  # fastembed: in-function model, no key needed


def qdrant_ping() -> bool:
    try:
        from qdrant_client import QdrantClient

        QdrantClient(
            url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY"), timeout=5
        ).get_collections()
        return True
    except Exception as exc:
        log.warning("qdrant ping failed: %s", exc)
        return False


def get_agent():
    from src.agents.conflict_detector_agent import ConflictDetectorAgent

    return ConflictDetectorAgent(
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.85")),
        conflict_confidence_threshold=float(os.getenv("CONFLICT_CONFIDENCE_THRESHOLD", "0.7")),
    )


def public_base_url(request: Request) -> str:
    if os.getenv("PUBLIC_BASE_URL"):
        return os.environ["PUBLIC_BASE_URL"].rstrip("/")
    host = os.getenv("VERCEL_URL")
    if host:
        return f"https://{host}"
    return str(request.base_url).rstrip("/")


# ------------------------------------------------------------------ schemas
class DocumentIn(BaseModel):
    filename: str = Field(max_length=255)
    blob_url: str
    content_type: Optional[str] = None
    size_bytes: Optional[int] = None


class WorkerIn(BaseModel):
    run_id: str


class ReviewIn(BaseModel):
    decision: Literal["accepted", "dismissed", "pending"]
    note: Optional[str] = Field(default=None, max_length=2000)
    reviewer: Optional[str] = Field(default=None, max_length=120)


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    n_results: int = Field(default=5, ge=1, le=20)


class ChatIn(BaseModel):
    message: str = Field(min_length=2, max_length=2000)


ALLOWED_SUFFIXES = {".pdf", ".docx", ".html", ".htm"}


# ------------------------------------------------------------------ routes
@app.get("/api/health")
def health():
    """Liveness + dependency status. Used by uptime checks and the UI."""
    checks = {
        "database": db.ping() if db.is_configured() else "not_configured",
        "cache": cache.ping() if cache.is_configured() else "not_configured",
        "blob": "configured" if blob.is_configured() else "not_configured",
        "queue": "configured" if queue.is_configured() else "not_configured (inline mode)",
        "vector_db": qdrant_ping() if os.getenv("QDRANT_URL") else "not_configured",
        "llm": "configured" if (os.getenv("GROQ_API_KEY") or os.getenv("GROQ_KEY")) else "not_configured",
        "embeddings": embeddings_status(),
        "auth": "configured" if os.getenv("APP_API_KEY") else "open (APP_API_KEY not set)",
    }
    healthy = all(v is not False for v in checks.values())
    return JSONResponse(
        {
            "status": "ok" if healthy else "degraded",
            "model": get_model(),
            "region": os.getenv("VERCEL_REGION", "local"),
            "environment": os.getenv("VERCEL_ENV", "development"),
            "commit": (os.getenv("VERCEL_GIT_COMMIT_SHA") or "")[:7],
            "checks": checks,
        },
        status_code=200 if healthy else 503,
    )


@app.get("/api/config")
def client_config():
    """Non-secret settings the browser needs."""
    return {
        "uploads": "blob" if blob.is_configured() else "disabled",
        "requires_api_key": bool(os.getenv("APP_API_KEY")),
        "model": get_model(),
    }


@app.get("/api/documents", dependencies=[Depends(require_db)])
def list_documents():
    return {"documents": db.list_documents()}


@app.post(
    "/api/documents",
    status_code=202,
    dependencies=[Depends(require_api_key), Depends(require_db), Depends(rate_limited(10, 60))],
)
def create_document(body: DocumentIn, request: Request):
    """Register an uploaded blob and queue it for analysis."""
    if Path(body.filename).suffix.lower() not in ALLOWED_SUFFIXES:
        raise HTTPException(400, f"unsupported file type; allowed: {sorted(ALLOWED_SUFFIXES)}")
    if not blob.is_blob_url(body.blob_url):
        raise HTTPException(400, "blob_url must point at this project's Vercel Blob store")

    doc = db.create_document(body.filename, body.blob_url, body.content_type, body.size_bytes)
    run = db.create_run(str(doc["id"]), get_model(), request.state.request_id)
    run_id = str(run["id"])

    if queue.is_configured():
        queue.publish(f"{public_base_url(request)}/api/worker", {"run_id": run_id}, dedup_id=run_id)
        mode = "queued"
    else:
        # No queue configured: process inside this request (simpler, but the
        # client waits and a long document can hit the function time limit).
        process_run(run_id, request.state.request_id)
        mode = "inline"

    return {"document_id": str(doc["id"]), "run_id": run_id, "mode": mode}


@app.post("/api/worker")
async def worker(request: Request):
    """Queue consumer. Only QStash (signed) or an API-key holder may call it."""
    raw = await request.body()
    signed = queue.verify_signature(request.headers.get("upstash-signature"), raw)
    has_key = os.getenv("APP_API_KEY") and request.headers.get("x-api-key") == os.getenv("APP_API_KEY")
    if not (signed or has_key):
        raise HTTPException(401, "invalid queue signature")
    # Authenticate before touching the database.
    await run_in_threadpool(require_db)

    body = WorkerIn.model_validate_json(raw)
    status = await run_in_threadpool(process_run, body.run_id, request.state.request_id)
    if status == "failed":
        # Non-2xx tells QStash to retry with backoff.
        raise HTTPException(500, "analysis failed; queue will retry")
    return {"run_id": body.run_id, "status": status}


def process_run(run_id: str, request_id: str) -> str:
    """Download the blob, analyse it, persist results. Idempotent."""
    run = db.claim_run(run_id)
    if run is None:
        log.info("run already finished, skipping", extra={"run_id": run_id, "request_id": request_id})
        return "skipped"

    extra = {"run_id": run_id, "request_id": request_id}
    from src import llm
    from src.knowledge import embeddings

    llm.reset_stats()
    embeddings.reset_stats()
    trace: dict = {}
    if run.get("started_at") and run.get("created_at"):
        trace["queue_wait_ms"] = round((run["started_at"] - run["created_at"]).total_seconds() * 1000)

    def timed(name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        trace[f"{name}_ms"] = round((time.perf_counter() - t) * 1000)
        return out

    try:
        workdir = Path(tempfile.gettempdir()) / "auditor" / run_id
        local = timed(
            "blob_download", blob.download_to, run["blob_url"], workdir / Path(run["filename"]).name
        )
        trace["file_bytes"] = local.stat().st_size

        agent = timed("agent_setup", get_agent)
        result = timed("analysis", agent.analyse_document_sync, str(local)).to_dict()

        trace.update(
            embeddings_texts=embeddings.stats["texts"],
            embeddings_cache_hits=embeddings.stats["cache_hits"],
            embeddings_api_calls=embeddings.stats["calls"],
            llm_calls=llm.stats["calls"],
            llm_cache_hits=llm.stats["cache_hits"],
            llm_tokens=llm.stats["tokens"],
            vectors_upserted=result["summary"].get("chunks_added_to_knowledge", 0),
            knowledge_base_chunks=result["summary"].get("knowledge_base_chunks", 0),
            embeddings_provider=provider_name(),
            worker_region=os.getenv("VERCEL_REGION", "local"),
            attempt=run.get("attempts", 1),
        )
        result["summary"]["cloud_trace"] = trace

        report_url = None
        if blob.is_configured():
            report = timed(
                "report_upload",
                blob.put,
                f"reports/{run_id}.json",
                json.dumps(result, default=str).encode(),
                "application/json",
            )
            report_url = report.get("url")

        db.complete_run(run_id, result, report_url)
        log.info("run completed", extra=extra)
        return "completed"
    except Exception as exc:
        log.exception("run failed", extra=extra)
        db.fail_run(run_id, f"{type(exc).__name__}: {exc}")
        return "failed"


@app.get("/api/runs/{run_id}", dependencies=[Depends(require_db)])
def get_run(run_id: str):
    try:
        uuid.UUID(run_id)
    except ValueError:
        raise HTTPException(400, "invalid run id")
    run = db.get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return run


@app.patch(
    "/api/findings/{finding_id}",
    dependencies=[Depends(require_api_key), Depends(require_db)],
)
def review_finding(finding_id: str, body: ReviewIn):
    """Human-in-the-loop decision; every change is appended to `reviews`."""
    row = db.review_finding(finding_id, body.decision, body.note, body.reviewer)
    if not row:
        raise HTTPException(404, "finding not found")
    return row


@app.post("/api/search", dependencies=[Depends(rate_limited(30, 60))])
def search(body: SearchIn):
    from src.knowledge.vector_store import VectorStore

    results = VectorStore().search(body.query, n_results=body.n_results)
    return {"results": [r.to_dict() for r in results]}


@app.post(
    "/api/chat",
    dependencies=[Depends(require_api_key), Depends(rate_limited(10, 60))],
)
async def chat(body: ChatIn):
    """Ask the AutoGen multi-agent team a question grounded in the knowledge base."""
    agent = get_agent()
    return {"response": await agent.chat(body.message)}


@app.get("/api/stats", dependencies=[Depends(require_db)])
def stats():
    return db.stats()


@app.post("/api/admin/migrate", dependencies=[Depends(require_api_key), Depends(require_db)])
def migrate():
    if not os.getenv("APP_API_KEY"):
        raise HTTPException(403, "set APP_API_KEY before using admin endpoints")
    return {"applied": db.migrate()}


# Local development convenience: serve the UI from the same process.
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "public" / "index.html")
