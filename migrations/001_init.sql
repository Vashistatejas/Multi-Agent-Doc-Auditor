-- Schema for the Multi-Agent Document Auditor (Neon Postgres).
-- Idempotent: safe to run on every deploy.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS documents (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    filename      TEXT NOT NULL,
    blob_url      TEXT NOT NULL,
    content_type  TEXT,
    size_bytes    BIGINT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS analysis_runs (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id   UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    status        TEXT NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    model         TEXT,
    summary       JSONB,
    report_url    TEXT,
    error         TEXT,
    request_id    TEXT,
    attempts      INT NOT NULL DEFAULT 0,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at    TIMESTAMPTZ,
    finished_at   TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS analysis_runs_document_idx ON analysis_runs(document_id);

CREATE TABLE IF NOT EXISTS findings (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id         UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    kind           TEXT NOT NULL CHECK (kind IN ('duplication', 'conflict', 'inconsistency')),
    finding_type   TEXT,
    severity       TEXT,
    confidence     REAL,
    description    TEXT,
    recommendation TEXT,
    evidence       JSONB,
    review_status  TEXT NOT NULL DEFAULT 'pending'
                   CHECK (review_status IN ('pending', 'accepted', 'dismissed')),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS findings_run_idx ON findings(run_id);

-- Append-only log of human review decisions (labels for evaluation).
CREATE TABLE IF NOT EXISTS reviews (
    id          BIGSERIAL PRIMARY KEY,
    finding_id  UUID NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    decision    TEXT NOT NULL CHECK (decision IN ('accepted', 'dismissed', 'pending')),
    note        TEXT,
    reviewer    TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS agent_metrics (
    id                 BIGSERIAL PRIMARY KEY,
    run_id             UUID NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
    agent_name         TEXT NOT NULL,
    items_found        INT,
    one_liner          TEXT,
    network_ms         REAL,
    calculation_ms     REAL,
    prompt_tokens      INT,
    completion_tokens  INT,
    total_tokens       INT
);
CREATE INDEX IF NOT EXISTS agent_metrics_run_idx ON agent_metrics(run_id);
