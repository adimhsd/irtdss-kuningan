"""SQLite WAL database initialization, connection helpers, and baseline snapshot seeding."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from gmaps_research.compliance import format_utc_iso

DDL_STATEMENTS = """
CREATE TABLE IF NOT EXISTS monitoring_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    period_tag TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    alpha REAL NOT NULL DEFAULT 0.5,
    notes TEXT DEFAULT '',
    is_baseline INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS snapshot_destination_metrics (
    snapshot_id TEXT NOT NULL,
    destination_id TEXT NOT NULL,
    marcos_score REAL NOT NULL,
    marcos_rank INTEGER NOT NULL,
    topsis_score REAL NOT NULL,
    topsis_rank INTEGER NOT NULL,
    mabac_score REAL NOT NULL,
    mabac_rank INTEGER NOT NULL,
    nearest_health_km REAL NOT NULL,
    poi_count_3km INTEGER NOT NULL,
    accommodation_3km INTEGER NOT NULL,
    primary_review_count INTEGER NOT NULL DEFAULT 0,
    primary_sentiment_score REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (snapshot_id, destination_id),
    FOREIGN KEY (snapshot_id) REFERENCES monitoring_snapshots(snapshot_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS simulation_scenarios (
    scenario_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    alpha REAL NOT NULL DEFAULT 0.5,
    overrides_json TEXT NOT NULL,
    result_summary_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_chat_logs (
    log_id TEXT PRIMARY KEY,
    destination_id TEXT,
    mode TEXT NOT NULL,
    provider TEXT DEFAULT 'ollama',
    model_name TEXT,
    retrieval_mode TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    retrieved_doc_ids_json TEXT NOT NULL,
    verification_status TEXT NOT NULL,
    hallucinated_citations_json TEXT NOT NULL,
    ttft_ms REAL,
    e2e_ms REAL,
    tokens_per_sec REAL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    peak_vram_mib REAL,
    route TEXT DEFAULT 'policy_rag',
    citation_status TEXT DEFAULT '',
    relevance_status TEXT DEFAULT '',
    abstained INTEGER DEFAULT 0,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS slm_benchmark_runs (
    run_id TEXT PRIMARY KEY,
    run_name TEXT NOT NULL,
    status TEXT NOT NULL,
    models_json TEXT NOT NULL,
    retrieval_modes_json TEXT NOT NULL,
    smoke_limit INTEGER NOT NULL DEFAULT 0,
    total_items INTEGER NOT NULL DEFAULT 0,
    completed_items INTEGER NOT NULL DEFAULT 0,
    recommended_model TEXT,
    summary_json TEXT DEFAULT '{}',
    error_message TEXT,
    started_at_utc TEXT NOT NULL,
    finished_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS slm_benchmark_items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    query_id TEXT NOT NULL,
    provider TEXT DEFAULT 'ollama',
    model_name TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    retrieved_doc_ids_json TEXT NOT NULL,
    response_text TEXT NOT NULL,
    cited_doc_ids_json TEXT NOT NULL,
    recall_at_3 REAL NOT NULL,
    mrr REAL NOT NULL,
    citation_f1 REAL NOT NULL,
    bracket_adherence INTEGER NOT NULL,
    hallucinated_docid INTEGER NOT NULL,
    false_abstention INTEGER NOT NULL,
    semantic_sim REAL NOT NULL,
    ttft_ms REAL NOT NULL,
    tokens_per_sec REAL NOT NULL,
    e2e_ms REAL NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    total_tokens INTEGER DEFAULT 0,
    peak_vram_mib REAL,
    raw_bracket_adherence INTEGER DEFAULT 0,
    exact_citation_f1 REAL DEFAULT 0.0,
    raw_cited_doc_ids_json TEXT DEFAULT '[]',
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES slm_benchmark_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS kunreview_submissions (
    review_id TEXT PRIMARY KEY,
    destination_id TEXT NOT NULL,
    destination_name TEXT NOT NULL,
    kecamatan TEXT NOT NULL,
    visit_date TEXT NOT NULL,
    review_text_clean TEXT NOT NULL,
    pii_redacted_count INTEGER NOT NULL DEFAULT 0,
    language_variant TEXT NOT NULL,
    rating_1_5 INTEGER NOT NULL,
    sentiment_label TEXT NOT NULL,
    aspect_labels TEXT DEFAULT '',
    consent_confirmed INTEGER NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'primary_survey_cc_by_4',
    license TEXT NOT NULL DEFAULT 'CC-BY-4.0',
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_index_documents (
    filename TEXT PRIMARY KEY,
    doc_prefix TEXT NOT NULL,
    title TEXT NOT NULL,
    source_type TEXT NOT NULL,
    file_sha256 TEXT,
    file_size_bytes INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'not_indexed',
    page_count INTEGER NOT NULL DEFAULT 0,
    text_page_count INTEGER NOT NULL DEFAULT 0,
    empty_page_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    warning_message TEXT DEFAULT '',
    error_message TEXT DEFAULT '',
    last_indexed_at_utc TEXT,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_index_chunks (
    chunk_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    chunk_id TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    doc_prefix TEXT NOT NULL,
    document_ref TEXT NOT NULL,
    source_type TEXT NOT NULL,
    page_start INTEGER NOT NULL,
    page_end INTEGER NOT NULL,
    pasal_label TEXT DEFAULT '',
    chunk_index_in_doc INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    text TEXT NOT NULL,
    faiss_pos INTEGER NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY (filename) REFERENCES vector_index_documents(filename) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_vector_chunks_filename ON vector_index_chunks(filename);
CREATE INDEX IF NOT EXISTS idx_vector_chunks_faiss_pos ON vector_index_chunks(faiss_pos);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, col_name: str, col_def: str) -> None:
    cols = {str(r["name"]).lower() for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if col_name.lower() not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")


def init_db(db_path: str | Path) -> None:
    """Create all operational tables and apply idempotent column migrations."""
    conn = get_connection(db_path)
    try:
        conn.executescript(DDL_STATEMENTS)
        for tbl in ("rag_chat_logs", "slm_benchmark_items"):
            _ensure_column(conn, tbl, "provider", "TEXT DEFAULT 'ollama'")
            _ensure_column(conn, tbl, "prompt_tokens", "INTEGER DEFAULT 0")
            _ensure_column(conn, tbl, "completion_tokens", "INTEGER DEFAULT 0")
            _ensure_column(conn, tbl, "total_tokens", "INTEGER DEFAULT 0")
        _ensure_column(conn, "rag_chat_logs", "route", "TEXT DEFAULT 'policy_rag'")
        _ensure_column(conn, "rag_chat_logs", "citation_status", "TEXT DEFAULT ''")
        _ensure_column(conn, "rag_chat_logs", "relevance_status", "TEXT DEFAULT ''")
        _ensure_column(conn, "rag_chat_logs", "abstained", "INTEGER DEFAULT 0")
        _ensure_column(conn, "slm_benchmark_items", "raw_bracket_adherence", "INTEGER DEFAULT 0")
        _ensure_column(conn, "slm_benchmark_items", "exact_citation_f1", "REAL DEFAULT 0.0")
        _ensure_column(conn, "slm_benchmark_items", "raw_cited_doc_ids_json", "TEXT DEFAULT '[]'")
        conn.commit()
    finally:
        conn.close()


def seed_baseline_snapshot(db_path: str | Path, data_store: Any) -> None:
    """Seed the immutable 2026-Q4-BASELINE snapshot with 32 kecamatan baseline metrics."""
    baseline_id = "2026-Q4-BASELINE"
    conn = get_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT snapshot_id FROM monitoring_snapshots WHERE snapshot_id = ?",
            (baseline_id,),
        ).fetchone()
        if existing is not None:
            return

        now_utc = format_utc_iso()
        conn.execute(
            """
            INSERT INTO monitoring_snapshots (snapshot_id, label, period_tag, created_at_utc, alpha, notes, is_baseline)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                baseline_id,
                "Baseline Penelitian THM 2026-Q4",
                "2026-Q4",
                now_utc,
                0.5,
                "Potret awal 32 kecamatan dari luaran tervalidasi gmaps-research-toolkit (alpha=0.5).",
                1,
            ),
        )

        rows_to_insert = []
        for dest_id, profile in sorted(data_store.kecamatan_by_id.items()):
            rows_to_insert.append(
                (
                    baseline_id,
                    dest_id,
                    float(profile["marcos_score"]),
                    int(profile["marcos_rank"]),
                    float(profile["topsis_score"]),
                    int(profile["topsis_rank"]),
                    float(profile["mabac_score"]),
                    int(profile["mabac_rank"]),
                    float(profile["nearest_health_km"]),
                    int(profile["poi_count_3km"]),
                    int(profile["accommodation_3km"]),
                    int(profile["primary_review_count"]),
                    float(profile["primary_sentiment_score"]),
                )
            )
        conn.executemany(
            """
            INSERT INTO snapshot_destination_metrics (
                snapshot_id, destination_id, marcos_score, marcos_rank,
                topsis_score, topsis_rank, mabac_score, mabac_rank,
                nearest_health_km, poi_count_3km, accommodation_3km,
                primary_review_count, primary_sentiment_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
    finally:
        conn.close()
