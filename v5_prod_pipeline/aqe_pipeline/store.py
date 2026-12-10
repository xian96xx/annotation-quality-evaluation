"""SQLite run state: images, boxes (stage machine), VLM call cache and local-client queue map."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    path TEXT NOT NULL,
    input_root TEXT DEFAULT '',
    rel_path TEXT DEFAULT '',
    width INTEGER, height INTEGER,
    sequence_id TEXT DEFAULT '',
    frame_index INTEGER,
    source_json_path TEXT DEFAULT '',
    origin TEXT DEFAULT 'image'
);
CREATE TABLE IF NOT EXISTS boxes (
    box_id TEXT PRIMARY KEY,
    file_stem TEXT UNIQUE NOT NULL,
    image_id TEXT NOT NULL,
    shape_index INTEGER,
    label TEXT NOT NULL,
    track_key TEXT DEFAULT '',
    mode TEXT NOT NULL,
    protected INTEGER DEFAULT 0,
    orig_bbox_json TEXT DEFAULT '',
    work_bbox_json TEXT DEFAULT '',
    l1_flags_json TEXT DEFAULT '[]',
    route TEXT DEFAULT '',
    state TEXT NOT NULL,
    crop_box_json TEXT DEFAULT '',
    s1_found INTEGER,
    s1_bbox_json TEXT DEFAULT '',
    s1_confidence TEXT DEFAULT '',
    s1_desc TEXT DEFAULT '',
    r1_action TEXT DEFAULT '',
    r1_bbox_json TEXT DEFAULT '',
    r1_confidence TEXT DEFAULT '',
    r1_reason TEXT DEFAULT '',
    r2_action TEXT DEFAULT '',
    r2_edges_json TEXT DEFAULT '',
    r2_confidence TEXT DEFAULT '',
    r2_reason TEXT DEFAULT '',
    final_bbox_json TEXT DEFAULT '',
    guardrail_note TEXT DEFAULT '',
    iou_with_ref REAL,
    area_ratio REAL,
    center_shift_px REAL,
    needs_review INTEGER DEFAULT 0,
    review_reasons_json TEXT DEFAULT '[]',
    status TEXT DEFAULT '',
    compare_path TEXT DEFAULT '',
    context_path TEXT DEFAULT '',
    human_verdict TEXT DEFAULT '',
    human_note TEXT DEFAULT '',
    updated_at TEXT DEFAULT '',
    vlm_bbox_json TEXT DEFAULT '',
    sam_json TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS vlm_calls (
    request_key TEXT PRIMARY KEY,
    box_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    provider TEXT DEFAULT '',
    view_path TEXT DEFAULT '',
    prompt_file TEXT DEFAULT '',
    status TEXT NOT NULL,
    response_text TEXT DEFAULT '',
    usage_json TEXT DEFAULT '',
    latency_ms REAL,
    attempts INTEGER DEFAULT 0,
    error TEXT DEFAULT '',
    created_at TEXT DEFAULT '',
    updated_at TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS queue_items (
    alias TEXT PRIMARY KEY,
    round_name TEXT NOT NULL,
    request_key TEXT NOT NULL,
    stage TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_boxes_state ON boxes(state);
CREATE INDEX IF NOT EXISTS idx_boxes_image ON boxes(image_id);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


MIGRATIONS = {"boxes": {"vlm_bbox_json": "TEXT DEFAULT ''", "sam_json": "TEXT DEFAULT ''"}}


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    for table, cols in MIGRATIONS.items():  # older run databases: add new nullable columns in place
        have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, decl in cols.items():
            if col not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    conn.commit()
    return conn


def get_meta(conn, key: str, default=None):
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return json.loads(row["value"]) if row else default


def set_meta(conn, key: str, value):
    conn.execute("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                 (key, json.dumps(value, ensure_ascii=False)))


def jl(text, default=None):
    """json.loads for nullable TEXT columns."""
    if text is None or text == "":
        return default
    return json.loads(text)


def update_box(conn, box_id: str, **fields):
    if not fields:
        return
    fields["updated_at"] = now_iso()
    cols = ", ".join(f"{k} = ?" for k in fields)
    conn.execute(f"UPDATE boxes SET {cols} WHERE box_id = ?", (*fields.values(), box_id))


def get_call(conn, request_key: str):
    return conn.execute("SELECT * FROM vlm_calls WHERE request_key = ?", (request_key,)).fetchone()


def upsert_call(conn, request_key: str, **fields):
    existing = get_call(conn, request_key)
    fields["updated_at"] = now_iso()
    if existing is None:
        fields.setdefault("created_at", fields["updated_at"])
        cols = ["request_key", *fields.keys()]
        conn.execute(f"INSERT INTO vlm_calls({', '.join(cols)}) VALUES({', '.join('?' for _ in cols)})",
                     (request_key, *fields.values()))
    else:
        cols = ", ".join(f"{k} = ?" for k in fields)
        conn.execute(f"UPDATE vlm_calls SET {cols} WHERE request_key = ?", (*fields.values(), request_key))
