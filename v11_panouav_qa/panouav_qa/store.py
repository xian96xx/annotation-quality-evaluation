"""SQLite storage and strict JSON schema validation for PanoUAV QA verdicts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any


ALLOWED_DEFECT_TYPES = frozenset(
    {
        "none",
        "loose_box",
        "offset_drift",
        "clipped",
        "false_positive_background",
        "missed_target",
        "true_empty",
        "unrecognizable",
        "other",
    }
)

ALLOWED_TRI_STATE = frozenset({"yes", "no", "uncertain", "not_applicable"})
ALLOWED_CONFIDENCE = frozenset({"high", "medium", "low"})


def _normalize_tri_state(val: Any, field: str) -> str:
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, str) and val in ALLOWED_TRI_STATE:
        return val
    raise ValueError(f"Field '{field}' must be bool or one of {sorted(ALLOWED_TRI_STATE)}, got {val!r}")


def validate_vlm_verdict(obj: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a single VLM QA verdict JSON object."""
    if not isinstance(obj, dict):
        raise ValueError("Verdict must be a JSON object")

    for req in ("recognized", "is_valid", "defect_type", "confidence", "reason"):
        if req not in obj:
            raise ValueError(f"Missing required verdict field: {req}")

    if not isinstance(obj["recognized"], bool):
        raise ValueError(f"'recognized' must be bool, got {obj['recognized']!r}")
    if not isinstance(obj["is_valid"], bool):
        raise ValueError(f"'is_valid' must be bool, got {obj['is_valid']!r}")

    defect_type = str(obj["defect_type"])
    if defect_type not in ALLOWED_DEFECT_TYPES:
        raise ValueError(f"Invalid defect_type {defect_type!r}; allowed: {sorted(ALLOWED_DEFECT_TYPES)}")

    confidence = str(obj["confidence"])
    if confidence not in ALLOWED_CONFIDENCE:
        raise ValueError(f"Invalid confidence {confidence!r}; allowed: {sorted(ALLOWED_CONFIDENCE)}")

    is_same = _normalize_tri_state(obj.get("is_same_as_anchor", "not_applicable"), "is_same_as_anchor")
    motion_ok = _normalize_tri_state(obj.get("motion_consistent", "not_applicable"), "motion_consistent")

    reason = str(obj["reason"]).strip()
    if not reason:
        raise ValueError("'reason' must be a non-empty string")

    return {
        "recognized": obj["recognized"],
        "is_valid": obj["is_valid"],
        "defect_type": defect_type,
        "is_same_as_anchor": is_same,
        "motion_consistent": motion_ok,
        "confidence": confidence,
        "reason": reason,
    }


class QAStore:
    """SQLite persistence for stratified PanoUAV QA samples and blind VLM verdicts."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS samples (
                sample_id TEXT PRIMARY KEY,
                camera TEXT NOT NULL,
                sequence TEXT NOT NULL,
                frame_index INTEGER NOT NULL,
                category TEXT NOT NULL,
                is_manual INTEGER NOT NULL,
                is_empty INTEGER NOT NULL,
                tracker_score REAL,
                next_anchor_iou REAL,
                elevation_deg REAL,
                is_seam_crossing INTEGER NOT NULL,
                projection_used TEXT NOT NULL,
                motion_flags_json TEXT NOT NULL,
                view_paths_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vlm_verdicts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                is_valid INTEGER NOT NULL,
                defect_type TEXT NOT NULL,
                is_same_as_anchor TEXT NOT NULL,
                motion_consistent TEXT NOT NULL,
                recognized INTEGER NOT NULL,
                confidence TEXT NOT NULL,
                reason TEXT NOT NULL,
                raw_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(sample_id, variant, provider, model),
                FOREIGN KEY(sample_id) REFERENCES samples(sample_id)
            );
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def upsert_sample(self, record: dict[str, Any]) -> None:
        self.conn.execute(
            """
            INSERT INTO samples (
                sample_id, camera, sequence, frame_index, category,
                is_manual, is_empty, tracker_score, next_anchor_iou,
                elevation_deg, is_seam_crossing, projection_used,
                motion_flags_json, view_paths_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sample_id) DO UPDATE SET
                camera=excluded.camera,
                sequence=excluded.sequence,
                frame_index=excluded.frame_index,
                category=excluded.category,
                is_manual=excluded.is_manual,
                is_empty=excluded.is_empty,
                tracker_score=excluded.tracker_score,
                next_anchor_iou=excluded.next_anchor_iou,
                elevation_deg=excluded.elevation_deg,
                is_seam_crossing=excluded.is_seam_crossing,
                projection_used=excluded.projection_used,
                motion_flags_json=excluded.motion_flags_json,
                view_paths_json=excluded.view_paths_json
            """,
            (
                record["sample_id"],
                record["camera"],
                record["sequence"],
                int(record["frame_index"]),
                record["category"],
                int(bool(record["is_manual"])),
                int(bool(record["is_empty"])),
                record.get("tracker_score"),
                record.get("next_anchor_iou"),
                record.get("elevation_deg"),
                int(bool(record.get("is_seam_crossing", False))),
                record["projection_used"],
                json.dumps(record.get("motion_flags", []), ensure_ascii=False),
                json.dumps(record.get("view_paths", {}), ensure_ascii=False),
            ),
        )
        self.conn.commit()

    def upsert_verdict(
        self,
        sample_id: str,
        variant: str,
        provider: str,
        model: str,
        verdict: dict[str, Any],
    ) -> dict[str, Any]:
        clean = validate_vlm_verdict(verdict)
        now = datetime.now(timezone.utc).isoformat()
        self.conn.execute(
            """
            INSERT INTO vlm_verdicts (
                sample_id, variant, provider, model, is_valid, defect_type,
                is_same_as_anchor, motion_consistent, recognized, confidence,
                reason, raw_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(sample_id, variant, provider, model) DO UPDATE SET
                is_valid=excluded.is_valid,
                defect_type=excluded.defect_type,
                is_same_as_anchor=excluded.is_same_as_anchor,
                motion_consistent=excluded.motion_consistent,
                recognized=excluded.recognized,
                confidence=excluded.confidence,
                reason=excluded.reason,
                raw_json=excluded.raw_json,
                created_at=excluded.created_at
            """,
            (
                sample_id,
                variant,
                provider,
                model,
                int(clean["is_valid"]),
                clean["defect_type"],
                clean["is_same_as_anchor"],
                clean["motion_consistent"],
                int(clean["recognized"]),
                clean["confidence"],
                clean["reason"],
                json.dumps(verdict, ensure_ascii=False),
                now,
            ),
        )
        self.conn.commit()
        return clean

    def list_samples(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM samples ORDER BY sequence, frame_index").fetchall()
        return [dict(r) for r in rows]

    def list_verdicts(self, variant: str | None = None) -> list[dict[str, Any]]:
        if variant:
            rows = self.conn.execute(
                "SELECT * FROM vlm_verdicts WHERE variant = ? ORDER BY sample_id",
                (variant,),
            ).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM vlm_verdicts ORDER BY variant, sample_id").fetchall()
        return [dict(r) for r in rows]
