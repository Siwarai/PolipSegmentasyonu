"""database/polip_kayitlari.db SQLite veritabanı şeması ve CRUD yardımcı modülü."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from typing import Any


DEFAULT_DB_PATH = Path("database/polip_kayitlari.db")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS training_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name TEXT NOT NULL,
    img_size INTEGER NOT NULL,
    epochs INTEGER NOT NULL,
    best_val_dice REAL NOT NULL,
    best_val_iou REAL NOT NULL,
    weights_path TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS inference_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER,
    input_image_path TEXT NOT NULL,
    overlay_image_path TEXT NOT NULL,
    threshold REAL NOT NULL,
    polyp_area_pct REAL NOT NULL,
    mean_prob REAL NOT NULL,
    max_prob REAL NOT NULL,
    decision_text TEXT NOT NULL,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (run_id) REFERENCES training_runs(run_id)
);
"""


def _connect(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    path = Path(db_path)
    with _connect(path) as conn:
        conn.executescript(SCHEMA_SQL)
    return path


def log_training_run(
    model_name: str,
    img_size: int,
    epochs: int,
    best_val_dice: float,
    best_val_iou: float,
    weights_path: str | Path,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO training_runs (
                model_name, img_size, epochs, best_val_dice, best_val_iou, weights_path
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(model_name),
                int(img_size),
                int(epochs),
                float(best_val_dice),
                float(best_val_iou),
                str(weights_path),
            ),
        )
        return int(cur.lastrowid)


def log_inference(
    input_image_path: str | Path,
    overlay_image_path: str | Path,
    threshold: float,
    polyp_area_pct: float,
    mean_prob: float,
    max_prob: float,
    decision_text: str,
    run_id: int | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO inference_logs (
                run_id, input_image_path, overlay_image_path, threshold,
                polyp_area_pct, mean_prob, max_prob, decision_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(input_image_path),
                str(overlay_image_path),
                float(threshold),
                float(polyp_area_pct),
                float(mean_prob),
                float(max_prob),
                str(decision_text),
            ),
        )
        return int(cur.lastrowid)


def get_latest_training_run(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any] | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM training_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row is not None else None


def list_training_runs(db_path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute("SELECT * FROM training_runs ORDER BY run_id DESC").fetchall()
        return [dict(r) for r in rows]


def list_inference_logs(
    limit: int = 50, db_path: str | Path = DEFAULT_DB_PATH
) -> list[dict[str, Any]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM inference_logs ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
        return [dict(r) for r in rows]
