import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def get_db_path() -> Path:
    """Resolve SQLite audit log path from environment at runtime."""
    return Path(os.getenv("RISK_PULSE_DB_PATH", "artifacts/predictions.db"))


def _connect() -> sqlite3.Connection:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the prediction audit log table if it does not already exist."""
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                asset_symbol TEXT NOT NULL,
                close_lag_1 REAL NOT NULL,
                predicted_next_price REAL NOT NULL,
                expected_return_pct REAL NOT NULL,
                risk_regime TEXT NOT NULL,
                active_shock_flags TEXT NOT NULL,
                drift_detected INTEGER NOT NULL,
                inference_latency_ms REAL NOT NULL
            )
            """
        )


def log_prediction(
    asset_symbol: str,
    close_lag_1: float,
    predicted_next_price: float,
    expected_return_pct: float,
    risk_regime: str,
    active_shock_flags: List[str],
    drift_detected: bool,
    inference_latency_ms: float,
) -> None:
    """Persist a single inference event to the SQLite audit log."""
    init_db()
    ts = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                timestamp_utc, asset_symbol, close_lag_1, predicted_next_price,
                expected_return_pct, risk_regime, active_shock_flags,
                drift_detected, inference_latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                asset_symbol,
                close_lag_1,
                predicted_next_price,
                expected_return_pct,
                risk_regime,
                json.dumps(active_shock_flags),
                int(drift_detected),
                inference_latency_ms,
            ),
        )


def fetch_recent_predictions(limit: int = 50) -> List[Dict[str, Any]]:
    """Return the most recent prediction log entries ordered newest-first."""
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp_utc, asset_symbol, close_lag_1, predicted_next_price,
                   expected_return_pct, risk_regime, active_shock_flags,
                   drift_detected, inference_latency_ms
            FROM prediction_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": row["id"],
            "timestamp_utc": row["timestamp_utc"],
            "asset_symbol": row["asset_symbol"],
            "close_lag_1": row["close_lag_1"],
            "predicted_next_price": row["predicted_next_price"],
            "expected_return_pct": row["expected_return_pct"],
            "risk_regime": row["risk_regime"],
            "active_shock_flags": json.loads(row["active_shock_flags"]),
            "drift_detected": bool(row["drift_detected"]),
            "inference_latency_ms": row["inference_latency_ms"],
        }
        for row in rows
    ]


def compute_monitoring_metrics() -> Dict[str, Any]:
    """Aggregate live serving metrics from the prediction audit log."""
    init_db()
    with _connect() as conn:
        summary = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   AVG(inference_latency_ms) AS avg_latency,
                   SUM(drift_detected) AS drift_count
            FROM prediction_logs
            """
        ).fetchone()
        regime_rows = conn.execute(
            "SELECT risk_regime, COUNT(*) AS cnt FROM prediction_logs GROUP BY risk_regime"
        ).fetchall()

    regime_counts = {"LOW": 0, "ELEVATED": 0, "CRITICAL": 0}
    for row in regime_rows:
        regime_counts[row["risk_regime"]] = int(row["cnt"])

    total = int(summary["total"] or 0)
    return {
        "total_predictions": total,
        "avg_latency_ms": round(float(summary["avg_latency"] or 0.0), 3),
        "drift_alerts_count": int(summary["drift_count"] or 0),
        "regime_counts": regime_counts,
    }
