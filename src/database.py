import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from src.schemas import DiagnosisReport, ModelAReview


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATABASE_PATH_OVERRIDE = os.getenv("AI5G_DATABASE_PATH")
DATABASE_PATH = (
    Path(_DATABASE_PATH_OVERRIDE).expanduser()
    if _DATABASE_PATH_OVERRIDE
    else PROJECT_ROOT / "data" / "ai5g.db"
)


def connect(path: Path = DATABASE_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    return connection


def init_database(path: Path = DATABASE_PATH) -> None:
    with connect(path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS diagnoses (
                report_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                risk_score REAL NOT NULL,
                summary TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_diagnoses_created_at "
            "ON diagnoses(created_at DESC)"
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS model_a_labels (
                candidate_id TEXT PRIMARY KEY,
                base_station TEXT NOT NULL,
                sector TEXT NOT NULL,
                candidate_timestamp TEXT NOT NULL,
                model_prediction INTEGER NOT NULL CHECK (model_prediction IN (0, 1)),
                model_score REAL NOT NULL,
                candidate_type TEXT NOT NULL,
                queue_type TEXT NOT NULL,
                sampling_weight REAL NOT NULL,
                review_decision TEXT NOT NULL CHECK (
                    review_decision IN ('confirmed_fault', 'false_alarm', 'uncertain')
                ),
                ground_truth_label INTEGER CHECK (
                    ground_truth_label IS NULL OR ground_truth_label IN (0, 1)
                ),
                confirmed_fault_type TEXT,
                label_source TEXT NOT NULL,
                alarm_id TEXT,
                evidence_reference TEXT,
                review_notes TEXT,
                reviewer TEXT NOT NULL,
                reviewed_at TEXT NOT NULL,
                source_snapshot_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_a_labels_reviewed_at "
            "ON model_a_labels(reviewed_at DESC)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_model_a_labels_queue_type "
            "ON model_a_labels(queue_type, model_prediction)"
        )


def save_diagnosis(
    report: DiagnosisReport, path: Path = DATABASE_PATH
) -> None:
    init_database(path)
    payload = report.model_dump(mode="json")
    with connect(path) as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO diagnoses (
                report_id, created_at, risk_level, risk_score, summary, report_json
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                report.report_id,
                payload["created_at"],
                report.risk_level,
                report.risk_score,
                report.summary,
                json.dumps(payload, ensure_ascii=False),
            ),
        )


def list_diagnoses(limit: int = 50, path: Path = DATABASE_PATH) -> list[dict]:
    init_database(path)
    with connect(path) as connection:
        rows = connection.execute(
            """
            SELECT report_id, created_at, risk_level, risk_score, summary
            FROM diagnoses
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_diagnosis(report_id: str, path: Path = DATABASE_PATH) -> dict | None:
    init_database(path)
    with connect(path) as connection:
        row = connection.execute(
            "SELECT report_json FROM diagnoses WHERE report_id = ?", (report_id,)
        ).fetchone()
    return None if row is None else json.loads(row["report_json"])


def save_model_a_review(
    review: ModelAReview, path: Path = DATABASE_PATH
) -> None:
    init_database(path)
    payload = review.model_dump(mode="json")
    now = datetime.now().astimezone().isoformat()
    with connect(path) as connection:
        connection.execute(
            """
            INSERT INTO model_a_labels (
                candidate_id, base_station, sector, candidate_timestamp,
                model_prediction, model_score, candidate_type, queue_type,
                sampling_weight, review_decision, ground_truth_label,
                confirmed_fault_type, label_source, alarm_id, evidence_reference,
                review_notes, reviewer, reviewed_at, source_snapshot_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_id) DO UPDATE SET
                base_station = excluded.base_station,
                sector = excluded.sector,
                candidate_timestamp = excluded.candidate_timestamp,
                model_prediction = excluded.model_prediction,
                model_score = excluded.model_score,
                candidate_type = excluded.candidate_type,
                queue_type = excluded.queue_type,
                sampling_weight = excluded.sampling_weight,
                review_decision = excluded.review_decision,
                ground_truth_label = excluded.ground_truth_label,
                confirmed_fault_type = excluded.confirmed_fault_type,
                label_source = excluded.label_source,
                alarm_id = excluded.alarm_id,
                evidence_reference = excluded.evidence_reference,
                review_notes = excluded.review_notes,
                reviewer = excluded.reviewer,
                reviewed_at = excluded.reviewed_at,
                source_snapshot_json = excluded.source_snapshot_json,
                updated_at = excluded.updated_at
            """,
            (
                review.candidate_id,
                review.base_station,
                review.sector,
                payload["candidate_timestamp"],
                review.model_prediction,
                review.model_score,
                review.candidate_type,
                review.queue_type,
                review.sampling_weight,
                review.review_decision,
                review.ground_truth_label,
                review.confirmed_fault_type,
                review.label_source,
                review.alarm_id,
                review.evidence_reference,
                review.review_notes,
                review.reviewer,
                payload["reviewed_at"],
                json.dumps(review.source_snapshot, ensure_ascii=False, sort_keys=True),
                now,
                now,
            ),
        )


def _decode_model_a_label(row: sqlite3.Row) -> dict:
    result = dict(row)
    result["source_snapshot"] = json.loads(result.pop("source_snapshot_json"))
    return result


def list_model_a_reviews(
    limit: int | None = None, path: Path = DATABASE_PATH
) -> list[dict]:
    init_database(path)
    query = """
        SELECT candidate_id, base_station, sector, candidate_timestamp,
               model_prediction, model_score, candidate_type, queue_type,
               sampling_weight, review_decision, ground_truth_label,
               confirmed_fault_type, label_source, alarm_id, evidence_reference,
               review_notes, reviewer, reviewed_at, source_snapshot_json,
               created_at, updated_at
        FROM model_a_labels
        ORDER BY reviewed_at DESC
    """
    parameters: tuple = ()
    if limit is not None:
        query += " LIMIT ?"
        parameters = (max(int(limit), 0),)
    with connect(path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [_decode_model_a_label(row) for row in rows]


def get_model_a_review(
    candidate_id: str, path: Path = DATABASE_PATH
) -> dict | None:
    init_database(path)
    with connect(path) as connection:
        row = connection.execute(
            "SELECT * FROM model_a_labels WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
    return None if row is None else _decode_model_a_label(row)
