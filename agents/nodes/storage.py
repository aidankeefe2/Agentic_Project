import json
import random
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .config import DB_PATH, TIMEZONE_LABEL


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                patient_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                dob TEXT NOT NULL,
                email TEXT,
                phone TEXT
            )
            """
        )
        # Backfill new columns for existing DBs
        try:
            conn.execute("ALTER TABLE patients ADD COLUMN phone TEXT")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS appointments (
                appointment_id TEXT PRIMARY KEY,
                patient_id TEXT NOT NULL,
                date_time TEXT NOT NULL,
                location TEXT NOT NULL,
                reason TEXT,
                notes TEXT,
                status TEXT NOT NULL,
                provider TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                log_id TEXT PRIMARY KEY,
                patient_id TEXT,
                event_type TEXT NOT NULL,
                payload TEXT,
                status TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def seed_data() -> None:
    with get_conn() as conn:
        existing = conn.execute("SELECT COUNT(*) as c FROM patients").fetchone()["c"]
        if existing == 0:
            john_id = "P-1001"
            conn.execute(
                "INSERT INTO patients (patient_id, name, dob, email, phone) VALUES (?, ?, ?, ?, ?)",
                (john_id, "John Smith", "1990-11-28", "johnsmith@gmail.com", "(902) 123-4567"),
            )
        else:
            sample = conn.execute(
                "SELECT * FROM patients WHERE name = ? AND dob = ?",
                ("John Smith", "1990-11-28"),
            ).fetchone()
            if not sample:
                conn.execute(
                    "INSERT INTO patients (patient_id, name, dob, email, phone) VALUES (?, ?, ?, ?, ?)",
                    (str(uuid.uuid4()), "John Smith", "1990-11-28", "johnsmith@gmail.com", "(902) 123-4567"),
                )
        now = datetime.now(timezone.utc).isoformat()
        reasons = [
            "Annual checkup",
            "Follow-up visit",
            "Blood pressure review",
            "Routine lab work",
            "General consultation",
        ]
        target_patient = conn.execute(
            "SELECT patient_id FROM patients WHERE name = ? AND dob = ?",
            ("John Smith", "1990-11-28"),
        ).fetchone()
        if target_patient:
            existing_rows = conn.execute(
                "SELECT date_time, status FROM appointments WHERE patient_id = ?",
                (target_patient["patient_id"],),
            ).fetchall()
            existing_scheduled_dates = {
                row["date_time"] for row in existing_rows if row["status"] == "scheduled"
            }
            seed_dates = [
                "2026-03-10T10:30:00",
                "2026-03-18T14:00:00",
                "2026-03-26T09:15:00",
            ]
            for dt_value in seed_dates:
                if dt_value in existing_scheduled_dates:
                    continue
                conn.execute(
                    """
                    INSERT INTO appointments
                    (appointment_id, patient_id, date_time, location, reason, notes, status, provider, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(uuid.uuid4()),
                        target_patient["patient_id"],
                        dt_value,
                        "Downtown Clinic",
                        random.choice(reasons),
                        "Bring insurance card",
                        "scheduled",
                        "Dr. Lee",
                        now,
                        now,
                    ),
                )
        conn.commit()


def log_event(patient_id: Optional[str], event_type: str, payload: Dict[str, Any], status: str) -> None:
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO audit_log (log_id, patient_id, event_type, payload, status, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                str(uuid.uuid4()),
                patient_id,
                event_type,
                json.dumps(payload),
                status,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()


def get_patient(patient_id: str, dob: str) -> Optional[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM patients WHERE patient_id = ? AND dob = ?", (patient_id, dob)
        ).fetchone()


def get_patients_by_last_name_dob(last_name: str, dob: str) -> List[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM patients WHERE lower(name) LIKE ? AND dob = ?",
            (f"% {last_name.lower()}", dob),
        ).fetchall()


def get_patient_by_id(patient_id: str) -> Optional[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()


def list_appointments(patient_id: str) -> List[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM appointments WHERE patient_id = ? AND status = 'scheduled' ORDER BY date_time",
            (patient_id,),
        ).fetchall()


def get_appointment(appointment_id: str) -> Optional[sqlite3.Row]:
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM appointments WHERE appointment_id = ?",
            (appointment_id,),
        ).fetchone()


def cancel_appointment(appointment_id: str) -> str:
    with get_conn() as conn:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE appointments SET status = 'canceled', updated_at = ? WHERE appointment_id = ?",
            (now, appointment_id),
        )
        conn.commit()
    return "Appointment canceled."


def cancel_all_appointments(patient_id: str) -> str:
    with get_conn() as conn:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "UPDATE appointments SET status = 'canceled', updated_at = ? WHERE patient_id = ? AND status = 'scheduled'",
            (now, patient_id),
        )
        conn.commit()
    return "All appointments have been canceled."


def reschedule_appointment(
    appointment_id: str, new_datetime: str, reason: Optional[str] = None
) -> str:
    with get_conn() as conn:
        now = datetime.now(timezone.utc).isoformat()
        if reason:
            conn.execute(
                "UPDATE appointments SET date_time = ?, reason = ?, updated_at = ? WHERE appointment_id = ?",
                (new_datetime, reason, now, appointment_id),
            )
        else:
            conn.execute(
                "UPDATE appointments SET date_time = ?, updated_at = ? WHERE appointment_id = ?",
                (new_datetime, now, appointment_id),
            )
        conn.commit()
    return f"Appointment rescheduled to {new_datetime} {TIMEZONE_LABEL}."


def add_appointment_note(appointment_id: str, note: str) -> None:
    if not note:
        return
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT notes FROM appointments WHERE appointment_id = ?",
            (appointment_id,),
        ).fetchone()
        current = (existing["notes"] if existing else "") or ""
        combined = (current + "\n" + note).strip() if current else note.strip()
        conn.execute(
            "UPDATE appointments SET notes = ?, updated_at = ? WHERE appointment_id = ?",
            (combined, datetime.now(timezone.utc).isoformat(), appointment_id),
        )
        conn.commit()


def create_appointment(
    patient_id: str,
    date_time: str,
    location: str,
    reason: str,
    notes: Optional[str] = None,
    provider: Optional[str] = None,
) -> str:
    appointment_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO appointments
            (appointment_id, patient_id, date_time, location, reason, notes, status, provider, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                appointment_id,
                patient_id,
                date_time,
                location,
                reason,
                notes or "",
                "scheduled",
                provider or "TBD",
                now,
                now,
            ),
        )
        conn.commit()
    return f"Appointment scheduled for {date_time} {TIMEZONE_LABEL}."


def get_preparation_instructions(reason: str) -> str:
    templates = {
        "annual checkup": "Arrive 10 minutes early, bring ID and insurance card, and bring a list of medications.",
        "blood work": "Drink water beforehand and bring any lab orders. Follow fasting instructions if given.",
        "imaging": "Wear comfortable clothing and remove metal accessories before your appointment.",
    }
    reason_key = (reason or "").strip().lower()
    for key, instructions in templates.items():
        if key in reason_key:
            return instructions
    return "Arrive 10 minutes early, bring ID and insurance card, and bring a list of medications."
