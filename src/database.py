"""Small SQLite database for the History page.

Privacy notes: records are tied to a random browser-session id, NOT to a login, so this is not
secure account storage. Only save what the user explicitly chooses to save. On Streamlit
Community Cloud the file is wiped whenever the app restarts."""
import json
import sqlite3
from datetime import datetime, timezone

from .config import DB_PATH

SCHEMA = """CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    patient_name TEXT,
    mobile TEXT,
    address TEXT,
    glucose_test TEXT,
    glucose_value REAL,
    inputs_json TEXT NOT NULL,
    result_json TEXT NOT NULL)"""


def connect(path=DB_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute(SCHEMA)
    return con


def save_record(session_id, patient, inputs, result, path=DB_PATH):
    """`patient` = dict with optional name, mobile, address, glucose_test, glucose_value."""
    summary = {"risk_group": result["risk_group"],
               "survival": {n: result["horizons"][n] for n in result["horizons"]}}
    with connect(path) as con:
        con.execute(
            "INSERT INTO records (session_id, created_at, patient_name, mobile, address, glucose_test,"
            " glucose_value, inputs_json, result_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (session_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             patient.get("name") or None, patient.get("mobile") or None, patient.get("address") or None,
             patient.get("glucose_test"), patient.get("glucose_value"),
             json.dumps(inputs), json.dumps(summary)))


def list_records(session_id, path=DB_PATH):
    with connect(path) as con:
        rows = con.execute("SELECT * FROM records WHERE session_id = ? ORDER BY id DESC", (session_id,)).fetchall()
    return [dict(r) for r in rows]


def delete_records(session_id, path=DB_PATH):
    with connect(path) as con:
        con.execute("DELETE FROM records WHERE session_id = ?", (session_id,))
