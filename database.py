"""
database.py
Handles all SQLite operations: user accounts and prediction history.
"""

import sqlite3
import hashlib
from datetime import datetime

DB_PATH = "stroke_app.db"


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """Create tables if they don't already exist."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            hypertension TEXT,
            heart_disease TEXT,
            ever_married TEXT,
            work_type TEXT,
            residence_type TEXT,
            avg_glucose_level REAL,
            bmi REAL,
            smoking_status TEXT,
            risk_probability REAL,
            risk_label TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def create_user(username: str, password: str) -> bool:
    """Returns True if user created, False if username already exists."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
            (username, hash_password(password), datetime.now().isoformat())
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def verify_user(username: str, password: str) -> bool:
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT password_hash FROM users WHERE username = ?", (username,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return False
    return row[0] == hash_password(password)


def save_prediction(data: dict):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO predictions (
            username, patient_name, age, gender, hypertension, heart_disease,
            ever_married, work_type, residence_type, avg_glucose_level, bmi,
            smoking_status, risk_probability, risk_label, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data["username"], data["patient_name"], data["age"], data["gender"],
        data["hypertension"], data["heart_disease"], data["ever_married"],
        data["work_type"], data["residence_type"], data["avg_glucose_level"],
        data["bmi"], data["smoking_status"], data["risk_probability"],
        data["risk_label"], datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


def get_history(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT patient_name, age, gender, risk_probability, risk_label, created_at
        FROM predictions
        WHERE username = ?
        ORDER BY created_at DESC
    """, (username,))
    rows = cur.fetchall()
    conn.close()
    return rows


def get_summary_stats(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM predictions WHERE username = ?", (username,))
    total = cur.fetchone()[0]
    cur.execute(
        "SELECT COUNT(*) FROM predictions WHERE username = ? AND risk_label = 'High Risk'",
        (username,)
    )
    high_risk = cur.fetchone()[0]
    cur.execute(
        "SELECT created_at FROM predictions WHERE username = ? ORDER BY created_at DESC LIMIT 1",
        (username,)
    )
    row = cur.fetchone()
    last_screen = row[0] if row else "No screenings yet"
    conn.close()
    return {"total": total, "high_risk": high_risk, "last_screening": last_screen}
