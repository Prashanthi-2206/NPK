"""
database.py
Handles all database operations: user accounts and prediction history.
Uses Postgres (Supabase) instead of local SQLite so data survives
Streamlit Cloud container restarts.
"""

import hashlib
from datetime import datetime
import psycopg2
import streamlit as st


def get_connection():
    return psycopg2.connect(st.secrets["DB_URL"])


def init_db():
    """Create tables if they don't already exist."""
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id SERIAL PRIMARY KEY,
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

    cur.execute("""
        CREATE TABLE IF NOT EXISTS symptom_checks (
            id SERIAL PRIMARY KEY,
            username TEXT NOT NULL,
            patient_name TEXT,
            face_drooping BOOLEAN,
            arm_weakness BOOLEAN,
            speech_difficulty BOOLEAN,
            balance_loss BOOLEAN,
            vision_change BOOLEAN,
            symptom_count INTEGER,
            result TEXT,
            created_at TEXT NOT NULL
        )
    """)

    conn.commit()
    cur.close()
    conn.close()


def save_symptom_check(data: dict):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        INSERT INTO symptom_checks (
            username, patient_name, face_drooping, arm_weakness,
            speech_difficulty, balance_loss, vision_change,
            symptom_count, result, created_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        data["username"], data["patient_name"], data["face_drooping"],
        data["arm_weakness"], data["speech_difficulty"], data["balance_loss"],
        data["vision_change"], data["symptom_count"], data["result"],
        datetime.now().isoformat()
    ))
    conn.commit()
    cur.close()
    conn.close()


def get_symptom_history(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT patient_name, symptom_count, result, created_at
        FROM symptom_checks
        WHERE username = %s
        ORDER BY created_at DESC
    """, (username,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def create_user(username: str, password: str) -> bool:
    username = username.strip()
    password = password.strip()
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            "INSERT INTO users (username, password_hash, created_at) VALUES (%s, %s, %s)",
            (username, hash_password(password), datetime.now().isoformat())
        )
        conn.commit()
        return True
    except psycopg2.errors.UniqueViolation:
        conn.rollback()
        return False
    finally:
        cur.close()
        conn.close()


def verify_user(username: str, password: str) -> bool:
    username = username.strip()
    password = password.strip()
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT password_hash FROM users WHERE username = %s", (username,))
    row = cur.fetchone()
    cur.close()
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
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """, (
        data["username"], data["patient_name"], data["age"], data["gender"],
        data["hypertension"], data["heart_disease"], data["ever_married"],
        data["work_type"], data["residence_type"], data["avg_glucose_level"],
        data["bmi"], data["smoking_status"], data["risk_probability"],
        data["risk_label"], datetime.now().isoformat()
    ))
    conn.commit()
    cur.close()
    conn.close()


def get_history(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT patient_name, age, gender, risk_probability, risk_label, created_at
        FROM predictions
        WHERE username = %s
        ORDER BY created_at DESC
    """, (username,))
    rows = cur.fetchall()
    cur.close()
    conn.close()
    return rows


def get_summary_stats(username: str):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM predictions WHERE username = %s", (username,))
    total = cur.fetchone()[0]
    cur.execute(
        "SELECT COUNT(*) FROM predictions WHERE username = %s AND risk_label = 'High Risk'",
        (username,)
    )
    high_risk = cur.fetchone()[0]
    cur.execute(
        "SELECT created_at FROM predictions WHERE username = %s ORDER BY created_at DESC LIMIT 1",
        (username,)
    )
    row = cur.fetchone()
    last_screen = row[0] if row else "No screenings yet"
    cur.close()
    conn.close()
    return {"total": total, "high_risk": high_risk, "last_screening": last_screen}
