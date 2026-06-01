"""
Database Module - db.py
Stores user queries, logs, chat histories, training data, and system analytics.
Uses SQLite for prototype phase (PostgreSQL-ready for production).
"""

import sqlite3
import os
import logging
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "chatbot.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    # Users table - with bcrypt hashed passwords (ethical consideration: no plain-text)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT DEFAULT (datetime('now')),
            is_admin INTEGER DEFAULT 0,
            consent_given INTEGER DEFAULT 0
        )
    """)

    # Chat sessions
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            user_id INTEGER,
            started_at TEXT DEFAULT (datetime('now')),
            ended_at TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    # Chat messages / interaction log
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            sender TEXT NOT NULL,
            message TEXT NOT NULL,
            intent TEXT,
            confidence REAL,
            response_time_ms REAL,
            timestamp TEXT DEFAULT (datetime('now'))
        )
    """)

    # System logs - performance data (response time, uptime, errors)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_level TEXT NOT NULL,
            module TEXT NOT NULL,
            message TEXT NOT NULL,
            response_time_ms REAL,
            timestamp TEXT DEFAULT (datetime('now'))
        )
    """)

    # Analytics - aggregated performance metrics
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analytics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            metric_name TEXT NOT NULL,
            metric_value REAL NOT NULL,
            recorded_at TEXT DEFAULT (datetime('now'))
        )
    """)

    conn.commit()
    conn.close()
    logging.info("Database initialized successfully.")

def log_message(session_id: str, sender: str, message: str, intent: str = None,
                confidence: float = None, response_time_ms: float = None):
    conn = get_connection()
    conn.execute("""
        INSERT INTO chat_messages (session_id, sender, message, intent, confidence, response_time_ms)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (session_id, sender, message, intent, confidence, response_time_ms))
    conn.commit()
    conn.close()

def log_system_event(level: str, module: str, message: str, response_time_ms: float = None):
    conn = get_connection()
    conn.execute("""
        INSERT INTO system_logs (log_level, module, message, response_time_ms)
        VALUES (?, ?, ?, ?)
    """, (level, module, message, response_time_ms))
    conn.commit()
    conn.close()

def get_chat_history(session_id: str):
    conn = get_connection()
    rows = conn.execute("""
        SELECT sender, message, intent, confidence, response_time_ms, timestamp
        FROM chat_messages WHERE session_id = ? ORDER BY id ASC
    """, (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_all_sessions_stats():
    conn = get_connection()
    stats = conn.execute("""
        SELECT
            COUNT(DISTINCT session_id) as total_sessions,
            COUNT(*) as total_messages,
            AVG(CASE WHEN sender='bot' THEN response_time_ms END) as avg_response_ms,
            MIN(CASE WHEN sender='bot' THEN response_time_ms END) as min_response_ms,
            MAX(CASE WHEN sender='bot' THEN response_time_ms END) as max_response_ms
        FROM chat_messages
    """).fetchone()
    conn.close()
    return dict(stats) if stats else {}

def get_intent_distribution():
    conn = get_connection()
    rows = conn.execute("""
        SELECT intent, COUNT(*) as count
        FROM chat_messages
        WHERE sender='bot' AND intent IS NOT NULL
        GROUP BY intent ORDER BY count DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_system_logs(limit: int = 100):
    conn = get_connection()
    rows = conn.execute("""
        SELECT * FROM system_logs ORDER BY id DESC LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def create_user(username: str, email: str, password_hash: str, consent: bool = False):
    conn = get_connection()
    try:
        conn.execute("""
            INSERT INTO users (username, email, password_hash, consent_given)
            VALUES (?, ?, ?, ?)
        """, (username, email, password_hash, 1 if consent else 0))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def get_user_by_email(email: str):
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    conn.close()
    return dict(row) if row else None
