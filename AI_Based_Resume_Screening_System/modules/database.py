
import sqlite3
import json

from pathlib import Path
from datetime import datetime, timezone


# Store database inside the project's data folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATABASE_PATH = (
    PROJECT_ROOT / "data" / "resume_screening.db"
)


def get_connection():
    """Create SQLite database connection."""

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def create_database():
    """Create screening and candidate tables."""

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS screening_sessions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                job_title TEXT NOT NULL,

                job_description TEXT NOT NULL,

                created_at TEXT NOT NULL

            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS candidates (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                session_id INTEGER NOT NULL,

                candidate_name TEXT,

                email TEXT,

                final_score REAL,

                skill_coverage REAL,

                semantic_similarity REAL,

                matched_skills TEXT,

                missing_skills TEXT,

                candidate_rank INTEGER,

                created_at TEXT NOT NULL,

                FOREIGN KEY (session_id)
                REFERENCES screening_sessions(id)
                ON DELETE CASCADE

            )
        """)

    return True


def save_screening_results(
    job_title,
    job_description,
    results
):
    """Save one screening session and its candidates."""

    create_database()

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    with get_connection() as connection:

        cursor = connection.execute("""
            INSERT INTO screening_sessions (
                job_title,
                job_description,
                created_at
            )
            VALUES (?, ?, ?)
        """, (
            job_title,
            job_description,
            timestamp
        ))

        session_id = cursor.lastrowid

        for candidate in results:

            connection.execute("""
                INSERT INTO candidates (

                    session_id,
                    candidate_name,
                    email,
                    final_score,
                    skill_coverage,
                    semantic_similarity,
                    matched_skills,
                    missing_skills,
                    candidate_rank,
                    created_at

                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (

                session_id,

                candidate.get(
                    "candidate_name", "Unknown"
                ),

                candidate.get(
                    "email", "Not Found"
                ),

                candidate.get("final_score", 0),

                candidate.get("skill_coverage", 0),

                candidate.get("semantic_similarity"),

                json.dumps(
                    candidate.get("matched_skills", [])
                ),

                json.dumps(
                    candidate.get("missing_skills", [])
                ),

                candidate.get("rank", 0),

                timestamp

            ))

    return session_id


def get_screening_history():
    """Retrieve previous screening sessions."""

    create_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                s.id,
                s.job_title,
                s.created_at,
                COUNT(c.id) AS candidate_count

            FROM screening_sessions s

            LEFT JOIN candidates c
            ON s.id = c.session_id

            GROUP BY s.id

            ORDER BY s.id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_session_results(session_id):
    """Retrieve candidates from a screening session."""

    create_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT *
            FROM candidates
            WHERE session_id = ?
            ORDER BY candidate_rank ASC
        """, (session_id,)).fetchall()

    results = []

    for row in rows:

        candidate = dict(row)

        candidate["matched_skills"] = json.loads(
            candidate["matched_skills"]
        )

        candidate["missing_skills"] = json.loads(
            candidate["missing_skills"]
        )

        results.append(candidate)

    return results


def delete_screening_session(session_id):
    """Delete a session and its associated candidates."""

    with get_connection() as connection:

        cursor = connection.execute("""
            DELETE FROM screening_sessions
            WHERE id = ?
        """, (session_id,))

    return cursor.rowcount > 0
