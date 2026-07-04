import sqlite3
from pathlib import Path
from typing import Optional


DATABASE_PATH = Path("ResumeDB.db")


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DATABASE_PATH)


def create_database() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resume_link (
                user_email TEXT PRIMARY KEY,
                link TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_user_record(user_email: str, file_link: str) -> None:
    create_database()

    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO resume_link (user_email, link)
            VALUES (?, ?)
            """,
            (user_email, file_link),
        )


def get_user_record(user_email: str) -> Optional[tuple[str, str, str]]:
    create_database()

    with get_connection() as conn:
        cursor = conn.execute(
            "SELECT user_email, link, created_at FROM resume_link WHERE user_email = ?",
            (user_email,),
        )
        return cursor.fetchone()
