"""SQLite persistent Research OS database layer."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from . import config
from .config import DB_PATH

_INITIAL_DEFAULT_DB_PATH = DB_PATH

NA_VALUE = "N/A (not provided by source)"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS student_profiles (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    academic_level TEXT NOT NULL DEFAULT '',
    university TEXT NOT NULL DEFAULT '',
    skills_json TEXT NOT NULL DEFAULT '[]',
    interests_json TEXT NOT NULL DEFAULT '[]',
    dislikes_json TEXT NOT NULL DEFAULT '[]',
    cv_summary TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    university TEXT NOT NULL DEFAULT '',
    readiness_score REAL NOT NULL,
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    matched_skills_json TEXT NOT NULL DEFAULT '[]',
    partial_skills_json TEXT NOT NULL DEFAULT '[]',
    estimated_prep_hours REAL NOT NULL DEFAULT 0,
    mermaid_graph TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT NOT NULL,
    session_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '',
    year INTEGER,
    venue TEXT NOT NULL DEFAULT '',
    citations INTEGER,
    doi_or_url TEXT NOT NULL DEFAULT '',
    role_in_lineage TEXT NOT NULL DEFAULT '',
    abstract_snippet TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (session_id, paper_id),
    FOREIGN KEY (session_id) REFERENCES research_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS paper_edges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    source_paper_id TEXT NOT NULL,
    target_paper_id TEXT NOT NULL,
    evolution_note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (session_id) REFERENCES research_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS professors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    affiliation TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    recent_focus TEXT NOT NULL DEFAULT '',
    h_index INTEGER,
    works_count INTEGER,
    fit_score REAL NOT NULL DEFAULT 0,
    matched_skills_json TEXT NOT NULL DEFAULT '[]',
    missing_skills_json TEXT NOT NULL DEFAULT '[]',
    cold_email_draft TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (session_id) REFERENCES research_sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS roadmap_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    week_number INTEGER NOT NULL,
    task_title TEXT NOT NULL,
    task_type TEXT NOT NULL DEFAULT 'reading',
    estimated_hours REAL NOT NULL DEFAULT 2,
    status TEXT NOT NULL DEFAULT 'pending',
    FOREIGN KEY (session_id) REFERENCES research_sessions(id) ON DELETE CASCADE
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    if db_path is not None:
        path = Path(db_path)
    elif DB_PATH != _INITIAL_DEFAULT_DB_PATH:
        path = Path(DB_PATH)
    else:
        path = config.get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and dict-like rows."""
    resolved = _resolve_db_path(db_path)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Create all Research OS tables if they do not exist."""
    resolved = _resolve_db_path(db_path)
    with get_connection(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
        # Ensure newer helper columns exist if an older DB file already existed.
        migrations = {
            "student_profiles": (("university", "TEXT NOT NULL DEFAULT ''"),),
            "research_sessions": (
                ("university", "TEXT NOT NULL DEFAULT ''"),
                ("matched_skills_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("partial_skills_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("estimated_prep_hours", "REAL NOT NULL DEFAULT 0"),
            ),
            "professors": (
                ("h_index", "INTEGER"),
                ("works_count", "INTEGER"),
            ),
        }
        for table_name, columns in migrations.items():
            existing_cols = {
                row["name"]
                for row in conn.execute(f"PRAGMA table_info({table_name});").fetchall()
            }
            for col_name, col_def in columns:
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_def};"
                    )
    return resolved


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in items:
        cleaned = str(raw).strip()
        if not cleaned:
            continue
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def _parse_json_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except json.JSONDecodeError:
        pass
    return []


def _normalize_optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    text = str(value).strip()
    if not text or text.lower().startswith("n/a"):
        return None
    try:
        return int(float(text.replace(",", "")))
    except ValueError:
        return None


def upsert_student_profile(
    *,
    student_id: int = 1,
    name: str = "",
    academic_level: str = "",
    university: str = "",
    skills: list[str] | None = None,
    interests: list[str] | None = None,
    dislikes: list[str] | None = None,
    cv_summary: str = "",
    merge: bool = True,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Create or update a persistent student profile in SQLite."""
    init_db(db_path)
    existing = fetch_student_profile(student_id=student_id, db_path=db_path)

    if merge and existing is not None:
        final_name = name.strip() or existing["name"]
        final_level = academic_level.strip() or existing["academic_level"]
        final_university = university.strip() or existing.get("university", "")
        final_skills = _dedupe_preserve_order(
            (existing["skills"] or []) + (skills or [])
        )
        final_interests = _dedupe_preserve_order(
            (existing["interests"] or []) + (interests or [])
        )
        final_dislikes = _dedupe_preserve_order(
            (existing["dislikes"] or []) + (dislikes or [])
        )
        final_cv = cv_summary.strip() or existing["cv_summary"]
    else:
        final_name = name.strip()
        final_level = academic_level.strip()
        final_university = university.strip()
        final_skills = _dedupe_preserve_order(skills or [])
        final_interests = _dedupe_preserve_order(interests or [])
        final_dislikes = _dedupe_preserve_order(dislikes or [])
        final_cv = cv_summary.strip()

    now = _utc_now_iso()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO student_profiles (
                id, name, academic_level, university, skills_json, interests_json,
                dislikes_json, cv_summary, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name = excluded.name,
                academic_level = excluded.academic_level,
                university = excluded.university,
                skills_json = excluded.skills_json,
                interests_json = excluded.interests_json,
                dislikes_json = excluded.dislikes_json,
                cv_summary = excluded.cv_summary,
                updated_at = excluded.updated_at;
            """,
            (
                student_id,
                final_name,
                final_level,
                final_university,
                json.dumps(final_skills),
                json.dumps(final_interests),
                json.dumps(final_dislikes),
                final_cv,
                now,
            ),
        )

    return fetch_student_profile(student_id=student_id, db_path=db_path) or {}


def fetch_student_profile(
    student_id: int = 1, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    """Fetch a student profile by ID, or None if not yet created."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM student_profiles WHERE id = ?;", (student_id,)
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "name": row["name"],
        "academic_level": row["academic_level"],
        "university": row["university"] or "",
        "skills": _parse_json_list(row["skills_json"]),
        "interests": _parse_json_list(row["interests_json"]),
        "dislikes": _parse_json_list(row["dislikes_json"]),
        "cv_summary": row["cv_summary"],
        "updated_at": row["updated_at"],
    }


def save_session_bundle(
    *,
    topic: str,
    readiness_score: float,
    missing_skills: list[str],
    mermaid_graph: str,
    papers: list[dict[str, Any]],
    paper_edges: list[dict[str, Any]],
    professors: list[dict[str, Any]],
    roadmap_tasks: list[dict[str, Any]],
    university: str = "",
    matched_skills: list[str] | None = None,
    partial_skills: list[str] | None = None,
    estimated_prep_hours: float = 0,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Persist a complete research session and all related records atomically."""
    init_db(db_path)
    now = _utc_now_iso()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO research_sessions (
                topic, university, readiness_score, missing_skills_json,
                matched_skills_json, partial_skills_json,
                estimated_prep_hours, mermaid_graph, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                topic.strip(),
                university.strip(),
                float(readiness_score),
                json.dumps(missing_skills or []),
                json.dumps(matched_skills or []),
                json.dumps(partial_skills or []),
                float(estimated_prep_hours),
                mermaid_graph or "",
                now,
            ),
        )
        session_id = int(cursor.lastrowid)

        papers_inserted = 0
        seen_paper_ids: set[str] = set()
        for idx, paper in enumerate(papers or [], start=1):
            paper_id = str(paper.get("paper_id") or f"paper_{idx}").strip()
            if paper_id in seen_paper_ids:
                paper_id = f"{paper_id}_{idx}"
            seen_paper_ids.add(paper_id)

            authors_val = paper.get("authors", "")
            if isinstance(authors_val, list):
                authors_val = ", ".join(str(a) for a in authors_val)

            conn.execute(
                """
                INSERT INTO papers (
                    paper_id, session_id, title, authors, year, venue,
                    citations, doi_or_url, role_in_lineage, abstract_snippet
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    paper_id,
                    session_id,
                    str(paper.get("title") or "").strip(),
                    str(authors_val or NA_VALUE),
                    _normalize_optional_int(paper.get("year")),
                    str(paper.get("venue") or NA_VALUE),
                    _normalize_optional_int(paper.get("citations")),
                    str(paper.get("doi_or_url") or ""),
                    str(paper.get("role_in_lineage") or ""),
                    str(paper.get("abstract_snippet") or ""),
                ),
            )
            papers_inserted += 1

        edges_inserted = 0
        for edge in paper_edges or []:
            src = str(edge.get("source_paper_id") or "").strip()
            dst = str(edge.get("target_paper_id") or "").strip()
            if not src or not dst:
                continue
            conn.execute(
                """
                INSERT INTO paper_edges (
                    session_id, source_paper_id, target_paper_id, evolution_note
                )
                VALUES (?, ?, ?, ?);
                """,
                (session_id, src, dst, str(edge.get("evolution_note") or "")),
            )
            edges_inserted += 1

        professors_inserted = 0
        for prof in professors or []:
            conn.execute(
                """
                INSERT INTO professors (
                    session_id, name, affiliation, source_url, recent_focus,
                    h_index, works_count, fit_score,
                    matched_skills_json, missing_skills_json, cold_email_draft
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    str(prof.get("name") or "").strip(),
                    str(prof.get("affiliation") or NA_VALUE),
                    str(prof.get("source_url") or ""),
                    str(prof.get("recent_focus") or ""),
                    _normalize_optional_int(prof.get("h_index")),
                    _normalize_optional_int(prof.get("works_count")),
                    float(prof.get("fit_score") or 0),
                    json.dumps(prof.get("matched_skills") or []),
                    json.dumps(prof.get("missing_skills") or []),
                    str(prof.get("cold_email_draft") or ""),
                ),
            )
            professors_inserted += 1

        tasks_inserted = 0
        for task in roadmap_tasks or []:
            conn.execute(
                """
                INSERT INTO roadmap_tasks (
                    session_id, week_number, task_title, task_type, estimated_hours, status
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    int(task.get("week_number") or 1),
                    str(task.get("task_title") or "").strip(),
                    str(task.get("task_type") or "reading"),
                    float(task.get("estimated_hours") or 2),
                    str(task.get("status") or "pending"),
                ),
            )
            tasks_inserted += 1

    return {
        "session_id": session_id,
        "papers_saved": papers_inserted,
        "edges_saved": edges_inserted,
        "professors_saved": professors_inserted,
        "tasks_saved": tasks_inserted,
        "created_at": now,
    }


def fetch_session_by_id(
    session_id: int, db_path: Path | str | None = None
) -> dict[str, Any] | None:
    """Fetch a single research session and all linked papers, edges, professors, tasks."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        session_row = conn.execute(
            "SELECT * FROM research_sessions WHERE id = ?;", (session_id,)
        ).fetchone()
        if session_row is None:
            return None

        paper_rows = conn.execute(
            "SELECT * FROM papers WHERE session_id = ? ORDER BY COALESCE(year, 9999), title;",
            (session_id,),
        ).fetchall()
        edge_rows = conn.execute(
            "SELECT * FROM paper_edges WHERE session_id = ? ORDER BY id;",
            (session_id,),
        ).fetchall()
        prof_rows = conn.execute(
            "SELECT * FROM professors WHERE session_id = ? ORDER BY fit_score DESC, id;",
            (session_id,),
        ).fetchall()
        task_rows = conn.execute(
            "SELECT * FROM roadmap_tasks WHERE session_id = ? ORDER BY week_number, id;",
            (session_id,),
        ).fetchall()

    return {
        "id": session_row["id"],
        "topic": session_row["topic"],
        "university": session_row["university"] or "",
        "readiness_score": session_row["readiness_score"],
        "missing_skills": _parse_json_list(session_row["missing_skills_json"]),
        "matched_skills": _parse_json_list(session_row["matched_skills_json"]),
        "partial_skills": _parse_json_list(session_row["partial_skills_json"]),
        "estimated_prep_hours": session_row["estimated_prep_hours"],
        "mermaid_graph": session_row["mermaid_graph"],
        "created_at": session_row["created_at"],
        "papers": [
            {
                "paper_id": r["paper_id"],
                "session_id": r["session_id"],
                "title": r["title"],
                "authors": r["authors"] or NA_VALUE,
                "year": r["year"] if r["year"] is not None else NA_VALUE,
                "venue": r["venue"] or NA_VALUE,
                "citations": r["citations"] if r["citations"] is not None else NA_VALUE,
                "doi_or_url": r["doi_or_url"],
                "role_in_lineage": r["role_in_lineage"],
                "abstract_snippet": r["abstract_snippet"],
            }
            for r in paper_rows
        ],
        "paper_edges": [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "source_paper_id": r["source_paper_id"],
                "target_paper_id": r["target_paper_id"],
                "evolution_note": r["evolution_note"],
            }
            for r in edge_rows
        ],
        "professors": [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "name": r["name"],
                "affiliation": r["affiliation"] or NA_VALUE,
                "source_url": r["source_url"],
                "recent_focus": r["recent_focus"],
                "h_index": r["h_index"] if r["h_index"] is not None else NA_VALUE,
                "works_count": r["works_count"] if r["works_count"] is not None else NA_VALUE,
                "fit_score": r["fit_score"],
                "matched_skills": _parse_json_list(r["matched_skills_json"]),
                "missing_skills": _parse_json_list(r["missing_skills_json"]),
                "cold_email_draft": r["cold_email_draft"],
            }
            for r in prof_rows
        ],
        "roadmap_tasks": [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "week_number": r["week_number"],
                "task_title": r["task_title"],
                "task_type": r["task_type"],
                "estimated_hours": r["estimated_hours"],
                "status": r["status"],
            }
            for r in task_rows
        ],
    }


def fetch_latest_workspace(db_path: Path | str | None = None) -> dict[str, Any]:
    """Return the latest student profile, latest session bundle, and session history."""
    init_db(db_path)
    profile = fetch_student_profile(student_id=1, db_path=db_path)
    with get_connection(db_path) as conn:
        latest_row = conn.execute(
            "SELECT id FROM research_sessions ORDER BY id DESC LIMIT 1;"
        ).fetchone()
        history_rows = conn.execute(
            "SELECT id, topic, university, readiness_score, created_at FROM research_sessions ORDER BY id DESC LIMIT 10;"
        ).fetchall()

    latest_session = (
        fetch_session_by_id(int(latest_row["id"]), db_path=db_path)
        if latest_row is not None
        else None
    )
    return {
        "student_profile": profile,
        "latest_session": latest_session,
        "sessions_history": [
            {
                "id": r["id"],
                "topic": r["topic"],
                "university": r["university"] or "",
                "readiness_score": r["readiness_score"],
                "created_at": r["created_at"],
            }
            for r in history_rows
        ],
    }


def update_roadmap_task_status(
    task_id: int, status: str, db_path: Path | str | None = None
) -> bool:
    """Update completion status of a roadmap task (e.g., pending, in_progress, done)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "UPDATE roadmap_tasks SET status = ? WHERE id = ?;",
            (status.strip(), task_id),
        )
        return cur.rowcount > 0
