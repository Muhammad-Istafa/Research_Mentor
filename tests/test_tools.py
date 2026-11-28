"""Offline unit tests for deterministic tools, SQLite Research OS, FastAPI, and MCP servers."""

from __future__ import annotations

import asyncio
import os
import sqlite3
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from research_mentor import config, database
from research_mentor.config import ACADEMIX_DIR, SERPAPI_MCP_DIR, resolve_uv_executable
from research_mentor.fallback_builder import (
    dedupe_and_cap_papers,
    extract_prerequisites_from_papers,
    parse_papers_from_tool_payload,
)
from research_mentor.mcp_clients import build_academix_toolset, build_filesystem_toolset
from research_mentor.tools import (
    _build_topic_search_queries,
    calculate_professor_fit_score,
    calculate_readiness_score,
    extract_text_from_cv_pdf,
    find_university_professors,
    generate_ics_roadmap,
    log_adaptation_event,
    score_institution_candidate,
)
from server import app as server_module


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing `text` without external deps."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET\n".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"endstream\nendobj\n"
        ),
    ]
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    body.extend(b"0000000000 65535 f \n")
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    body.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(body)


def test_calculate_readiness_score_exact_and_partial() -> None:
    required = [
        "Python",
        "Linear Algebra",
        "Basic CNNs",
        "PyTorch",
        "Self-Attention",
        "Medical Image Segmentation",
    ]
    student = ["python", "Linear Algebra", "Basic CNNs"]
    partial = ["PyTorch"]

    result = calculate_readiness_score(required, student, partial)

    assert result["matched_skills"] == ["Python", "Linear Algebra", "Basic CNNs"]
    assert result["partial_skills"] == ["PyTorch"]
    assert result["missing_prerequisites"] == [
        "Self-Attention",
        "Medical Image Segmentation",
    ]
    # (3 * 1.0 + 1 * 0.5) / 6 * 100 = 58.333... -> 58
    assert result["readiness_percent"] == 58
    # missing (2) * 4 + partial (1) * 2 = 10
    assert result["estimated_prep_hours"] == 10


def test_calculate_readiness_score_edge_cases() -> None:
    empty = calculate_readiness_score([], ["Python"])
    assert empty["readiness_percent"] == 0
    assert empty["estimated_prep_hours"] == 0

    # Student skill already matched must not also count as partial.
    dedup = calculate_readiness_score(
        ["Python", "PyTorch (basic)"],
        ["Python", "PyTorch"],
        ["PyTorch"],
    )
    assert dedup["readiness_percent"] == 100
    assert dedup["partial_skills"] == []
    assert dedup["missing_prerequisites"] == []


def test_calculate_professor_fit_score() -> None:
    prof_topics = [
        "Vision Transformers",
        "Medical Image Segmentation",
        "Python",
        "3D Point Clouds",
    ]
    student_skills = ["Python", "CNNs"]
    student_interests = ["Vision Transformers", "Medical AI"]

    fit = calculate_professor_fit_score(prof_topics, student_skills, student_interests)
    assert fit["fit_percent"] == 62
    assert "Vision Transformers" in fit["matched_strengths"]
    assert "Python" in fit["matched_strengths"]
    assert "3D Point Clouds" in fit["skill_gaps"]

    empty_fit = calculate_professor_fit_score([], student_skills, student_interests)
    assert empty_fit["fit_percent"] == 0


def test_generate_ics_roadmap_rfc5545() -> None:
    tasks = [
        {
            "week_number": 1,
            "task_title": "PyTorch & Self-Attention Bootcamp, Part 1",
            "task_type": "prerequisite",
            "estimated_hours": 4,
        },
        {
            "week_number": 2,
            "task_title": "Read Survey: ViTs in Medical Imaging",
            "task_type": "survey",
            "estimated_hours": 3,
        },
    ]
    ics = generate_ics_roadmap("Vision Transformers in Medical AI", tasks)

    assert "BEGIN:VCALENDAR" in ics
    assert "VERSION:2.0" in ics
    assert ics.count("BEGIN:VEVENT") == 2
    assert ics.count("END:VEVENT") == 2
    assert "END:VCALENDAR" in ics
    assert r"Part 1" in ics
    assert r"\," in ics  # comma escaped per RFC-5545

    tomorrow_str = (date.today() + timedelta(days=1)).strftime("%Y%m%d")
    assert f"DTSTART:{tomorrow_str}T090000" in ics
    assert f"DTEND:{tomorrow_str}T110000" in ics


def test_extract_text_from_cv_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "student_cv.pdf"
    pdf_path.write_bytes(_build_minimal_pdf("Skills: Python, Linear Algebra, PyTorch"))

    extracted = extract_text_from_cv_pdf(str(pdf_path))
    assert "Python" in extracted
    assert "Linear Algebra" in extracted
    assert "PyTorch" in extracted

    missing = extract_text_from_cv_pdf(str(tmp_path / "does_not_exist.pdf"))
    assert missing.startswith("Error: CV PDF not found")


def test_sqlite_research_os_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "research_os_test.db"

    # Turn 1: initial profile
    p1 = database.upsert_student_profile(
        name="Maya Chen",
        academic_level="2nd-year CS",
        skills=["Python", "Linear Algebra"],
        interests=["Computer Vision"],
        db_path=db_file,
    )
    assert p1["name"] == "Maya Chen"
    assert p1["skills"] == ["Python", "Linear Algebra"]

    # Turn 2: merge new skill without losing earlier skills
    p2 = database.upsert_student_profile(
        skills=["Basic CNNs", "python"],
        interests=["Medical AI"],
        db_path=db_file,
    )
    assert p2["name"] == "Maya Chen"
    assert p2["skills"] == ["Python", "Linear Algebra", "Basic CNNs"]
    assert p2["interests"] == ["Computer Vision", "Medical AI"]

    # Save full session bundle including missing citations (None -> N/A on read)
    saved = database.save_session_bundle(
        topic="Vision Transformers for Medical AI",
        readiness_score=58,
        missing_skills=["Self-Attention", "Medical Image Segmentation"],
        matched_skills=["Python", "Linear Algebra", "Basic CNNs"],
        partial_skills=["PyTorch"],
        estimated_prep_hours=10,
        mermaid_graph='flowchart TD\n  P1["ViT (2020)"] --> P2["TransUNet (2021)"]',
        papers=[
            {
                "paper_id": "W1",
                "title": "An Image is Worth 16x16 Words",
                "authors": "Alexey Dosovitskiy et al.",
                "year": 2020,
                "venue": "ICLR",
                "citations": 42000,
                "doi_or_url": "https://arxiv.org/abs/2010.11929",
                "role_in_lineage": "Foundational ViT",
                "abstract_snippet": "Applies pure transformer to image patches.",
            },
            {
                "paper_id": "W2",
                "title": "TransUNet",
                "authors": "Jieneng Chen et al.",
                "year": 2021,
                "venue": "",
                "citations": None,
                "doi_or_url": "https://arxiv.org/abs/2102.04306",
                "role_in_lineage": "Medical ViT + U-Net bridge",
                "abstract_snippet": "Combines Transformer with U-Net.",
            },
        ],
        paper_edges=[
            {
                "source_paper_id": "W1",
                "target_paper_id": "W2",
                "evolution_note": "Adapts ViT encoder into medical U-Net segmentation.",
            }
        ],
        professors=[
            {
                "name": "Alan Yuille",
                "affiliation": "Johns Hopkins University",
                "source_url": "https://scholar.google.com/",
                "recent_focus": "Medical Image Segmentation, Transformers",
                "fit_score": 75,
                "matched_skills": ["CNNs", "Medical AI"],
                "missing_skills": ["3D Registration"],
                "cold_email_draft": "Dear Prof. Yuille, I read TransUNet...",
            }
        ],
        roadmap_tasks=[
            {
                "week_number": 1,
                "task_title": "Self-Attention Math & PyTorch Lab",
                "task_type": "prerequisite",
                "estimated_hours": 4,
                "status": "pending",
            }
        ],
        db_path=db_file,
    )
    assert saved["papers_saved"] == 2
    assert saved["edges_saved"] == 1
    assert saved["professors_saved"] == 1
    assert saved["tasks_saved"] == 1

    ws = database.fetch_latest_workspace(db_path=db_file)
    assert ws["student_profile"]["name"] == "Maya Chen"
    session = ws["latest_session"]
    assert session is not None
    assert session["topic"] == "Vision Transformers for Medical AI"
    assert session["papers"][1]["citations"] == database.NA_VALUE
    assert session["papers"][1]["venue"] == database.NA_VALUE

    task_id = session["roadmap_tasks"][0]["id"]
    assert database.update_roadmap_task_status(task_id, "done", db_path=db_file) is True
    ws_after = database.fetch_latest_workspace(db_path=db_file)
    assert ws_after["latest_session"]["roadmap_tasks"][0]["status"] == "done"


def test_log_adaptation_event() -> None:
    event = log_adaptation_event(
        stage="citation_lineage",
        reason="OpenAlex returned 0 edges",
        fallback_action="Switched to chronological Academix search",
    )
    assert event["logged"] == "true"
    assert event["stage"] == "citation_lineage"


def test_fastapi_endpoints_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temp_db = tmp_path / "api_test.db"
    temp_ws = tmp_path / "student_workspace"
    temp_ws.mkdir()
    (temp_ws / ".gitkeep").write_text("", encoding="utf-8")
    (temp_ws / "references.bib").write_text("@article{test2024,\n  title={Test}\n}\n", encoding="utf-8")

    monkeypatch.setattr(database, "DB_PATH", temp_db)
    monkeypatch.setattr(server_module, "STUDENT_WORKSPACE_DIR", temp_ws)

    with TestClient(server_module.app) as client:
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "Research Mentor Agent" in r_index.text

        r_railway_health = client.get("/health")
        assert r_railway_health.status_code == 200
        assert r_railway_health.json() == {"status": "ok"}

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ws = client.get("/api/workspace")
        assert r_ws.status_code == 200
        ws_json = r_ws.json()
        assert [f["name"] for f in ws_json["workspace_files"]] == ["references.bib"]

        r_file = client.get("/api/files/references.bib")
        assert r_file.status_code == 200
        assert "@article{test2024" in r_file.text

        # Path traversal & .gitkeep must be blocked
        assert client.get("/api/files/.gitkeep").status_code == 404
        assert client.get("/api/files/..%2F.env").status_code == 404

        # PDF upload endpoint
        pdf_bytes = _build_minimal_pdf("Experience with Python and FastAPI")
        r_cv = client.post(
            "/api/upload-cv",
            files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
        )
        assert r_cv.status_code == 200
        assert "Python" in r_cv.json()["extracted_text"]


def test_mcp_servers_spawn_without_errors() -> None:
    """Verify Academix and Filesystem MCP servers start & expose filtered tools, plus serpapi-mcp imports."""
    ax_ts = build_academix_toolset()
    fs_ts = build_filesystem_toolset()

    async def _check_mcp() -> tuple[list[str], list[str]]:
        try:
            ax = await ax_ts.get_tools()
            fs = await fs_ts.get_tools()
            return sorted(t.name for t in ax), sorted(t.name for t in fs)
        finally:
            await ax_ts.close()
            await fs_ts.close()

    ax_names, fs_names = asyncio.run(_check_mcp())
    assert "academic_search_papers" in ax_names
    assert "academic_get_bibtex" in ax_names
    assert fs_names == ["create_directory", "list_directory", "read_file", "write_file"]

    # Also verify cloned serpapi-mcp stdio module imports cleanly with zero syntax/dependency errors.
    assert ACADEMIX_DIR.exists()
    assert SERPAPI_MCP_DIR.exists()
    proc = subprocess.run(
        [
            resolve_uv_executable(),
            "run",
            "--directory",
            str(SERPAPI_MCP_DIR.resolve()),
            "--frozen",
            "--no-dev",
            "python",
            "-c",
            "import src.stdio; print('serpapi-mcp-ok')",
        ],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        timeout=45,
        env={**os.environ, "SERPAPI_API_KEY": "test_placeholder"},
    )
    assert proc.returncode == 0, f"serpapi-mcp import check failed: {proc.stderr}"
    assert "serpapi-mcp-ok" in proc.stdout


def test_fallback_parser_and_paper_cap() -> None:
    """Verify real MCP paper parsing and strict 10-paper credit cap."""
    md_payload = {
        "result": {
            "content": [
                {
                    "type": "text",
                    "text": (
                        "1. **Explaining and Harnessing Adversarial Examples**\n"
                        "   *Authors*: Ian J. Goodfellow, Jonathon Shlens\n"
                        "   *Year*: 2014\n"
                        "   *Citations*: 25000\n"
                        "   *arXiv*: 1412.6572\n"
                        "   *Abstract*: Neural networks are vulnerable to adversarial perturbation.\n"
                        "   *ID*: `W2963207607`"
                    ),
                }
            ]
        }
    }
    parsed = parse_papers_from_tool_payload("academic_search_papers", md_payload)
    assert len(parsed) == 1
    assert parsed[0]["paper_id"] == "W2963207607"
    assert parsed[0]["year"] == 2014
    assert parsed[0]["citations"] == 25000

    many = [{"paper_id": f"P{i}", "title": f"Paper {i}"} for i in range(15)] + [
        {"paper_id": "P0_dup", "title": "Paper 0"}
    ]
    capped = dedupe_and_cap_papers(many, max_papers=10)
    assert len(capped) == 10

    prereqs = extract_prerequisites_from_papers(parsed, "adversarial attacks on deep learning")
    assert "Adversarial Machine Learning" in prereqs
    assert "Neural Networks" in prereqs


def test_institution_scoring_and_topic_queries() -> None:
    """Verify deterministic institution acronym scoring and empty-university guard."""
    fast_nuces_inst = {
        "id": "https://openalex.org/I201384688",
        "display_name": "National University of Computer and Emerging Sciences",
        "display_name_acronyms": ["NUCES"],
        "display_name_alternatives": ["FAST", "FAST-NU", "Foundation for Advancement of Science and Technology"],
        "works_count": 7148,
    }
    unrelated_inst = {
        "id": "https://openalex.org/I999999",
        "display_name": "Fast Institute of Unrelated Crafts",
        "display_name_acronyms": ["FIUC"],
        "display_name_alternatives": ["Fast"],
        "works_count": 120,
    }
    fast_score = score_institution_candidate("FAST NUCES", fast_nuces_inst)
    other_score = score_institution_candidate("FAST NUCES", unrelated_inst)
    assert fast_score > other_score
    assert fast_score >= 90.0

    queries = _build_topic_search_queries("adversarial attacks on deep learning cyber security")
    assert len(queries) >= 2
    assert queries[0] == "adversarial attacks on deep learning cyber security"

    skipped = find_university_professors("", "Deep Learning")
    assert skipped["status"] == "skipped"
    assert skipped["professors"] == []


def test_sqlite_university_and_professor_stats_persistence(tmp_path: Path) -> None:
    """Verify university, h_index, and works_count round-trip & schema migration in SQLite."""
    db_file = tmp_path / "legacy_research_os.db"

    # Simulate an older DB without university / h_index / works_count columns.
    with sqlite3.connect(db_file) as conn:
        conn.executescript(
            """
            CREATE TABLE student_profiles (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL DEFAULT '',
                academic_level TEXT NOT NULL DEFAULT '',
                skills_json TEXT NOT NULL DEFAULT '[]',
                interests_json TEXT NOT NULL DEFAULT '[]',
                dislikes_json TEXT NOT NULL DEFAULT '[]',
                cv_summary TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL
            );
            CREATE TABLE research_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                readiness_score REAL NOT NULL,
                missing_skills_json TEXT NOT NULL DEFAULT '[]',
                mermaid_graph TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );
            CREATE TABLE papers (
                paper_id TEXT NOT NULL,
                session_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                authors TEXT NOT NULL DEFAULT '',
                year INTEGER,
                venue TEXT NOT NULL DEFAULT '',
                citations INTEGER,
                doi_or_url TEXT NOT NULL DEFAULT '',
                role_in_lineage TEXT NOT NULL DEFAULT '',
                abstract_snippet TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE paper_edges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                source_paper_id TEXT NOT NULL,
                target_paper_id TEXT NOT NULL,
                evolution_note TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE professors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                affiliation TEXT NOT NULL DEFAULT '',
                source_url TEXT NOT NULL DEFAULT '',
                recent_focus TEXT NOT NULL DEFAULT '',
                fit_score REAL NOT NULL DEFAULT 0,
                matched_skills_json TEXT NOT NULL DEFAULT '[]',
                missing_skills_json TEXT NOT NULL DEFAULT '[]',
                cold_email_draft TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE roadmap_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                week_number INTEGER NOT NULL,
                task_title TEXT NOT NULL,
                task_type TEXT NOT NULL DEFAULT 'reading',
                estimated_hours REAL NOT NULL DEFAULT 2,
                status TEXT NOT NULL DEFAULT 'pending'
            );
            """
        )

    profile = database.upsert_student_profile(
        name="Ayesha Khan",
        academic_level="BS CS",
        university="FAST NUCES",
        skills=["Python", "PyTorch"],
        db_path=db_file,
    )
    assert profile["university"] == "FAST NUCES"

    saved = database.save_session_bundle(
        topic="Deep Learning Cyber Security",
        university="FAST NUCES",
        readiness_score=55,
        missing_skills=["Adversarial ML"],
        mermaid_graph="flowchart TD\nP1 --> P2",
        papers=[],
        paper_edges=[],
        professors=[
            {
                "name": "Sufian Hameed",
                "affiliation": "National University of Computer and Emerging Sciences (NUCES)",
                "source_url": "https://openalex.org/A5005835956",
                "recent_focus": "Network Security",
                "h_index": 21,
                "works_count": 59,
                "fit_score": 80,
                "matched_skills": ["Cybersecurity"],
                "missing_skills": [],
                "cold_email_draft": "Dear Prof. Sufian Hameed...",
            },
            {
                "name": "Author Without Stats",
                "affiliation": database.NA_VALUE,
                "source_url": "",
                "recent_focus": "ML",
                "fit_score": 50,
            },
        ],
        roadmap_tasks=[],
        db_path=db_file,
    )

    ws = database.fetch_latest_workspace(db_path=db_file)
    assert ws["student_profile"]["university"] == "FAST NUCES"
    assert ws["latest_session"]["id"] == saved["session_id"]
    assert ws["latest_session"]["university"] == "FAST NUCES"
    profs = ws["latest_session"]["professors"]
    assert profs[0]["h_index"] == 21
    assert profs[0]["works_count"] == 59
    assert profs[1]["h_index"] == database.NA_VALUE
    assert profs[1]["works_count"] == database.NA_VALUE


def test_storage_dir_env_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify STORAGE_DIR redirects SQLite DB_PATH and STUDENT_WORKSPACE_DIR seamlessly."""
    storage_root = tmp_path / "railway_storage"
    monkeypatch.setenv("STORAGE_DIR", str(storage_root))

    resolved_db, resolved_ws = config.ensure_storage_directories()
    assert resolved_db == storage_root.resolve() / "research_os.db"
    assert resolved_ws == storage_root.resolve() / "student_workspace"
    assert resolved_db.parent.exists()
    assert resolved_ws.exists()
    assert database._resolve_db_path() == resolved_db

    monkeypatch.delenv("STORAGE_DIR", raising=False)
    assert config.get_db_path() == config.BASE_DIR / "data" / "research_os.db"
    assert config.get_student_workspace_dir() == config.BASE_DIR / "student_workspace"
