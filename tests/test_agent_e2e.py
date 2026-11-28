"""Live end-to-end integration test executed after API keys are configured in .env."""

from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path

import pytest
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from research_mentor import database
from research_mentor.agent import build_root_agent, root_agent
from research_mentor.config import (
    FALLBACK_GEMINI_MODELS,
    STUDENT_WORKSPACE_DIR,
    get_gemini_model,
    get_google_api_key,
)
from research_mentor.mcp_clients import active_mcp_toolsets


@pytest.mark.asyncio
async def test_live_research_mentor_e2e() -> None:
    """Execute a live student research onboarding query via Google ADK + MCP servers."""
    if not get_google_api_key():
        pytest.skip("GOOGLE_API_KEY not configured in .env; skipping live E2E test.")

    database.init_db()
    session_service = InMemorySessionService()

    prompt = (
        "Hi! My name is Maya Chen and I am a 2nd-year CS undergraduate. "
        "My current technical skills are: Python, Linear Algebra, Basic CNNs, NumPy. "
        "My interests are: Vision Transformers, Medical AI. "
        "I want to start research in Vision Transformers for Medical Image Segmentation. "
        "Please run the complete 6-step Research Mentor workflow using real papers and authors, "
        "persist everything to SQLite, and write all 5 Research Starter Pack files into student_workspace/."
    )
    message = types.Content(role="user", parts=[types.Part.from_text(text=prompt)])

    primary_model = get_gemini_model()
    models_to_try = [primary_model] + [
        m for m in FALLBACK_GEMINI_MODELS if m != primary_model
    ]

    tool_calls: list[str] = []
    final_chunks: list[str] = []
    used_model = primary_model

    try:
        for idx, model_name in enumerate(models_to_try):
            active_agent = root_agent if idx == 0 else build_root_agent(model=model_name)
            runner = Runner(
                app_name="research_mentor_e2e",
                agent=active_agent,
                session_service=session_service,
                auto_create_session=True,
            )
            used_model = model_name
            succeeded = False
            for rate_attempt in range(3):
                tool_calls.clear()
                final_chunks.clear()
                t_start = time.time()
                print(f"\n[E2E] Running with model={model_name} (attempt {rate_attempt + 1})", flush=True)
                try:
                    async for event in runner.run_async(
                        user_id="e2e_student",
                        session_id=f"e2e_session_{idx + 1}_{rate_attempt}",
                        new_message=message,
                    ):
                        if getattr(event, "error_message", None):
                            err_msg = str(event.error_message)
                            err_code = str(getattr(event, "error_code", "") or "")
                            print(f"[{time.time() - t_start:.1f}s] Event error: {err_code} {err_msg}", flush=True)
                            if any(
                                tok in f"{err_code} {err_msg}"
                                for tok in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "404", "NOT_FOUND", "429", "RESOURCE_EXHAUSTED")
                            ):
                                raise RuntimeError(f"{err_code} {err_msg}")
                        content = getattr(event, "content", None)
                        parts = getattr(content, "parts", None) if content else None
                        if not parts:
                            continue
                        for part in parts:
                            fc = getattr(part, "function_call", None)
                            if fc is not None:
                                tool_calls.append(fc.name)
                                print(f"[{time.time() - t_start:.1f}s] -> tool_call: {fc.name}", flush=True)
                            fr = getattr(part, "function_response", None)
                            if fr is not None:
                                print(f"[{time.time() - t_start:.1f}s] <- tool_result: {fr.name}", flush=True)
                            text = getattr(part, "text", None)
                            if text and not getattr(part, "thought", False) and event.is_final_response():
                                final_chunks.append(text)
                    succeeded = True
                    break
                except Exception as exc:
                    err_str = str(exc)
                    if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and rate_attempt < 2:
                        print(f"[RateLimit] {model_name} hit 429; sleeping 22s before retry...", flush=True)
                        await asyncio.sleep(22)
                        continue
                    if (
                        any(tok in err_str for tok in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED"))
                        and idx + 1 >= len(models_to_try)
                        and rate_attempt < 2
                    ):
                        print(f"[Transient] {model_name} hit 503/504; sleeping 10s before retry...", flush=True)
                        await asyncio.sleep(10)
                        continue
                    if (
                        any(tok in err_str for tok in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "404", "NOT_FOUND"))
                        and idx + 1 < len(models_to_try)
                    ):
                        print(f"[Fallback] {model_name} unavailable ({err_str[:120]}); retrying with {models_to_try[idx + 1]}", flush=True)
                        break
                    raise
            if succeeded:
                break
    finally:
        for ts in active_mcp_toolsets:
            try:
                await ts.close()
            except Exception:
                pass

    final_output = "\n".join(final_chunks).strip()
    assert final_output, "Agent produced empty final response."

    # Verify real MCP + deterministic tool calls occurred.
    assert any(t.startswith("academic_") for t in tool_calls), f"No Academix MCP calls: {tool_calls}"
    assert "calculate_readiness_score" in tool_calls
    assert "calculate_professor_fit_score" in tool_calls
    assert "save_research_workspace_to_db" in tool_calls
    assert "generate_ics_roadmap" in tool_calls
    assert "write_file" in tool_calls

    # Verify SQLite Research OS persisted real rows.
    ws = database.fetch_latest_workspace()
    assert ws["student_profile"] is not None
    session = ws["latest_session"]
    assert session is not None
    assert len(session["papers"]) >= 4
    assert len(session["professors"]) >= 2
    assert len(session["roadmap_tasks"]) >= 4

    # Verify all 5 Research Starter Pack files exist and are non-empty.
    required_files = [
        "profile.json",
        "lineage_graph.md",
        "professor_outreach.md",
        "study_roadmap.ics",
        "references.bib",
    ]
    for fname in required_files:
        fpath: Path = STUDENT_WORKSPACE_DIR / fname
        assert fpath.exists(), f"Missing generated Starter Pack file: {fpath}"
        assert fpath.stat().st_size > 20, f"Starter Pack file too small/empty: {fpath}"

    ics_text = (STUDENT_WORKSPACE_DIR / "study_roadmap.ics").read_text(encoding="utf-8")
    assert "BEGIN:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" in ics_text
    assert "END:VCALENDAR" in ics_text

    bib_text = (STUDENT_WORKSPACE_DIR / "references.bib").read_text(encoding="utf-8")
    assert re.search(r"@\w+\{", bib_text), "references.bib missing valid BibTeX entries"

    print("\n=== E2E VERIFICATION REPORT ===")
    print(f"Model used: {used_model}")
    print(f"Tool calls ({len(tool_calls)}): {tool_calls}")
    print(f"Readiness Score: {session['readiness_score']}% (Prep hours: {session['estimated_prep_hours']})")
    print("Papers saved:")
    for p in session["papers"]:
        print(f"  - [{p['year']}] {p['title']} | Citations: {p['citations']} | URL: {p['doi_or_url']}")
    print("Professors matched:")
    for prof in session["professors"]:
        print(f"  - {prof['name']} ({prof['affiliation']}) | Fit: {prof['fit_score']}%")
