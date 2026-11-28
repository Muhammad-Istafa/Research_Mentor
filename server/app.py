"""FastAPI presentation server wrapping Google ADK Runner + SSE trace + Research OS."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from google.adk.runners import RunConfig, Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, Field

from research_mentor import database
from research_mentor.agent import build_root_agent, root_agent
from research_mentor.config import (
    BASE_DIR,
    FALLBACK_GEMINI_MODELS,
    STUDENT_WORKSPACE_DIR,
    ensure_storage_directories,
    get_gemini_model,
    get_google_api_key,
    get_max_llm_calls,
    get_max_papers_budget,
    get_student_workspace_dir,
    get_time_budget_seconds,
)
from research_mentor.fallback_builder import (
    dedupe_and_cap_papers,
    extract_text_from_mcp_result,
    parse_papers_from_tool_payload,
    synthesize_starter_pack_from_real_papers,
)
from research_mentor.mcp_clients import active_mcp_toolsets, get_mcp_status
from research_mentor.tools import extract_text_from_cv_pdf

logger = logging.getLogger(__name__)
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"
_DEFAULT_WORKSPACE_DIR = STUDENT_WORKSPACE_DIR


def _active_workspace_dir() -> Path:
    """Resolve persistent Starter Pack folder while honoring test monkeypatches."""
    if STUDENT_WORKSPACE_DIR != _DEFAULT_WORKSPACE_DIR:
        return STUDENT_WORKSPACE_DIR
    return get_student_workspace_dir()


session_service = InMemorySessionService()
runner = Runner(
    app_name="research_mentor",
    agent=root_agent,
    session_service=session_service,
    auto_create_session=True,
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite schema on startup and cleanly close MCP toolsets on shutdown."""
    ensure_storage_directories()
    database.init_db()
    _active_workspace_dir().mkdir(parents=True, exist_ok=True)
    yield
    for toolset in active_mcp_toolsets:
        try:
            await toolset.close()
        except Exception as exc:  # pragma: no cover - defensive shutdown cleanup
            logger.debug("Ignoring MCP close error during shutdown: %s", exc)


app = FastAPI(
    title="Research Mentor Agent API",
    description="Presentation UI & API wrapping Google ADK Research Mentor Agent + MCPs.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunAgentRequest(BaseModel):
    topic: str = Field(..., min_length=2, description="Target research topic")
    skills: list[str] = Field(default_factory=list)
    academic_level: str = Field(default="")
    student_name: str = Field(default="")
    university: str = Field(default="")
    interests: list[str] = Field(default_factory=list)
    cv_text: str = Field(default="")
    session_id: str = Field(default="research-mentor-web-session")
    max_papers: int = Field(default=10, ge=3, le=15)
    time_budget_seconds: int = Field(default=90, ge=20, le=180)


class TaskStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(pending|in_progress|done)$")


def classify_tool_server(tool_name: str) -> str:
    """Map an ADK/MCP tool name to a human-readable trace server badge."""
    if tool_name.startswith("academic_"):
        return "Academix MCP"
    if tool_name == "search":
        return "Google Scholar MCP"
    if tool_name == "find_university_professors":
        return "OpenAlex Institutional API"
    if tool_name in {"read_file", "write_file", "list_directory", "create_directory"}:
        return "Filesystem MCP"
    if tool_name == "log_adaptation_event":
        return "Adaptation / Fallback"
    return "Deterministic Engine"


def _sse_event(event_name: str, payload: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, default=str)}\n\n"


def _truncate_preview(data: Any, limit: int = 700) -> str:
    if isinstance(data, str):
        text = data
    else:
        try:
            text = json.dumps(data, indent=2, default=str)
        except TypeError:
            text = str(data)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated]"


def _build_student_prompt(req: RunAgentRequest) -> str:
    target_uni = req.university.strip()
    lines = [
        f"Research Topic Goal: {req.topic.strip()}",
        f"Student Name: {req.student_name.strip() or 'Not provided'}",
        f"Academic Level: {req.academic_level.strip() or 'Not provided'}",
        f"Target University (Professors Lookup): {target_uni or 'Not specified (match paper authors)'}",
        f"Current Technical Skills: {', '.join(req.skills) if req.skills else 'Not provided'}",
        f"Additional Research Interests: {', '.join(req.interests) if req.interests else req.topic.strip()}",
        f"Strict Credit Budget: Fetch at most {req.max_papers} papers total and finish within {req.time_budget_seconds}s.",
    ]
    if target_uni:
        lines.append(
            f'Important: Call `find_university_professors(university="{target_uni}", topic="{req.topic.strip()}", limit=5)` '
            "in Turn 1 so the Professor Fit Matrix prioritizes verified faculty from this university."
        )
    if req.cv_text.strip():
        lines.append("\nExtracted CV / Resume Text:\n" + req.cv_text.strip()[:5000])
    lines.append(
        "\nPlease execute the compact 4-turn Research Mentor workflow using real MCP lookups, "
        "deterministic scoring, SQLite persistence, and Starter Pack generation in student_workspace/."
    )
    return "\n".join(lines)


def _build_markdown_summary_from_db(note: str = "") -> str:
    """Render a clean presentation summary from already-persisted SQLite workspace state."""
    ws = database.fetch_latest_workspace()
    session = ws.get("latest_session") or {}
    papers = session.get("papers") or []
    profs = session.get("professors") or []
    matched = session.get("matched_skills") or []
    missing = session.get("missing_skills") or []
    uni = (session.get("university") or "").strip()

    prof_lines = "\n".join(
        f"- **{p['name']}** ({p.get('affiliation') or 'N/A'}) — Fit: **{p.get('fit_score', 0)}%**"
        + (f", h-index: {p.get('h_index')}" if p.get("h_index") not in (None, "", database.NA_VALUE) else "")
        for p in profs[:5]
    ) or "- None recorded"

    notice_block = f"> **Note:** {note}\n\n" if note else ""
    uni_line = f"- **Target University:** {uni}\n" if uni else ""
    return (
        f"### Research Mentor Run Completed — {session.get('topic', 'Research Topic')}\n\n"
        f"{notice_block}"
        f"- **Deterministic Readiness Score:** **{session.get('readiness_score', 0)}%** "
        f"(Est. Prep: **{session.get('estimated_prep_hours', 0)} hrs**)\n"
        f"{uni_line}"
        f"- **Matched Skills:** {', '.join(matched) or 'None'}\n"
        f"- **Missing Prerequisites:** {', '.join(missing) or 'None'}\n"
        f"- **Retrieved Papers:** {len(papers)} saved in SQLite & `lineage_graph.md`\n\n"
        f"#### Matched Professors ({len(profs)})\n{prof_lines}\n\n"
        f"**Starter Pack Saved:** `profile.json`, `lineage_graph.md`, `professor_outreach.md`, "
        f"`study_roadmap.ics`, `references.bib`"
    )


@app.get("/")
async def serve_index() -> FileResponse:
    """Serve the single-page presentation frontend."""
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(FRONTEND_INDEX))


@app.get("/health")
async def railway_health_check() -> dict[str, str]:
    """Lightweight HTTP 200 health endpoint for Railway & container probes."""
    return {"status": "ok"}


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Return server, model, and MCP connectivity status."""
    return {
        "status": "ok",
        "agent": root_agent.name,
        "model": get_gemini_model(),
        "google_api_key_configured": bool(get_google_api_key()),
        "mcp": get_mcp_status(),
    }


@app.post("/api/upload-cv")
async def upload_cv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept a PDF resume upload, extract text via pypdf, and return preview."""
    filename = file.filename or "uploaded_cv.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files (.pdf) are supported.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        extracted = extract_text_from_cv_pdf(tmp_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if extracted.startswith("Error reading PDF") or extracted.startswith("Error: CV PDF"):
        raise HTTPException(status_code=400, detail=extracted)

    return {
        "filename": filename,
        "char_count": len(extracted),
        "extracted_text": extracted,
    }


@app.post("/api/run-agent")
async def run_agent_sse(request: RunAgentRequest) -> StreamingResponse:
    """Stream real-time Google ADK reasoning, MCP tool calls, and final response via SSE."""

    async def event_stream() -> AsyncIterator[str]:
        if not get_google_api_key():
            yield _sse_event(
                "error",
                {
                    "message": (
                        "GOOGLE_API_KEY is missing in .env. Please configure GOOGLE_API_KEY "
                        "and restart or retry."
                    )
                },
            )
            return

        yield _sse_event(
            "status",
            {
                "message": (
                    f"Starting Research Mentor Agent ({get_gemini_model()}) for "
                    f"topic: {request.topic.strip()}"
                )
            },
        )

        prompt_text = _build_student_prompt(request)
        user_content = types.Content(
            role="user", parts=[types.Part.from_text(text=prompt_text)]
        )

        primary_model = get_gemini_model()
        models_to_try = [primary_model] + [
            m for m in FALLBACK_GEMINI_MODELS if m != primary_model
        ]
        max_papers = request.max_papers or get_max_papers_budget()
        budget_secs = request.time_budget_seconds or get_time_budget_seconds()
        deadline = time.monotonic() + budget_secs
        run_cfg = RunConfig(max_llm_calls=get_max_llm_calls())

        collected_papers: list[dict[str, Any]] = []
        collected_bibtex = ""
        collected_readiness: dict[str, Any] | None = None
        workspace_saved_in_run = False
        final_chunks: list[str] = []
        last_error: Exception | None = None
        fallback_reason = ""

        for idx, model_name in enumerate(models_to_try):
            remaining = deadline - time.monotonic()
            if remaining <= 3:
                fallback_reason = (
                    f"Time budget ({budget_secs}s) reached; synthesizing from real retrieved papers"
                )
                break

            active_runner = (
                runner
                if idx == 0
                else Runner(
                    app_name="research_mentor_fallback",
                    agent=build_root_agent(model=model_name),
                    session_service=session_service,
                    auto_create_session=True,
                )
            )
            sid = request.session_id if idx == 0 else f"{request.session_id}-fb-{idx}-{int(time.time())}"
            if idx > 0:
                yield _sse_event(
                    "tool_call",
                    {
                        "tool_name": "log_adaptation_event",
                        "server": "Adaptation / Fallback",
                        "arguments": {
                            "stage": "llm_model_rotation",
                            "reason": f"{models_to_try[idx - 1]} rate-limited/unavailable ({str(last_error)[:140]})",
                            "fallback_action": f"Rotated automatically to {model_name}",
                        },
                    },
                )

            for rate_attempt in range(2):
                remaining = deadline - time.monotonic()
                if remaining <= 3:
                    fallback_reason = (
                        f"Time budget ({budget_secs}s) reached; finalizing retrieved results"
                    )
                    break

                try:
                    async with asyncio.timeout(remaining):
                        async for event in active_runner.run_async(
                            user_id="student",
                            session_id=sid if rate_attempt == 0 else f"{sid}-r{rate_attempt}",
                            new_message=user_content,
                            run_config=run_cfg,
                        ):
                            if getattr(event, "error_message", None):
                                err_msg = str(event.error_message)
                                err_code = str(getattr(event, "error_code", "") or "")
                                if any(
                                    tok in f"{err_code} {err_msg}"
                                    for tok in (
                                        "503",
                                        "UNAVAILABLE",
                                        "504",
                                        "DEADLINE_EXCEEDED",
                                        "404",
                                        "NOT_FOUND",
                                        "429",
                                        "RESOURCE_EXHAUSTED",
                                    )
                                ):
                                    raise RuntimeError(f"{err_code} {err_msg}")
                                yield _sse_event(
                                    "error",
                                    {"message": err_msg, "error_code": err_code or None},
                                )

                            content = getattr(event, "content", None)
                            parts = getattr(content, "parts", None) if content else None
                            if not parts:
                                continue

                            for part in parts:
                                fc = getattr(part, "function_call", None)
                                if fc is not None:
                                    tool_name = getattr(fc, "name", "unknown_tool")
                                    args = dict(getattr(fc, "args", None) or {})
                                    yield _sse_event(
                                        "tool_call",
                                        {
                                            "tool_name": tool_name,
                                            "server": classify_tool_server(tool_name),
                                            "arguments": args,
                                        },
                                    )

                                fr = getattr(part, "function_response", None)
                                if fr is not None:
                                    tool_name = getattr(fr, "name", "unknown_tool")
                                    response_payload = getattr(fr, "response", None)

                                    # Harvest real papers & BibTeX continuously for budget fallback
                                    parsed = parse_papers_from_tool_payload(
                                        tool_name, response_payload
                                    )
                                    if parsed:
                                        collected_papers = dedupe_and_cap_papers(
                                            collected_papers + parsed,
                                            max_papers=max_papers,
                                        )
                                    if tool_name == "calculate_readiness_score" and isinstance(
                                        response_payload, dict
                                    ):
                                        if "readiness_percent" in response_payload:
                                            collected_readiness = dict(response_payload)
                                    if tool_name == "academic_get_bibtex":
                                        bib_text = extract_text_from_mcp_result(
                                            response_payload
                                        )
                                        if "@" in bib_text:
                                            collected_bibtex = bib_text
                                    if tool_name == "save_research_workspace_to_db":
                                        workspace_saved_in_run = True

                                    yield _sse_event(
                                        "tool_result",
                                        {
                                            "tool_name": tool_name,
                                            "server": classify_tool_server(tool_name),
                                            "preview": _truncate_preview(response_payload),
                                        },
                                    )
                                    if tool_name in {
                                        "save_research_workspace_to_db",
                                        "save_or_update_student_profile",
                                        "write_file",
                                    }:
                                        yield _sse_event(
                                            "workspace_updated", {"trigger": tool_name}
                                        )

                                text = getattr(part, "text", None)
                                if text:
                                    if getattr(part, "thought", False):
                                        yield _sse_event("agent_thought", {"text": text})
                                    elif event.is_final_response():
                                        final_chunks.append(text)
                    last_error = None
                    break
                except TimeoutError:
                    fallback_reason = (
                        f"Time budget ({budget_secs}s) reached; presenting "
                        f"{len(collected_papers)}/{max_papers} papers fetched so far"
                    )
                    last_error = TimeoutError(fallback_reason)
                    break
                except Exception as exc:
                    err_str = str(exc)
                    is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                    is_daily_limit = any(
                        tok in err_str
                        for tok in ("PerDay", "GenerateRequestsPerDay", "GenerateContentRequestsPerDay")
                    )
                    is_model_unavailable = any(
                        tok in err_str
                        for tok in ("503", "UNAVAILABLE", "504", "DEADLINE_EXCEEDED", "404", "NOT_FOUND")
                    )

                    # If Turn 3 already persisted the full workspace, skip slow model retries.
                    if workspace_saved_in_run:
                        last_error = None
                        fallback_reason = (
                            f"Workspace persisted cleanly before Turn 4 response limit ({err_str[:120]})"
                        )
                        break

                    # Rotate immediately to next Gemini model on daily quota or 503/504/404,
                    # or on TPM 429 when another model is available.
                    if (is_rate_limit or is_model_unavailable) and idx + 1 < len(models_to_try):
                        last_error = exc
                        final_chunks.clear()
                        break

                    # If no fresh model remains and it's a short TPM limit with time left, sleep & retry once
                    if (
                        is_rate_limit
                        and not is_daily_limit
                        and rate_attempt == 0
                        and (deadline - time.monotonic()) > 25
                    ):
                        final_chunks.clear()
                        yield _sse_event(
                            "status",
                            {
                                "message": (
                                    f"Gemini API TPM limit reached on {model_name}; "
                                    "pausing 18s before retry..."
                                )
                            },
                        )
                        await asyncio.sleep(18)
                        continue

                    last_error = exc
                    fallback_reason = (
                        f"Gemini API quota/limit reached ({err_str[:160]}); "
                        "completed deterministically from real retrieved papers"
                    )
                    break

            if last_error is None or isinstance(last_error, TimeoutError) or workspace_saved_in_run:
                break

        final_markdown = "\n".join(final_chunks).strip()

        if workspace_saved_in_run and not final_markdown:
            final_markdown = _build_markdown_summary_from_db(fallback_reason)
        # Guaranteed audience-ready output if API limit, call budget, or time limit stopped the run early
        elif not workspace_saved_in_run or not final_markdown:
            reason_msg = fallback_reason or (
                str(last_error)[:180]
                if last_error
                else f"Run reached credit/turn budget ({max_papers} papers cap)"
            )
            yield _sse_event(
                "tool_call",
                {
                    "tool_name": "log_adaptation_event",
                    "server": "Adaptation / Fallback",
                    "arguments": {
                        "stage": "credit_budget_completion",
                        "reason": reason_msg,
                        "fallback_action": (
                            f"Synthesizing verified Starter Pack from {len(collected_papers)} real "
                            f"papers fetched (cap: {max_papers})"
                        ),
                    },
                },
            )
            synth = await synthesize_starter_pack_from_real_papers(
                topic=request.topic.strip(),
                student_name=request.student_name.strip(),
                academic_level=request.academic_level.strip(),
                university=request.university.strip(),
                skills=request.skills,
                interests=request.interests,
                cv_text=request.cv_text,
                collected_papers=collected_papers,
                collected_bibtex=collected_bibtex,
                collected_readiness=collected_readiness,
                max_papers=max_papers,
                reason=reason_msg,
            )
            yield _sse_event(
                "tool_result",
                {
                    "tool_name": "save_research_workspace_to_db",
                    "server": "Deterministic Engine",
                    "preview": (
                        f"Saved {synth['papers_count']} real papers, "
                        f"{synth['professors_count']} professors, "
                        f"Readiness={synth['readiness_percent']}%, 5 Starter Pack files written."
                    ),
                },
            )
            final_markdown = synth["markdown"]

        yield _sse_event("agent_message", {"markdown": final_markdown})
        yield _sse_event("workspace_updated", {"trigger": "run_complete"})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/workspace")
async def get_workspace() -> dict[str, Any]:
    """Return latest SQLite Research OS state and real files in student_workspace/."""
    workspace = database.fetch_latest_workspace()
    workspace_dir = _active_workspace_dir()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    for entry in sorted(workspace_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.is_file() and entry.name != ".gitkeep":
            stat = entry.stat()
            files.append(
                {
                    "name": entry.name,
                    "size": stat.st_size,
                    "modified": stat.st_mtime,
                }
            )

    mcp_status = get_mcp_status()
    return {
        **workspace,
        "workspace_files": files,
        "config": {
            "gemini_model": get_gemini_model(),
            **mcp_status,
        },
    }


@app.get("/api/files/{filename}")
async def get_workspace_file(
    filename: str,
    download: int = Query(default=0, ge=0, le=1),
):
    """View or download a real generated file inside student_workspace/."""
    workspace_root = _active_workspace_dir().resolve()
    target = (workspace_root / filename).resolve()
    if target.parent != workspace_root or not target.is_file() or target.name == ".gitkeep":
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    if download:
        media_type = (
            "text/calendar; charset=utf-8"
            if target.suffix.lower() == ".ics"
            else "application/octet-stream"
        )
        return FileResponse(
            path=str(target),
            filename=target.name,
            media_type=media_type,
        )

    return PlainTextResponse(target.read_text(encoding="utf-8", errors="replace"))


@app.post("/api/tasks/{task_id}/status")
async def set_task_status(task_id: int, body: TaskStatusUpdate) -> dict[str, Any]:
    """Persist roadmap task completion updates in SQLite."""
    updated = database.update_roadmap_task_status(task_id, body.status)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Task {task_id} not found.")
    return {"updated": True, "task_id": task_id, "status": body.status}
