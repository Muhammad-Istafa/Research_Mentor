"""Configuration helpers and path resolution for Research Mentor Agent."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ENV_PATH: Path = BASE_DIR / ".env"


def load_env(override: bool = False) -> None:
    """Load environment variables from the project .env file if present."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=override)


# Load .env eagerly on import so ADK CLI (`adk web`), FastAPI, and STORAGE_DIR share config.
load_env()


def get_storage_dir() -> Path | None:
    """Return resolved STORAGE_DIR path when configured (e.g. Railway /app/storage)."""
    raw = os.getenv("STORAGE_DIR", "").strip()
    return Path(raw).expanduser().resolve() if raw else None


def get_db_path() -> Path:
    """Resolve persistent SQLite DB path dynamically from STORAGE_DIR or local data/."""
    storage_dir = get_storage_dir()
    if storage_dir is not None:
        return storage_dir / "research_os.db"
    return BASE_DIR / "data" / "research_os.db"


def get_student_workspace_dir() -> Path:
    """Resolve persistent Starter Pack folder dynamically from STORAGE_DIR or student_workspace/."""
    storage_dir = get_storage_dir()
    if storage_dir is not None:
        return storage_dir / "student_workspace"
    return BASE_DIR / "student_workspace"


def ensure_storage_directories() -> tuple[Path, Path]:
    """Ensure DB parent directory and Starter Pack workspace directory exist."""
    db_path = get_db_path()
    workspace_dir = get_student_workspace_dir()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    return db_path, workspace_dir


_INITIAL_STORAGE_DIR = get_storage_dir()
DATA_DIR: Path = _INITIAL_STORAGE_DIR if _INITIAL_STORAGE_DIR else (BASE_DIR / "data")
DB_PATH: Path = get_db_path()
STUDENT_WORKSPACE_DIR: Path = get_student_workspace_dir()
EXTERNAL_DIR: Path = BASE_DIR / "external"
ACADEMIX_DIR: Path = EXTERNAL_DIR / "Academix"
SERPAPI_MCP_DIR: Path = EXTERNAL_DIR / "serpapi-mcp"

ensure_storage_directories()

DEFAULT_GEMINI_MODEL: str = "gemini-3.8-flash"
FALLBACK_GEMINI_MODEL: str = "gemini-4-hydrogen"
FALLBACK_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
)
DEFAULT_MAX_PAPERS: int = 10
DEFAULT_MAX_LLM_CALLS: int = 8
DEFAULT_TIME_BUDGET_SECONDS: int = 90


def get_gemini_model() -> str:
    """Return configured Gemini model, defaulting to gemini-3.8-flash."""
    load_env()
    value = os.getenv("GEMINI_MODEL", "").strip()
    return value or DEFAULT_GEMINI_MODEL


def get_google_api_key() -> str:
    """Return the Google Gemini API key from environment."""
    load_env()
    return os.getenv("GOOGLE_API_KEY", "").strip()


def get_academix_email() -> str:
    """Return the OpenAlex/CrossRef polite-pool email for Academix MCP."""
    load_env()
    return os.getenv("ACADEMIX_EMAIL", "").strip()


def get_serpapi_api_key() -> str:
    """Return optional SerpApi API key for Google Scholar MCP."""
    load_env()
    return os.getenv("SERPAPI_API_KEY", "").strip()


def get_semantic_scholar_api_key() -> str:
    """Return optional Semantic Scholar API key for Academix MCP."""
    load_env()
    return os.getenv("SEMANTIC_SCHOLAR_API_KEY", "").strip()


def get_max_papers_budget() -> int:
    """Return max paper credit budget per run (default 10)."""
    load_env()
    raw = os.getenv("MAX_PAPERS_BUDGET", "").strip()
    try:
        return max(3, min(15, int(raw))) if raw else DEFAULT_MAX_PAPERS
    except ValueError:
        return DEFAULT_MAX_PAPERS


def get_max_llm_calls() -> int:
    """Return max LLM calls per ADK run (default 8)."""
    load_env()
    raw = os.getenv("MAX_LLM_CALLS_PER_RUN", "").strip()
    try:
        return max(4, min(20, int(raw))) if raw else DEFAULT_MAX_LLM_CALLS
    except ValueError:
        return DEFAULT_MAX_LLM_CALLS


def get_time_budget_seconds() -> int:
    """Return time budget in seconds per run (default 90)."""
    load_env()
    raw = os.getenv("RUN_TIME_BUDGET_SECONDS", "").strip()
    try:
        return max(20, min(300, int(raw))) if raw else DEFAULT_TIME_BUDGET_SECONDS
    except ValueError:
        return DEFAULT_TIME_BUDGET_SECONDS


def resolve_uv_executable() -> str:
    """Locate the `uv` executable across PATH and standard install folders."""
    found = shutil.which("uv")
    if found:
        return found
    candidates = [
        Path.home() / ".local" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
        Path.home() / ".cargo" / "bin" / ("uv.exe" if os.name == "nt" else "uv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "uv"


def resolve_npx_executable() -> str:
    """Locate `npx` reliably on Windows (.cmd avoids PowerShell script policy)."""
    if os.name == "nt":
        for name in ("npx.cmd", "npx.exe", "npx"):
            found = shutil.which(name)
            if found:
                return found
        default_win = Path("C:/Program Files/nodejs/npx.cmd")
        if default_win.exists():
            return str(default_win)
        return "npx.cmd"
    return shutil.which("npx") or "npx"
