"""Synchronous Google ADK McpToolset builders for Research Mentor Agent."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from google.adk.tools.mcp_tool.mcp_session_manager import (
    StdioConnectionParams,
    StreamableHTTPConnectionParams,
)
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import StdioServerParameters
from mcp.client.stdio import get_default_environment

from . import config
from .config import (
    ACADEMIX_DIR,
    SERPAPI_MCP_DIR,
    get_academix_email,
    get_semantic_scholar_api_key,
    get_serpapi_api_key,
    resolve_npx_executable,
    resolve_uv_executable,
)

ACADEMIX_TOOL_FILTER: list[str] = [
    "academic_search_papers",
    "academic_get_paper_details",
    "academic_get_citation_network",
    "academic_get_citations",
    "academic_search_author",
    "academic_get_related_papers",
    "academic_get_bibtex",
]

SERPAPI_TOOL_FILTER: list[str] = [
    "search",
]

FILESYSTEM_TOOL_FILTER: list[str] = [
    "read_file",
    "write_file",
    "list_directory",
    "create_directory",
]


def _build_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Build a safe Windows/POSIX subprocess env preserving PATH and tool bins."""
    env = get_default_environment()
    extra_bins = [
        str(Path(resolve_uv_executable()).parent),
        str(Path(resolve_npx_executable()).parent),
    ]
    current_path = env.get("PATH") or os.environ.get("PATH", "")
    path_parts = [p for p in extra_bins if p and p != "."] + (
        [current_path] if current_path else []
    )
    env["PATH"] = os.pathsep.join(path_parts)
    if extra:
        for key, value in extra.items():
            if value:
                env[key] = value
    return env


def build_academix_toolset() -> McpToolset:
    """Instantiate the Academix MCP server synchronously."""
    academix_email = get_academix_email() or "research-mentor@example.com"
    extra_env = {"ACADEMIX_EMAIL": academix_email}
    s2_key = get_semantic_scholar_api_key()
    if s2_key:
        extra_env["SEMANTIC_SCHOLAR_API_KEY"] = s2_key

    academix_dir = os.path.abspath(str(ACADEMIX_DIR))
    local_bin = ACADEMIX_DIR / ".venv" / ("Scripts" if os.name == "nt" else "bin") / (
        "academix.exe" if os.name == "nt" else "academix"
    )
    if local_bin.exists():
        command = os.path.abspath(str(local_bin))
        args: list[str] = []
    else:
        command = resolve_uv_executable()
        args = ["run", "--directory", academix_dir, "academix"]

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=command,
                args=args,
                env=_build_subprocess_env(extra_env),
            ),
            timeout=30.0,
        ),
        tool_filter=ACADEMIX_TOOL_FILTER,
    )


def build_serpapi_toolset() -> McpToolset | None:
    """Instantiate SerpApi Google Scholar MCP synchronously if SERPAPI_API_KEY is set.

    Defaults to hosted Streamable HTTP (`https://mcp.serpapi.com/mcp`) for fast ~2-3s
    MCP handshakes; set `SERPAPI_USE_LOCAL_STDIO=1` to force local `external/serpapi-mcp`.
    """
    api_key = get_serpapi_api_key()
    if not api_key:
        return None

    if os.getenv("SERPAPI_USE_LOCAL_STDIO", "").strip() == "1":
        serpapi_dir = os.path.abspath(str(SERPAPI_MCP_DIR))
        serpapi_stdio = os.path.abspath(str(SERPAPI_MCP_DIR / "src" / "stdio.py"))
        local_py = SERPAPI_MCP_DIR / ".venv" / ("Scripts" if os.name == "nt" else "bin") / (
            "python.exe" if os.name == "nt" else "python"
        )
        if local_py.exists():
            return McpToolset(
                connection_params=StdioConnectionParams(
                    server_params=StdioServerParameters(
                        command=os.path.abspath(str(local_py)),
                        args=[serpapi_stdio],
                        env=_build_subprocess_env({"SERPAPI_API_KEY": api_key}),
                    ),
                    timeout=30.0,
                ),
                tool_filter=SERPAPI_TOOL_FILTER,
            )
        return McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=resolve_uv_executable(),
                    args=[
                        "run",
                        "--directory",
                        serpapi_dir,
                        "--frozen",
                        "--no-dev",
                        "src/stdio.py",
                    ],
                    env=_build_subprocess_env({"SERPAPI_API_KEY": api_key}),
                ),
                timeout=30.0,
            ),
            tool_filter=SERPAPI_TOOL_FILTER,
        )

    return McpToolset(
        connection_params=StreamableHTTPConnectionParams(
            url="https://mcp.serpapi.com/mcp",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30.0,
        ),
        tool_filter=SERPAPI_TOOL_FILTER,
    )


def build_filesystem_toolset() -> McpToolset:
    """Instantiate the MCP Filesystem server scoped dynamically to STUDENT_WORKSPACE_DIR."""
    workspace_dir = config.get_student_workspace_dir()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    workspace_abs = os.path.abspath(str(workspace_dir))

    # Prefer globally pre-installed binary inside Docker so cold starts never download npm packages.
    global_fs_bin = shutil.which("mcp-server-filesystem")
    if global_fs_bin:
        command = global_fs_bin
        args = [workspace_abs]
    else:
        command = resolve_npx_executable()
        args = ["-y", "@modelcontextprotocol/server-filesystem", workspace_abs]

    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=command,
                args=args,
                env=_build_subprocess_env(),
            ),
            timeout=30.0,
        ),
        tool_filter=FILESYSTEM_TOOL_FILTER,
    )


# Synchronous module-level instantiation required by Google ADK (`adk web` & Runner).
academix_toolset: McpToolset = build_academix_toolset()
serpapi_toolset: McpToolset | None = build_serpapi_toolset()
filesystem_toolset: McpToolset = build_filesystem_toolset()

active_mcp_toolsets: list[McpToolset] = [
    ts for ts in (academix_toolset, serpapi_toolset, filesystem_toolset) if ts is not None
]


def get_mcp_status() -> dict[str, Any]:
    """Return active MCP toolset metadata for diagnostics and UI badges."""
    return {
        "academix_enabled": academix_toolset is not None,
        "serpapi_enabled": serpapi_toolset is not None,
        "filesystem_enabled": filesystem_toolset is not None,
        "student_workspace_dir": os.path.abspath(str(config.get_student_workspace_dir())),
    }
