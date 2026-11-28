# Research Mentor Agent

**Agentathon Submission · Track: Automating Boring Stuff**  
Repository: `https://github.com/Muhammad-Istafa/Research_Mentor.git`  
Live Demo: **https://research-mentor-agent.containers.snapdeploy.app** *(free container sleeps after ~15 min idle and wakes on request)*

> From *"I want to start research in X"* to a verified **Paper Lineage Graph**, **Deterministic Readiness Audit**, **University-Matched Professor Fit Matrix** with grounded cold emails, and a ready-to-import **Research Starter Pack** — powered by **Google ADK**, **Gemini API**, **SQLite Research OS**, **OpenAlex Institutional Lookup**, and **3 MCP Servers**.

---

## Problem Statement

Students starting academic research face four tedious, error-prone bottlenecks that generic chatbots make worse:

1. **Citation Hallucinations & Paper Overload:** Generic LLMs invent fake DOIs, misstate citation counts, and dump unsequenced reading lists without showing how seminal papers evolved into current SOTA.
2. **Unverified Readiness Guesswork:** Students do not know whether their existing math and coding skills actually cover the prerequisites required to understand a subfield.
3. **Blind Professor Outreach:** Identifying active faculty — especially within a student's own target university — whose recent papers overlap with the student's background takes hours of manual Scholar and institutional searching.
4. **Manual Starter Pack Assembly:** Turning reading lists into a scheduled study calendar (`.ics`), authentic LaTeX citations (`.bib`), outreach trackers, and persistent learning logs is repetitive busywork.

### Why Research Mentor Agent Beats a Generic Chatbot

| Dimension | Generic LLM Chatbot | Research Mentor Agent (Research OS) |
|---|---|---|
| **Academic Literature** | Static training weights (prone to fake DOIs & years) | Live MCP calls to **Academix** (OpenAlex, DBLP, Semantic Scholar, arXiv, CrossRef) & **SerpApi Google Scholar** |
| **University Faculty Discovery** | Guesses or hallucinates outdated lab pages | Live **OpenAlex Institutional API** resolution (including multi-acronym universities like `FAST NUCES`) returning verified affiliations, `h-index`, `works_count`, and OpenAlex author URLs |
| **Readiness & Fit Scores** | Hand-waved LLM estimates | **100% deterministic Python formulas** over extracted paper prerequisites and real student skills/CV |
| **Cross-Turn Memory** | Ephemeral chat context | Normalized **SQLite database** (`data/research_os.db`) + `student_workspace/profile.json` |
| **Actionable Output** | Text wall in chat | Automated **Research Starter Pack** written via **Filesystem MCP** (`study_roadmap.ics`, `references.bib`, `lineage_graph.md`, `professor_outreach.md`, `profile.json`) |
| **Quota & API Resilience** | Fails mid-stream or truncates silently | Enforces **credit & time budgets** (`MAX_PAPERS_BUDGET=10`, `RUN_TIME_BUDGET_SECONDS=90`), rotates Gemini fallback models, and completes deterministically from already-retrieved real papers via `fallback_builder.py` |

---

## System Architecture

```mermaid
flowchart TB
    UI["Presentation Web SPA (Tailwind + Mermaid + SSE Trace)"] --> API["FastAPI Server (server/app.py)"]
    ADKWEB["Google ADK Web UI (adk web)"] --> AGENT
    API --> RUNNER["Google ADK Runner + InMemorySessionService"]
    RUNNER --> AGENT["LlmAgent: research_mentor_agent (Gemini API)"]
    API -->|"Budget / Quota Guard"| FB["Deterministic Fallback Builder\n(research_mentor/fallback_builder.py)"]

    AGENT --> DET["Deterministic Python & Institutional Engine\n(research_mentor/tools.py)"]
    FB --> DET
    DET --> OA["OpenAlex Institutional API\n(/institutions · /works · /authors)"]
    DET --> DB[("SQLite Research OS\ndata/research_os.db")]

    AGENT -->|"Stdio MCP"| AX["Academix MCP Server\n(OpenAlex · DBLP · S2 · arXiv · CrossRef)"]
    AGENT -->|"Streamable HTTP / Stdio MCP (Optional Key)"| SERP["SerpApi Google Scholar MCP\n(google_scholar · google_scholar_author)"]
    AGENT -->|"Stdio MCP"| FS["Filesystem MCP Server\n(@modelcontextprotocol/server-filesystem)"]

    FS --> PACK["student_workspace/\nprofile.json · lineage_graph.md · professor_outreach.md\nstudy_roadmap.ics · references.bib"]
    FB --> PACK
```

---

## Project Structure

```text
research-mentor-agent/
├── .env.example                    # Environment & credit/time budget template
├── .gitignore
├── Dockerfile                      # Container build for Cloud Run
├── README.md
├── pyproject.toml                  # Ruff / Pytest configuration
├── requirements.txt                # Pinned Python dependencies
├── external/
│   ├── Academix/                   # Cloned Academix MCP server
│   └── serpapi-mcp/                # Cloned SerpApi MCP server (optional local stdio)
├── research_mentor/                # Standard Google ADK package (`adk web` compatible)
│   ├── __init__.py                 # Exports `agent` (`root_agent`)
│   ├── config.py                   # Paths, executable resolvers, model & budget config
│   ├── database.py                 # SQLite schema, migrations, and workspace persistence
│   ├── tools.py                    # Deterministic scoring, ICS builder, PDF CV parser, OpenAlex university lookup
│   ├── mcp_clients.py              # Synchronous McpToolset builders (Academix, SerpApi, Filesystem)
│   ├── fallback_builder.py         # Deterministic budget/quota synthesis from real retrieved papers
│   └── agent.py                    # Google ADK 4-turn LlmAgent exposing `root_agent`
├── server/
│   ├── __init__.py
│   └── app.py                      # FastAPI backend + SSE trace stream + CV upload + file downloads
├── frontend/
│   └── index.html                  # Zero-build presentation SPA (Tailwind CDN, Mermaid.js, Marked + DOMPurify)
├── data/
│   └── .gitkeep                    # Stores `research_os.db` at runtime
├── student_workspace/
│   └── .gitkeep                    # Target folder for generated Research Starter Packs
└── tests/
    ├── test_tools.py               # 12 offline unit tests (deterministic math, SQLite, ICS, PDF, MCP spawn, endpoints)
    └── test_agent_e2e.py           # Live Google ADK + Gemini + MCP integration test
```

---

## Tool & MCP Inventory

| Source / Engine | Active Tools (`tool_filter` / Export) | Responsibility |
|---|---|---|
| **Academix MCP** (`external/Academix`, Stdio) | `academic_search_papers`, `academic_get_paper_details`, `academic_get_citation_network`, `academic_get_citations`, `academic_search_author`, `academic_get_related_papers`, `academic_get_bibtex` | Survey & milestone paper discovery, citation networks, author lookup, and authentic BibTeX retrieval |
| **SerpApi Google Scholar MCP** (Hosted Streamable HTTP `https://mcp.serpapi.com/mcp`, or local Stdio via `SERPAPI_USE_LOCAL_STDIO=1`) | `search` (`engine="google_scholar"`, `engine="google_scholar_author"`) | Optional live Scholar snippets, citation counts, author IDs, verified profiles, and h-index metrics when `SERPAPI_API_KEY` is configured |
| **Filesystem MCP** (`@modelcontextprotocol/server-filesystem`, Stdio) | `read_file`, `write_file`, `list_directory`, `create_directory` | Manages persistent files exclusively inside `student_workspace/` |
| **Deterministic Engine & SQLite** (`research_mentor/tools.py`, `database.py`) | `get_student_profile`, `save_or_update_student_profile`, `find_university_professors`, `calculate_readiness_score`, `calculate_professor_fit_score`, `generate_ics_roadmap`, `save_research_workspace_to_db`, `extract_text_from_cv_pdf`, `log_adaptation_event` | University faculty matching via OpenAlex, exact skill-gap readiness & fit percentages, RFC-5545 `.ics` roadmap generation, PDF text extraction (`pypdf`), adaptation logging, and normalized SQLite storage |

---

## Zero-Fake-Data & Credit Budget Safeguards

- **No Fabricated Metadata:** Every paper title, author, publication year, venue, citation count, OpenAlex `h-index`, `works_count`, DOI/URL, and `.bib` entry comes directly from live MCP or OpenAlex responses.
- **Honest Missing Fields:** Whenever an upstream source omits a metric (such as venue, citation count, `h-index`, or affiliation), the system records `"N/A (not provided by source)"` instead of guessing.
- **Deterministic Math:** `calculate_readiness_score` and `calculate_professor_fit_score` compute exact percentages in Python (`exact` = 1.0 weight, `token`/`partial` = 0.5 weight).
- **Bounded Cost & Time:** Runs default to **`max_papers = 10`**, **`max_llm_calls = 8`**, and **`time_budget_seconds = 90`**. If a Gemini API rate/quota limit or time budget interrupts a run, [`fallback_builder.py`](research_mentor/fallback_builder.py) preserves already-fetched real papers, runs deterministic prerequisite extraction + `find_university_professors` (if a university was given), and writes the full 5-file Starter Pack cleanly. If Turn 3 already persisted the session before a Turn 4 stream error, [`server/app.py`](server/app.py) renders the summary directly from SQLite instead of burning extra quota retrying from Turn 1.

---

## Local Setup

### Prerequisites

- **Git**, **Node.js / `npx`** (v18+ recommended), and **`uv`** (`https://astral.sh/uv`)
- **Python 3.12+**

### 1. Clone External MCP Servers & Sync Environments

```bash
git clone https://github.com/xingyulu23/Academix.git external/Academix
uv sync --directory external/Academix

git clone https://github.com/serpapi/serpapi-mcp.git external/serpapi-mcp
uv sync --directory external/serpapi-mcp --frozen --no-dev
uv run --directory external/serpapi-mcp --frozen --no-dev python build-engines.py
```

### 2. Create Virtual Environment & Install Dependencies

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

*(On macOS/Linux, use `.venv/bin/python` instead of `.venv/Scripts/python.exe`.)*

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your keys (`.env` is gitignored):

```bash
cp .env.example .env
```

| Variable | Required | Default / Notes |
|---|---|---|
| `GOOGLE_API_KEY` | **Yes** | Google Gemini API key used by Google ADK |
| `ACADEMIX_EMAIL` | **Yes** | Contact email for OpenAlex / CrossRef polite pool |
| `SERPAPI_API_KEY` | Optional (Recommended) | Enables live Google Scholar & Google Scholar Author MCP |
| `SEMANTIC_SCHOLAR_API_KEY` | Optional | Higher Semantic Scholar rate limits inside Academix |
| `GEMINI_MODEL` | Optional | Defaults to `gemini-3.8-flash`; rotates through fallback models (`gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3-flash-preview`) on quota/503/504 errors |
| `MAX_PAPERS_BUDGET` | Optional | `10` (clamped 3–15) — caps total papers fetched per run |
| `RUN_TIME_BUDGET_SECONDS` | Optional | `90` (clamped 20–180) — switches to deterministic completion cleanly before timeout |
| `MAX_LLM_CALLS_PER_RUN` | Optional | `8` (clamped 4–20) — Google ADK `RunConfig` LLM call cap |
| `STORAGE_DIR` | Optional (Railway) | When set (e.g. `/app/storage`), stores SQLite (`<STORAGE_DIR>/research_os.db`) & Starter Packs (`<STORAGE_DIR>/student_workspace`) cleanly on a persistent volume |
| `SERPAPI_USE_LOCAL_STDIO` | Optional | Set `1` to force local `external/serpapi-mcp` stdio instead of hosted `https://mcp.serpapi.com/mcp` |

---

## Running the Application

### Option A: Presentation Web UI (FastAPI + Live MCP Trace Panel)

**Windows (PowerShell):**
```powershell
$env:Path = "$HOME\.local\bin;C:\Program Files\nodejs;$env:Path"
.venv\Scripts\python.exe -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

**macOS / Linux:**
```bash
.venv/bin/python -m uvicorn server.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser:
- **Left Workspace (70%):** Student Intake (Topic, Skills, Academic Level, Optional **Target University**, Max Papers / Time Budget, and PDF CV upload) + 5 interactive tabs:
  1. *Overview & Readiness Audit*
  2. *Paper Lineage Graph* (Mermaid diagram + sorted milestone papers table)
  3. *Professor Fit Matrix* (`University Faculty Match` badge, `h-index`, `Works`, deterministic fit score, and copyable cold email drafts)
  4. *Weekly Roadmap* (interactive status checkboxes + `study_roadmap.ics` download)
  5. *Starter Pack Files* (live viewer & downloader for `profile.json`, `lineage_graph.md`, `professor_outreach.md`, `study_roadmap.ics`, `references.bib`)
- **Right Panel (30%):** Live Agent & MCP Decision Trace streaming every tool call, MCP server badge, fallback adaptation event, and result preview over SSE.

### Option B: Google ADK Developer Web UI (`adk web`)

```powershell
.venv\Scripts\adk.exe web .
```

Select **`research_mentor`** in the ADK Web UI dropdown to inspect native ADK session state, events, and tool calls.

---

## Key FastAPI Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /` | Serves the single-page presentation UI (`frontend/index.html`) |
| `GET /health` | Lightweight Railway / container healthcheck returning HTTP `200` (`{"status": "ok"}`) |
| `GET /api/health` | Returns active Gemini model, API key status, and MCP status |
| `GET /api/workspace` | Returns persistent SQLite student profile, latest session bundle, history, and `student_workspace/` files |
| `POST /api/upload-cv` | Accepts a `.pdf` upload, extracts text via `pypdf`, and returns `extracted_text` preview |
| `POST /api/run-agent` | Streams live ADK/MCP/OpenAlex execution events over Server-Sent Events (`text/event-stream`) |
| `POST /api/tasks/{task_id}/status` | Updates weekly roadmap task status (`pending`, `in_progress`, `done`) |
| `GET /api/files/{filename}` | Views or downloads generated Starter Pack files inside `student_workspace/` (`?download=1`) |

---

## Testing

### Offline Unit Tests (No API Keys Required)

```powershell
$env:Path = "$HOME\.local\bin;C:\Program Files\nodejs;$env:Path"
.venv\Scripts\pytest.exe tests\test_tools.py -v
```

Validates all 12 offline tests: deterministic Readiness & Professor Fit math, RFC-5545 `.ics` roadmap generation, PDF CV parsing, SQLite CRUD + schema migration persistence, adaptation logging, FastAPI offline endpoints, MCP server startup checks, paper parser/cap logic, and university acronym scoring (`score_institution_candidate`).

### Live End-to-End Integration Test (Requires `.env` Keys)

```powershell
.venv\Scripts\pytest.exe tests\test_agent_e2e.py -v -s
```

Runs a live onboarding query through Google ADK + Gemini + MCP servers and verifies `data/research_os.db` and all 5 Starter Pack files in `student_workspace/`.

---

## Live Production Deployment (SnapDeploy Docker)

- **Live URL:** **https://research-mentor-agent.containers.snapdeploy.app**
- **Health Endpoints:** `/health` (`{"status":"ok"}`) & `/api/health` (`academix_enabled`, `serpapi_enabled`, `filesystem_enabled`)
- **Container Specs:** Deployed from [`Dockerfile`](Dockerfile) (`small`, 512 MB RAM, port `8000`, `NODE_OPTIONS=--max-old-space-size=128`, `--workers 1`).
- *(Free-tier containers sleep after ~15 minutes of inactivity and wake automatically within ~30–60s on incoming requests.)*

---

## Render Deployment (Free Tier Docker Blueprint)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/Muhammad-Istafa/Research_Mentor)

[`render.yaml`](render.yaml) configures a Docker Web Service on Render (`healthCheckPath: /health`, `NODE_OPTIONS=--max-old-space-size=128`, single-worker `uvicorn`):

1. Click **Deploy to Render** above (or go to **Render Dashboard -> New + -> Blueprint** and select `https://github.com/Muhammad-Istafa/Research_Mentor.git`).
2. Enter your environment variables when prompted (`sync: false` keeps secrets out of Git):
   - `GOOGLE_API_KEY` *(your Gemini API key)*
   - `ACADEMIX_EMAIL` *(your email for OpenAlex/CrossRef polite pool)*
   - `SERPAPI_API_KEY` *(optional — enables Google Scholar MCP)*
3. Click **Deploy Blueprint** and wait for `GET /health` to pass. *(Note: Render Free tier resets local container storage on spin-down; attach a paid Render Disk at `/app/storage` + set `STORAGE_DIR=/app/storage` if persistent cross-restart disk storage is needed.)*

---

## Railway Deployment (Docker + Persistent Volume)

This repository includes a production [`Dockerfile`](Dockerfile) (Python 3.12 + Node.js 24 + `uv` + cloned `Academix` & `serpapi-mcp` + pre-installed `@modelcontextprotocol/server-filesystem`) and [`railway.json`](railway.json) configured with `healthcheckPath: "/health"`.

1. **Create Project from GitHub:** Connect `https://github.com/Muhammad-Istafa/Research_Mentor.git` in Railway (or deploy via `railway up`).
2. **Attach Persistent Volume:** Mount a Railway Volume at **`/app/storage`** so `research_os.db` and generated Starter Packs persist across container restarts and redeploys.
3. **Set Service Variables:**
   - `STORAGE_DIR=/app/storage`
   - `GOOGLE_API_KEY` *(your Gemini API key)*
   - `ACADEMIX_EMAIL` *(your email for OpenAlex/CrossRef polite pool)*
   - `SERPAPI_API_KEY` *(optional — enables Google Scholar MCP)*
   - `GEMINI_MODEL=gemini-3.5-flash-lite` *(or `gemini-3.8-flash`)*
   - `MAX_PAPERS_BUDGET=10`, `RUN_TIME_BUDGET_SECONDS=90`
4. **Generate Public Domain:** Enable Railway Networking to expose `https://<your-app>.up.railway.app` (verified via `/health` and `/api/workspace`).

### Live Demo Quick-Check
1. Enter a topic (e.g., `Deep Learning for Cyber Security`) and optional Target University (e.g., `FAST NUCES`).
2. Click **Run Research Mentor Agent** and watch the right-hand **Live MCP Decision Trace** stream Academix, OpenAlex Institutional API, Deterministic Engine, and Filesystem MCP events.
3. Switch across **Readiness Audit**, **Paper Lineage Graph**, **Professor Fit Matrix** (with verified `h-index`, `Works`, and cold email drafts), **Weekly Roadmap** (`.ics`), and **Starter Pack Files**.

---

## Cloud Run Deployment

You can also deploy the same [`Dockerfile`](Dockerfile) to Google Cloud Run:

```bash
gcloud run deploy research-mentor-agent \
  --source . \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --timeout 300 \
  --set-env-vars "GEMINI_MODEL=gemini-3.8-flash,MAX_PAPERS_BUDGET=10,RUN_TIME_BUDGET_SECONDS=90,ACADEMIX_EMAIL=your-email@example.com" \
  --set-secrets "GOOGLE_API_KEY=GOOGLE_API_KEY:latest,SERPAPI_API_KEY=SERPAPI_API_KEY:latest"
```
