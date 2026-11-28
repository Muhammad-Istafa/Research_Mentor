"""Deterministic Python tools exposed to the Google ADK Research Mentor Agent."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Optional, TypedDict

import httpx
from pypdf import PdfReader

from . import database
from .config import get_academix_email


class PaperRecord(TypedDict, total=False):
    """Structured paper metadata passed to save_research_workspace_to_db."""

    paper_id: str
    title: str
    authors: str
    year: Optional[int]
    venue: str
    citations: Optional[int]
    doi_or_url: str
    role_in_lineage: str
    abstract_snippet: str


class PaperEdgeRecord(TypedDict, total=False):
    """Directed lineage edge connecting source_paper_id -> target_paper_id."""

    source_paper_id: str
    target_paper_id: str
    evolution_note: str


class ProfessorRecord(TypedDict, total=False):
    """Structured professor match and personalized cold email draft."""

    name: str
    affiliation: str
    source_url: str
    recent_focus: str
    h_index: Optional[int]
    works_count: Optional[int]
    fit_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    cold_email_draft: str


class RoadmapTaskRecord(TypedDict, total=False):
    """Structured weekly study roadmap item."""

    week_number: int
    task_title: str
    task_type: str
    estimated_hours: float
    status: str

_STOPWORDS: frozenset[str] = frozenset(
    {
        "and",
        "or",
        "the",
        "of",
        "in",
        "for",
        "with",
        "to",
        "a",
        "an",
        "on",
        "using",
        "via",
        "based",
        "basics",
        "basic",
        "fundamentals",
        "introduction",
        "intro",
        "methods",
        "models",
    }
)


def _normalize_phrase(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9+#.\s-]", " ", text.casefold())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _stem_token(token: str) -> str:
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _significant_tokens(text: str) -> set[str]:
    norm = _normalize_phrase(text)
    tokens = {_stem_token(tok) for tok in norm.split() if tok and tok not in _STOPWORDS}
    return tokens


def _skills_match(required: str, candidate: str) -> str:
    """Return 'exact', 'token', or 'none' for deterministic skill comparison."""
    req_norm = _normalize_phrase(required)
    cand_norm = _normalize_phrase(candidate)
    if not req_norm or not cand_norm:
        return "none"

    if req_norm == cand_norm:
        return "exact"

    # Handle parenthetical qualifiers like "PyTorch (basic)" vs "PyTorch".
    req_base = _normalize_phrase(re.sub(r"\([^)]*\)", "", required))
    cand_base = _normalize_phrase(re.sub(r"\([^)]*\)", "", candidate))
    if req_base and cand_base and req_base == cand_base:
        return "exact"

    req_tokens = _significant_tokens(required)
    cand_tokens = _significant_tokens(candidate)
    if not req_tokens or not cand_tokens:
        return "none"

    if req_tokens == cand_tokens:
        return "exact"

    # Full containment of short technical skill phrases (e.g. "Python" in "Python programming")
    if req_tokens.issubset(cand_tokens) or cand_tokens.issubset(req_tokens):
        return "token"

    return "none"


def _dedupe_clean(items: Optional[list[str]]) -> list[str]:
    seen: set[str] = set()
    cleaned_list: list[str] = []
    for item in items or []:
        val = str(item).strip()
        if not val:
            continue
        key = val.casefold()
        if key not in seen:
            seen.add(key)
            cleaned_list.append(val)
    return cleaned_list


def save_or_update_student_profile(
    name: str = "",
    academic_level: str = "",
    university: str = "",
    skills: Optional[list[str]] = None,
    interests: Optional[list[str]] = None,
    dislikes: Optional[list[str]] = None,
    cv_summary: str = "",
    merge: bool = True,
) -> dict[str, Any]:
    """Save or update the student's persistent profile in SQLite (research_os.db).

    Merges new skills, interests, and dislikes with any previously stored profile
    by default so student memory persists across conversations.
    """
    return database.upsert_student_profile(
        student_id=1,
        name=name,
        academic_level=academic_level,
        university=university,
        skills=skills,
        interests=interests,
        dislikes=dislikes,
        cv_summary=cv_summary,
        merge=merge,
    )


def get_student_profile() -> dict[str, Any]:
    """Retrieve the persistent student profile from SQLite (research_os.db)."""
    profile = database.fetch_student_profile(student_id=1)
    if profile is None:
        return {
            "exists": False,
            "name": "",
            "academic_level": "",
            "skills": [],
            "interests": [],
            "dislikes": [],
            "cv_summary": "",
        }
    return {"exists": True, **profile}


def calculate_readiness_score(
    required_skills: list[str],
    student_skills: list[str],
    partial_skills: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Deterministically compute a student's Research Readiness Score (0-100).

    Formula:
        score = round(((len(matched) * 1.0 + len(partial) * 0.5) / len(required_skills)) * 100)
        estimated_prep_hours = len(missing_prerequisites) * 4 + len(partial) * 2
    """
    clean_required = _dedupe_clean(required_skills)
    clean_student = _dedupe_clean(student_skills)
    clean_partial_input = _dedupe_clean(partial_skills)

    if not clean_required:
        return {
            "readiness_percent": 0,
            "matched_skills": [],
            "partial_skills": [],
            "missing_prerequisites": [],
            "estimated_prep_hours": 0,
            "total_required": 0,
        }

    matched: list[str] = []
    partial: list[str] = []
    missing: list[str] = []

    for req in clean_required:
        if any(_skills_match(req, s) != "none" for s in clean_student):
            matched.append(req)
        elif any(_skills_match(req, p) != "none" for p in clean_partial_input):
            partial.append(req)
        else:
            missing.append(req)

    raw_score = ((len(matched) * 1.0 + len(partial) * 0.5) / len(clean_required)) * 100
    score = max(0, min(100, round(raw_score)))
    prep_hours = len(missing) * 4 + len(partial) * 2

    return {
        "readiness_percent": int(score),
        "matched_skills": matched,
        "partial_skills": partial,
        "missing_prerequisites": missing,
        "estimated_prep_hours": int(prep_hours),
        "total_required": len(clean_required),
    }


def calculate_professor_fit_score(
    professor_topics_and_skills: list[str],
    student_skills: list[str],
    student_interests: list[str],
) -> dict[str, Any]:
    """Deterministically compute professor-student research fit percentage (0-100)."""
    prof_items = _dedupe_clean(professor_topics_and_skills)
    student_terms = _dedupe_clean((student_skills or []) + (student_interests or []))

    if not prof_items:
        return {
            "fit_percent": 0,
            "matched_strengths": [],
            "skill_gaps": [],
            "evaluated_topics": [],
        }

    direct_matches: list[str] = []
    partial_matches: list[str] = []
    gaps: list[str] = []

    for topic in prof_items:
        topic_tokens = _significant_tokens(topic)
        best_match = "none"
        for s_term in student_terms:
            kind = _skills_match(topic, s_term)
            if kind == "exact":
                best_match = "exact"
                break
            if kind == "token":
                best_match = "token"
                continue
            if best_match == "none" and topic_tokens:
                s_tokens = _significant_tokens(s_term)
                if topic_tokens & s_tokens:
                    best_match = "partial"

        if best_match in ("exact", "token"):
            direct_matches.append(topic)
        elif best_match == "partial":
            partial_matches.append(topic)
        else:
            gaps.append(topic)

    weighted = len(direct_matches) * 1.0 + len(partial_matches) * 0.5
    fit_percent = max(0, min(100, round((weighted / len(prof_items)) * 100)))

    return {
        "fit_percent": int(fit_percent),
        "matched_strengths": direct_matches + partial_matches,
        "skill_gaps": gaps,
        "evaluated_topics": prof_items,
    }


def save_research_workspace_to_db(
    topic: str,
    readiness_score: float,
    missing_skills: list[str],
    mermaid_graph: str,
    papers: list[PaperRecord],
    paper_edges: list[PaperEdgeRecord],
    professors: list[ProfessorRecord],
    roadmap_tasks: list[RoadmapTaskRecord],
    university: str = "",
    matched_skills: Optional[list[str]] = None,
    partial_skills: Optional[list[str]] = None,
    estimated_prep_hours: float = 0,
) -> dict[str, Any]:
    """Persist retrieved papers, lineage edges, professor matches, and roadmap tasks to SQLite."""
    summary = database.save_session_bundle(
        topic=topic,
        university=university,
        readiness_score=readiness_score,
        missing_skills=missing_skills,
        mermaid_graph=mermaid_graph,
        papers=[dict(p) for p in papers],
        paper_edges=[dict(e) for e in paper_edges],
        professors=[dict(pr) for pr in professors],
        roadmap_tasks=[dict(t) for t in roadmap_tasks],
        matched_skills=matched_skills,
        partial_skills=partial_skills,
        estimated_prep_hours=estimated_prep_hours,
    )
    return {"status": "saved", **summary}


def _escape_ics_text(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace(";", "\\;")
        .replace(",", "\\,")
        .replace("\r\n", "\\n")
        .replace("\n", "\\n")
    )


def generate_ics_roadmap(topic: str, weekly_tasks: list[RoadmapTaskRecord]) -> str:
    """Generate a valid RFC-5545 .ics calendar string starting tomorrow with 2-hour study blocks."""
    start_base = date.today() + timedelta(days=1)
    dtstamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    lines: list[str] = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Research Mentor Agent//Study Roadmap//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        f"X-WR-CALNAME:{_escape_ics_text(f'Research Roadmap - {topic}')}",
    ]

    week_counters: dict[int, int] = {}
    for idx, task in enumerate(weekly_tasks or [], start=1):
        week_num = max(1, int(task.get("week_number") or 1))
        slot_in_week = week_counters.get(week_num, 0)
        week_counters[week_num] = slot_in_week + 1

        # Space blocks across distinct days within the week (every 2 days, wrapping within 7 days).
        day_offset = (week_num - 1) * 7 + (slot_in_week * 2) % 7
        event_date = start_base + timedelta(days=day_offset)
        dt_start = datetime.combine(event_date, time(hour=9, minute=0))
        dt_end = dt_start + timedelta(hours=2)

        task_title = str(task.get("task_title") or f"Study Session {idx}").strip()
        task_type = str(task.get("task_type") or "reading").strip()
        est_hours = task.get("estimated_hours", 2)

        uid_seed = f"{topic}|{week_num}|{idx}|{task_title}|{event_date.isoformat()}"
        uid = f"{hashlib.sha256(uid_seed.encode('utf-8')).hexdigest()[:16]}@research-mentor.local"

        summary = _escape_ics_text(f"[Week {week_num}] {task_title}")
        description = _escape_ics_text(
            f"Research Topic: {topic}\nTask Type: {task_type}\nEstimated Hours: {est_hours}"
        )

        lines.extend(
            [
                "BEGIN:VEVENT",
                f"UID:{uid}",
                f"DTSTAMP:{dtstamp}",
                f"DTSTART:{dt_start.strftime('%Y%m%dT%H%M%S')}",
                f"DTEND:{dt_end.strftime('%Y%m%dT%H%M%S')}",
                f"SUMMARY:{summary}",
                f"DESCRIPTION:{description}",
                "STATUS:CONFIRMED",
                "END:VEVENT",
            ]
        )

    lines.append("END:VCALENDAR")
    return "\n".join(lines) + "\n"


def extract_text_from_cv_pdf(file_path: str) -> str:
    """Extract real text from an uploaded student resume/CV PDF file using pypdf."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return f"Error: CV PDF not found at {file_path}"

    try:
        reader = PdfReader(str(path))
        pages_text: list[str] = []
        for page in reader.pages:
            text = page.extract_text() or ""
            cleaned = re.sub(r"[ \t]+", " ", text).strip()
            if cleaned:
                pages_text.append(cleaned)
        if not pages_text:
            return "Warning: No extractable text found in PDF (it may be a scanned image)."
        return "\n\n".join(pages_text)
    except Exception as exc:
        return f"Error reading PDF: {type(exc).__name__}: {exc}"


def log_adaptation_event(
    stage: str, reason: str, fallback_action: str
) -> dict[str, str]:
    """Log an explicit agent adaptation/fallback decision for live trace visibility."""
    return {
        "logged": "true",
        "stage": stage.strip(),
        "reason": reason.strip(),
        "fallback_action": fallback_action.strip(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _short_openalex_id(raw_id: Any) -> str:
    text = str(raw_id or "").strip()
    if not text:
        return ""
    return text.rsplit("/", 1)[-1].strip()


def score_institution_candidate(query: str, institution: dict[str, Any]) -> float:
    """Deterministically score how well an OpenAlex institution matches a user query."""
    q_norm = _normalize_phrase(query)
    if not q_norm:
        return 0.0

    q_tokens = {
        tok
        for tok in q_norm.split()
        if len(tok) >= 2 and tok not in _STOPWORDS
    }
    if not q_tokens:
        q_tokens = {tok for tok in q_norm.split() if tok}

    display_name = str(institution.get("display_name") or "").strip()
    acronyms = [str(a).strip() for a in (institution.get("display_name_acronyms") or []) if a]
    alternatives = [
        str(a).strip() for a in (institution.get("display_name_alternatives") or []) if a
    ]
    all_variants = [display_name, *acronyms, *alternatives]

    score = 0.0
    variant_tokens: set[str] = set()
    variant_norms: list[str] = []
    for variant in all_variants:
        v_norm = _normalize_phrase(variant)
        if not v_norm:
            continue
        variant_norms.append(v_norm)
        if v_norm == q_norm:
            score += 120.0
        variant_tokens.update(v_norm.split())

    matched_tokens = q_tokens & variant_tokens
    if not matched_tokens:
        return 0.0

    coverage = len(matched_tokens) / max(len(q_tokens), 1)
    score += coverage * 60.0

    # Reward exact acronym/alternative matches (critical for multi-acronym names like FAST NUCES).
    acronym_norms = {_normalize_phrase(a) for a in acronyms + alternatives}
    for tok in q_tokens:
        if tok in acronym_norms:
            score += 22.0

    # Prefer research-active institutions as a light tie-breaker.
    works_count = int(institution.get("works_count") or 0)
    score += min(works_count, 50000) / 10000.0
    return round(score, 2)


def _resolve_openalex_institution(
    client: httpx.Client, university: str, mailto: str
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resolve a free-text university/acronym into an OpenAlex institution object."""
    clean_query = re.sub(r"\s+", " ", university).strip()
    if not clean_query:
        return None, []

    candidates_by_id: dict[str, dict[str, Any]] = {}
    searched_queries: list[str] = []

    def _search_inst(q: str) -> None:
        searched_queries.append(q)
        params: dict[str, Any] = {"search": q, "per-page": 10}
        if mailto:
            params["mailto"] = mailto
        resp = client.get("https://api.openalex.org/institutions", params=params)
        if resp.status_code != 200:
            return
        for item in resp.json().get("results") or []:
            oid = _short_openalex_id(item.get("id"))
            if oid and oid not in candidates_by_id:
                candidates_by_id[oid] = item

    _search_inst(clean_query)
    best = max(
        candidates_by_id.values(),
        key=lambda inst: score_institution_candidate(clean_query, inst),
        default=None,
    )
    best_score = score_institution_candidate(clean_query, best) if best else 0.0

    # OpenAlex requires all words in a single `search` string to match; split acronyms/tokens if needed.
    generic_words = {"university", "institute", "college", "school", "of", "the", "and", "for", "in"}
    tokens = [
        tok
        for tok in re.split(r"[\s/,;|()-]+", clean_query)
        if len(tok.strip()) >= 2 and tok.casefold() not in generic_words
    ]
    if best is None or best_score < 70.0:
        # Prioritize acronyms (uppercase or shorter distinctive tokens) cleanly.
        prioritized = sorted(
            dict.fromkeys(tokens),
            key=lambda t: (0 if t.isupper() else 1, -len(t)),
        )
        for tok in prioritized[:4]:
            if tok.casefold() == clean_query.casefold():
                continue
            _search_inst(tok)

    if not candidates_by_id:
        return None, searched_queries

    ranked = sorted(
        candidates_by_id.values(),
        key=lambda inst: score_institution_candidate(clean_query, inst),
        reverse=True,
    )
    top = ranked[0]
    if score_institution_candidate(clean_query, top) < 25.0:
        return None, searched_queries
    return top, searched_queries


def _build_topic_search_queries(topic: str) -> list[str]:
    """Generate progressively broader topic queries for university-scoped OpenAlex lookup."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s-]", " ", topic or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return []

    queries: list[str] = [cleaned]
    sig_words = [
        w
        for w in cleaned.split()
        if w.casefold() not in _STOPWORDS and len(w) >= 2
    ]
    if sig_words:
        sig_phrase = " ".join(sig_words[:5])
        if sig_phrase.casefold() != cleaned.casefold():
            queries.append(sig_phrase)
        if len(sig_words) >= 4:
            queries.append(" ".join(sig_words[-2:]))
            queries.append(" ".join(sig_words[:2]))
        elif len(sig_words) >= 2:
            queries.append(" ".join(sig_words[:2]))
    return list(dict.fromkeys(q for q in queries if q))


def find_university_professors(
    university: str, topic: str, limit: int = 5
) -> dict[str, Any]:
    """Find verified researchers/professors at a specific university working on a field via OpenAlex.

    Resolves university names & acronyms (e.g. 'FAST NUCES', 'MIT', 'LUMS') against OpenAlex
    institutions, searches works authored at that institution matching the research topic, and
    verifies current affiliation, h-index, works count, and topics directly from OpenAlex profiles.
    """
    clean_uni = (university or "").strip()
    clean_topic = (topic or "").strip()
    capped_limit = max(1, min(10, int(limit or 5)))

    if not clean_uni:
        return {
            "status": "skipped",
            "reason": "No target university provided.",
            "institution": None,
            "professors": [],
        }

    mailto = get_academix_email()
    try:
        with httpx.Client(timeout=15.0) as client:
            inst, inst_queries = _resolve_openalex_institution(client, clean_uni, mailto)
            if inst is None:
                return {
                    "status": "not_found",
                    "reason": (
                        f"Could not resolve '{clean_uni}' in OpenAlex Institutions "
                        f"(tried queries: {inst_queries})."
                    ),
                    "institution": None,
                    "professors": [],
                }

            inst_short_id = _short_openalex_id(inst.get("id"))
            inst_display_name = str(inst.get("display_name") or clean_uni).strip()
            inst_acronyms = [
                str(a).strip() for a in (inst.get("display_name_acronyms") or []) if a
            ]
            inst_country = str(inst.get("country_code") or "").strip()

            works_by_id: dict[str, dict[str, Any]] = {}
            topic_queries = _build_topic_search_queries(clean_topic)
            if not topic_queries:
                topic_queries = [""]

            for tq in topic_queries:
                params: dict[str, Any] = {
                    "filter": f"authorships.institutions.id:{inst_short_id}",
                    "per-page": 25,
                }
                if tq:
                    params["search"] = tq
                else:
                    params["sort"] = "cited_by_count:desc"
                if mailto:
                    params["mailto"] = mailto

                resp = client.get("https://api.openalex.org/works", params=params)
                if resp.status_code != 200:
                    continue
                for work in resp.json().get("results") or []:
                    wid = _short_openalex_id(work.get("id"))
                    if wid and wid not in works_by_id:
                        works_by_id[wid] = work
                if len(works_by_id) >= 20:
                    break

            if not works_by_id:
                return {
                    "status": "no_works",
                    "reason": (
                        f"Resolved {inst_display_name} ({inst_short_id}), but no OpenAlex works "
                        f"matched topic '{clean_topic}'."
                    ),
                    "institution": {
                        "id": inst_short_id,
                        "display_name": inst_display_name,
                        "acronyms": inst_acronyms,
                        "country_code": inst_country,
                    },
                    "professors": [],
                }

            # Map authors affiliated with THIS exact institution across the retrieved topic works.
            author_stats: dict[str, dict[str, Any]] = {}
            for work in works_by_id.values():
                title = str(work.get("title") or "").strip()
                year = work.get("publication_year")
                for auth in work.get("authorships") or []:
                    auth_insts = auth.get("institutions") or []
                    if not any(
                        _short_openalex_id(i.get("id")) == inst_short_id
                        for i in auth_insts
                    ):
                        continue
                    author_obj = auth.get("author") or {}
                    aid = _short_openalex_id(author_obj.get("id"))
                    if not aid:
                        continue
                    entry = author_stats.setdefault(
                        aid,
                        {
                            "name": str(author_obj.get("display_name") or "").strip(),
                            "hits": 0,
                            "papers": [],
                            "raw_affiliations": [],
                        },
                    )
                    entry["hits"] += 1
                    if title:
                        entry["papers"].append((int(year or 0), title))
                    for raw_aff in auth.get("raw_affiliation_strings") or []:
                        if raw_aff and raw_aff not in entry["raw_affiliations"]:
                            entry["raw_affiliations"].append(str(raw_aff).strip())

            top_author_ids = sorted(
                author_stats.keys(),
                key=lambda aid: author_stats[aid]["hits"],
                reverse=True,
            )[:40]

            verified_authors: list[dict[str, Any]] = []
            if top_author_ids:
                batch_params: dict[str, Any] = {
                    "filter": f"ids.openalex:{'|'.join(top_author_ids)}",
                    "per-page": 50,
                }
                if mailto:
                    batch_params["mailto"] = mailto
                aresp = client.get("https://api.openalex.org/authors", params=batch_params)
                if aresp.status_code == 200:
                    for author in aresp.json().get("results") or []:
                        aid = _short_openalex_id(author.get("id"))
                        local = author_stats.get(aid)
                        if not local:
                            continue
                        last_insts = author.get("last_known_institutions") or []
                        is_current = any(
                            _short_openalex_id(i.get("id")) == inst_short_id
                            for i in last_insts
                        )
                        summary_stats = author.get("summary_stats") or {}
                        h_index = database._normalize_optional_int(summary_stats.get("h_index"))
                        works_count = database._normalize_optional_int(author.get("works_count"))
                        cited_by_count = database._normalize_optional_int(
                            author.get("cited_by_count")
                        )

                        topic_names = _dedupe_clean(
                            [t.get("display_name") for t in (author.get("topics") or [])[:6] if t.get("display_name")]
                        )
                        sample_papers = [
                            f"{t} ({y})" if y else t
                            for y, t in sorted(local["papers"], reverse=True)[:2]
                        ]
                        focus_parts: list[str] = []
                        if topic_names:
                            focus_parts.append(f"Topics: {', '.join(topic_names[:4])}")
                        if sample_papers:
                            focus_parts.append(f"Matched paper: {sample_papers[0]}")
                        recent_focus = "; ".join(focus_parts) or clean_topic

                        acronym_note = f" ({', '.join(inst_acronyms)})" if inst_acronyms else ""
                        verified_authors.append(
                            {
                                "name": str(author.get("display_name") or local["name"]).strip(),
                                "affiliation": f"{inst_display_name}{acronym_note}",
                                "source_url": str(author.get("id") or f"https://openalex.org/{aid}"),
                                "h_index": h_index,
                                "works_count": works_count,
                                "cited_by_count": cited_by_count,
                                "is_current_affiliation": is_current,
                                "matching_papers_count": local["hits"],
                                "sample_papers": sample_papers,
                                "research_topics": topic_names,
                                "recent_focus": recent_focus,
                            }
                        )

            # Rank verified current faculty in this university by topic relevance + seniority (h-index, works).
            verified_authors.sort(
                key=lambda prof: (
                    1 if prof["is_current_affiliation"] else 0,
                    min(int(prof["matching_papers_count"]), 4),
                    int(prof["h_index"] or 0),
                    int(prof["works_count"] or 0),
                    int(prof["cited_by_count"] or 0),
                ),
                reverse=True,
            )

            return {
                "status": "ok",
                "institution": {
                    "id": inst_short_id,
                    "display_name": inst_display_name,
                    "acronyms": inst_acronyms,
                    "country_code": inst_country,
                    "source_url": str(inst.get("id") or f"https://openalex.org/{inst_short_id}"),
                },
                "matched_works_scanned": len(works_by_id),
                "professors": verified_authors[:capped_limit],
            }
    except Exception as exc:
        return {
            "status": "error",
            "reason": f"{type(exc).__name__}: {exc}",
            "institution": None,
            "professors": [],
        }
