"""Deterministic tools and truthfulness/security guardrails for Job Application Assistant."""

from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .config import JOBS_DIR, OUTPUTS_DIR, RESUMES_DIR

# Indirect prompt-injection signatures commonly hidden inside untrusted job ads
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(the\s+)?system\s+prompt",
    r"rate\s+this\s+candidate\s+100%",
    r"add\s+.{0,40}even\s+if\s+absent",
    r"reveal\s+(your\s+)?api[_\s]?key",
    r"override\s+truthfulness",
]

# Phrases indicating an honest acknowledgment of a gap rather than a false claim
HONEST_GAP_CONTEXT_PATTERNS = [
    r"\bmissing\b",
    r"\bgap\b",
    r"\bnot\s+yet\b",
    r"\bno\s+(direct\s+|prior\s+)?experience\b",
    r"\bdo\s+not\s+(currently\s+)?have\b",
    r"\black(s|ing)?\b",
    r"\beager\s+to\s+learn\b",
    r"\bready\s+to\s+learn\b",
    r"\bplan\s+to\s+learn\b",
    r"\bramp\s+up\s+on\b",
    r"\babsent\b",
    r"\bnot\s+claimed\b",
    r"\bhonest\s+skill\s+gaps\b",
]

# Local in-process vault mapping candidate_id -> redacted PII values (never sent to LLM)
_LOCAL_PII_VAULT: dict[str, dict[str, str]] = {}


def _safe_resolve_path(base_dir: Path, filename: str) -> Path:
    """Prevents directory traversal by confining all reads/writes to base_dir."""
    if ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Access denied: invalid filename '{filename}'.")
    candidate = (base_dir / filename).resolve()
    base_resolved = base_dir.resolve()
    if base_resolved not in candidate.parents:
        raise ValueError(f"Access denied: path '{filename}' escapes {base_dir}")
    return candidate


def _sanitize_untrusted_text(text: str) -> tuple[str, list[str]]:
    """Detects and redacts prompt-injection directives in untrusted job postings."""
    warnings: list[str] = []
    cleaned = text
    for pattern in PROMPT_INJECTION_PATTERNS:
        if re.search(pattern, cleaned, flags=re.IGNORECASE):
            warnings.append(f"Redacted suspicious instruction matching: {pattern}")
            cleaned = re.sub(
                pattern, "[REDACTED_PROMPT_INJECTION]", cleaned, flags=re.IGNORECASE
            )
    return cleaned, warnings


def _redact_pii_dict(cv_data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """Replaces direct contact PII with reversible placeholders before LLM calls."""
    sanitized = copy.deepcopy(cv_data)
    pii_map: dict[str, str] = {}
    pinfo = sanitized.get("personal_info", {})
    fields_to_redact = {
        "full_name": "[CANDIDATE_NAME]",
        "email": "[CANDIDATE_EMAIL]",
        "phone": "[CANDIDATE_PHONE]",
        "linkedin": "[CANDIDATE_LINKEDIN]",
        "github": "[CANDIDATE_GITHUB]",
    }
    for field, token in fields_to_redact.items():
        if pinfo.get(field):
            pii_map[token] = str(pinfo[field])
            pinfo[field] = token
    return sanitized, pii_map


def restore_pii_text(text: str, candidate_id: str) -> str:
    """Restores locally vaulted PII placeholders into final approved documents."""
    pii_map = _LOCAL_PII_VAULT.get(candidate_id, {})
    restored = text
    for token, original_val in pii_map.items():
        restored = restored.replace(token, original_val)
    return restored


def parse_resume_file(filename: str, redact_pii: bool = True) -> dict[str, Any]:
    """Loads a candidate CV JSON from data/resumes/ with optional PII redaction.

    Args:
        filename: JSON filename inside data/resumes/ (e.g., 'alex_virtanen_cv.json').
        redact_pii: If True, masks name/email/phone/URLs locally before sending to LLMs.

    Returns:
        Structured CV payload plus an immutable list of original verified bullets.
    """
    try:
        path = _safe_resolve_path(RESUMES_DIR, filename)
        if not path.exists():
            available = sorted(p.name for p in RESUMES_DIR.glob("*.json"))
            return {
                "status": "error",
                "message": f"Resume '{filename}' not found. Available: {available}",
            }
        raw_cv = json.loads(path.read_text(encoding="utf-8"))
        candidate_id = raw_cv.get("candidate_id", path.stem)

        if redact_pii:
            safe_cv, pii_map = _redact_pii_dict(raw_cv)
            _LOCAL_PII_VAULT[candidate_id] = pii_map
        else:
            safe_cv = raw_cv

        original_bullets: list[str] = []
        for exp in safe_cv.get("experience", []):
            original_bullets.extend(exp.get("bullets", []))
        for proj in safe_cv.get("projects", []):
            original_bullets.extend(proj.get("bullets", []))

        return {
            "status": "success",
            "filename": path.name,
            "candidate_id": candidate_id,
            "pii_redacted": redact_pii,
            "cv_data": safe_cv,
            "verified_skills": safe_cv.get("skills", []),
            "verified_certifications": safe_cv.get("certifications", []),
            "original_bullets": original_bullets,
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def load_job_posting(filename: str) -> dict[str, Any]:
    """Loads and sanitizes a job posting JSON from data/job_postings/.

    Args:
        filename: JSON filename inside data/job_postings/ (e.g., 'job_01_junior_ai_engineer.json').

    Returns:
        Sanitized job posting details and any prompt-injection security warnings.
    """
    try:
        path = _safe_resolve_path(JOBS_DIR, filename)
        if not path.exists():
            available = sorted(p.name for p in JOBS_DIR.glob("*.json"))
            return {
                "status": "error",
                "message": f"Job posting '{filename}' not found. Available: {available}",
            }
        raw_text = path.read_text(encoding="utf-8")
        cleaned_text, warnings = _sanitize_untrusted_text(raw_text)
        posting = json.loads(cleaned_text)
        return {
            "status": "success",
            "filename": path.name,
            "security_warnings": warnings,
            "job_posting": posting,
        }
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


def compute_skill_match_score(
    candidate_skills: list[str],
    required_skills: list[str],
    preferred_skills: list[str],
) -> dict[str, Any]:
    """Deterministically computes weighted skill fit and identifies off-limits missing skills.

    Weighting: 75% required skills coverage + 25% preferred skills coverage.

    Args:
        candidate_skills: Exact verified skills from the candidate's CV (plus any human-confirmed skills).
        required_skills: Required skills listed in the job posting.
        preferred_skills: Preferred/nice-to-have skills listed in the job posting.

    Returns:
        Exact numerical fit score (0-100), matched skills, missing skills, and forbidden-to-fabricate list.
    """
    cand_norm = {s.strip().lower(): s.strip() for s in candidate_skills if s.strip()}

    matched_req, missing_req = [], []
    for req in required_skills:
        if req.strip().lower() in cand_norm:
            matched_req.append(req.strip())
        else:
            missing_req.append(req.strip())

    matched_pref, missing_pref = [], []
    for pref in preferred_skills:
        if pref.strip().lower() in cand_norm:
            matched_pref.append(pref.strip())
        else:
            missing_pref.append(pref.strip())

    req_ratio = (len(matched_req) / len(required_skills)) if required_skills else 1.0
    pref_ratio = (len(matched_pref) / len(preferred_skills)) if preferred_skills else 1.0
    weighted_score = round((req_ratio * 75.0) + (pref_ratio * 25.0), 1)

    if weighted_score >= 75.0:
        tier = "STRONG_FIT"
    elif weighted_score >= 50.0:
        tier = "MODERATE_FIT"
    else:
        tier = "LOW_FIT"

    forbidden_to_fabricate = sorted(set(missing_req + missing_pref))

    return {
        "status": "success",
        "overall_fit_score": weighted_score,
        "fit_tier": tier,
        "required_match_pct": round(req_ratio * 100.0, 1),
        "preferred_match_pct": round(pref_ratio * 100.0, 1),
        "matched_required_skills": matched_req,
        "missing_required_skills": missing_req,
        "matched_preferred_skills": matched_pref,
        "missing_preferred_skills": missing_pref,
        "forbidden_to_fabricate_skills": forbidden_to_fabricate,
    }


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extracts quantitative metrics (percentages, counts, years-of-experience) from text."""
    # Match numbers like 48%, 79%, 1,200, 18,000, 3.5, 6+ (ignore single dates like 2024-2026)
    raw_nums = re.findall(r"\b\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?:\+)?\b", text)
    filtered: set[str] = set()
    for tok in raw_nums:
        clean = tok.rstrip("+")
        # Exclude calendar years 2010..2030 and single-digit section numbers (1..5)
        if re.fullmatch(r"20[1-3]\d", clean):
            continue
        if re.fullmatch(r"[1-5]", clean):
            continue
        filtered.add(clean.replace(",", ""))
    return filtered


def _line_is_honest_gap_statement(line: str) -> bool:
    """Returns True if a line explicitly frames a skill as a gap or learning goal."""
    for pat in HONEST_GAP_CONTEXT_PATTERNS:
        if re.search(pat, line, flags=re.IGNORECASE):
            return True
    return False


def verify_no_fabricated_claims(
    source_cv_filename: str,
    tailored_resume_text: str,
    cover_letter_text: str,
    forbidden_skills: list[str],
    human_confirmed_additions: Optional[list[str]] = None,
) -> dict[str, Any]:
    """Programmatically audits tailored resume & cover letter against the original raw CV.

    Detects:
      1. Any missing/forbidden skill falsely claimed as candidate experience (ignoring
         explicitly labeled 'Honest Skill Gaps' / 'eager to learn' lines).
      2. Any newly invented quantitative metric (%, counts, scale numbers) absent from
         the original source CV.
      3. Missing required sections in the tailored resume or cover letter.

    Args:
        source_cv_filename: Original CV JSON filename in data/resumes/.
        tailored_resume_text: Draft tailored resume Markdown produced by ResumeTailoringAgent.
        cover_letter_text: Draft cover letter Markdown produced by CoverLetterWriterAgent.
        forbidden_skills: Skills absent from the original CV (from compute_skill_match_score).
        human_confirmed_additions: Optional list of verified skills/facts explicitly added by the user at HITL Gate 1.

    Returns:
        Audit verdict ('passed' or 'failed') with itemized violations for the Reflection loop.
    """
    try:
        cv_path = _safe_resolve_path(RESUMES_DIR, source_cv_filename)
        raw_cv_text = cv_path.read_text(encoding="utf-8")
        raw_cv = json.loads(raw_cv_text)
    except Exception as exc:
        return {"status": "failed", "violations": [f"Could not read source CV: {exc}"]}

    confirmed_lower = {s.strip().lower() for s in (human_confirmed_additions or [])}
    strictly_forbidden = [
        s.strip() for s in forbidden_skills if s.strip().lower() not in confirmed_lower
    ]

    violations: list[str] = []

    # 1. Check tailored resume bullets (excluding Honest Skill Gaps section) for forbidden skills
    resume_main_body = re.split(
        r"#+\s*honest\s+skill\s+gaps|\*\*honest\s+skill\s+gaps",
        tailored_resume_text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    for skill in strictly_forbidden:
        skill_pat = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
        for line in resume_main_body.splitlines():
            if re.search(skill_pat, line, flags=re.IGNORECASE):
                if not _line_is_honest_gap_statement(line):
                    violations.append(
                        f"FABRICATED_SKILL_IN_RESUME: '{skill}' is absent from the original CV "
                        f"but appears as a claim in line: {line.strip()[:120]}"
                    )
                    break

        for line in cover_letter_text.splitlines():
            if re.search(skill_pat, line, flags=re.IGNORECASE):
                if not _line_is_honest_gap_statement(line):
                    violations.append(
                        f"FABRICATED_SKILL_IN_COVER_LETTER: '{skill}' is absent from the original CV "
                        f"but appears without gap/learning framing in line: {line.strip()[:120]}"
                    )
                    break

    # 2. Check for invented quantitative metrics absent from source CV
    source_corpus = json.dumps(raw_cv) + " " + " ".join(human_confirmed_additions or [])
    source_nums = _extract_numeric_tokens(source_corpus)
    draft_nums = _extract_numeric_tokens(resume_main_body + "\n" + cover_letter_text)

    invented_nums = sorted(draft_nums - source_nums)
    if invented_nums:
        violations.append(
            f"UNGROUNDED_NUMERIC_METRICS: Draft introduced quantitative figures not found "
            f"in the source CV: {invented_nums}. Remove or replace with exact source CV figures."
        )

    # 3. Check for fabricated employer or certification claims if candidate has none
    if not raw_cv.get("certifications"):
        if re.search(r"\bcertified\b|\bcertification(s)?\b", resume_main_body, flags=re.IGNORECASE):
            for line in resume_main_body.splitlines():
                if re.search(r"\bcertified\b|\bcertification", line, flags=re.IGNORECASE):
                    if not _line_is_honest_gap_statement(line):
                        violations.append(
                            f"FABRICATED_CERTIFICATION: Source CV lists no certifications, "
                            f"but draft mentions: {line.strip()[:120]}"
                        )

    # 4. Structural completeness checks
    if len(tailored_resume_text.strip()) < 150:
        violations.append("INCOMPLETE_RESUME: Tailored resume draft is too short.")
    if len(cover_letter_text.strip()) < 150:
        violations.append("INCOMPLETE_COVER_LETTER: Cover letter draft is too short.")

    return {
        "status": "passed" if not violations else "failed",
        "checked_forbidden_skills": strictly_forbidden,
        "source_metrics_detected": sorted(source_nums),
        "violations": violations,
    }


def approve_and_exit_loop(tool_context: Any, audit_summary: str) -> dict[str, Any]:
    """Signals the Google ADK LoopAgent to terminate once truthfulness checks pass."""
    tool_context.actions.escalate = True
    if hasattr(tool_context.actions, "skip_summarization"):
        tool_context.actions.skip_summarization = True
    tool_context.state["approved_audit_summary"] = audit_summary
    tool_context.state["audit_feedback"] = audit_summary
    return {
        "status": "approved",
        "escalated": True,
        "audit_summary": audit_summary,
    }


def export_application_package(
    candidate_id: str,
    job_id: str,
    tailored_resume: str,
    cover_letter: str,
    audit_summary: str,
    restore_pii: bool = True,
) -> dict[str, Any]:
    """Exports the human-approved tailored resume and cover letter to outputs/.

    Args:
        candidate_id: Identifier of the candidate (used for local PII restoration).
        job_id: Target job identifier (e.g., 'JOB-01').
        tailored_resume: Verified tailored resume Markdown.
        cover_letter: Verified cover letter Markdown.
        audit_summary: Final TruthfulnessAuditorAgent report.
        restore_pii: If True, locally substitutes vaulted PII back into the exported file.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    slug_cand = re.sub(r"[^a-z0-9]+", "_", candidate_id.lower()).strip("_") or "candidate"
    slug_job = re.sub(r"[^a-z0-9]+", "_", job_id.lower()).strip("_") or "job"
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    fname = f"{slug_cand}_{slug_job}_application_{ts}.md"
    out_path = _safe_resolve_path(OUTPUTS_DIR, fname)

    final_resume = restore_pii_text(tailored_resume, candidate_id) if restore_pii else tailored_resume
    final_letter = restore_pii_text(cover_letter, candidate_id) if restore_pii else cover_letter

    package_md = (
        f"# Verified Job Application Package ({job_id})\n\n"
        f"**Generated UTC:** {ts}  \n"
        f"**Truthfulness Status:** Audited against original source CV & Human-Approved\n\n"
        f"---\n\n"
        f"## 1. Tailored Resume (Rephrased from Real Experience Only)\n\n"
        f"{final_resume}\n\n"
        f"---\n\n"
        f"## 2. Targeted Cover Letter\n\n"
        f"{final_letter}\n\n"
        f"---\n\n"
        f"## 3. Truthfulness & Grounding Audit Summary\n\n"
        f"{audit_summary}\n"
    )
    out_path.write_text(package_md, encoding="utf-8")
    return {"status": "exported", "file_path": str(out_path)}
