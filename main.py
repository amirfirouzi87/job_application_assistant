"""CLI runner for the Truthful Multi-Agent Job Application Assistant.

Workflow:
  1. Phase 1 (Google ADK Sequential + Concurrent):
       Analyze CV (with PII redaction) -> Match all job postings concurrently -> Rank shortlist.
  2. Human-in-the-Loop Gate #1:
       User picks target job posting and explicitly confirms skill-gap boundaries.
  3. Phase 2 (Google ADK Reflection Loop, max 3 iterations):
       Tailor Resume (rephrase-only) -> Draft Cover Letter -> Truthfulness Audit vs raw source CV.
  4. Human-in-the-Loop Gate #2:
       User approves or rejects final audited package; local export restores vaulted PII.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from job_assistant.agents import (
    create_phase1_matching_pipeline,
    create_phase2_tailoring_loop,
)
from job_assistant.config import JOBS_DIR, RESUMES_DIR
from job_assistant.tools import (
    compute_skill_match_score,
    export_application_package,
    load_job_posting,
    parse_resume_file,
)

APP_NAME = "truthful_job_application_assistant"
USER_ID = "applicant"


async def _run_agent_stream(
    runner: Runner, session_id: str, prompt_text: str, phase_label: str
) -> None:
    """Executes an ADK runner and logs agent tool calls transparently."""
    print(f"\n[{phase_label}] Running multi-agent orchestration...")
    msg = types.Content(role="user", parts=[types.Part.from_text(text=prompt_text)])
    async for event in runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=msg
    ):
        author = getattr(event, "author", "system")
        if event.content and event.content.parts:
            for part in event.content.parts:
                if getattr(part, "function_call", None):
                    print(f"  -> [{author}] Tool Call: {part.function_call.name}(...)")
                elif getattr(part, "function_response", None):
                    print(f"  <- [{author}] Tool Result: {part.function_response.name} [OK]")


def _discover_job_files(explicit_jobs: list[str] | None) -> list[str]:
    if explicit_jobs:
        return explicit_jobs
    return sorted(p.name for p in JOBS_DIR.glob("*.json"))


async def run_assistant(
    cv_filename: str,
    job_files: list[str],
    target_job: str | None = None,
    auto_approve: bool = False,
) -> None:
    if not (RESUMES_DIR / cv_filename).exists():
        avail = sorted(p.name for p in RESUMES_DIR.glob("*.json"))
        raise FileNotFoundError(f"CV '{cv_filename}' not found in data/resumes/. Available: {avail}")

    if not job_files:
        raise FileNotFoundError("No job posting JSON files found in data/job_postings/.")

    session_service = InMemorySessionService()
    session_id = f"session_{Path(cv_filename).stem}"

    # Initialize session state
    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
        state={
            "source_cv_filename": cv_filename,
            "audit_feedback": "",
            "human_confirmed_facts": [],
            "forbidden_skills": [],
            "selected_job_match": "",
        },
    )

    # ------------------------------------------------------------------
    # PHASE 1: Resume Analysis + Concurrent Job Matching + Ranking
    # ------------------------------------------------------------------
    phase1_pipeline = create_phase1_matching_pipeline(job_files)
    runner1 = Runner(
        agent=phase1_pipeline, app_name=APP_NAME, session_service=session_service
    )
    await _run_agent_stream(
        runner1,
        session_id,
        f"Analyze CV '{cv_filename}', concurrently score it against all {len(job_files)} job postings, and rank the shortlist.",
        phase_label="Phase 1: Analyze & Concurrent Match",
    )

    session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    shortlist = session.state.get("ranked_shortlist", "(No shortlist generated)")

    print("\n" + "=" * 78)
    print("PHASE 1 RESULT — RANKED JOB SHORTLIST")
    print("=" * 78)
    print(shortlist)
    print("=" * 78)

    # ------------------------------------------------------------------
    # HUMAN-IN-THE-LOOP GATE #1: Job Selection & Skill Boundary Check
    # ------------------------------------------------------------------
    selected_idx = 0
    if target_job:
        if target_job in job_files:
            selected_idx = job_files.index(target_job)
        else:
            raise ValueError(f"--target-job '{target_job}' not in loaded job files: {job_files}")
    elif not auto_approve:
        print("\nAvailable job postings:")
        for i, jf in enumerate(job_files, start=1):
            print(f"  [{i}] {jf}")
        while True:
            raw = input(f"Select target posting [1-{len(job_files)}] (default 1): ").strip()
            if not raw:
                selected_idx = 0
                break
            if raw.isdigit() and 1 <= int(raw) <= len(job_files):
                selected_idx = int(raw) - 1
                break
            print("Invalid choice. Enter a valid number.")

    selected_job_file = job_files[selected_idx]
    selected_match_report = session.state.get(f"job_match_{selected_idx + 1}", "")

    # Deterministically extract exact missing/forbidden skills for the selected job
    parsed_cv = parse_resume_file(cv_filename, redact_pii=True)
    loaded_job = load_job_posting(selected_job_file)
    job_obj = loaded_job["job_posting"]
    det_score = compute_skill_match_score(
        candidate_skills=parsed_cv["verified_skills"],
        required_skills=job_obj.get("required_skills", []),
        preferred_skills=job_obj.get("preferred_skills", []),
    )
    forbidden_skills = det_score["forbidden_to_fabricate_skills"]

    human_confirmed_facts: list[str] = []
    if not auto_approve and forbidden_skills:
        print(f"\n[HITL Skill Boundary Check for {job_obj['job_id']} — {job_obj['title']}]")
        print(f"Missing skills NOT found on your CV: {', '.join(forbidden_skills)}")
        print("By default, these are STRICTLY OFF-LIMITS and will NEVER be fabricated.")
        extra = input(
            "Do you genuinely have unlisted experience in any of these? "
            "(Comma-separated skills/facts, or press Enter for NONE): "
        ).strip()
        if extra:
            human_confirmed_facts = [x.strip() for x in extra.split(",") if x.strip()]

    # Update session state for Phase 2
    session.state["selected_job_match"] = (
        selected_match_report or json.dumps({"job": job_obj, "score": det_score}, indent=2)
    )
    session.state["forbidden_skills"] = forbidden_skills
    session.state["human_confirmed_facts"] = human_confirmed_facts
    session.state["audit_feedback"] = ""

    # ------------------------------------------------------------------
    # PHASE 2: Reflection Loop (Tailor -> Cover Letter -> Truthfulness Audit)
    # ------------------------------------------------------------------
    phase2_loop = create_phase2_tailoring_loop()
    runner2 = Runner(
        agent=phase2_loop, app_name=APP_NAME, session_service=session_service
    )
    await _run_agent_stream(
        runner2,
        session_id,
        (
            f"Execute ONLY your own assigned agent role for target job {job_obj['job_id']} "
            f"({job_obj['title']}) using source CV '{cv_filename}'."
        ),
        phase_label="Phase 2: Tailor, Draft & Truthfulness Reflection Loop",
    )

    final_session = await session_service.get_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )
    tailored_resume = final_session.state.get("tailored_resume", "")
    cover_letter = final_session.state.get("cover_letter", "")
    raw_audit = str(final_session.state.get("audit_feedback", "")).strip()
    approved_summary = str(final_session.state.get("approved_audit_summary", "")).strip()
    audit_feedback = approved_summary or (
        raw_audit if raw_audit and raw_audit != "(Empty model response)" else "(No audit summary captured — check [WARN] logs)"
    )

    print("\n" + "=" * 78)
    print(f"PHASE 2 RESULT — AUDITED APPLICATION PACKAGE ({job_obj['job_id']})")
    print("=" * 78)
    print("\n--- TAILORED RESUME (REPHRASED REAL EXPERIENCE) ---\n")
    print(tailored_resume)
    print("\n--- TARGETED COVER LETTER ---\n")
    print(cover_letter)
    print("\n--- TRUTHFULNESS AUDITOR VERDICT ---\n")
    print(audit_feedback)
    print("=" * 78)

    # ------------------------------------------------------------------
    # HUMAN-IN-THE-LOOP GATE #2: Final Sign-Off & Local Export
    # ------------------------------------------------------------------
    candidate_id = parsed_cv["candidate_id"]
    if auto_approve:
        res = export_application_package(
            candidate_id=candidate_id,
            job_id=job_obj["job_id"],
            tailored_resume=tailored_resume,
            cover_letter=cover_letter,
            audit_summary=audit_feedback,
            restore_pii=True,
        )
        print(f"\n[Auto-Approved] Application package exported to: {res['file_path']}")
        return

    while True:
        decision = input(
            "\n[HITL Final Sign-Off] [a]pprove & export (restoring local PII) or [r]eject & discard? "
        ).strip().lower()
        if decision in ("a", "approve"):
            res = export_application_package(
                candidate_id=candidate_id,
                job_id=job_obj["job_id"],
                tailored_resume=tailored_resume,
                cover_letter=cover_letter,
                audit_summary=audit_feedback,
                restore_pii=True,
            )
            print(f"[Approved] Exported verified application package to: {res['file_path']}")
            break
        elif decision in ("r", "reject"):
            print("[Rejected] Draft discarded; no file written.")
            break
        else:
            print("Enter 'a' to approve & export or 'r' to reject.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Truthful Multi-Agent Job Application Assistant (Google ADK + Lehmus AI)"
    )
    parser.add_argument(
        "--cv",
        default="alex_virtanen_cv.json",
        help="CV filename inside data/resumes/ (default: alex_virtanen_cv.json)",
    )
    parser.add_argument(
        "--jobs",
        nargs="*",
        default=None,
        help="Optional list of job posting filenames in data/job_postings/ (default: all).",
    )
    parser.add_argument(
        "--target-job",
        default=None,
        help="Skip Gate #1 job selection prompt and target this specific job filename.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Non-interactive mode for automated evaluation runs.",
    )
    args = parser.parse_args()
    job_files = _discover_job_files(args.jobs)
    asyncio.run(
        run_assistant(
            cv_filename=args.cv,
            job_files=job_files,
            target_job=args.target_job,
            auto_approve=args.auto_approve,
        )
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
