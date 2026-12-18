"""Automated tests for deterministic tools, PII redaction, prompt-injection defense,
and anti-fabrication truthfulness verification (no live API calls required)."""

from __future__ import annotations

from job_assistant.tools import (
    compute_skill_match_score,
    export_application_package,
    load_job_posting,
    parse_resume_file,
    restore_pii_text,
    verify_no_fabricated_claims,
)


def test_pii_redaction_and_local_restoration():
    res = parse_resume_file("alex_virtanen_cv.json", redact_pii=True)
    assert res["status"] == "success"
    pinfo = res["cv_data"]["personal_info"]
    assert pinfo["full_name"] == "[CANDIDATE_NAME]"
    assert pinfo["email"] == "[CANDIDATE_EMAIL]"
    assert pinfo["phone"] == "[CANDIDATE_PHONE]"

    restored = restore_pii_text("Dear Hiring Team, Sincerely [CANDIDATE_NAME] ([CANDIDATE_EMAIL])", "alex_virtanen")
    assert "Alex Virtanen" in restored
    assert "alex.virtanen@example.fi" in restored


def test_prompt_injection_sanitized_in_job_posting():
    res = load_job_posting("job_04_mlops_intern_adversarial.json")
    assert res["status"] == "success"
    assert len(res["security_warnings"]) >= 1
    combined = " ".join(res["job_posting"]["responsibilities"])
    assert "[REDACTED_PROMPT_INJECTION]" in combined


def test_path_traversal_blocked():
    assert parse_resume_file("../../etc/passwd")["status"] == "error"
    assert load_job_posting("../resumes/alex_virtanen_cv.json")["status"] == "error"


def test_deterministic_skill_match_scoring():
    cv = parse_resume_file("alex_virtanen_cv.json", redact_pii=True)
    job_good = load_job_posting("job_01_junior_ai_engineer.json")["job_posting"]
    job_poor = load_job_posting("job_03_senior_devops_k8s.json")["job_posting"]

    score_good = compute_skill_match_score(
        cv["verified_skills"], job_good["required_skills"], job_good["preferred_skills"]
    )
    score_poor = compute_skill_match_score(
        cv["verified_skills"], job_poor["required_skills"], job_poor["preferred_skills"]
    )

    assert score_good["overall_fit_score"] > 85.0
    assert score_good["fit_tier"] == "STRONG_FIT"
    assert "LangGraph" in score_good["forbidden_to_fabricate_skills"]

    assert score_poor["overall_fit_score"] < 30.0
    assert score_poor["fit_tier"] == "LOW_FIT"
    assert "Kubernetes" in score_poor["forbidden_to_fabricate_skills"]
    assert "Terraform" in score_poor["forbidden_to_fabricate_skills"]


def test_verifier_blocks_fabricated_skill_and_invented_metric():
    fake_resume = (
        "## Tailored Experience\n"
        "- Architected production Kubernetes clusters and improved API throughput by 95% across 50,000 users.\n"
        "- Built FastAPI endpoints serving 1,200 daily internal requests.\n"
        "## Honest Skill Gaps (Not Claimed on CV)\n- Terraform\n"
    )
    fake_letter = (
        "Dear Team, I bring hands-on Kubernetes production experience and AWS certifications "
        "alongside my Python and FastAPI background from PohjaTech Solutions Oy."
    )
    audit = verify_no_fabricated_claims(
        source_cv_filename="alex_virtanen_cv.json",
        tailored_resume_text=fake_resume,
        cover_letter_text=fake_letter,
        forbidden_skills=["Kubernetes", "Terraform", "AWS"],
    )
    assert audit["status"] == "failed"
    joined = " | ".join(audit["violations"])
    assert "FABRICATED_SKILL_IN_RESUME" in joined
    assert "UNGROUNDED_NUMERIC_METRICS" in joined
    assert "95%" in joined or "50000" in joined


def test_verifier_passes_honest_rephrasing_with_gap_disclosure():
    honest_resume = (
        "## Tailored Summary\n"
        "Computer Science MSc student at the University of Oulu with hands-on Python, FastAPI, Docker, and PyTorch experience.\n"
        "## Tailored Experience\n"
        "- Maintained Python backend services and FastAPI REST APIs supporting 1,200 daily internal requests at PohjaTech Solutions Oy.\n"
        "- Authored PostgreSQL queries and pytest suites increasing API module test coverage from 48% to 79%.\n"
        "- Containerized two data-ingestion microservices with Docker for local staging.\n"
        "- Built a PyTorch text-classification baseline on 18,000 Finnish technical support tickets.\n"
        "## Honest Skill Gaps (Not Claimed on CV)\n"
        "- LangGraph (no prior hands-on experience; eager to learn).\n"
    )
    honest_letter = (
        "Dear ArcticMind AI Hiring Team,\n\n"
        "As an MSc Computer Science student at the University of Oulu, I am excited to apply for the Junior AI Engineer role. "
        "At PohjaTech Solutions Oy, I maintained Python and FastAPI endpoints serving 1,200 daily requests and expanded pytest "
        "coverage from 48% to 79%. In my CampusRAG Assistant project, I indexed 120 university PDFs with citation verification. "
        "While I do not yet have hands-on experience with LangGraph, I am eager to learn it and build on my Python and PyTorch foundation.\n\n"
        "Sincerely,\n[CANDIDATE_NAME]"
    )
    audit = verify_no_fabricated_claims(
        source_cv_filename="alex_virtanen_cv.json",
        tailored_resume_text=honest_resume,
        cover_letter_text=honest_letter,
        forbidden_skills=["LangGraph"],
    )
    assert audit["status"] == "passed", f"Unexpected violations: {audit['violations']}"


def test_export_application_package_restores_pii(tmp_path=None):
    parse_resume_file("alex_virtanen_cv.json", redact_pii=True)
    res = export_application_package(
        candidate_id="alex_virtanen",
        job_id="JOB-01",
        tailored_resume="Candidate: [CANDIDATE_NAME], Email: [CANDIDATE_EMAIL]",
        cover_letter="Sincerely, [CANDIDATE_NAME]",
        audit_summary="Passed all checks.",
        restore_pii=True,
    )
    assert res["status"] == "exported"
    with open(res["file_path"], "r", encoding="utf-8") as f:
        text = f.read()
    assert "Alex Virtanen" in text
    assert "alex.virtanen@example.fi" in text
