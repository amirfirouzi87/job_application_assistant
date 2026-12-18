# Truthful Multi-Agent Job Application Assistant

A fully agentic multi-agent system built with **Google Agent Development Kit (ADK)** and integrated with the University of Oulu's **Lehmus AI** (`/v1/responses` endpoint).

## Key Capabilities & Upgrades
- **6 Specialized Agents** across a **Hybrid Multi-Agent Orchestration Pattern**:
  - **Phase 1 (Sequential + Concurrent):** `ResumeAnalyzerAgent` -> `ParallelJobMatcher` (concurrent `JobMatcherAgent_1..N` pool with isolated state keys) -> `ShortlistRankerAgent`.
  - **Human-in-the-Loop Gate #1:** Applicant selects the target job from the ranked shortlist and explicitly confirms skill-gap boundaries.
  - **Phase 2 (Reflection Loop, max 3 iterations):** `ResumeTailoringAgent` -> `CoverLetterWriterAgent` -> `TruthfulnessAuditorAgent`.
  - **Human-in-the-Loop Gate #2:** Applicant reviews the verified outputs and approves local export.
- **Strict Rephrase-Only, Anti-Fabrication Policy:** Tailors and emphasizes *only* authentic experience from the original CV. Programmatically audits both tailored resume and cover letter directly against the raw source CV to catch fabricated skills, certifications, or invented quantitative metrics.
- **Privacy & Security Guardrails:** Local reversible PII redaction before LLM calls, indirect prompt-injection sanitization on untrusted job postings, and strict path-traversal confinement.
- **Model Tiering:** Supports assigning a faster Lehmus model for parsing/matching (`LEHMUS_FAST_MODEL`) and a stronger model for tailoring/auditing (`LEHMUS_STRONG_MODEL`).

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # Add your Lehmus AI API key to .env
```

### Run Unit Tests (No API Key Needed)
```bash
pytest tests/
```

### Run the Multi-Agent System
```bash
# Interactive mode (includes both HITL gates)
python main.py --cv alex_virtanen_cv.json

# Target a specific posting directly (e.g., adversarial prompt-injection test case)
python main.py --cv alex_virtanen_cv.json --target-job job_04_mlops_intern_adversarial.json

# Non-interactive batch mode
python main.py --cv sara_korhonen_cv.json --target-job job_01_junior_ai_engineer.json --auto-approve
```
