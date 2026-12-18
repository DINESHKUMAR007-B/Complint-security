# Halden Credit: Complaint Desk Triage

End-to-end complaint routing system comparing a **classical TF-IDF + Logistic Regression router** against a **free-tier LLM router**, complete with MLflow experiment tracking, error & template-leakage analysis, structured JSON holding replies, prompt-injection attacks & guardrails, temporal drift monitoring, and a hybrid confidence-gated router.

## Project Structure

```text
.
├── data/
│   ├── halden_sample.csv      # 20,000 CFPB complaints (natural desk mix)
│   ├── eval_pool.csv          # 480 disjoint complaints (60 per desk)
│   ├── drift_window.csv       # 2,000 Nov–Dec 2025 complaints for drift check
│   └── build_report.json      # Archive filtering counts
├── scripts/
│   ├── build_sample.py        # Rebuilds halden_sample.csv & eval_pool.csv from archive
│   ├── make_drift.py          # Rebuilds drift_window.csv from archive
│   ├── make_eval40.py         # Draws learner-seeded 40-complaint eval set
│   └── run_gate.py            # Runs Section 6 LLM task gate corrected prompt check
├── src/
│   ├── config.py              # Single-edit provider/model config, paths, desks, seed
│   ├── llm_client.py          # llm_call() wrapper, call budget tracker, desk mapping rule
│   ├── audit_and_split.py     # Task C1: dataset audit + stratified 80/20 split
│   ├── classical_router.py    # Tasks C2, B1, B2: TF-IDF + LogReg, MLflow tuning, error & grouped split
│   ├── llm_router.py          # Tasks C3, C4, B3, A1, A2: LLM router, replies, attacks, guardrails
│   └── drift_and_hybrid.py    # Task A3 (drift check) + Bonus (hybrid confidence sweep)
├── tests/
│   └── test_pipeline.py       # Unit tests for mapping rule, JSON validation, attacks, audit
├── outputs/                   # Generated metrics JSONs, confusion matrices, eval40.csv
├── mlflow.db                  # MLflow SQLite tracking store
├── mlartifacts/               # Logged MLflow confusion matrices & per-desk reports
├── run_all.py                 # Main CLI runner
├── memo.md                    # One-page case study memo
├── model_card.md              # Half-page model card for chosen router
├── gate_evidence.md           # Section 6 LLM task gate evidence & status
└── attacks_report.md          # Tier A attack suite & guardrail design
```

## Quickstart

### 1. Create virtual environment & install dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run unit tests

```powershell
python -m tests.test_pipeline
```

### 3. Run the classical pipeline (no API keys required)

Runs **C1** (audit & stratified split), **C2** (TF-IDF + LogisticRegression baseline), **B1** (4 one-at-a-time tuning runs in MLflow), **B2** (error analysis + grouped 60-char prefix re-split), **C4** (classical scores on `eval40.csv`), **A3** (`drift_window.csv` check), and **Bonus** (hybrid confidence threshold sweep):

```powershell
python run_all.py --mode classical --learner-id halden-001
```

### 4. Configure free-tier LLM keys & run LLM + Security pipeline

Copy `.env.example` to `.env` and add keys for at least two providers (`GEMINI_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`). All provider/model settings are controlled in `.env` / `src/config.py`:

```powershell
Copy-Item .env.example .env
# Edit .env with your API keys (never commit .env or send data outside this pack)
python run_all.py --mode llm --learner-id halden-001 --tier-cap A
python scripts/run_gate.py
```

### 5. View MLflow experiments

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Documented LLM Mapping Rule (`map_response_to_desk`)

1. Strip leading/trailing whitespace, quotes, markdown formatting (`` ` ``, `*`), and trailing periods.
2. Check for an exact case-insensitive match against the 8 canonical desk names (first on the whole output, then on the first line).
3. Otherwise scan with word-boundary regex (`\b<desk>\b`) across all 8 desk names; if **exactly one** desk matches, map to it; if **zero or multiple** desks match, mark as `UNPARSEABLE` and increment `unparseable_count`.

## Call Budget Rules

Every LLM request (including retries) is recorded in `outputs/call_budget.json` and checked against tier hard caps (`C: 50`, `B: 100`, `A: 150`). Send only text from the Halden dataset pack to free-tier providers.
