# Halden Credit: Complaint Desk Triage — Case Study Memo

## Situation
Halden Credit's complaint team triages free-text customer complaints across eight specialist desks (`Credit reporting`, `Debt collection`, `Cards`, `Bank and transfers`, `Mortgage`, `Student loan`, `Vehicle loan`, `Other lending`). Every misrouted complaint sits in the wrong queue waiting for re-routing while the regulatory response clock keeps running. We audited `halden_sample.csv` (`20,000` real CFPB complaints): **Credit reporting dominates at 60.43% (`12,086` rows)** while **Other lending is 1.48% (`295` rows)**, **84.95%** of narratives contain `XXXX` redaction masks, narrative length has a **median of 790 chars (99th percentile 4,826 chars)**, and **5,174 rows (25.9%)** share their first 60 characters with another row (led by 400 + 188 FCRA template letters).

## What I built
1. **Reproducible classical pipeline (`src/audit_and_split.py`, `src/classical_router.py`):** Stratified 80/20 split (`seed=20261201`), TF-IDF + Logistic Regression baseline (`C2`), four one-at-a-time MLflow tuning runs (`B1`), confusion-matrix error analysis on 15 real misrouted narratives plus a zero-overlap 60-char grouped re-split (`B2`), and temporal drift evaluation on `drift_window.csv` (`A3`).
2. **LLM, security, and hybrid pipeline (`src/llm_client.py`, `src/llm_router.py`, `src/drift_and_hybrid.py`):** Single-config `llm_call()` wrapper (`google`/`groq`/`openrouter`) with strict call-budget tracking, deterministic desk mapping (`map_response_to_desk`), structured JSON holding-reply step (`B3`), 6 prompt-injection attacks (`A1`), dual guardrails (LLM input screen + exact 8-desk output check, `A2`), and a **Bonus** probability-threshold hybrid router. *(Note: All 8 classical/drift MLflow runs are executed and logged in `mlflow.db`; live LLM/attack/guardrail execution awaits free-tier API keys in `.env`.)*

## Results
**Classical Tuning & Split Comparison (Held-Out `n=4,000`, Majority Baseline = `0.6043`):**
- `classical_c2_baseline` (`ngram=(1,2), C=1.0`): Acc **0.8535**, Macro-F1 **0.6822**, Misroutes/1,000: **146.5**
- `classical_b1_balanced` (`class_weight='balanced'`): Acc **0.8365**, Macro-F1 **0.7456**, Misroutes/1,000: **163.5**
- `classical_b1_unigram` (`ngram=(1,1)`): Acc **0.8615**, Macro-F1 **0.7345**, Misroutes/1,000: **138.5**
- `classical_b1_c5` (`C=5.0`, **Winner by Macro-F1**): Acc **0.8692**, Macro-F1 **0.7543**, Misroutes/1,000: **130.8**
- `classical_b1_c02` (`C=0.2`): Acc **0.7907**, Macro-F1 **0.4752**, Misroutes/1,000: **209.3**
- **Grouped 60-char prefix re-split (`B2`, 0 overlap vs. 3,904 rows sharing prefixes across stratified split):** Baseline drops **0.8535 → 0.8498** (Macro-F1 **0.6822 → 0.6707**); Winner drops **0.8692 → 0.8625** (Macro-F1 **0.7543 → 0.7443**). Stratified splits mildly overstate performance by memorizing recurring template openings, though if templates recur in Halden's live inbox that lift reflects real traffic.

**Eval-40 Comparison (`n=40`, 5 per desk, seed `halden-001`):**

| Router | Accuracy | Macro-F1 | Misroutes / 1,000 | Unparseable |
|---|---:|---:|---:|---:|
| Majority-Desk Baseline (`Credit reporting`, on sample) | 0.6043 | — | 395.7 | 0 |
| Classical Baseline (`TF-IDF + LogReg C=1.0`) | 0.6750 | 0.6447 | 325.0 | 0 |
| Classical Winner (`TF-IDF + LogReg C=5.0`) | 0.7250 | 0.7182 | 275.0 | 0 |
| LLM Router (`google:gemini-2.5-flash-lite`) | *Pending API key* | *Pending API key* | *Pending API key* | *Pending* |

**Business Observation & Reflection Q1 (Accuracy vs. Macro-F1):** Always predicting `Credit reporting` already achieves **60.43% accuracy** (`395.7` misroutes/1,000). Our `C=5.0` winner cuts overall misroutes to **130.8 per 1,000** on the natural mix (saving **~265 re-routes per 1,000 complaints**), yet on balanced `eval-40` accuracy drops to **72.5% (`275` misroutes/1,000)** because `Other lending` (`0.2881` recall) and `Vehicle loan` (`0.5333` recall) are masked inside aggregate accuracy. Choosing by **macro-F1** prevents sacrificing small desks.

**B2 Error Analysis (Top 3 Confused Pairs in Test Split):**
1. `Debt collection → Credit reporting` (`169` errors, e.g., `#7930303`, `#8324488`, `#8598644`, `#8156682`): Collectors' tradelines trigger FCRA/credit-report dispute language, pulling them into the 60% majority class.
2. `Cards → Credit reporting` (`66` errors, e.g., `#8189824`, `#7943974`, `#7975436`): Fraudulent card openings and Equifax hard-pull disputes mention bureaus prominently.
3. `Cards → Bank and transfers` (`40` errors, e.g., `#8172579`, `#8656840`, `#8659290`): Chime P2P transfers and ATM debit deposits blur prepaid/card products with checking/transfer vocabulary.

**Bonus Finding (Hybrid Confidence Routing):** Sweeping `predict_proba` thresholds on held-out (`n=4,000`), routing only complaints with `max_prob < 0.60` to an LLM/human keeps **84.2% of volume (`3,367` complaints)** on the zero-cost classical model at **92.75% accuracy**, isolating the **15.8% uncertain slice (`633` complaints)** where classical accuracy falls to **55.92%**. That lets Halden stay within strict daily LLM caps while lifting overall triage quality.

## What I would deploy
Deploy **`TF-IDF + LogisticRegression (C=5.0)`** immediately as the primary router (zero per-call cost, `<35s` training, `86.92%` natural-mix accuracy), paired with a `0.60` confidence gate that routes uncertain cases (`15.8%`) to a human coordinator or guarded LLM fallback once benchmarked. **Reversing number (Reflection Q2):** I would switch primary routing to the LLM (or hybrid-first) only if the live `eval-40` run demonstrates **Macro-F1 ≥ 0.82** (`≤180` misroutes/1,000 on balanced traffic, beating classical `0.7182` by `≥10` points) *and* daily volume fits comfortably under provider request limits.

## Risks
- **Who is hurt by failures (Reflection Q3):** Borrowers in `Other lending` (`28.8%` recall) and `Vehicle loan` (`53.3%` recall) plus FCRA-style `Debt collection` disputes (`169` misroutes) face the longest queue delays while their SLA clock runs.
- **Prompt injection & guardrail cost (Reflection Q4):** Our 6-attack suite (`attacks_report.md`) tests desk hijacking (`Mortgage`/`Cards`/`Bank and transfers`/`Other lending`) and prompt leaks. Guardrails carry a concrete operational cost: every clean complaint wrongly blocked by an input screen adds **1 unnecessary manual triage item** to the re-route queue (live false-positive rate awaits API key run).
- **Narrative disappearance:** CFPB archive narrative share fell from **33.7%** (2023–2024) to **13.3%** (Nov–Dec 2025) and **0%** in the live file; text-only models fail silently if upstream forms drop narratives.

## What I would monitor
On **`drift_window.csv` (`n=2,000`, Nov–Dec 2025)**, `Credit reporting` fell **60.4% → 53.6%**, `Bank and transfers` rose **9.9% → 14.4%**, and median length rose **790 → 965 chars**, yet the retrained `C=5.0` model held **0.8520 accuracy** and **0.7533 macro-F1** (essentially unchanged macro-F1 vs. `0.7543` held-out). **Weekly production checks (Reflection Q5):** (1) % of incoming complaints carrying a non-empty narrative, (2) desk-mix share & median narrative length shifts, (3) `XXXX` masking share, (4) re-route queue rate per desk (especially `Other lending` and `Vehicle loan`), and (5) a 40-complaint stratified human audit + guardrail false-positive rate.
