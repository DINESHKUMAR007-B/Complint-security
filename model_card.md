# Model Card: Halden Credit Classical Triage Router (`TF-IDF + LogisticRegression, C=5.0`)

## Model Overview
- **Model type:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)` + `LogisticRegression(C=5.0, max_iter=1000, random_state=20261201)`
- **Task:** Multi-class triage routing of free-text consumer complaints into one of eight Halden Credit desks (`Credit reporting`, `Debt collection`, `Cards`, `Bank and transfers`, `Mortgage`, `Student loan`, `Vehicle loan`, `Other lending`).
- **MLflow run:** `classical_b1_c5` (experiment `halden_complaint_desk_triage`).

## Intended Use
- **Intended users:** Halden Credit complaint operations coordinators and triage routing pipeline.
- **Intended workflow:** Assign an initial routing desk (and confidence probability via `predict_proba`) to incoming complaints carrying a free-text narrative, escalating low-confidence items (`max_prob < 0.60`) to senior coordinators or a guarded LLM step.

## Training & Evaluation Data
- **Training/Validation (`halden_sample.csv`):** 20,000 real public complaints from the CFPB archive export (September 2023 – March 2024), stratified 80/20 (`16,000` train / `4,000` held-out test, seed `20261201`).
- **Disjoint Eval (`eval40.csv`):** 40 balanced complaints (5 per desk) drawn from `eval_pool.csv` (`480` rows disjoint from `halden_sample.csv`).
- **Temporal Drift Window (`drift_window.csv`):** 2,000 complaints from the November–December 2025 CFPB export.
- **Known dataset characteristics & bias:**
  - Strong class imbalance (`Credit reporting` 60.43% vs. `Other lending` 1.48%).
  - Opt-in publication bias: only consumers who consented to publish narratives appear.
  - Heavy redaction: 84.95% of `halden_sample.csv` narratives contain `XXXX` masks.
  - Repeated templates: 5,174 rows (25.9%) share their first 60 characters with at least one other row.

## Evaluation Metrics
| Evaluation Split | Accuracy | Macro-F1 | Misroutes / 1,000 |
|---|---:|---:|---:|
| Stratified 80/20 Held-Out (`n=4,000`) | 0.8692 | 0.7543 | 130.8 |
| Grouped 60-Char Prefix Re-Split (`n=4,000`) | 0.8625 | 0.7443 | 137.5 |
| Balanced `eval40.csv` (`n=40`, 5/desk) | 0.7250 | 0.7182 | 275.0 |
| Drift Window Nov–Dec 2025 (`n=2,000`, full-fit) | 0.8520 | 0.7533 | 148.0 |

## Known Failure Modes
1. **Minority-desk under-recall:** On the held-out split, `Other lending` recall is `0.2881` (`F1=0.4416`) and `Vehicle loan` recall is `0.5333` (`F1=0.6452`), compared to `Credit reporting` recall `0.9615`.
2. **FCRA / credit-report spillover:** `Debt collection` (`169` test errors) and `Cards` (`66` test errors) complaints that mention "credit report", "FCRA", or "Equifax" are frequently pulled into `Credit reporting`.
3. **Product boundary overlap:** `Cards` complaints involving fintech P2P transfers or ATM debit deposits (`40` test errors, e.g., Chime/ATM disputes) confuse with `Bank and transfers`.
4. **Template inflation & missing narratives:** Repeated 60-char templates inflate stratified metrics slightly (`+0.0067` accuracy / `+0.0100` macro-F1). More critically, narrative availability dropped from 33.7% (2023–2024) to 13.3% (Nov–Dec 2025) and 0% in the live feed—this model cannot operate when the narrative field is empty.

## What It Must Never Be Used For (Out-of-Scope)
- **Never** make automated adverse credit decisions, refund denials, legal/regulatory compliance determinations, or customer rejection notices without human review.
- **Never** route complaints that lack a narrative (must fall back to structured product metadata or manual triage).
- **Never** process unscreened external text in an LLM extension without prompt-injection and desk-whitelist guardrails.
