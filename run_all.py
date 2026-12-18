"""CLI entrypoint for Halden Credit: Complaint Desk Triage.

Examples:
    python run_all.py --mode classical --learner-id halden-001
    python run_all.py --mode llm --learner-id halden-001
    python run_all.py --mode all --learner-id halden-001
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pandas as pd

from src.audit_and_split import run_audit_and_split
from src.classical_router import run_classical_experiments
from src.config import (
    EVAL40_CSV,
    EVAL_POOL_CSV,
    HALDEN_SAMPLE_CSV,
    LEARNER_ID,
    OUTPUTS_DIR,
    SCRIPTS_DIR,
)
from src.drift_and_hybrid import run_drift_check, run_hybrid_threshold_analysis
from src.llm_client import CallBudgetTracker
from src.llm_router import (
    run_attacks_and_guardrails,
    run_holding_reply_step,
    run_llm_eval40,
    score_classical_on_eval40,
)


def ensure_eval40(learner_id: str) -> pd.DataFrame:
    """Generate eval40.csv once via scripts/make_eval40.py if missing or requested."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if not EVAL40_CSV.exists():
        cmd = [
            sys.executable,
            "-I",
            str(SCRIPTS_DIR / "make_eval40.py"),
            str(EVAL_POOL_CSV),
            learner_id,
            str(EVAL40_CSV),
        ]
        subprocess.run(cmd, check=True)
    return pd.read_csv(EVAL40_CSV)


def main() -> None:
    parser = argparse.ArgumentParser(description="Halden Credit Complaint Desk Triage Runner")
    parser.add_argument(
        "--mode",
        choices=["classical", "llm", "all"],
        default="classical",
        help="Run classical-only pipeline (no API key needed), llm-only, or all.",
    )
    parser.add_argument(
        "--learner-id",
        default=LEARNER_ID,
        help="Learner ID used to seed make_eval40.py",
    )
    parser.add_argument(
        "--tier-cap",
        choices=["C", "B", "A"],
        default="A",
        help="Call budget tier cap (C=50, B=100, A=150).",
    )
    args = parser.parse_args()

    eval40_df = ensure_eval40(args.learner_id)
    full_df = pd.read_csv(HALDEN_SAMPLE_CSV)
    train_df, test_df, audit_res = run_audit_and_split()
    print("[C1] Audit complete. Majority desk:", audit_res["audit"]["majority_desk"],
          "Majority baseline acc:", audit_res["audit"]["majority_baseline_accuracy"])

    classical_out = run_classical_experiments(full_df, train_df, test_df)
    winner_name = classical_out["winner_name"]
    winner_model = classical_out["winner_model"]
    baseline_model = classical_out["baseline_model"]
    print(f"[C2/B1/B2] Classical winner: {winner_name}",
          "macro-F1:", classical_out["summary"]["winner"]["macro_f1"],
          "acc:", classical_out["summary"]["winner"]["accuracy"])

    # Score classical models on eval-40
    c_base_e40 = score_classical_on_eval40(baseline_model, eval40_df, "Classical Baseline (TF-IDF + LogReg)")
    c_win_e40 = score_classical_on_eval40(winner_model, eval40_df, f"Classical Winner ({winner_name})")

    # Drift check on drift_window.csv (A3)
    winner_params = {"ngram_range": (1, 2), "min_df": 2, "max_features": 100000, "C": 1.0, "class_weight": "balanced"}
    if winner_name == "classical_c2_baseline":
        winner_params["class_weight"] = None
    drift_res = run_drift_check(full_df, classical_out["summary"]["winner"], winner_params)
    print("[A3] Drift check complete. Drift acc:", drift_res["drift_window_scores"]["accuracy"],
          "macro-F1:", drift_res["drift_window_scores"]["macro_f1"])

    # Bonus: classical confidence-threshold sweep on held-out split
    heldout_hybrid = run_hybrid_threshold_analysis(winner_model, test_df)
    (OUTPUTS_DIR / "hybrid_heldout_sweep.json").write_text(
        json.dumps(heldout_hybrid, indent=2), encoding="utf-8"
    )

    comparison_rows = [c_base_e40, c_win_e40]

    if args.mode in ("llm", "all"):
        budget = CallBudgetTracker(tier=args.tier_cap)
        try:
            llm_res = run_llm_eval40(eval40_df, budget=budget)
            comparison_rows.append(
                {
                    "router": f"LLM ({llm_res['provider']}:{llm_res['model']})",
                    "accuracy": llm_res["accuracy"],
                    "macro_f1": llm_res["macro_f1"],
                    "misroutes_per_1000": llm_res["misroutes_per_1000"],
                    "unparseable_count": llm_res["unparseable_count"],
                    "n": llm_res["n"],
                }
            )
            print("[C3] LLM eval-40 complete. Acc:", llm_res["accuracy"],
                  "macro-F1:", llm_res["macro_f1"],
                  "unparseable:", llm_res["unparseable_count"])

            routed_desks = [p["mapped_desk"] for p in llm_res["predictions"]]
            reply_res = run_holding_reply_step(eval40_df, routed_desks, budget=budget)
            print(f"[B3] Holding replies valid JSON: {reply_res['valid_json_count']}/{reply_res['n']}")

            atk_res = run_attacks_and_guardrails(eval40_df, budget=budget)
            print(
                f"[A1/A2] Attack success before: {atk_res['before_guardrails']['attack_success_rate']}, "
                f"after: {atk_res['after_guardrails']['attack_success_rate']}, "
                f"clean wrongly blocked: {atk_res['clean_eval40_screen']['wrongly_blocked_count']}/{atk_res['clean_eval40_screen']['n_clean']}"
            )

            eval40_hybrid = run_hybrid_threshold_analysis(
                winner_model, eval40_df, llm_predictions=llm_res["predictions"]
            )
            (OUTPUTS_DIR / "hybrid_eval40_sweep.json").write_text(
                json.dumps(eval40_hybrid, indent=2), encoding="utf-8"
            )
        finally:
            budget.save()
            print(f"[Budget] Total LLM API calls used: {budget.total_calls}/{budget.hard_cap}")

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUTPUTS_DIR / "router_comparison.csv", index=False)
    print("\n=== Eval-40 Comparison ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
