"""
Compute all released metrics for the current main.py pipeline configuration.

What this does:
    1. Runs main.py against the given input file (or skips if --skip-pipeline)
    2. Computes retrieval metrics: Precision@5, Recall@5, F1@5
    3. Computes generation metrics via LLM-as-judge: Correctness, Faithfulness,
       Completeness
    4. Computes the leaderboard score formula
    5. Writes a complete report to logs/full_metrics_report.json

Usage:
    python3 -m experiments.run_all_metrics \\
        --input validation-set-golden-qa-pairs.json \\
        --judge-model api-gpt-oss-120b

Skip the pipeline run if you've already produced output_validation.json:
    python3 -m experiments.run_all_metrics \\
        --input validation-set-golden-qa-pairs.json \\
        --skip-pipeline \\
        --judge-model api-gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def run_pipeline(input_file: Path, output_file: Path) -> None:
    """Invoke main.py to produce predictions."""
    print(f"[1/3] Running main.py on {input_file}...")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, "main.py",
         "--input", str(input_file),
         "--output", str(output_file)],
        capture_output=False,
    )
    if result.returncode != 0:
        raise RuntimeError("main.py failed")
    print(f"  done in {time.time() - t0:.1f}s")


def run_retrieval_eval(predictions_file: Path,
                       ground_truth_file: Path) -> dict:
    """Compute Precision@5, Recall@5, F1@5."""
    print(f"\n[2/3] Computing retrieval metrics...")
    from experiments.eval_retrieval import evaluate_retrieval

    preds = json.loads(predictions_file.read_text())
    gt = json.loads(ground_truth_file.read_text())
    scores = evaluate_retrieval(preds, gt, k=5)
    retr_score = (scores.precision + scores.recall + scores.f1) / 3
    print(f"  Precision@5: {scores.precision:.4f}")
    print(f"  Recall@5:    {scores.recall:.4f}")
    print(f"  F1@5:        {scores.f1:.4f}")
    print(f"  Retrieval Score: {retr_score:.4f}")
    return {
        "precision_at_5": scores.precision,
        "recall_at_5": scores.recall,
        "f1_at_5": scores.f1,
        "retrieval_score": retr_score,
        "n_questions": scores.n_questions,
    }


def run_generation_eval(predictions_file: Path,
                        ground_truth_file: Path,
                        judge_model: str,
                        sleep_between: float) -> dict:
    """Compute Correctness, Faithfulness, Completeness via LLM judge."""
    print(f"\n[3/3] Computing generation metrics with {judge_model}...")
    from experiments.eval_judge import Judge, evaluate_config

    preds = json.loads(predictions_file.read_text())
    gt = json.loads(ground_truth_file.read_text())
    judge = Judge(model=judge_model)
    report = evaluate_config(
        config_name=predictions_file.stem,
        predictions=preds,
        ground_truth=gt,
        judge=judge,
        sleep_between=sleep_between,
    )
    print(f"  Correctness:  {report.correctness_mean:.4f}")
    print(f"  Faithfulness: {report.faithfulness_mean:.4f}")
    print(f"  Completeness: {report.completeness_mean:.4f} / 5  "
          f"({report.completeness_normalized:.4f} normalized)")
    print(f"  Generation Score (released metrics only): "
          f"{report.generation_score:.4f}")
    return {
        "correctness_mean": report.correctness_mean,
        "faithfulness_mean": report.faithfulness_mean,
        "completeness_mean": report.completeness_mean,
        "completeness_normalized": report.completeness_normalized,
        "generation_score_released_only": report.generation_score,
        "per_question": report.per_question,
        "n_questions": report.n_questions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True,
                        help="Input JSON (validation/golden) — used as both pipeline "
                             "input and ground-truth source for evaluation")
    parser.add_argument("--predictions", default="output_validation.json",
                        help="Where main.py writes its output")
    parser.add_argument("--judge-model", default="api-gpt-oss-120b")
    parser.add_argument("--sleep", type=float, default=0.3,
                        help="Seconds between judge calls (rate limiting)")
    parser.add_argument("--skip-pipeline", action="store_true",
                        help="Skip main.py and use existing predictions file")
    parser.add_argument("--out", default="logs/full_metrics_report.json")
    args = parser.parse_args()

    input_file = Path(args.input)
    predictions_file = Path(args.predictions)
    ground_truth_file = input_file  # same file for both roles

    if not args.skip_pipeline:
        run_pipeline(input_file, predictions_file)
    else:
        print(f"Skipping pipeline; using existing {predictions_file}")
        if not predictions_file.exists():
            raise FileNotFoundError(f"{predictions_file} not found")

    retrieval = run_retrieval_eval(predictions_file, ground_truth_file)
    generation = run_generation_eval(
        predictions_file, ground_truth_file,
        args.judge_model, args.sleep,
    )

    # Leaderboard estimate (released metrics only — Hidden1, Hidden2 unknown).
    # The actual formula divides Generation Score by 5 metrics; using only the
    # 3 released ones we divide by 3, which over-estimates if hidden metrics
    # are tougher than released ones, under-estimates if they're easier.
    leaderboard_estimate = (
        0.5 * retrieval["retrieval_score"] +
        0.5 * generation["generation_score_released_only"]
    )

    summary = {
        "config_name": predictions_file.stem,
        "n_questions": retrieval["n_questions"],
        "retrieval": {
            "precision_at_5": round(retrieval["precision_at_5"], 4),
            "recall_at_5":    round(retrieval["recall_at_5"], 4),
            "f1_at_5":        round(retrieval["f1_at_5"], 4),
            "retrieval_score": round(retrieval["retrieval_score"], 4),
        },
        "generation_released_metrics": {
            "correctness":  round(generation["correctness_mean"], 4),
            "faithfulness": round(generation["faithfulness_mean"], 4),
            "completeness_raw":   round(generation["completeness_mean"], 4),
            "completeness_norm":  round(generation["completeness_normalized"], 4),
            "generation_score":   round(generation["generation_score_released_only"], 4),
        },
        "leaderboard_estimate_released_only": round(leaderboard_estimate, 4),
        "note": (
            "Leaderboard estimate uses only the 3 released generation metrics; "
            "the actual formula includes 2 hidden binary metrics that the TAs "
            "apply on the hidden test set."
        ),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Write summary + per-question detail separately for diff-friendliness
    out.write_text(json.dumps(summary, indent=2))
    detail_out = out.parent / (out.stem + "_per_question.json")
    detail_out.write_text(json.dumps(generation["per_question"], indent=2))

    # ----- Final report on stdout -----
    print("\n" + "=" * 70)
    print("FULL METRICS REPORT")
    print("=" * 70)
    print(f"Questions evaluated:    {summary['n_questions']}")
    print()
    print("RETRIEVAL")
    print(f"  Precision@5:          {summary['retrieval']['precision_at_5']}")
    print(f"  Recall@5:             {summary['retrieval']['recall_at_5']}")
    print(f"  F1@5:                 {summary['retrieval']['f1_at_5']}")
    print(f"  Retrieval Score:      {summary['retrieval']['retrieval_score']}")
    print()
    print("GENERATION (released metrics only)")
    print(f"  Correctness:          {summary['generation_released_metrics']['correctness']}")
    print(f"  Faithfulness:         {summary['generation_released_metrics']['faithfulness']}")
    print(f"  Completeness (raw):   {summary['generation_released_metrics']['completeness_raw']} / 5")
    print(f"  Completeness (norm):  {summary['generation_released_metrics']['completeness_norm']}")
    print(f"  Generation Score:     {summary['generation_released_metrics']['generation_score']}")
    print()
    print("LEADERBOARD ESTIMATE (released metrics only)")
    print(f"  Score:                {summary['leaderboard_estimate_released_only']}")
    print()
    print(f"Full report:            {out}")
    print(f"Per-question detail:    {detail_out}")


if __name__ == "__main__":
    main()