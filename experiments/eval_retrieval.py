"""
Retrieval evaluation: Precision@k, Recall@k, F1@k.

A retrieved chunk is considered a "hit" for a question if its (file, line range)
overlaps with at least one of the ground-truth source_evidence spans for that
question. This matches the definition in the project statement.

This is a stand-alone script: it takes an output JSON (the kind main.py produces)
and a ground-truth JSON (the released validation set or your golden_qa.json),
and prints per-config retrieval scores. It does NOT call an LLM.

Usage:
    python3 -m experiments.eval_retrieval \\
        --output output_validation.json \\
        --ground-truth validation_set.json \\
        --k 5
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievalScores:
    precision: float
    recall: float
    f1: float
    n_questions: int


def _spans_overlap(a: tuple[str, int, int], b: tuple[str, int, int]) -> bool:
    """Two (file, start, end) spans overlap iff same file and ranges intersect."""
    if a[0] != b[0]:
        return False
    return not (a[2] < b[1] or b[2] < a[1])


def _normalize_span(d: dict) -> tuple[str, int, int]:
    """Convert a {'file': ..., 'lines': [s, e]} dict to a (file, s, e) tuple."""
    file = d["file"]
    s, e = d["lines"]
    if s > e:
        s, e = e, s
    return (file, int(s), int(e))


def evaluate_retrieval(
    predictions: list[dict],
    ground_truth: list[dict],
    k: int = 5,
) -> RetrievalScores:
    """
    Compute aggregate Precision@k, Recall@k, F1@k.

    Args:
        predictions:  list of {"question_id": int, "sources": [...]}, e.g.
                      from main.py output.
        ground_truth: list of {"question_id": int, "source_evidence": [...]},
                      e.g. the released validation set.
        k:            cap predicted sources to top-k per question.

    A predicted span counts as relevant if it overlaps any ground-truth span.
    A ground-truth span counts as covered if any predicted span overlaps it.
    """
    gt_by_id = {int(g["question_id"]): g for g in ground_truth}
    p_sum = r_sum = f1_sum = 0.0
    n = 0

    for pred in predictions:
        qid = int(pred["question_id"])
        if qid not in gt_by_id:
            continue  # question not in ground truth (shouldn't happen)
        gt = gt_by_id[qid]
        gt_spans = [_normalize_span(s) for s in gt["source_evidence"]]
        pred_spans = [_normalize_span(s) for s in pred.get("sources", [])][:k]

        if not pred_spans:
            n += 1
            continue  # contributes 0 to all metrics

        # Precision: fraction of predicted spans that overlap any GT span
        relevant = sum(
            1 for p in pred_spans if any(_spans_overlap(p, g) for g in gt_spans)
        )
        precision = relevant / len(pred_spans) if pred_spans else 0.0

        # Recall: fraction of GT spans covered by some predicted span
        covered = sum(
            1 for g in gt_spans if any(_spans_overlap(p, g) for p in pred_spans)
        )
        recall = covered / len(gt_spans) if gt_spans else 0.0

        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        p_sum += precision
        r_sum += recall
        f1_sum += f1
        n += 1

    if n == 0:
        return RetrievalScores(0.0, 0.0, 0.0, 0)
    return RetrievalScores(
        precision=p_sum / n,
        recall=r_sum / n,
        f1=f1_sum / n,
        n_questions=n,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="main.py output JSON")
    parser.add_argument("--ground-truth", required=True, help="validation/golden JSON")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    preds = json.loads(Path(args.output).read_text())
    gt = json.loads(Path(args.ground_truth).read_text())
    scores = evaluate_retrieval(preds, gt, k=args.k)

    print(f"Evaluated {scores.n_questions} questions @k={args.k}")
    print(f"  Precision@{args.k}: {scores.precision:.4f}")
    print(f"  Recall@{args.k}:    {scores.recall:.4f}")
    print(f"  F1@{args.k}:        {scores.f1:.4f}")
    print(f"  Avg (P+R+F1)/3:    {(scores.precision + scores.recall + scores.f1)/3:.4f}")


if __name__ == "__main__":
    main()
