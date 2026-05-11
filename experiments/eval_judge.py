"""
LLM-as-judge evaluation.

Reads:
    - A predictions JSON (from main.py output OR run_experiments.py
      logs/<config>/predictions.json), with question_id + retrieved_context
      + answer.
    - A ground-truth JSON (validation_set.json or golden_qa.json) with
      question_id + question + reference_answer.

Calls a strong TritonAI model as judge using the prompt template from the
release packet (or a faithful inline equivalent). Records per-question:
    - Correctness (Pass/Fail)
    - Faithfulness (Pass/Fail)
    - Completeness (0-5 integer)

Aggregates to per-config means and writes a summary file.

Usage (single config):
    python3 -m experiments.eval_judge \\
        --predictions output_validation.json \\
        --ground-truth validation-set-golden-qa-pairs.json \\
        --out logs/judge_main.json

Usage (top-N configs from the sweep):
    python3 -m experiments.eval_judge \\
        --sweep-dir logs --top 3 \\
        --ground-truth validation-set-golden-qa-pairs.json \\
        --judge-model api-gpt-oss-120b
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from src.generation import DEFAULT_BASE_URL, load_api_key


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = (
    "You are an expert evaluator scoring answers to questions about technical "
    "documentation. You will be given a question, a reference answer, the "
    "retrieved context the answer was based on, and the candidate answer. "
    "Score the candidate answer on three metrics and return STRICT JSON only."
)

JUDGE_USER_TEMPLATE = """Question: {question}

Reference Answer: {reference_answer}

Retrieved Context: {retrieved_context}

Candidate Answer: {candidate_answer}

Score the candidate answer on:
1. Correctness (Pass/Fail): Are the claims in the candidate answer consistent with
   the reference answer, with no factual errors on the main claim?
2. Faithfulness (Pass/Fail): Is every substantive claim in the candidate answer
   grounded in the retrieved context, or does it introduce unsupported information?
3. Completeness (integer 0-5): Does the candidate answer cover all relevant aspects
   the reference answer addresses? 5=fully covers, 0=misses everything.

Return STRICT JSON only, no prose, with this exact schema:
{{"correctness": "Pass" | "Fail", "faithfulness": "Pass" | "Fail", "completeness": <int 0-5>, "rationale": "<one sentence>"}}"""


DEFAULT_JUDGE_MODEL = "api-gpt-oss-120b"


# ---------------------------------------------------------------------------
# Judge client
# ---------------------------------------------------------------------------

@dataclass
class JudgeScore:
    correctness: int      # 0 or 1
    faithfulness: int     # 0 or 1
    completeness: int     # 0..5
    rationale: str

    @property
    def normalized_completeness(self) -> float:
        return self.completeness / 5.0

    @property
    def generation_score(self) -> float:
        return (self.correctness + self.faithfulness + self.normalized_completeness) / 3.0


class Judge:
    def __init__(self, model: str = DEFAULT_JUDGE_MODEL,
                 base_url: str = DEFAULT_BASE_URL,
                 temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=load_api_key(), base_url=base_url)

    def score(self, question: str, reference_answer: str,
              retrieved_context: str, candidate_answer: str) -> JudgeScore:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user",   "content": JUDGE_USER_TEMPLATE.format(
                    question=question,
                    reference_answer=reference_answer,
                    retrieved_context=retrieved_context or "(no context retrieved)",
                    candidate_answer=candidate_answer or "(no answer produced)",
                )},
            ],
            temperature=self.temperature,
            max_tokens=2048,
        )
        raw = (resp.choices[0].message.content or "").strip()
        return _parse_judge_output(raw)


def _parse_judge_output(raw: str) -> JudgeScore:
    """
    Robust parser: strict JSON, then truncation-tolerant JSON extraction,
    then free-text regex as final fallback.
    """
    # Strip markdown code fences if the model added them
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()

    # Attempt 1: strict JSON
    try:
        data = json.loads(cleaned)
        return _from_dict(data)
    except (ValueError, json.JSONDecodeError):
        pass

    # Attempt 2: truncation-tolerant JSON extraction.
    # Handles missing closing brace, missing rationale, mid-value cutoff, or
    # values written without quotes.
    def _json_str(label: str) -> str | None:
        # Fully-closed string value: "label": "value"
        m = re.search(rf'"{label}"\s*:\s*"([^"]+)"', cleaned, re.IGNORECASE)
        if m:
            return m.group(1)
        # Truncated mid-value: "label": "value<EOF>
        m = re.search(rf'"{label}"\s*:\s*"([^"]*?)$', cleaned, re.IGNORECASE | re.MULTILINE)
        if m:
            return m.group(1)
        # Bare word value: "label": Pass
        m = re.search(rf'"{label}"\s*:\s*(\w+)', cleaned, re.IGNORECASE)
        return m.group(1) if m else None

    def _json_int(label: str) -> int | None:
        m = re.search(rf'"{label}"\s*:\s*(\d+)', cleaned, re.IGNORECASE)
        return int(m.group(1)) if m else None

    correctness_str = _json_str("correctness") or ""
    faithfulness_str = _json_str("faithfulness") or ""
    completeness_int = _json_int("completeness")

    if correctness_str or faithfulness_str or completeness_int is not None:
        rationale_str = _json_str("rationale") or "(truncated, but core fields recovered)"
        return JudgeScore(
            correctness=1 if correctness_str.lower().startswith("p") else 0,
            faithfulness=1 if faithfulness_str.lower().startswith("p") else 0,
            completeness=max(0, min(5, completeness_int)) if completeness_int is not None else 0,
            rationale=rationale_str[:300],
        )

    # Attempt 3: free-text fallback (e.g. "Correctness: Pass" without JSON)
    def _extract_pass(label: str) -> int:
        m = re.search(rf"{label}\s*[:\"']*\s*(Pass|Fail)", raw, re.IGNORECASE)
        return 1 if (m and m.group(1).lower() == "pass") else 0

    def _extract_int(label: str) -> int:
        m = re.search(rf"{label}\s*[:\"']*\s*(\d)", raw)
        return int(m.group(1)) if m else 0

    return JudgeScore(
        correctness=_extract_pass("correctness"),
        faithfulness=_extract_pass("faithfulness"),
        completeness=min(5, _extract_int("completeness")),
        rationale="(parse fallback) " + raw[:200],
    )


def _from_dict(data: dict) -> JudgeScore:
    """Build a JudgeScore from a parsed JSON dict."""
    return JudgeScore(
        correctness=1 if str(data.get("correctness", "")).lower().startswith("p") else 0,
        faithfulness=1 if str(data.get("faithfulness", "")).lower().startswith("p") else 0,
        completeness=max(0, min(5, int(data.get("completeness", 0)))),
        rationale=str(data.get("rationale", ""))[:300],
    )


# ---------------------------------------------------------------------------
# Eval one config: predictions + ground truth -> aggregate metrics
# ---------------------------------------------------------------------------

@dataclass
class ConfigJudgeReport:
    config_name: str
    n_questions: int
    correctness_mean: float
    faithfulness_mean: float
    completeness_mean: float
    completeness_normalized: float
    generation_score: float
    per_question: list[dict]


def evaluate_config(
    config_name: str,
    predictions: list[dict],
    ground_truth: list[dict],
    judge: Judge,
    sleep_between: float = 0.0,
) -> ConfigJudgeReport:
    gt_by_id = {int(g["question_id"]): g for g in ground_truth}
    per_q: list[dict] = []
    correct = faith = 0
    comp_total = 0

    for i, pred in enumerate(predictions, 1):
        qid = int(pred["question_id"])
        gt = gt_by_id.get(qid)
        if not gt:
            continue
        try:
            score = judge.score(
                question=gt["question"],
                reference_answer=gt["reference_answer"],
                retrieved_context=pred.get("retrieved_context", ""),
                candidate_answer=pred.get("answer", ""),
            )
        except Exception as e:
            print(f"  [{i}] qid={qid} judge error: {e!r}; skipping")
            continue
        correct += score.correctness
        faith += score.faithfulness
        comp_total += score.completeness
        per_q.append({
            "question_id": qid,
            "correctness": score.correctness,
            "faithfulness": score.faithfulness,
            "completeness": score.completeness,
            "rationale": score.rationale,
        })
        if i % 5 == 0 or i == len(predictions):
            print(f"  [{i}/{len(predictions)}] judged (qid={qid})")
        if sleep_between:
            time.sleep(sleep_between)

    n = len(per_q) or 1
    correctness_mean = correct / n
    faithfulness_mean = faith / n
    completeness_mean = comp_total / n
    completeness_norm = completeness_mean / 5.0
    gen_score = (correctness_mean + faithfulness_mean + completeness_norm) / 3

    return ConfigJudgeReport(
        config_name=config_name,
        n_questions=n,
        correctness_mean=correctness_mean,
        faithfulness_mean=faithfulness_mean,
        completeness_mean=completeness_mean,
        completeness_normalized=completeness_norm,
        generation_score=gen_score,
        per_question=per_q,
    )


# ---------------------------------------------------------------------------
# Sweep helpers
# ---------------------------------------------------------------------------

def pick_top_configs_from_sweep(sweep_dir: Path, top_n: int) -> list[tuple[str, Path]]:
    summary_path = sweep_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"No {summary_path}; did run_experiments.py finish?")
    summary = json.loads(summary_path.read_text())
    summary.sort(key=lambda r: -r["retrieval_score"])
    picks: list[tuple[str, Path]] = []
    for r in summary[:top_n]:
        name = r["name"]
        preds = sweep_dir / name / "predictions.json"
        if preds.exists():
            picks.append((name, preds))
    return picks


def regenerate_answers_for_predictions(predictions: list[dict],
                                       config_path: Path) -> list[dict]:
    """
    For each prediction, build the actual pipeline at the same config and
    call the generator on the SAVED retrieved_context (so retrieval is not
    redone). Returns predictions enriched with `answer`.
    """
    from src.generation import Generator

    config_dict = json.loads(config_path.read_text())
    gen = Generator(
        model=config_dict.get("model", "llama-3.1-8b-instruct"),
        temperature=config_dict.get("temperature", 0.0),
        max_tokens=config_dict.get("max_tokens", 600),
    )

    enriched = []
    for i, p in enumerate(predictions, 1):
        if p.get("answer"):
            enriched.append(p)
            continue
        ctx = p.get("retrieved_context", "")
        question = p.get("question", "")
        try:
            answer = gen.generate(ctx, question) if ctx and question else ""
        except Exception as e:
            answer = f"[gen error: {type(e).__name__}]"
        enriched.append({**p, "answer": answer})
        if i % 5 == 0:
            print(f"    regenerated {i}/{len(predictions)}")
    return enriched


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", help="Single predictions JSON to judge")
    parser.add_argument("--sweep-dir", help="Sweep root (e.g. logs/) — judges top-N configs from summary.json")
    parser.add_argument("--top", type=int, default=3, help="Number of top configs to judge from sweep")
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--out", default="logs/judge_summary.json")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="Seconds to sleep between judge calls (rate limiting)")
    args = parser.parse_args()

    if not (args.predictions or args.sweep_dir):
        parser.error("Provide either --predictions or --sweep-dir")

    gt = json.loads(Path(args.ground_truth).read_text())
    judge = Judge(model=args.judge_model)

    reports: list[ConfigJudgeReport] = []

    if args.predictions:
        preds = json.loads(Path(args.predictions).read_text())
        report = evaluate_config(
            config_name=Path(args.predictions).stem,
            predictions=preds,
            ground_truth=gt,
            judge=judge,
            sleep_between=args.sleep,
        )
        reports.append(report)

    if args.sweep_dir:
        sweep_dir = Path(args.sweep_dir)
        picks = pick_top_configs_from_sweep(sweep_dir, args.top)
        print(f"Top {len(picks)} configs from sweep: {[p[0] for p in picks]}")

        q_by_id = {int(g["question_id"]): g["question"] for g in gt}

        for name, preds_path in picks:
            print(f"\n=== Judging config: {name} ===")
            preds = json.loads(preds_path.read_text())
            for p in preds:
                p["question"] = q_by_id.get(int(p["question_id"]), "")
            preds = regenerate_answers_for_predictions(
                preds, sweep_dir / name / "config.json"
            )
            report = evaluate_config(
                config_name=name,
                predictions=preds,
                ground_truth=gt,
                judge=judge,
                sleep_between=args.sleep,
            )
            reports.append(report)
            (sweep_dir / name / "judge.json").write_text(
                json.dumps(report.__dict__, indent=2, default=str)
            )

    # Aggregate summary + per-question detail (per-q goes alongside summary
    # for easier debugging without re-running the judge)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = [
        {
            "config_name": r.config_name,
            "n_questions": r.n_questions,
            "correctness_mean": round(r.correctness_mean, 4),
            "faithfulness_mean": round(r.faithfulness_mean, 4),
            "completeness_mean": round(r.completeness_mean, 4),
            "generation_score": round(r.generation_score, 4),
        }
        for r in reports
    ]
    summary.sort(key=lambda r: -r["generation_score"])
    out.write_text(json.dumps(summary, indent=2))

    # Also write per-question detail beside the summary
    detail_path = out.parent / (out.stem + "_detail.json")
    detail_path.write_text(json.dumps(
        [
            {
                "config_name": r.config_name,
                "per_question": r.per_question,
            }
            for r in reports
        ],
        indent=2,
    ))

    print("\n=== Judge Summary ===")
    print(f"{'Config':<30} {'C':>6} {'F':>6} {'Comp':>6} {'GenSc':>8}")
    for r in summary:
        print(f"{r['config_name']:<30} {r['correctness_mean']:>6.3f} "
              f"{r['faithfulness_mean']:>6.3f} {r['completeness_mean']:>6.2f} "
              f"{r['generation_score']:>8.4f}")
    print(f"\nWrote {out}")
    print(f"Per-question detail written to {detail_path}")


if __name__ == "__main__":
    main()