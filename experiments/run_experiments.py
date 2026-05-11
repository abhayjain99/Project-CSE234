"""
Multi-config RAG experiment driver.

Runs the same pipeline (src/pipeline.py) over multiple configurations,
evaluates retrieval metrics for each, and writes per-config outputs +
logs into ./logs/ for the report.

Usage:
    python3 -m experiments.run_experiments \\
        --validation validation_set.json \\
        --logs-dir logs

Designed to be runnable on the 8-core/32GB Datahub instance. Each config
takes a few minutes (most of the time is index build + retrieval; LLM is
not called at this stage). Generation/judge eval is a separate step run
only on the top configs.

Why a plain Python grid instead of RapidFire AI's run_evals?
    1. Datahub is CPU-only with a REMOTE generator (TritonAI). RapidFire's
       hyperparallel scheduler shines on multi-GPU machines for self-hosted
       models — neither applies here.
    2. We get full control over what's logged and where, in the exact
       structure the project statement expects (rapidfire.log + metrics
       files under experiments_path).
    3. Easier to debug a single failing config — no opaque scheduler.

If you want a RapidFire AI run_evals version, see run_experiments_rfai.py.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from src.pipeline import PipelineConfig, RAGPipeline
from experiments.eval_retrieval import evaluate_retrieval


# ---------------------------------------------------------------------------
# The 8 configs
#
# Each pair of configs differs in EXACTLY ONE knob from some baseline so
# we can attribute metric deltas to specific design choices. This is what
# "meaningfully distinct" means in the project statement.
#
# Knobs varied across the 8:
#   - chunk_size: 500 vs. 800 vs. 1200
#   - chunk_overlap: 50 vs. 150 vs. 250
#   - embedding_model: bge-small vs. bge-base vs. MiniLM
#   - k: 3 vs. 5 vs. 8
#   - search_type: similarity vs. mmr
# ---------------------------------------------------------------------------

CONFIGS: list[tuple[str, PipelineConfig]] = [
    ("baseline_bge_small_k5",     PipelineConfig(chunk_size=800,  chunk_overlap=150, embedding_model="BAAI/bge-small-en-v1.5", k=5,  search_type="similarity")),
    ("smaller_chunks",            PipelineConfig(chunk_size=500,  chunk_overlap=100, embedding_model="BAAI/bge-small-en-v1.5", k=5,  search_type="similarity")),
    ("larger_chunks",             PipelineConfig(chunk_size=1200, chunk_overlap=200, embedding_model="BAAI/bge-small-en-v1.5", k=5,  search_type="similarity")),
    ("bge_base_embedding",        PipelineConfig(chunk_size=800,  chunk_overlap=150, embedding_model="BAAI/bge-base-en-v1.5",  k=5,  search_type="similarity")),
    ("minilm_embedding",          PipelineConfig(chunk_size=800,  chunk_overlap=150, embedding_model="sentence-transformers/all-MiniLM-L6-v2", k=5, search_type="similarity")),
    ("low_k_3",                   PipelineConfig(chunk_size=800,  chunk_overlap=150, embedding_model="BAAI/bge-small-en-v1.5", k=3,  search_type="similarity")),
    ("high_k_8",                  PipelineConfig(chunk_size=500,  chunk_overlap=100, embedding_model="BAAI/bge-small-en-v1.5", k=8,  search_type="similarity")),
    ("mmr_diversity",             PipelineConfig(chunk_size=800,  chunk_overlap=150, embedding_model="BAAI/bge-small-en-v1.5", k=5,  search_type="mmr", fetch_k=20, lambda_mult=0.5)),
]


@dataclass
class ConfigResult:
    name: str
    config: dict
    precision_at_5: float
    recall_at_5: float
    f1_at_5: float
    retrieval_score: float
    num_chunks: int
    duration_seconds: float


# ---------------------------------------------------------------------------
# Logging setup — writes rapidfire.log in the structure the statement expects
# ---------------------------------------------------------------------------

def setup_logging(logs_dir: Path) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / "rapidfire.log"
    logger = logging.getLogger("experiments")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()  # avoid duplicate logs on re-runs
    fh = logging.FileHandler(log_file, mode="a")
    sh = logging.StreamHandler()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh.setFormatter(fmt)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ---------------------------------------------------------------------------
# Run a single config: build pipeline, retrieve for all questions, eval
# (skips LLM generation — retrieval-only sweep is much faster)
# ---------------------------------------------------------------------------

def run_one_config(
    name: str,
    config: PipelineConfig,
    questions: list[dict],
    ground_truth: list[dict],
    logs_dir: Path,
    logger: logging.Logger,
) -> ConfigResult:
    logger.info(f"=== Config: {name} ===")
    logger.info(f"    {asdict(config)}")
    t0 = time.time()

    # Build pipeline (no LLM call yet)
    pipeline = RAGPipeline(config)
    logger.info(f"    Index built: {pipeline.num_chunks} chunks")

    # Retrieve sources for every question — no generation, just retrieval
    # + context assembly so the `sources` field is populated correctly.
    predictions = []
    for q in questions:
        qid = int(q["question_id"])
        retrieved = pipeline.retriever.invoke(q["question"])
        from src.context import assemble_context
        ctx = assemble_context(retrieved, chunk_budget=config.chunk_budget)
        predictions.append({
            "question_id": qid,
            "sources": ctx.sources,
            # We don't need answer/context for retrieval-only metrics, but
            # keeping retrieved_context lets us reuse this output later for
            # judge eval if this config wins.
            "retrieved_context": ctx.context_string,
        })

    # Score
    scores = evaluate_retrieval(predictions, ground_truth, k=5)
    duration = time.time() - t0
    retrieval_score = (scores.precision + scores.recall + scores.f1) / 3

    # Persist per-config artifacts
    out_dir = logs_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(config), indent=2))
    (out_dir / "predictions.json").write_text(json.dumps(predictions, indent=2))
    metrics = {
        "precision_at_5": scores.precision,
        "recall_at_5":    scores.recall,
        "f1_at_5":        scores.f1,
        "retrieval_score": retrieval_score,
        "n_questions":    scores.n_questions,
        "num_chunks":     pipeline.num_chunks,
        "duration_sec":   round(duration, 2),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    logger.info(
        f"    P@5={scores.precision:.4f}  R@5={scores.recall:.4f}  "
        f"F1@5={scores.f1:.4f}  retr_score={retrieval_score:.4f}  "
        f"({duration:.1f}s)"
    )

    return ConfigResult(
        name=name,
        config=asdict(config),
        precision_at_5=scores.precision,
        recall_at_5=scores.recall,
        f1_at_5=scores.f1,
        retrieval_score=retrieval_score,
        num_chunks=pipeline.num_chunks,
        duration_seconds=duration,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True, help="Validation/golden JSON")
    parser.add_argument("--logs-dir", default="logs", help="Where to write logs/metrics")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    logger = setup_logging(logs_dir)

    val = json.loads(Path(args.validation).read_text())
    questions = [{"question_id": v["question_id"], "question": v["question"]} for v in val]

    logger.info(f"Loaded {len(questions)} validation questions")
    logger.info(f"Running {len(CONFIGS)} configs")

    results: list[ConfigResult] = []
    for name, config in CONFIGS:
        try:
            r = run_one_config(name, config, questions, val, logs_dir, logger)
            results.append(r)
        except Exception as e:
            logger.exception(f"Config {name} failed: {e}")

    # Summary table — useful for the report
    summary_path = logs_dir / "summary.json"
    summary_path.write_text(json.dumps([asdict(r) for r in results], indent=2))

    logger.info("\n=== Summary ===")
    logger.info(f"{'Config':<30} {'P@5':>8} {'R@5':>8} {'F1@5':>8} {'Score':>8}")
    for r in sorted(results, key=lambda r: -r.retrieval_score):
        logger.info(
            f"{r.name:<30} {r.precision_at_5:>8.4f} {r.recall_at_5:>8.4f} "
            f"{r.f1_at_5:>8.4f} {r.retrieval_score:>8.4f}"
        )
    logger.info(f"\nSummary written to {summary_path}")


if __name__ == "__main__":
    main()
