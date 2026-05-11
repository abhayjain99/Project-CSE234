"""
main.py — CLI entry point for the deterministic final RAG pipeline.

Usage (per the project statement):
    python3 main.py --input <input_filename> --output <output_filename>

Input  JSON: list of {"question_id": int, "question": str}
Output JSON: list of {
    "question_id": int,
    "answer": str,
    "retrieved_context": str,    # CRITICAL: judge uses this for Faithfulness
    "sources": [{"file": str, "lines": [int, int]}, ...]
}

This script is intentionally thin: all logic lives in src/pipeline.py so the
same code is reused by experiments and offline evaluation. The only thing
main.py owns is argument parsing and JSON I/O.

Configuration knobs (chunk size, embedding model, k, etc.) are set ONCE,
here, to whatever combination won the RapidFire AI experiments. To change
them after experimenting, edit the PipelineConfig values below.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from src.pipeline import PipelineConfig, RAGPipeline


# ---------------------------------------------------------------------------
# FINAL CONFIGURATION
#
# Update these values after running RapidFire AI experiments. The defaults
# below are reasonable starting points for first end-to-end validation.
# ---------------------------------------------------------------------------

FINAL_CONFIG = PipelineConfig(
    corpus_dir="./corpus",
    chunk_size=800,
    chunk_overlap=150,
    embedding_model="BAAI/bge-small-en-v1.5",
    k=5,
    search_type="similarity",
    chunk_budget=1700,
    model="api-gpt-oss-120b",
    temperature=0.0,
    max_tokens=400,
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_input(path: Path) -> list[dict]:
    """Load and validate the input JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Input JSON must be a list of dicts, got {type(data).__name__}")
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} is not a dict")
        if "question_id" not in item or "question" not in item:
            raise ValueError(f"Item {i} missing question_id or question")
    return data


def write_output(path: Path, results: list[dict]) -> None:
    """Write the output JSON file with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the final RAG pipeline on an input questions file."
    )
    parser.add_argument("--input",  required=True, help="Path to input JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)

    print(f"Input:  {in_path}")
    print(f"Output: {out_path}")

    # 1) Load questions
    questions = load_input(in_path)
    print(f"Loaded {len(questions)} questions")

    # 2) Build the pipeline (one-time index construction)
    print("Building RAG pipeline (loading corpus, chunking, embedding, indexing)...")
    t0 = time.time()
    pipeline = RAGPipeline(FINAL_CONFIG)
    print(f"  index built: {pipeline.num_files} files, {pipeline.num_chunks} chunks "
          f"in {time.time() - t0:.1f}s")

    # 3) Answer all questions
    print("Answering questions...")
    t0 = time.time()
    results = pipeline.answer_batch(questions)
    print(f"  done in {time.time() - t0:.1f}s ({len(results)} answers)")

    # 4) Write output
    write_output(out_path, results)
    print(f"Wrote {len(results)} records to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
