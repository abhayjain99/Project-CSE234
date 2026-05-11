"""
RapidFire AI run_evals demo — v0.15.2-correct, modeled after the FiQA tutorial.

What this is:
    A 4-config grid (2 chunk sizes x 2 retrieval k values) over the validation
    set, generating answers via TritonAI (OpenAI-compatible) and reporting
    Precision/Recall/F1 retrieval metrics in the in-notebook table.

What it differs from the FiQA tutorial:
    - Generator is OpenAI-API (TritonAI gateway) instead of self-hosted vLLM.
    - Dataset is our validation_set.json instead of FiQA queries.
    - Retrieval metrics use file-level overlap as a simple proxy (the
      project's grading rubric uses line-span overlap; line numbers don't
      flow through RFLangChainRagSpec by default, so we measure file-level
      here. The plain run_experiments.py script does line-level scoring.)
    - Reranker is omitted to keep the demo focused on chunking/k.

Run from a Jupyter notebook for the live metrics table + IC Ops panel.
CLI works too but you only see the final summary.
"""

from __future__ import annotations

import os
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import json
from pathlib import Path
from typing import Any, Dict, List as listtype

# RapidFire AI v0.15.2 — flat imports
from rapidfireai import Experiment
from rapidfireai.automl import (
    List as RFList,
    RFLangChainRagSpec,
    RFOpenAIAPIModelConfig,
    RFGridSearch,
)

# LangChain
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from datasets import Dataset

from src.generation import DEFAULT_BASE_URL, load_api_key


# ---------------------------------------------------------------------------
# Paths and constants
# ---------------------------------------------------------------------------

CORPUS_DIR = "./corpus"
VALIDATION_FILE = "./validation-set-golden-qa-pairs.json"
EXPERIMENTS_PATH = "./rapidfire_experiments"
EXPERIMENT_NAME = "rfai-rag-demo"

# Replace with the exact model string from the TritonAI model_hub_table
TRITON_MODEL = "llama-3.1-8b-instruct"


# ---------------------------------------------------------------------------
# RAG spec — v0.15.2 cfg-dict style
# ---------------------------------------------------------------------------

def build_rag_spec() -> RFLangChainRagSpec:
    return RFLangChainRagSpec(
        document_loader=DirectoryLoader(
            path=CORPUS_DIR,
            glob="**/*.rst",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
        ),
        # Two chunking variants — first knob in the grid
        text_splitter=RFList([
            RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=100,
                separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
                add_start_index=True,
            ),
            RecursiveCharacterTextSplitter(
                chunk_size=800, chunk_overlap=150,
                separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
                add_start_index=True,
            ),
        ]),
        # NEW v0.15.2 cfg-dict shape: {"class": SomeClass, ...kwargs...}
        embedding_cfg={
            "class": HuggingFaceEmbeddings,
            "model_name": "BAAI/bge-small-en-v1.5",
            "model_kwargs": {"device": "cpu"},
            "encode_kwargs": {"normalize_embeddings": True, "batch_size": 32},
        },
        vector_store_cfg={"type": "faiss"},
        # Vary k as the second knob — 2 chunkers x 2 k = 4 configs
        search_cfg={
            "type": "similarity",
            "k": RFList([3, 5]),
        },
        enable_gpu_search=False,  # CPU-only on Datahub
    )


# ---------------------------------------------------------------------------
# Generator config — TritonAI via OpenAI-compatible client
# ---------------------------------------------------------------------------

def build_openai_config(rag_spec: RFLangChainRagSpec) -> RFOpenAIAPIModelConfig:
    return RFOpenAIAPIModelConfig(
        client_config={
            "api_key": load_api_key(),
            "base_url": DEFAULT_BASE_URL,
            "max_retries": 2,
        },
        model_config={
            "model": TRITON_MODEL,
            "temperature": 0.0,
            "max_tokens": 400,
        },
        rag=rag_spec,
        prompt_manager=None,         # we build prompts inside preprocess_fn
        rpm_limit=200,
        tpm_limit=200_000,
    )


# ---------------------------------------------------------------------------
# preprocess / postprocess / metrics — adapted from FiQA tutorial
# ---------------------------------------------------------------------------

SYSTEM_INSTRUCTIONS = (
    "You answer questions about the RapidFire AI documentation. "
    "Use ONLY the provided context to answer. "
    "If the answer is not in the context, say you don't know. "
    "Be concise and accurate. Do not invent facts."
)


def sample_preprocess_fn(
    batch: Dict[str, listtype],
    rag: RFLangChainRagSpec,
    prompt_manager: Any,
) -> Dict[str, listtype]:
    """Retrieve context for each query and assemble the chat prompt."""
    all_context = rag.get_context(batch_queries=batch["query"], serialize=False)

    retrieved_sources = [
        [
            {
                "file": Path(doc.metadata.get("source", "unknown")).name,
                "start_index": int(doc.metadata.get("start_index", 0)),
                "length": len(doc.page_content),
            }
            for doc in docs
        ]
        for docs in all_context
    ]

    serialized_context = rag.serialize_documents(all_context)

    return {
        "prompts": [
            [
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {
                    "role": "user",
                    "content": (
                        f"Context:\n{ctx}\n\n"
                        f"Question: {q}\n\nAnswer:"
                    ),
                },
            ]
            for q, ctx in zip(batch["query"], serialized_context)
        ],
        "retrieved_sources": retrieved_sources,
        "retrieved_context_str": serialized_context,
        **batch,
    }


def sample_postprocess_fn(batch: Dict[str, listtype]) -> Dict[str, listtype]:
    """Extract the set of GT files for each query for metric scoring."""
    batch["ground_truth_files"] = [
        {s["file"] for s in evidence}
        for evidence in batch["source_evidence"]
    ]
    return batch


def sample_compute_metrics_fn(batch: Dict[str, listtype]) -> Dict[str, Dict[str, Any]]:
    """Per-batch file-level Precision/Recall/F1."""
    precisions, recalls, f1s = [], [], []
    n = len(batch["query"])
    for retrieved, gt_files in zip(batch["retrieved_sources"], batch["ground_truth_files"]):
        retrieved_files = {r["file"] for r in retrieved}
        if not retrieved_files:
            precisions.append(0.0); recalls.append(0.0); f1s.append(0.0); continue
        hits = retrieved_files & gt_files
        p = len(hits) / len(retrieved_files)
        r = len(hits) / len(gt_files) if gt_files else 0.0
        f1 = (2*p*r/(p+r)) if (p+r) else 0.0
        precisions.append(p); recalls.append(r); f1s.append(f1)
    return {
        "Total":     {"value": n},
        "Precision": {"value": sum(precisions) / n},
        "Recall":    {"value": sum(recalls)    / n},
        "F1 Score":  {"value": sum(f1s)        / n},
    }


def sample_accumulate_metrics_fn(
    aggregated_metrics: Dict[str, listtype],
) -> Dict[str, Dict[str, Any]]:
    """Weighted-by-batch-size mean across all batches."""
    n_per_batch = [m["value"] for m in aggregated_metrics["Total"]]
    total = sum(n_per_batch) or 1
    metric_keys = ["Precision", "Recall", "F1 Score"]
    return {
        "Total": {"value": total},
        **{
            k: {
                "value": sum(
                    m["value"] * n
                    for m, n in zip(aggregated_metrics[k], n_per_batch)
                ) / total,
                "is_algebraic": True,
                "value_range": (0, 1),
            }
            for k in metric_keys
        },
    }


# ---------------------------------------------------------------------------
# Eval dataset
# ---------------------------------------------------------------------------

def build_eval_dataset() -> Dataset:
    val = json.loads(Path(VALIDATION_FILE).read_text())
    return Dataset.from_list([
        {
            "query_id": int(v["question_id"]),
            "query": v["question"],
            "reference_answer": v.get("reference_answer", ""),
            "source_evidence": v.get("source_evidence", []),
        }
        for v in val
    ])


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    Path(EXPERIMENTS_PATH).mkdir(parents=True, exist_ok=True)

    rag_spec = build_rag_spec()
    openai_cfg = build_openai_config(rag_spec)

    config_set: Dict[str, Any] = {
        "openai_config": openai_cfg,
        "batch_size": 4,
        "preprocess_fn": sample_preprocess_fn,
        "postprocess_fn": sample_postprocess_fn,
        "compute_metrics_fn": sample_compute_metrics_fn,
        "accumulate_metrics_fn": sample_accumulate_metrics_fn,
        "online_strategy_kwargs": {
            "strategy_name": "normal",
            "confidence_level": 0.95,
            "use_fpc": True,
        },
    }

    config_group = RFGridSearch(config_set)

    experiment = Experiment(
        experiment_name=EXPERIMENT_NAME,
        mode="evals",
        # experiments_path=EXPERIMENTS_PATH,
    )
    print(f"Experiment '{EXPERIMENT_NAME}' created at {EXPERIMENTS_PATH}")

    eval_dataset = build_eval_dataset()
    print(f"Loaded {len(eval_dataset)} eval queries")

    print("Launching run_evals across configs...")
    results = experiment.run_evals(
        config_group=config_group,
        dataset=eval_dataset,
        num_actors=1,
        num_shards=4,
        seed=42,
    )

    summary = {
        str(run_id): {"aggregated": agg, "cumulative": cum}
        for run_id, (agg, cum) in results.items()
    }
    out = Path("logs") / "rfai_demo_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nWrote summary to {out}")
    print(f"Native artifacts under {EXPERIMENTS_PATH}/")

    try:
        log_file = experiment.get_log_file_path()
        print(f"\nLog file: {log_file}")
    except Exception as e:
        print(f"(could not get log path: {e})")


if __name__ == "__main__":
    main()