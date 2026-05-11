# CSE/DSC 234 Project 1: RAG and Context Engineering

End-to-end Q&A pipeline over the RapidFire AI OSS documentation, with multi-config
experimentation and LLM-as-judge evaluation.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# RapidFire AI evals init (one-time, only needed for run_experiments_rfai.py):
rapidfireai init --evals
```

API key: place your TritonAI key in `~/api-key.txt` (per the project statement)
or export it as `TRITON_API_KEY`.

Unzip the documentation corpus from the release packet into `./corpus/`.

## Run the final pipeline (the deliverable)

```bash
python3 main.py --input validation_set.json --output output_validation.json
```

Produces a JSON list with `question_id`, `answer`, `retrieved_context`, and
`sources` for each input question, all under the 2000-token per-query budget.

## Run experiments

Plain Python multi-config sweep (8 configs, retrieval-only):

```bash
python3 -m experiments.run_experiments \
    --validation validation_set.json \
    --logs-dir logs
```

Native RapidFire AI `run_evals` demo (4 configs, retrieval + generation):

```bash
python3 -m experiments.run_experiments_rfai
```

LLM-as-judge eval over top-3 sweep configs:

```bash
python3 -m experiments.eval_judge \
    --sweep-dir logs --top 3 \
    --ground-truth validation_set.json \
    --judge-model llama-3.1-70b-instruct \
    --out logs/judge_summary.json \
    --sleep 0.3
```

Standalone retrieval scoring (P@5 / R@5 / F1@5):

```bash
python3 -m experiments.eval_retrieval \
    --output output_validation.json \
    --ground-truth validation_set.json \
    --k 5
```

## Repository Layout

```
.
├── main.py                          # CLI entry — deterministic final pipeline
├── requirements.txt
├── README.md
├── golden_qa.json                   # 20+ hand-labeled Q&A pairs (you provide)
├── validation_set.json              # Released validation set (from packet)
├── output_validation.json           # Final pipeline output on validation set
├── corpus/                          # Unzipped RST docs from release packet
├── src/
│   ├── chunking.py                  # Loading + chunking with line-tracking
│   ├── retrieval.py                 # Embeddings + FAISS + retriever
│   ├── context.py                   # Token-budgeted context assembly
│   ├── generation.py                # TritonAI OpenAI-compatible client
│   └── pipeline.py                  # Wires everything end-to-end
├── experiments/
│   ├── run_experiments.py           # Plain Python multi-config sweep
│   ├── run_experiments_rfai.py      # RapidFire AI run_evals demo
│   ├── eval_retrieval.py            # P@5 / R@5 / F1@5 scoring
│   └── eval_judge.py                # LLM-as-judge for generation metrics
├── logs/                            # rapidfire.log + per-config metrics
└── report.pdf                       # Project report
```

## Final Configuration

The config baked into `main.py:FINAL_CONFIG`:

| Knob              | Value                       |
|-------------------|-----------------------------|
| chunk_size        | 800                         |
| chunk_overlap     | 150                         |
| embedding_model   | BAAI/bge-small-en-v1.5      |
| k                 | 5                           |
| search_type       | similarity                  |
| chunk_budget      | 1700 (out of 2000 total)    |
| generator model   | _(set in main.py)_          |
| temperature       | 0.0                         |

_Update this table after running experiments and updating `FINAL_CONFIG`._

## Notes

- The 2000-token budget is enforced via `assert_within_budget` in `src/context.py`
  and called before every LLM request in `src/generation.py`.
- Each retrieved chunk's `{source, start_line, end_line}` metadata flows from
  chunking through retrieval into the output JSON `sources` field unchanged.
- `retrieved_context` is always populated in the output; per the project
  statement, an empty value would zero out Faithfulness in grading.
