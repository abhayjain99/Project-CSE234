"""
Generation client for the TritonAI LLM gateway.

The gateway is OpenAI-compatible, so we use the official `openai` SDK with
a custom base_url. Per the project statement:
    - API key lives in ~/api-key.txt on Datahub
    - Model list: https://tritonai-api.ucsd.edu/ui/model_hub_table/
    - The example snippets on that table show how each model is called

Why a small dedicated module?
    - Keeps the prompt template in one auditable place (matters for the
      faithfulness metric — small prompt changes = large faithfulness deltas).
    - Lets us swap the model, base URL, or temperature in one place during
      experiments without editing pipeline.py.
    - Encapsulates the hard-cap budget assertion so main.py can't accidentally
      bypass it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI

from src.context import (
    TOTAL_CONTEXT_BUDGET,
    assert_within_budget,
    count_tokens,
)


# ---------------------------------------------------------------------------
# Defaults — change here, not in pipeline.py
# ---------------------------------------------------------------------------

DEFAULT_BASE_URL = "https://tritonai-api.ucsd.edu/v1"

# Pick a small, fast, instruction-tuned model for the deterministic pipeline.
# The TritonAI model_hub_table lists the exact strings that work; common
# choices are llama-3.1-8b-instruct or similar. Update this to match a model
# from the table that has shown good results in your experiments.
DEFAULT_MODEL = "llama-3.1-8b-instruct"

DEFAULT_TEMPERATURE = 0.0   # deterministic — required for reproducible grading
DEFAULT_MAX_TOKENS = 400    # cap on the answer; budget is for INPUT context


# ---------------------------------------------------------------------------
# System prompt
#
# Design notes (relevant for F2F interview):
#   - Imperative + short. Long system prompts waste budget.
#   - "Use ONLY the provided context" maximizes Faithfulness (the judge
#     penalizes claims not grounded in the retrieved context).
#   - "If the answer is not in the context, say so" prevents the model from
#     padding answers with training-data knowledge, which can pass
#     Correctness but fail Faithfulness.
#   - We do NOT ask for citations in the answer text. The graders score
#     Faithfulness against retrieved_context, so embedded citations in the
#     answer add tokens without metric benefit.
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You answer questions about the RapidFire AI documentation. "
    "Use ONLY the provided context to answer. "
    "If the answer is not in the context, say you don't know. "
    "Be concise and accurate. Do not invent facts."
)

USER_TEMPLATE = (
    "Context:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


# ---------------------------------------------------------------------------
# Auth: load API key per the project statement
# ---------------------------------------------------------------------------

def load_api_key() -> str:
    """
    Resolve the TritonAI API key.

    Priority:
      1. TRITON_API_KEY environment variable (cleanest for CI/grading).
      2. ~/api-key.txt — the path the project statement specifies on Datahub.
      3. ./api-key.txt — fallback for local dev.
    """
    env = os.environ.get("TRITON_API_KEY")
    if env:
        return env.strip()
    for candidate in (Path.home() / "api-key.txt", Path("api-key.txt")):
        if candidate.exists():
            return candidate.read_text().strip()
    raise RuntimeError(
        "Could not find TritonAI API key. Set TRITON_API_KEY env var or "
        "place the key in ~/api-key.txt (per the project statement)."
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

@dataclass
class Generator:
    """
    Thin wrapper around the OpenAI-compatible TritonAI client.

    Use:
        gen = Generator()
        answer = gen.generate(context_string, question)
    """
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS

    def __post_init__(self) -> None:
        self._client = OpenAI(api_key=load_api_key(), base_url=self.base_url)

    def build_messages(self, context: str, question: str) -> list[dict]:
        """Build the chat-completion message list."""
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": USER_TEMPLATE.format(
                context=context, question=question
            )},
        ]

    def assert_budget(self, context: str, question: str) -> int:
        """
        Verify the assembled prompt is within the 2000-token cap before we
        send it. Counts the system prompt + the user prompt; we don't add
        an explicit chat-template overhead because cl100k tends to OVER-count
        for modern models (covered in src/context.py docstring).
        """
        full = SYSTEM_PROMPT + "\n" + USER_TEMPLATE.format(
            context=context, question=question
        )
        return assert_within_budget(full, TOTAL_CONTEXT_BUDGET)

    def generate(self, context: str, question: str) -> str:
        """
        Generate an answer. Returns plain text (the assistant message content).
        Enforces the 2000-token input budget before the network call.
        """
        # Hard cap enforcement — fail locally, not in grading.
        self.assert_budget(context, question)

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=self.build_messages(context, question),
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


# ---------------------------------------------------------------------------
# Self-test:
#   python -m src.generation ./corpus "What is RFGridSearch?"
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from src.chunking import load_corpus, chunk_corpus
    from src.retrieval import build_embeddings, build_vector_store, build_retriever
    from src.context import assemble_context

    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "./corpus"
    question = sys.argv[2] if len(sys.argv) > 2 else "What is RFGridSearch?"

    files = load_corpus(corpus_path)
    chunks = chunk_corpus(files)
    emb = build_embeddings()
    vs = build_vector_store(chunks, emb)
    retriever = build_retriever(vs, k=5)

    retrieved = retriever.invoke(question)
    ctx = assemble_context(retrieved)

    gen = Generator()
    n_input_tokens = gen.assert_budget(ctx.context_string, question)

    print(f"Question:   {question}")
    print(f"Input tok:  {n_input_tokens} / {TOTAL_CONTEXT_BUDGET}")
    print(f"Sources:    {len(ctx.sources)}")
    print()
    print("Calling TritonAI...")
    answer = gen.generate(ctx.context_string, question)
    print(f"\nAnswer:\n{answer}")
