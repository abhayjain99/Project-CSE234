"""
Context assembly under a strict token budget.

Responsibilities:
    1. Count tokens deterministically (tiktoken cl100k_base).
    2. Pack as many retrieved chunks as fit into the available budget,
       in retrieval-rank order (most relevant first).
    3. Emit the `sources` field in the exact schema the grader expects:
           [{"file": "<filename>", "lines": [<start>, <end>]}, ...]
    4. Emit the `retrieved_context` string the grader passes to the LLM judge
       for Faithfulness scoring.

Why tiktoken cl100k_base?
    It's the tokenizer used by GPT-3.5/GPT-4 family. The TritonAI gateway
    serves models that may use slightly different tokenizers, but cl100k is
    a strong, deterministic proxy and tends to OVER-count for most modern
    models — i.e., it's conservative, which is what we want for a hard cap.

Why pack greedily in rank order?
    The retriever has already sorted by relevance. Greedy packing keeps the
    most relevant chunks and drops the least relevant if the budget is tight,
    which preserves Precision@k metrics. (We don't reorder by line number or
    source — that would degrade retrieval signal for marginal layout gains.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import tiktoken
from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

_ENCODER = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in `text` using cl100k_base (deterministic, fast)."""
    return len(_ENCODER.encode(text))


# ---------------------------------------------------------------------------
# Context assembly
# ---------------------------------------------------------------------------

# Per the project statement: "per-query context budget of 2,000 tokens passed
# to the LLM, including system prompt and any other content in the context."
TOTAL_CONTEXT_BUDGET = 2000

# Reserve room for the system prompt + the user's question + chat overhead.
# Measured empirically (system prompt ~150, question ~50, overhead ~50);
# we leave a 50-token safety margin on top.
PROMPT_OVERHEAD_RESERVE = 300

# Effective budget for retrieved-chunk context.
DEFAULT_CHUNK_BUDGET = TOTAL_CONTEXT_BUDGET - PROMPT_OVERHEAD_RESERVE  # 1700

# Format used to serialize each chunk into the context string. Kept compact:
# the header gives the LLM source attribution (helps faithfulness) without
# burning many tokens.
CHUNK_TEMPLATE = "[Source: {source} (lines {start}-{end})]\n{content}\n"
SEPARATOR = "\n---\n"


@dataclass
class AssembledContext:
    """Output of `assemble_context`."""
    context_string: str             # the full text passed to the generator LLM
    sources: list[dict]             # [{"file": ..., "lines": [s, e]}, ...]
    chunks_used: int                # how many of the input chunks we kept
    chunks_dropped: int             # how many we dropped due to budget
    token_count: int                # actual token count of context_string


def assemble_context(
    retrieved_chunks: Sequence[Document],
    chunk_budget: int = DEFAULT_CHUNK_BUDGET,
) -> AssembledContext:
    """
    Pack retrieved chunks into a context string under `chunk_budget` tokens,
    preserving retrieval rank order. Always emits the `sources` list for
    every chunk that was actually included in the context.

    If the very first chunk alone exceeds the budget (rare but possible with
    very large chunks), it is truncated to fit so that the LLM still has
    something to ground on.
    """
    if not retrieved_chunks:
        return AssembledContext(
            context_string="",
            sources=[],
            chunks_used=0,
            chunks_dropped=0,
            token_count=0,
        )

    sep_tokens = count_tokens(SEPARATOR)
    pieces: list[str] = []
    sources: list[dict] = []
    used_tokens = 0
    used = 0

    for i, doc in enumerate(retrieved_chunks):
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        start = int(meta.get("start_line", 0))
        end = int(meta.get("end_line", 0))

        formatted = CHUNK_TEMPLATE.format(
            source=source, start=start, end=end, content=doc.page_content
        )
        # Account for the separator that will go between this chunk and
        # the previous one (no separator before the first chunk).
        added_sep = sep_tokens if pieces else 0
        chunk_tokens = count_tokens(formatted)

        if used_tokens + added_sep + chunk_tokens <= chunk_budget:
            if pieces:
                pieces.append(SEPARATOR)
                used_tokens += sep_tokens
            pieces.append(formatted)
            used_tokens += chunk_tokens
            sources.append({"file": source, "lines": [start, end]})
            used += 1
        else:
            # Edge case: nothing fit yet AND this is the first chunk.
            # Truncate it character-by-character until it fits, so we never
            # return empty context when the retriever found something.
            if not pieces:
                truncated = _truncate_to_budget(formatted, chunk_budget)
                pieces.append(truncated)
                used_tokens = count_tokens(truncated)
                sources.append({"file": source, "lines": [start, end]})
                used += 1
            # Otherwise: stop packing (later chunks are less relevant anyway).
            break

    context_string = "".join(pieces)
    return AssembledContext(
        context_string=context_string,
        sources=sources,
        chunks_used=used,
        chunks_dropped=len(retrieved_chunks) - used,
        token_count=used_tokens,
    )


def _truncate_to_budget(text: str, budget: int) -> str:
    """
    Trim `text` so that it fits in `budget` tokens. Used only for the
    pathological case of a single chunk exceeding the budget.
    """
    tokens = _ENCODER.encode(text)
    if len(tokens) <= budget:
        return text
    return _ENCODER.decode(tokens[:budget])


# ---------------------------------------------------------------------------
# Final-output token-budget guard.
# Wraps the WHOLE prompt the LLM will see (system + context + question)
# and enforces the hard 2000-token cap. Use this as a last line of defense
# before sending to the LLM in Step 6.
# ---------------------------------------------------------------------------

def assert_within_budget(full_prompt_text: str, budget: int = TOTAL_CONTEXT_BUDGET) -> int:
    """
    Verify the assembled prompt is within budget. Returns the actual token
    count. Raises ValueError if over budget so a misconfiguration fails
    loudly during local testing rather than silently in grading.
    """
    n = count_tokens(full_prompt_text)
    if n > budget:
        raise ValueError(
            f"Prompt is {n} tokens, exceeds {budget}-token budget. "
            f"Reduce DEFAULT_CHUNK_BUDGET or trim system prompt."
        )
    return n


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from src.chunking import load_corpus, chunk_corpus
    from src.retrieval import build_embeddings, build_vector_store, build_retriever

    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "./corpus"
    query = sys.argv[2] if len(sys.argv) > 2 else "What is RFGridSearch?"

    files = load_corpus(corpus_path)
    chunks = chunk_corpus(files)
    emb = build_embeddings()
    vs = build_vector_store(chunks, emb)
    retriever = build_retriever(vs, k=5)

    retrieved = retriever.invoke(query)
    ctx = assemble_context(retrieved)

    print(f"Query: {query}")
    print(f"Retrieved: {len(retrieved)} chunks")
    print(f"Used:      {ctx.chunks_used}")
    print(f"Dropped:   {ctx.chunks_dropped}")
    print(f"Tokens:    {ctx.token_count} / {DEFAULT_CHUNK_BUDGET} budget")
    print(f"Sources:")
    for s in ctx.sources:
        print(f"  {s}")
    print(f"\n--- Context preview ---")
    print(ctx.context_string[:600] + "...")
