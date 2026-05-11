"""
End-to-end RAG pipeline.

Wires loading -> chunking -> embedding -> retrieval -> context assembly ->
generation into a single reusable class. Every config knob that we tune in
RapidFire AI experiments is exposed as a constructor argument so the same
class can serve `main.py`, the experiment scripts, and offline eval tools.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.chunking import load_corpus, chunk_corpus
from src.context import (
    DEFAULT_CHUNK_BUDGET,
    AssembledContext,
    assemble_context,
)
from src.generation import (
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_TEMPERATURE,
    Generator,
)
from src.retrieval import (
    build_embeddings,
    build_retriever,
    build_vector_store,
)


@dataclass
class PipelineConfig:
    """All knobs in one place — easy to dump to JSON for the report."""
    # Corpus / chunking
    corpus_dir: str = "./corpus"
    chunk_size: int = 800
    chunk_overlap: int = 150
    # Embedding
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Retrieval
    k: int = 5
    search_type: str = "similarity"     # or "mmr"
    fetch_k: int = 20                   # only used when search_type == "mmr"
    lambda_mult: float = 0.5            # only used when search_type == "mmr"
    # Context budgeting
    chunk_budget: int = DEFAULT_CHUNK_BUDGET
    # Generation
    model: str = DEFAULT_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS


@dataclass
class AnswerRecord:
    """One answered question. Mirrors the required output JSON schema."""
    question_id: int
    answer: str
    retrieved_context: str
    sources: list[dict]


class RAGPipeline:
    """
    Build once, query many times.

    Index construction (loading + chunking + embedding) is the slow step;
    we do it once in __init__. Each call to .answer() is fast: retrieval
    + context assembly + one LLM call.
    """

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self.config = config or PipelineConfig()

        # --- Index construction (one-time) ---------------------------------
        files = load_corpus(self.config.corpus_dir)
        if not files:
            raise RuntimeError(
                f"No .rst files found under {self.config.corpus_dir}. "
                f"Did you unzip the corpus?"
            )
        chunks = chunk_corpus(
            files,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        embeddings = build_embeddings(model_name=self.config.embedding_model)
        vector_store = build_vector_store(chunks, embeddings)
        self.retriever = build_retriever(
            vector_store,
            k=self.config.k,
            search_type=self.config.search_type,
            fetch_k=self.config.fetch_k,
            lambda_mult=self.config.lambda_mult,
        )

        # --- Generator ------------------------------------------------------
        self.generator = Generator(
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )

        # Cached for diagnostics / report
        self.num_files = len(files)
        self.num_chunks = len(chunks)

    # -----------------------------------------------------------------------
    # Single-question answering
    # -----------------------------------------------------------------------
    def answer(self, question_id: int, question: str) -> AnswerRecord:
        retrieved = self.retriever.invoke(question)
        ctx: AssembledContext = assemble_context(
            retrieved, chunk_budget=self.config.chunk_budget
        )

        # If retrieval returns nothing (shouldn't happen with a built index,
        # but defensive), still emit a valid record with empty fields rather
        # than crashing the whole batch.
        if not ctx.context_string:
            return AnswerRecord(
                question_id=question_id,
                answer="I don't know based on the provided documentation.",
                retrieved_context="",
                sources=[],
            )

        try:
            answer_text = self.generator.generate(ctx.context_string, question)
        except Exception as e:
            # Don't let one bad question take down the whole run; emit a
            # safe placeholder and keep going. The TAs run our script over
            # an entire test set — partial failure should never be total.
            answer_text = f"[generation error: {type(e).__name__}]"

        return AnswerRecord(
            question_id=question_id,
            answer=answer_text,
            retrieved_context=ctx.context_string,
            sources=ctx.sources,
        )

    # -----------------------------------------------------------------------
    # Batch answering (used by main.py)
    # -----------------------------------------------------------------------
    def answer_batch(self, questions: list[dict[str, Any]]) -> list[dict]:
        """
        Take a list of {"question_id": int, "question": str} dicts and
        return a list of dicts in the exact output schema:
            {question_id, answer, retrieved_context, sources}
        """
        results: list[dict] = []
        for i, q in enumerate(questions, 1):
            qid = int(q["question_id"])
            qtext = str(q["question"])
            rec = self.answer(qid, qtext)
            results.append({
                "question_id": rec.question_id,
                "answer": rec.answer,
                "retrieved_context": rec.retrieved_context,
                "sources": rec.sources,
            })
            if i % 5 == 0 or i == len(questions):
                print(f"  [{i}/{len(questions)}] answered (qid={qid})")
        return results
