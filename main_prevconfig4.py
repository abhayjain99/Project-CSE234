"""
main.py — Enhanced RAG pipeline for CSE/DSC 234 Project 1.

Improvements over baseline:
    1. Hybrid BM25 + Dense retrieval with Reciprocal Rank Fusion (RRF)
    2. Multi-query expansion via LLM before retrieval
    3. Cross-encoder reranking (BGE-reranker-base) on merged candidates
    4. Upgraded embedding model: BAAI/bge-large-en-v1.5
    5. Faithfulness-enforcing system prompt with explicit completeness instruction
    6. Sentence-boundary-aware chunking (smaller chunks, tighter overlap)

Usage:
    python3 main.py --input <input_filename> --output <output_filename>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import tiktoken
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

# BM25 — install with: pip install rank_bm25
from rank_bm25 import BM25Okapi

# Cross-encoder reranker — install with: pip install sentence-transformers
from sentence_transformers import CrossEncoder


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class PipelineConfig:
    # Corpus / chunking
    corpus_dir: str = "./corpus"
    chunk_size: int = 600          # smaller → more precise chunks → higher P@5
    chunk_overlap: int = 100

    # Embedding — upgraded to large for better semantic coverage
    embedding_model: str = "BAAI/bge-large-en-v1.5"

    # Dense retrieval
    k: int = 10                    # retrieve more, reranker will cut down
    search_type: str = "similarity"

    # BM25 retrieval
    bm25_k: int = 10               # top-k from BM25 leg

    # Cross-encoder reranker
    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_top_n: int = 6        # final chunks fed to generator

    # Multi-query expansion
    num_query_variants: int = 3    # extra query variants generated per question

    # Context budgeting
    chunk_budget: int = 1700

    # Generation
    base_url: str = "https://tritonai-api.ucsd.edu/v1"
    model: str = "api-gpt-oss-120b"
    temperature: float = 0.0


FINAL_CONFIG = PipelineConfig()


# =============================================================================
# TOKEN COUNTING
# =============================================================================

_ENCODER = tiktoken.get_encoding("cl100k_base")
TOTAL_CONTEXT_BUDGET = 2000


def count_tokens(text: str) -> int:
    return len(_ENCODER.encode(text))


def assert_within_budget(full_prompt_text: str,
                         budget: int = TOTAL_CONTEXT_BUDGET) -> int:
    n = count_tokens(full_prompt_text)
    if n > budget:
        raise ValueError(
            f"Prompt is {n} tokens, exceeds {budget}-token budget."
        )
    return n


# =============================================================================
# DOCUMENT LOADING + CHUNKING WITH LINE-NUMBER TRACKING
# =============================================================================

@dataclass
class LoadedFile:
    filename: str
    text: str
    line_offsets: list[int]


def _compute_line_offsets(text: str) -> list[int]:
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def _offset_to_line(offset: int, line_offsets: list[int]) -> int:
    lo, hi = 0, len(line_offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if line_offsets[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def load_corpus(corpus_dir: str | Path) -> list[LoadedFile]:
    corpus_dir = Path(corpus_dir)
    files: list[LoadedFile] = []
    for path in sorted(corpus_dir.rglob("*.rst")):
        text = path.read_text(encoding="utf-8")
        files.append(
            LoadedFile(
                filename=path.name,
                text=text,
                line_offsets=_compute_line_offsets(text),
            )
        )
    return files


_DEFAULT_CHUNK_SEPARATORS: list[str] = [
    "\n\n\n",
    "\n\n.. ",
    "\n\n",
    "\n.. ",
    "\n",
    ". ",
    " ",
    "",
]


def chunk_corpus(files: Iterable[LoadedFile],
                 chunk_size: int = 600,
                 chunk_overlap: int = 100,
                 separators: Sequence[str] | None = None) -> list[Document]:
    seps = list(separators) if separators is not None else _DEFAULT_CHUNK_SEPARATORS
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=seps,
        length_function=len,
        add_start_index=True,
    )
    all_chunks: list[Document] = []
    for f in files:
        docs = splitter.create_documents(
            texts=[f.text],
            metadatas=[{"source": f.filename}],
        )
        for doc in docs:
            start_offset = doc.metadata.get("start_index", 0)
            end_offset = start_offset + len(doc.page_content) - 1
            start_line = _offset_to_line(start_offset, f.line_offsets)
            end_line = _offset_to_line(max(end_offset, start_offset), f.line_offsets)
            doc.metadata = {
                "source": f.filename,
                "start_line": start_line,
                "end_line": end_line,
            }
            all_chunks.append(doc)
    return all_chunks


# =============================================================================
# BM25 INDEX
# =============================================================================

class BM25Index:
    """Lightweight BM25 wrapper over the same chunk list used for dense retrieval."""

    def __init__(self, chunks: list[Document]) -> None:
        self.chunks = chunks
        tokenized = [self._tokenize(doc.page_content) for doc in chunks]
        self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return text.lower().split()

    def retrieve(self, query: str, k: int = 10) -> list[Document]:
        scores = self.bm25.get_scores(self._tokenize(query))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.chunks[i] for i in top_indices]


# =============================================================================
# RECIPROCAL RANK FUSION
# =============================================================================

def reciprocal_rank_fusion(
    ranked_lists: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    """
    Merge multiple ranked lists via RRF.
    Uses (source, start_line) as the document identity key.
    """
    scores: dict[tuple, float] = {}
    doc_map: dict[tuple, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            key = (doc.metadata.get("source", ""), doc.metadata.get("start_line", 0))
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            doc_map[key] = doc

    sorted_keys = sorted(scores, key=lambda x: scores[x], reverse=True)
    return [doc_map[k_] for k_ in sorted_keys]


# =============================================================================
# CROSS-ENCODER RERANKER
# =============================================================================

class Reranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, docs: list[Document], top_n: int = 6) -> list[Document]:
        if not docs:
            return []
        pairs = [(query, doc.page_content) for doc in docs]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[:top_n]]


# =============================================================================
# EMBEDDINGS + VECTOR STORE
# =============================================================================

def build_embeddings(model_name: str = "BAAI/bge-large-en-v1.5",
                     normalize: bool = True) -> HuggingFaceEmbeddings:
    base: dict[str, Any] = {
        "model_name": model_name,
        "model_kwargs": {"device": "cpu"},
        "encode_kwargs": {"normalize_embeddings": normalize, "batch_size": 16},
    }
    if "bge" in model_name.lower():
        try:
            return HuggingFaceEmbeddings(
                **base,
                query_encode_kwargs={
                    "prompt": "Represent this sentence for searching relevant passages: ",
                },
            )
        except TypeError:
            pass
    return HuggingFaceEmbeddings(**base)


def build_vector_store(chunks: Sequence[Document],
                       embeddings: HuggingFaceEmbeddings) -> FAISS:
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunk list")
    return FAISS.from_documents(documents=list(chunks), embedding=embeddings)


# =============================================================================
# MULTI-QUERY EXPANSION
# =============================================================================

QUERY_EXPANSION_SYSTEM = (
    "You are a query expansion assistant for a technical documentation retrieval system. "
    "Given a question, generate concise alternative phrasings that capture different "
    "aspects of the same information need. Output ONLY the alternative questions, "
    "one per line, with no numbering or explanation."
)


def expand_query(question: str, client: OpenAI, model: str,
                 num_variants: int = 3) -> list[str]:
    """Generate `num_variants` alternative queries via LLM."""
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": QUERY_EXPANSION_SYSTEM},
                {"role": "user", "content": (
                    f"Generate {num_variants} alternative search queries for:\n{question}"
                )},
            ],
            temperature=0.4,
            max_tokens=200,
        )
        raw = (resp.choices[0].message.content or "").strip()
        variants = [line.strip() for line in raw.splitlines() if line.strip()]
        return variants[:num_variants]
    except Exception:
        return []  # graceful fallback: just use the original


# =============================================================================
# CONTEXT ASSEMBLY UNDER TOKEN BUDGET
# =============================================================================

CHUNK_TEMPLATE = "{source} L{start}-{end}\n{content}\n"
SEPARATOR = "\n\n"


@dataclass
class AssembledContext:
    context_string: str
    sources: list[dict]
    chunks_used: int
    chunks_dropped: int
    token_count: int


def assemble_context(retrieved_chunks: Sequence[Document],
                     chunk_budget: int) -> AssembledContext:
    if not retrieved_chunks:
        return AssembledContext("", [], 0, 0, 0)

    sep_tokens = count_tokens(SEPARATOR)
    pieces: list[str] = []
    sources: list[dict] = []
    used_tokens = 0
    used = 0

    for doc in retrieved_chunks:
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        start = int(meta.get("start_line", 0))
        end = int(meta.get("end_line", 0))

        formatted = CHUNK_TEMPLATE.format(
            source=source, start=start, end=end, content=doc.page_content
        )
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
            if not pieces:
                tokens = _ENCODER.encode(formatted)
                truncated = _ENCODER.decode(tokens[:chunk_budget])
                pieces.append(truncated)
                used_tokens = count_tokens(truncated)
                sources.append({"file": source, "lines": [start, end]})
                used += 1
            break

    return AssembledContext(
        context_string="".join(pieces),
        sources=sources,
        chunks_used=used,
        chunks_dropped=len(retrieved_chunks) - used,
        token_count=used_tokens,
    )


# =============================================================================
# GENERATION VIA TRITONAI
# =============================================================================

SYSTEM_PROMPT = (
    "You are an expert assistant that answers questions strictly using the provided context. "
    "Rules:\n"
    "1. Use ONLY information present in the context below — never add outside knowledge.\n"
    "2. If the answer spans multiple context excerpts, synthesize ALL relevant pieces.\n"
    "3. For numbered steps, lists, or enumerations: include EVERY item from the context; "
    "   do not truncate or summarize list items.\n"
    "4. If two excerpts contradict each other, state both versions briefly.\n"
    "5. If the context does not contain the answer, respond with exactly: "
    "   \"I don't know based on the provided documentation.\"\n"
    "6. Never fabricate facts, names, numbers, or dates.\n"
    "7. Be complete: a partial answer that omits relevant context details is penalized."
)

USER_TEMPLATE = (
    "Context:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Using every relevant piece of information from the context above, "
    "provide a complete and faithful answer. Include all steps, items, or details "
    "that appear in the context.\n"
    "Answer:"
)


def load_api_key() -> str:
    env = os.environ.get("TRITON_API_KEY")
    if env:
        return env.strip()
    for candidate in (Path.home() / "api-key.txt", Path("api-key.txt")):
        if candidate.exists():
            return candidate.read_text().strip()
    raise RuntimeError(
        "Could not find TritonAI API key. Set TRITON_API_KEY env var or "
        "place the key in ~/api-key.txt."
    )


class Generator:
    def __init__(self, base_url: str, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=load_api_key(), base_url=base_url)

    def generate(self, context: str, question: str) -> str:
        full = SYSTEM_PROMPT + "\n" + USER_TEMPLATE.format(
            context=context, question=question
        )
        assert_within_budget(full, TOTAL_CONTEXT_BUDGET)

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(
                    context=context, question=question
                )},
            ],
            temperature=self.temperature,
        )
        return (resp.choices[0].message.content or "").strip()

    @property
    def client(self) -> OpenAI:
        return self._client


# =============================================================================
# END-TO-END PIPELINE
# =============================================================================

@dataclass
class AnswerRecord:
    question_id: int
    answer: str
    retrieved_context: str
    sources: list[dict]


class RAGPipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

        print("  Loading corpus...")
        files = load_corpus(config.corpus_dir)
        if not files:
            raise RuntimeError(
                f"No .rst files found under {config.corpus_dir}. "
                f"Did you unzip the corpus?"
            )

        print("  Chunking corpus...")
        chunks = chunk_corpus(
            files,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )

        print("  Building dense (FAISS) index...")
        embeddings = build_embeddings(model_name=config.embedding_model)
        vector_store = build_vector_store(chunks, embeddings)
        self._dense_retriever = vector_store.as_retriever(
            search_type=config.search_type,
            search_kwargs={"k": config.k},
        )

        print("  Building BM25 index...")
        self._bm25 = BM25Index(chunks)

        print(f"  Loading reranker ({config.reranker_model})...")
        self._reranker = Reranker(model_name=config.reranker_model)

        self.generator = Generator(
            base_url=config.base_url,
            model=config.model,
            temperature=config.temperature,
        )

        self.num_files = len(files)
        self.num_chunks = len(chunks)

    def _retrieve_for_query(self, query: str) -> list[Document]:
        """Hybrid retrieval: BM25 + Dense → RRF merge."""
        dense_results = self._dense_retriever.invoke(query)
        bm25_results = self._bm25.retrieve(query, k=self.config.bm25_k)
        return reciprocal_rank_fusion([dense_results, bm25_results])

    def answer(self, question_id: int, question: str) -> AnswerRecord:
        # 1. Multi-query expansion
        variants = expand_query(
            question,
            client=self.generator.client,
            model=self.config.model,
            num_variants=self.config.num_query_variants,
        )
        all_queries = [question] + variants

        # 2. Hybrid retrieval for each query, merge via RRF
        per_query_results = [self._retrieve_for_query(q) for q in all_queries]
        merged = reciprocal_rank_fusion(per_query_results)

        # 3. Cross-encoder reranking
        reranked = self._reranker.rerank(
            question, merged, top_n=self.config.reranker_top_n
        )

        # 4. Assemble context under budget
        ctx = assemble_context(reranked, chunk_budget=self.config.chunk_budget)

        if not ctx.context_string:
            return AnswerRecord(
                question_id=question_id,
                answer="I don't know based on the provided documentation.",
                retrieved_context="",
                sources=[],
            )

        # 5. Generate answer
        try:
            answer_text = self.generator.generate(ctx.context_string, question)
        except Exception as e:
            answer_text = f"[generation error: {type(e).__name__}]"

        return AnswerRecord(
            question_id=question_id,
            answer=answer_text,
            retrieved_context=ctx.context_string,
            sources=ctx.sources,
        )

    def answer_batch(self, questions: list[dict[str, Any]]) -> list[dict]:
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


# =============================================================================
# I/O HELPERS
# =============================================================================

def load_input(path: Path) -> list[dict]:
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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the enhanced RAG pipeline on an input questions file."
    )
    parser.add_argument("--input",  required=True, help="Path to input JSON file.")
    parser.add_argument("--output", required=True, help="Path to output JSON file.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    in_path  = Path(args.input)
    out_path = Path(args.output)

    print(f"Input:  {in_path}")
    print(f"Output: {out_path}")

    questions = load_input(in_path)
    print(f"Loaded {len(questions)} questions")

    print("Building enhanced RAG pipeline...")
    t0 = time.time()
    pipeline = RAGPipeline(FINAL_CONFIG)
    print(
        f"  index built: {pipeline.num_files} files, {pipeline.num_chunks} chunks "
        f"in {time.time() - t0:.1f}s"
    )

    print("Answering questions...")
    t0 = time.time()
    results = pipeline.answer_batch(questions)
    print(f"  done in {time.time() - t0:.1f}s ({len(results)} answers)")

    write_output(out_path, results)
    print(f"Wrote {len(results)} records to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
