"""
main.py — single-file deterministic RAG pipeline for CSE/DSC 234 Project 1.

Usage (per the project statement):
    python3 main.py --input <input_filename> --output <output_filename>

Input  JSON: list of {"question_id": int, "question": str}
Output JSON: list of {
    "question_id": int,
    "answer": str,
    "retrieved_context": str,    # CRITICAL: judge uses this for Faithfulness
    "sources": [{"file": str, "lines": [int, int]}, ...]
}

Pipeline:
    1. Load all .rst files under ./corpus/ as plain text with line offsets
    2. Chunk via RecursiveCharacterTextSplitter, tracking start/end line numbers
    3. Embed with HuggingFace BAAI/bge-small-en-v1.5 (CPU)
    4. Index in FAISS (in-memory, rebuilt on every run)
    5. For each question: retrieve top-k, assemble context under 2000-token cap,
       call TritonAI generator, write output

This file is intentionally self-contained — no imports from local modules.
The only runtime dependencies are pip packages listed in requirements.txt.

Configuration is set ONCE in FINAL_CONFIG below. Edit there, do not pass
CLI flags for it.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import tiktoken
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI


# =============================================================================
# CONFIGURATION
#
# All knobs in one place. After running RapidFire AI experiments, update
# these values to whatever combination won. The defaults below are the
# baseline configuration evaluated in the project report.
# =============================================================================

@dataclass
class PipelineConfig:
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
    chunk_budget: int = 1700            # 2000 total - 300 for system+question
    # Generation (TritonAI gateway, OpenAI-compatible)
    base_url: str = "https://tritonai-api.ucsd.edu/v1"
    model: str = "api-gpt-oss-120b"
    temperature: float = 0.0
    max_tokens: int = 600


FINAL_CONFIG = PipelineConfig()


# =============================================================================
# TOKEN COUNTING + BUDGET ENFORCEMENT
# =============================================================================

_ENCODER = tiktoken.get_encoding("cl100k_base")
TOTAL_CONTEXT_BUDGET = 2000


def count_tokens(text: str) -> int:
    """Token count via cl100k_base — deterministic, conservative for modern models."""
    return len(_ENCODER.encode(text))


def assert_within_budget(full_prompt_text: str,
                         budget: int = TOTAL_CONTEXT_BUDGET) -> int:
    """Fail loudly if the assembled prompt exceeds the hard cap."""
    n = count_tokens(full_prompt_text)
    if n > budget:
        raise ValueError(
            f"Prompt is {n} tokens, exceeds {budget}-token budget. "
            f"Reduce chunk_budget or trim system prompt."
        )
    return n


# =============================================================================
# DOCUMENT LOADING + CHUNKING WITH LINE-NUMBER TRACKING
#
# Each chunk's metadata carries:
#     - source: filename (e.g., "experiment.rst")
#     - start_line: 1-indexed line where the chunk starts
#     - end_line:   1-indexed line where the chunk ends (inclusive)
# This metadata flows untouched through retrieval into the output JSON's
# `sources` field, which the leaderboard scores by line-span overlap.
# =============================================================================

@dataclass
class LoadedFile:
    filename: str
    text: str
    line_offsets: list[int]    # line_offsets[i] = char offset where line (i+1) starts


def _compute_line_offsets(text: str) -> list[int]:
    """Precompute byte-offset of each line for fast offset->line lookup."""
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def _offset_to_line(offset: int, line_offsets: list[int]) -> int:
    """Binary search: which 1-indexed line contains `offset`?"""
    lo, hi = 0, len(line_offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if line_offsets[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def load_corpus(corpus_dir: str | Path) -> list[LoadedFile]:
    """Load every .rst file under corpus_dir (recursively)."""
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


def chunk_corpus(files: Iterable[LoadedFile],
                 chunk_size: int = 800,
                 chunk_overlap: int = 150) -> list[Document]:
    """Split files into chunks, populating {source, start_line, end_line} metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        length_function=len,
        add_start_index=True,    # critical: gives us the byte offset of each chunk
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
# EMBEDDINGS + VECTOR STORE + RETRIEVER
# =============================================================================

def build_embeddings(model_name: str = "BAAI/bge-small-en-v1.5",
                     normalize: bool = True) -> HuggingFaceEmbeddings:
    """CPU-bound HuggingFace embedding model."""
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": normalize, "batch_size": 32},
    )


def build_vector_store(chunks: Sequence[Document],
                       embeddings: HuggingFaceEmbeddings) -> FAISS:
    """Build an in-memory FAISS index. Chunk metadata flows through unchanged."""
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunk list")
    return FAISS.from_documents(documents=list(chunks), embedding=embeddings)


def build_retriever(vector_store: FAISS,
                    k: int = 5,
                    search_type: str = "similarity",
                    fetch_k: int = 20,
                    lambda_mult: float = 0.5) -> BaseRetriever:
    """Wrap a FAISS index in a LangChain retriever."""
    if search_type == "mmr":
        search_kwargs = {"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult}
    else:
        search_kwargs = {"k": k}
    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )


# =============================================================================
# CONTEXT ASSEMBLY UNDER TOKEN BUDGET
# =============================================================================

CHUNK_TEMPLATE = "[Source: {source} (lines {start}-{end})]\n{content}\n"
SEPARATOR = "\n---\n"


@dataclass
class AssembledContext:
    context_string: str
    sources: list[dict]
    chunks_used: int
    chunks_dropped: int
    token_count: int


def assemble_context(retrieved_chunks: Sequence[Document],
                     chunk_budget: int) -> AssembledContext:
    """Pack retrieved chunks under chunk_budget tokens, preserving rank order."""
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
            # If nothing fits yet AND this is the first chunk, truncate to fit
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
# GENERATION VIA TRITONAI (OpenAI-compatible)
# =============================================================================

SYSTEM_PROMPT = (
    "You answer questions about the RapidFire AI documentation. "
    "Use ONLY the provided context to answer. "
    "If the answer is not in the context, say you don't know. "
    "Be thorough and accurate. Cover all relevant details from the context. "
    "Do not invent facts."
)

USER_TEMPLATE = (
    "Context:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


def load_api_key() -> str:
    """Resolve TritonAI API key from env var, ~/api-key.txt, or ./api-key.txt."""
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


class Generator:
    def __init__(self, base_url: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 600) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = OpenAI(api_key=load_api_key(), base_url=base_url)

    def generate(self, context: str, question: str) -> str:
        # Hard cap enforcement — fail locally rather than silently in grading
        full = SYSTEM_PROMPT + "\n" + USER_TEMPLATE.format(
            context=context, question=question
        )
        assert_within_budget(full, TOTAL_CONTEXT_BUDGET)

        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": USER_TEMPLATE.format(
                    context=context, question=question
                )},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()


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
    """Build once, query many times. Index construction is the slow step."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

        files = load_corpus(config.corpus_dir)
        if not files:
            raise RuntimeError(
                f"No .rst files found under {config.corpus_dir}. "
                f"Did you unzip the corpus?"
            )
        chunks = chunk_corpus(
            files,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        embeddings = build_embeddings(model_name=config.embedding_model)
        vector_store = build_vector_store(chunks, embeddings)
        self.retriever = build_retriever(
            vector_store,
            k=config.k,
            search_type=config.search_type,
            fetch_k=config.fetch_k,
            lambda_mult=config.lambda_mult,
        )
        self.generator = Generator(
            base_url=config.base_url,
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
        )

        self.num_files = len(files)
        self.num_chunks = len(chunks)

    def answer(self, question_id: int, question: str) -> AnswerRecord:
        retrieved = self.retriever.invoke(question)
        ctx = assemble_context(retrieved, chunk_budget=self.config.chunk_budget)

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
            # Don't let one bad question take down the whole batch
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
        description="Run the deterministic RAG pipeline on an input questions file."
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

    questions = load_input(in_path)
    print(f"Loaded {len(questions)} questions")

    print("Building RAG pipeline (loading corpus, chunking, embedding, indexing)...")
    t0 = time.time()
    pipeline = RAGPipeline(FINAL_CONFIG)
    print(f"  index built: {pipeline.num_files} files, {pipeline.num_chunks} chunks "
          f"in {time.time() - t0:.1f}s")

    print("Answering questions...")
    t0 = time.time()
    results = pipeline.answer_batch(questions)
    print(f"  done in {time.time() - t0:.1f}s ({len(results)} answers)")

    write_output(out_path, results)
    print(f"Wrote {len(results)} records to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
