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

After changing this file, re-run main.py before metrics; do not use --skip-pipeline
unless output_validation.json was produced with the same revision.

Pipeline:
    1. Load all .rst files under ./corpus/ as plain text with line offsets
    2. Chunk via RecursiveCharacterTextSplitter, tracking start/end line numbers
    3. Embed with HuggingFace BGE (CPU), index FAISS, optionally rerank with BGE cross-encoder
    4. Index in FAISS (in-memory, rebuilt on every run)
    5. For each question: optional query fan-out → dense + corpus BM25 + lexical
       ranks fused via multi-list RRF, cross-encoder rerank to top-k, assemble
       context under 2000-token cap, call TritonAI generator, write output

This file is intentionally self-contained — no imports from local modules.
The only runtime dependencies are pip packages listed in requirements.txt.

Configuration is set ONCE in FINAL_CONFIG below. Edit there, do not pass
CLI flags for it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

import tiktoken
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from sentence_transformers import CrossEncoder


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
    chunk_size: int = 750
    chunk_overlap: int = 180
    # Dense retrieval — base beats small on recall; worth the one-time index cost.
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_batch_size: int = 48
    # Retrieval
    k: int = 5
    search_type: str = "similarity"     # or "mmr"
    fetch_k: int = 20                   # only used when search_type == "mmr"
    lambda_mult: float = 0.5            # only used when search_type == "mmr"
    # Multi-source RRF: dense (optionally multi-query) + full-corpus BM25 + lexical
    # on the union, then cross-encoder rerank (strong Precision@5 on tech docs).
    use_rrf_hybrid: bool = True
    use_bm25_hybrid: bool = True
    # Fan-out can dilute RRF when sub-queries are noisy; single dense + augment is stronger here.
    use_query_fanout: bool = False
    fanout_max_variants: int = 4
    fanout_per_query_k: int = 22            # floor with candidate_pool_k for dense_k
    dense_query_augmentation: bool = True   # append `backtick` terms to dense query (no LLM)
    candidate_pool_k: int = 58              # slightly wider dense + BM25 pool for CE
    post_rrf_pool_cap: int = 72             # more candidates before cross-encoder
    rrf_constant: int = 48                  # a bit more weight on top ranks in RRF
    use_cross_encoder: bool = True
    reranker_model: str = "BAAI/bge-reranker-large"
    rerank_predict_batch_size: int = 8    # large model: smaller batches on CPU
    # Widen each hit in the source file (metadata lines updated for span-overlap eval).
    # Keep windows modest so five chunks still fit under chunk_budget.
    source_context_pad_lines: int = 11
    max_expanded_span_lines: int = 30
    # Context budgeting — prompt kept compact so five expanded chunks fit under 2000-token cap
    chunk_budget: int = 1790
    # Generation (TritonAI gateway, OpenAI-compatible)
    base_url: str = "https://tritonai-api.ucsd.edu/v1"
    model: str = "api-gpt-oss-120b"
    temperature: float = 0.0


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


def files_by_name(files: Iterable[LoadedFile]) -> dict[str, LoadedFile]:
    return {f.filename: f for f in files}


_BACKTICK_RE = re.compile(r"`([^`]{2,120})`")


def augment_dense_query(question: str) -> str:
    """Append inline-code / identifier tokens from backticks — improves dense recall, no LLM."""
    q = question.strip()
    if not q:
        return q
    terms = list(dict.fromkeys(_BACKTICK_RE.findall(q)))[:10]
    if not terms:
        return q
    return f"{q} {' '.join(terms)}"


def expand_chunk_with_neighbors(
    doc: Document,
    files_by_name: dict[str, LoadedFile],
    pad: int,
    max_span_lines: int,
) -> Document:
    """Widen chunk to ±pad lines in the source file (metadata lines updated for span-overlap eval)."""
    if pad <= 0:
        return doc
    meta = dict(doc.metadata or {})
    source = str(meta.get("source", ""))
    start = int(meta.get("start_line", 1))
    end = int(meta.get("end_line", start))
    lf = files_by_name.get(source)
    if lf is None:
        return doc
    lines = lf.text.splitlines()
    n_file = max(1, len(lines))
    ns = max(1, start - pad)
    ne = min(n_file, end + pad)
    if ne < ns:
        return doc
    if ne - ns + 1 > max_span_lines:
        mid = (start + end) // 2
        half = max_span_lines // 2
        ns = max(1, mid - half)
        ne = min(n_file, ns + max_span_lines - 1)
    content = "\n".join(lines[ns - 1 : ne])
    meta["start_line"] = ns
    meta["end_line"] = ne
    return Document(page_content=content, metadata=meta)


# RST-friendly split order: prefer blank-line + directive boundaries before generic newlines.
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
                 chunk_size: int = 800,
                 chunk_overlap: int = 150,
                 separators: Sequence[str] | None = None) -> list[Document]:
    """Split files into chunks, populating {source, start_line, end_line} metadata."""
    seps = list(separators) if separators is not None else _DEFAULT_CHUNK_SEPARATORS
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=seps,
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
                     normalize: bool = True,
                     batch_size: int = 48) -> HuggingFaceEmbeddings:
    """CPU-bound HuggingFace embedding model."""
    base: dict[str, Any] = {
        "model_name": model_name,
        "model_kwargs": {"device": "cpu"},
        "encode_kwargs": {"normalize_embeddings": normalize, "batch_size": batch_size},
    }
    # BGE: asymmetric retrieval prompt on queries only (documents stay plain).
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
# HYBRID RETRIEVAL: BM25 + MULTI-QUERY DENSE + LEXICAL → RRF → CROSS-ENCODER
#
# - Corpus-wide BM25 catches exact terminology FAISS misses.
# - Query fan-out runs multiple cheap dense searches on sub-questions, then RRF
#   merges ranks (no extra LLM calls — deterministic).
# - Lexical ordering on the union adds a third rank signal before reranking.
# =============================================================================

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _doc_key(doc: Document) -> tuple[str, int, int]:
    m = doc.metadata or {}
    return (str(m.get("source", "")), int(m.get("start_line", 0)), int(m.get("end_line", 0)))


def _query_terms(question: str) -> list[str]:
    """Lowercased tokens, length > 2, for overlap scoring."""
    return [t.lower() for t in _TOKEN_RE.findall(question) if len(t) > 2]


def _lexical_sort_key(question: str, doc: Document) -> tuple[int, int, str]:
    """Higher (distinct_hits, capped_freq_sum) is better; tie-break on source text."""
    qterms = _query_terms(question)
    if not qterms:
        return (0, 0, doc.page_content[:80])
    text = doc.page_content.lower()
    distinct = sum(1 for t in qterms if t in text)
    freq = sum(min(3, text.count(t)) for t in qterms)
    return (distinct, freq, doc.page_content[:80])


def lexical_ranked_documents(docs: Sequence[Document], question: str) -> list[Document]:
    """Sort unique-ish docs by lexical relevance to the question (for RRF arm)."""
    if not docs:
        return []
    dl = list(docs)
    keys = [_lexical_sort_key(question, d) for d in dl]
    order = sorted(
        range(len(dl)),
        key=lambda i: (-keys[i][0], -keys[i][1], keys[i][2], i),
    )
    return [dl[i] for i in order]


def fanout_queries(question: str, max_variants: int) -> list[str]:
    """Deterministic sub-queries: full text plus clause splits (no LLM)."""
    q = question.strip()
    if not q:
        return []
    seen: set[str] = set()
    out: list[str] = []

    def add(s: str) -> None:
        t = s.strip()
        if len(t) < 12:
            return
        low = t.lower()
        if low in seen:
            return
        seen.add(low)
        out.append(t)

    add(q)
    for part in re.split(r"\?\s+", q):
        add(part)
    for part in re.split(r"\s*;\s+", q):
        add(part)
    for part in re.split(r"\s+and\s+(?:what|how|which|when|where|why)\s+", q, flags=re.I):
        add(part)
    return out[:max(1, max_variants)]


def rrf_fuse_ranked_lists(
    ranked_lists: Sequence[Sequence[Document]],
    *,
    rrf_k: int,
) -> list[Document]:
    """Reciprocal rank fusion over any number of ranked lists (same chunk may appear once per list)."""
    lists = [list(lst) for lst in ranked_lists if lst]
    if not lists:
        return []
    scores: dict[tuple[str, int, int], float] = {}
    doc_by_key: dict[tuple[str, int, int], Document] = {}
    for lst in lists:
        for rank, doc in enumerate(lst, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            doc_by_key.setdefault(key, doc)
    keys_sorted = sorted(scores.keys(), key=lambda k: (-scores[k], k))
    return [doc_by_key[k] for k in keys_sorted]


def _unique_docs_preserve(*lists: Sequence[Document]) -> list[Document]:
    seen: set[tuple[str, int, int]] = set()
    out: list[Document] = []
    for lst in lists:
        for d in lst:
            k = _doc_key(d)
            if k not in seen:
                seen.add(k)
                out.append(d)
    return out


class BM25Index:
    """Okapi BM25 over chunk texts — complements dense embeddings at negligible cost."""

    def __init__(self, documents: list[Document], *, k1: float = 1.5, b: float = 0.75) -> None:
        self._docs = documents
        self._k1 = k1
        self._b = b
        self._N = len(documents)
        self._doc_tokens: list[list[str]] = []
        for d in documents:
            toks = [t.lower() for t in _TOKEN_RE.findall(d.page_content) if len(t) > 1]
            self._doc_tokens.append(toks)
        df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self._df = df
        self._dl = [len(t) for t in self._doc_tokens]
        self._avgdl = sum(self._dl) / max(self._N, 1)

    def search(self, query: str, top_n: int) -> list[Document]:
        qtoks = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) > 1]
        if not qtoks or self._N == 0:
            return []
        scores = [0.0] * self._N
        for i in range(self._N):
            doc_toks = self._doc_tokens[i]
            dl = self._dl[i]
            tf: dict[str, int] = {}
            for t in doc_toks:
                tf[t] = tf.get(t, 0) + 1
            s = 0.0
            for t in qtoks:
                f = tf.get(t)
                if not f:
                    continue
                dfi = self._df.get(t, 0)
                idf = math.log((self._N - dfi + 0.5) / (dfi + 0.5) + 1.0)
                denom = f + self._k1 * (1.0 - self._b + self._b * dl / self._avgdl)
                s += idf * (f * (self._k1 + 1.0)) / denom
            scores[i] = s
        order = sorted(range(self._N), key=lambda i: (-scores[i], i))[:top_n]
        return [self._docs[i] for i in order]


class BgeCrossEncoderReranker:
    """Rerank a candidate pool with BGE cross-encoder (sharpens Precision@k)."""

    def __init__(self, model_name: str, predict_batch_size: int = 16) -> None:
        self._batch = predict_batch_size
        self._model = CrossEncoder(model_name, device="cpu")

    def rerank(self, query: str, docs: list[Document], top_n: int) -> list[Document]:
        if not docs:
            return []
        if len(docs) <= top_n:
            return list(docs)
        pairs = [(query, d.page_content) for d in docs]
        scores = self._model.predict(
            pairs,
            batch_size=self._batch,
            show_progress_bar=False,
        )
        ranked = sorted(
            zip(scores, range(len(docs)), docs),
            key=lambda t: (-float(t[0]), t[1]),
        )
        return [d for _, __, d in ranked[:top_n]]


# =============================================================================
# CONTEXT ASSEMBLY UNDER TOKEN BUDGET
# =============================================================================

# Compact header + single newline between chunks to maximize evidence under budget.
CHUNK_TEMPLATE = "{source}:{start}-{end}\n{content}\n"
SEPARATOR = "\n"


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
    "Answer only from the RapidFire AI context. No outside knowledge.\n"
    "Include every list item, step, or parameter the context gives.\n"
    "If the context is insufficient, say exactly: "
    "\"I don't know based on the provided documentation.\" "
    "Never invent names, numbers, ports, or flags."
)

USER_TEMPLATE = (
    "Context:\n{context}\n\nQuestion: {question}\n\n"
    "If the question has multiple parts, cover each part the context supports.\n"
    "Answer:\n"
)

_API_KEY_OVERRIDE_PATH: Path | None = None

def load_api_key() -> str:
    """Resolve API key. Priority: --apikey-txt CLI flag, then OPENAI_API_KEY /
    TRITON_API_KEY env vars, then ~/api-key.txt, then ./api-key.txt."""
    if _API_KEY_OVERRIDE_PATH is not None:
        return Path(_API_KEY_OVERRIDE_PATH).read_text().strip()
    env = os.environ.get("OPENAI_API_KEY") or os.environ.get("TRITON_API_KEY")
    if env:
        return env.strip()
    for candidate in (Path.home() / "api-key.txt", Path("api-key.txt")):
        if candidate.exists():
            return candidate.read_text().strip()
    raise RuntimeError(
        "Could not find API key. Pass --apikey-txt, set OPENAI_API_KEY, "
        "or place the key in ~/api-key.txt (per the TA submission spec)."
    )


class Generator:
    def __init__(self, base_url: str, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature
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
        self._files_by_name = files_by_name(files)
        chunks = chunk_corpus(
            files,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        embeddings = build_embeddings(
            model_name=config.embedding_model,
            batch_size=config.embedding_batch_size,
        )
        vector_store = build_vector_store(chunks, embeddings)
        self.vector_store = vector_store
        self.retriever = build_retriever(
            vector_store,
            k=config.k,
            search_type=config.search_type,
            fetch_k=config.fetch_k,
            lambda_mult=config.lambda_mult,
        )
        self._reranker: BgeCrossEncoderReranker | None = None
        if config.use_cross_encoder:
            print("  loading cross-encoder reranker (one-time download if missing)...")
            self._reranker = BgeCrossEncoderReranker(
                config.reranker_model,
                predict_batch_size=config.rerank_predict_batch_size,
            )
        self._bm25: BM25Index | None = None
        if config.use_bm25_hybrid:
            print("  building BM25 index over chunks...")
            self._bm25 = BM25Index(list(chunks))
        self.generator = Generator(
            base_url=config.base_url,
            model=config.model,
            temperature=config.temperature,
        )

        self.num_files = len(files)
        self.num_chunks = len(chunks)

    def answer(self, question_id: int, question: str) -> AnswerRecord:
        use_ce = self._reranker is not None
        use_rrf = self.config.use_rrf_hybrid
        use_bm25 = self._bm25 is not None
        use_fan = self.config.use_query_fanout

        if not use_rrf and not use_ce and not use_bm25 and not use_fan:
            retrieved = self.retriever.invoke(question)
        else:
            pool_k = max(self.config.candidate_pool_k, self.config.k)
            dense_k = max(pool_k, self.config.fanout_per_query_k)
            ranked_lists: list[list[Document]] = []
            dq = (
                augment_dense_query(question)
                if self.config.dense_query_augmentation
                else question.strip()
            )

            if use_fan:
                for sq in fanout_queries(question, self.config.fanout_max_variants):
                    ranked_lists.append(
                        list(self.vector_store.similarity_search(sq, k=dense_k))
                    )
            else:
                ranked_lists.append(
                    list(self.vector_store.similarity_search(dq, k=dense_k))
                )

            if use_bm25:
                ranked_lists.append(self._bm25.search(dq, top_n=pool_k))

            if use_rrf:
                union_docs = _unique_docs_preserve(*ranked_lists)
                lists_for_rrf = list(ranked_lists)
                lists_for_rrf.append(lexical_ranked_documents(union_docs, question))
                pool = rrf_fuse_ranked_lists(lists_for_rrf, rrf_k=self.config.rrf_constant)
            else:
                pool = _unique_docs_preserve(*ranked_lists)

            pool = pool[: self.config.post_rrf_pool_cap]

            if use_ce:
                assert self._reranker is not None
                retrieved = self._reranker.rerank(question, pool, top_n=self.config.k)
            else:
                retrieved = pool[: self.config.k]

        retrieved = [
            expand_chunk_with_neighbors(
                d,
                self._files_by_name,
                self.config.source_context_pad_lines,
                self.config.max_expanded_span_lines,
            )
            for d in retrieved
        ]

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
    parser.add_argument("--corpus-dir", default=None,
                        help="Path to directory containing the .rst corpus. "
                             "Overrides FINAL_CONFIG.corpus_dir.")
    parser.add_argument("--apikey-txt", default=None,
                        help="Path to a text file containing the TritonAI API key. "
                             "Overrides ~/api-key.txt and OPENAI_API_KEY env var.")
    parser.add_argument("--generation-model", default=None,
                        help="TritonAI model id for generation. "
                             "Overrides FINAL_CONFIG.model.")
    return parser.parse_args()


def main() -> int:
    global _API_KEY_OVERRIDE_PATH
    args = parse_args()
    in_path = Path(args.input)
    out_path = Path(args.output)

    # Apply CLI overrides on top of FINAL_CONFIG before building the pipeline.
    config = FINAL_CONFIG
    if args.corpus_dir:
        config = replace(config, corpus_dir=args.corpus_dir)
    if args.generation_model:
        config = replace(config, model=args.generation_model)
    if args.apikey_txt:
        _API_KEY_OVERRIDE_PATH = Path(args.apikey_txt)

    print(f"Input:        {in_path}")
    print(f"Output:       {out_path}")
    print(f"Corpus dir:   {config.corpus_dir}")
    print(f"Model:        {config.model}")
    if args.apikey_txt:
        print(f"API key from: {args.apikey_txt}")

    questions = load_input(in_path)
    print(f"Loaded {len(questions)} questions")

    print("Building RAG pipeline (loading corpus, chunking, embedding, indexing)...")
    t0 = time.time()
    pipeline = RAGPipeline(config)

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
