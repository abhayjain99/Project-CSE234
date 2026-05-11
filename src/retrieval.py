"""
Embeddings + vector store + retriever.

Wraps a CPU-friendly HuggingFace embedding model around a FAISS in-memory index.
LangChain's FAISS wrapper preserves Document.metadata across embedding/search,
so the {source, start_line, end_line} fields set during chunking flow through
to retrieved Documents unchanged.

Default embedding: BAAI/bge-small-en-v1.5
    - ~33M params, ~130MB on disk
    - Strong on retrieval benchmarks for technical English
    - Runs comfortably on the 8-core/32GB Datahub instance
    - Outputs 384-dim vectors

Default search: top-k similarity (k=5)
    - Simple, deterministic, well-understood baseline
    - MMR is the obvious knob to experiment with for diversity
"""

from __future__ import annotations

from typing import Sequence

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings


def build_embeddings(
    model_name: str = "BAAI/bge-small-en-v1.5",
    normalize: bool = True,
) -> HuggingFaceEmbeddings:
    """
    Build a CPU-bound HuggingFace embedding model.

    `normalize=True` is recommended for BGE models: it produces unit vectors,
    which makes inner-product similarity equivalent to cosine similarity and
    is what BGE was trained against.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": normalize, "batch_size": 32},
    )


def build_vector_store(
    chunks: Sequence[Document],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    """
    Build an in-memory FAISS index from chunk Documents. Metadata is preserved
    automatically by FAISS.from_documents — each retrieved Document will carry
    the same {source, start_line, end_line} dict it had at chunking time.
    """
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunk list")
    return FAISS.from_documents(documents=list(chunks), embedding=embeddings)


def build_retriever(
    vector_store: FAISS,
    k: int = 5,
    search_type: str = "similarity",
    fetch_k: int = 20,
    lambda_mult: float = 0.5,
) -> BaseRetriever:
    """
    Wrap a FAISS index in a LangChain retriever.

    search_type:
        "similarity" — plain top-k cosine similarity (default).
        "mmr"        — maximal marginal relevance; uses fetch_k and lambda_mult
                       to trade off relevance vs. diversity.
    """
    if search_type == "mmr":
        search_kwargs = {"k": k, "fetch_k": fetch_k, "lambda_mult": lambda_mult}
    else:
        search_kwargs = {"k": k}
    return vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )


# ---------------------------------------------------------------------------
# Self-test: build the index over your corpus and run a sample query.
#   python -m src.retrieval ./corpus "How do I run multi-config experiments?"
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    from src.chunking import load_corpus, chunk_corpus

    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "./corpus"
    query = sys.argv[2] if len(sys.argv) > 2 else "What is RFGridSearch?"

    print(f"Loading corpus from {corpus_path}...")
    files = load_corpus(corpus_path)
    chunks = chunk_corpus(files)
    print(f"  {len(files)} files, {len(chunks)} chunks")

    print("Building embeddings (first run downloads the model)...")
    emb = build_embeddings()

    print("Building FAISS index...")
    vs = build_vector_store(chunks, emb)
    retriever = build_retriever(vs, k=5)

    print(f"\nQuery: {query}")
    results = retriever.invoke(query)
    print(f"Retrieved {len(results)} chunks:\n")
    for i, doc in enumerate(results, 1):
        m = doc.metadata
        preview = doc.page_content[:140].replace("\n", " ")
        print(f"  [{i}] {m['source']} L{m['start_line']}-{m['end_line']}")
        print(f"      {preview}...\n")
