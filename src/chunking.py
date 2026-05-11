"""
Document loading and chunking with file + line-number tracking.

Each chunk's metadata carries:
    - source: filename (e.g., "experiment.rst")
    - start_line: 1-indexed line where the chunk starts
    - end_line: 1-indexed line where the chunk ends (inclusive)

This metadata is what eventually populates the `sources` field in the
output JSON, and what the retrieval evaluation script uses to compute
Precision/Recall/F1 against ground-truth source_evidence spans.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class LoadedFile:
    """One source file loaded from disk, with line offsets pre-computed."""
    filename: str           # bare filename, e.g. "experiment.rst"
    text: str               # full file contents
    line_offsets: list[int] # line_offsets[i] = char offset where line (i+1) starts


def _compute_line_offsets(text: str) -> list[int]:
    """
    Return a list where index i (0-based) holds the character offset at which
    line (i+1) begins. Line numbers are 1-indexed to match the validation set.
    """
    offsets = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def _offset_to_line(offset: int, line_offsets: list[int]) -> int:
    """
    Binary search: which 1-indexed line contains `offset`?
    Returns the largest line number L such that line_offsets[L-1] <= offset.
    """
    lo, hi = 0, len(line_offsets) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if line_offsets[mid] <= offset:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1  # convert to 1-indexed


def load_corpus(corpus_dir: str | Path) -> list[LoadedFile]:
    """
    Load every .rst file under corpus_dir (recursively) into LoadedFile records.
    The `filename` stored is the bare basename, matching the convention used
    in the validation set's source_evidence entries.
    """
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


def chunk_corpus(
    files: Iterable[LoadedFile],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[Document]:
    """
    Split each loaded file into chunks while tracking the line-number span
    each chunk occupies in its source file.

    Defaults (chunk_size=800 chars, overlap=150) target ~200 tokens per chunk
    with mild overlap, which lets us fit ~6-8 chunks within the 2000-token
    context budget after prompt overhead. Tune via experiments.

    Returns LangChain Documents with metadata:
        {"source": <filename>, "start_line": <int>, "end_line": <int>}
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Prefer breaking on RST structural separators first, then paragraphs,
        # then sentences, then words. This keeps semantic units together.
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        length_function=len,  # character-length splitting (fast, deterministic)
        add_start_index=True, # critical: gives us the byte offset of each chunk
    )

    all_chunks: list[Document] = []
    for f in files:
        # create_documents preserves start_index in metadata when add_start_index=True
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


# ---------------------------------------------------------------------------
# Self-test: run `python -m src.chunking ./corpus` to sanity-check.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    corpus_path = sys.argv[1] if len(sys.argv) > 1 else "./corpus"
    files = load_corpus(corpus_path)
    print(f"Loaded {len(files)} files from {corpus_path}")
    chunks = chunk_corpus(files)
    print(f"Produced {len(chunks)} chunks")
    print("\nSample chunks:")
    for c in chunks[:3]:
        meta = c.metadata
        preview = c.page_content[:120].replace("\n", " ")
        print(f"  [{meta['source']} L{meta['start_line']}-{meta['end_line']}] {preview}...")
    print("\nChunk size distribution:")
    sizes = [len(c.page_content) for c in chunks]
    print(f"  min={min(sizes)}, max={max(sizes)}, avg={sum(sizes)//len(sizes)}")
