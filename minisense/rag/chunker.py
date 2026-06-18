"""
Document chunking strategies for the RAG pipeline.

The assessment asks candidates to "choose and justify your chunking strategy —
fixed-size, sentence-aware, or semantic."

We implement all three and default to **sentence-aware** chunking because:
1. FAQ documents have natural Q&A boundaries that fixed-size splits would break.
2. Sentence-aware chunking preserves semantic coherence within each chunk.
3. It keeps answer context together with the question, improving retrieval quality.
4. Semantic chunking (embedding-based) is more expensive and adds latency
   without significant benefit for well-structured FAQ text.
"""

from __future__ import annotations

import re
from typing import List, Dict, Any


def chunk_document(
    text: str,
    strategy: str = "sentence_aware",
    chunk_size: int = 300,
    chunk_overlap: int = 50,
) -> List[Dict[str, Any]]:
    """Chunk a document using the specified strategy.

    Args:
        text: The full document text.
        strategy: One of "fixed_size", "sentence_aware", or "semantic".
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks in characters.

    Returns:
        List of chunk dicts with 'text', 'chunk_id', and 'metadata'.
    """
    if strategy == "fixed_size":
        return _fixed_size_chunking(text, chunk_size, chunk_overlap)
    elif strategy == "sentence_aware":
        return _sentence_aware_chunking(text, chunk_size, chunk_overlap)
    elif strategy == "semantic":
        return _semantic_chunking(text, chunk_size, chunk_overlap)
    else:
        raise ValueError(f"Unknown chunking strategy: {strategy}")


def _fixed_size_chunking(
    text: str, chunk_size: int, overlap: int
) -> List[Dict[str, Any]]:
    """Simple fixed-size chunking with overlap.

    Pros: Deterministic, fast, uniform chunk sizes.
    Cons: May break sentences and Q&A pairs mid-stream, hurting retrieval.
    """
    chunks = []
    start = 0
    chunk_id = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "text": chunk_text,
                "chunk_id": f"chunk_{chunk_id:04d}",
                "metadata": {
                    "strategy": "fixed_size",
                    "char_start": start,
                    "char_end": min(end, len(text)),
                    "chunk_size": len(chunk_text),
                },
            })
            chunk_id += 1

        start = end - overlap

    return chunks


def _sentence_aware_chunking(
    text: str, chunk_size: int, overlap: int
) -> List[Dict[str, Any]]:
    """Sentence-aware chunking (DEFAULT strategy).

    Splits on Q&A boundaries first, then on sentence boundaries if a section
    exceeds chunk_size. Preserves semantic coherence of FAQ entries.

    Justification:
    - FAQ documents are structured as Q&A pairs. Splitting within a pair
      degrades retrieval because the answer loses its question context.
    - Sentence boundaries prevent mid-thought splits.
    - Overlap ensures edge queries still find relevant context.
    """
    # Step 1: Split by Q&A boundaries (Q: ... A: ... forms a unit)
    qa_pattern = r"(Q:\s*.*?(?=Q:|$))"
    qa_blocks = re.findall(qa_pattern, text, re.DOTALL)

    # If no Q&A structure, fall back to paragraph splitting
    if not qa_blocks:
        qa_blocks = [p.strip() for p in text.split("\n\n") if p.strip()]

    # Also capture any header/title text before first Q:
    first_q_pos = text.find("Q:")
    if first_q_pos > 0:
        header = text[:first_q_pos].strip()
        if header:
            qa_blocks.insert(0, header)

    # Step 2: Merge small blocks, split large ones
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    current_buffer = ""

    for block in qa_blocks:
        block = block.strip()
        if not block:
            continue

        # If adding this block exceeds chunk_size, flush buffer first
        if current_buffer and len(current_buffer) + len(block) + 2 > chunk_size:
            chunks.append({
                "text": current_buffer.strip(),
                "chunk_id": f"chunk_{chunk_id:04d}",
                "metadata": {
                    "strategy": "sentence_aware",
                    "chunk_size": len(current_buffer.strip()),
                },
            })
            chunk_id += 1

            # Keep overlap from end of buffer
            if overlap > 0:
                current_buffer = current_buffer[-overlap:] + "\n\n" + block
            else:
                current_buffer = block
        else:
            if current_buffer:
                current_buffer += "\n\n" + block
            else:
                current_buffer = block

        # If single block is larger than chunk_size, split by sentences
        if len(current_buffer) > chunk_size * 1.5:
            sentences = re.split(r'(?<=[.!?])\s+', current_buffer)
            temp = ""
            for sent in sentences:
                if len(temp) + len(sent) + 1 > chunk_size:
                    if temp.strip():
                        chunks.append({
                            "text": temp.strip(),
                            "chunk_id": f"chunk_{chunk_id:04d}",
                            "metadata": {
                                "strategy": "sentence_aware",
                                "chunk_size": len(temp.strip()),
                            },
                        })
                        chunk_id += 1
                    temp = sent
                else:
                    temp = f"{temp} {sent}" if temp else sent
            current_buffer = temp

    # Flush remaining buffer
    if current_buffer.strip():
        chunks.append({
            "text": current_buffer.strip(),
            "chunk_id": f"chunk_{chunk_id:04d}",
            "metadata": {
                "strategy": "sentence_aware",
                "chunk_size": len(current_buffer.strip()),
            },
        })

    return chunks


def _semantic_chunking(
    text: str, chunk_size: int, overlap: int
) -> List[Dict[str, Any]]:
    """Semantic chunking — uses paragraph structure as a proxy for semantic
    boundaries (true embedding-based segmentation would require an embedding
    model at ingest time, adding complexity).

    For this assessment, we split on double-newlines and merge short segments.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: List[Dict[str, Any]] = []
    chunk_id = 0
    buffer = ""

    for para in paragraphs:
        if buffer and len(buffer) + len(para) + 2 > chunk_size:
            chunks.append({
                "text": buffer.strip(),
                "chunk_id": f"chunk_{chunk_id:04d}",
                "metadata": {
                    "strategy": "semantic",
                    "chunk_size": len(buffer.strip()),
                },
            })
            chunk_id += 1
            buffer = para
        else:
            buffer = f"{buffer}\n\n{para}" if buffer else para

    if buffer.strip():
        chunks.append({
            "text": buffer.strip(),
            "chunk_id": f"chunk_{chunk_id:04d}",
            "metadata": {
                "strategy": "semantic",
                "chunk_size": len(buffer.strip()),
            },
        })

    return chunks
