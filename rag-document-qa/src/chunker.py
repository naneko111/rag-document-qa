"""
chunker.py
Splits raw text into overlapping chunks for embedding.

Why overlapping chunks?
- Ensures context is not lost at chunk boundaries.
- A sentence split across two chunks will still be retrievable.
"""

from typing import List


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[str]:
    """
    Split text into overlapping word-based chunks.

    Args:
        text:       Raw input text.
        chunk_size: Number of words per chunk.
        overlap:    Number of words shared between consecutive chunks.

    Returns:
        List of text chunk strings.
    """
    words = text.split()
    chunks: List[str] = []

    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks
