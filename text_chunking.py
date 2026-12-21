"""Sentence-aware short text segmentation for Audio8's recommended input length."""

from __future__ import annotations

import re


def _split_long_piece(piece: str, max_chars: int) -> list[str]:
    """Split overlong text on whitespace, then hard-split pathological tokens."""
    remaining = piece.strip()
    results: list[str] = []
    while len(remaining) > max_chars:
        window = remaining[: max_chars + 1]
        cut = max(window.rfind(" "), window.rfind(","), window.rfind(";"), window.rfind(":"))
        if cut < max_chars // 2:
            cut = max_chars
        part = remaining[:cut].strip()
        if part:
            results.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        results.append(remaining)
    return results


def split_text(text: str, max_chars: int = 140) -> list[str]:
    """Split prose at sentence boundaries while keeping every chunk <= max_chars."""
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20")
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        parts = _split_long_piece(sentence, max_chars)
        for part in parts:
            candidate = f"{current} {part}".strip() if current else part
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = part

    if current:
        chunks.append(current)

    if any(len(chunk) > max_chars for chunk in chunks):
        raise AssertionError("Text chunking produced an oversized segment")
    return chunks
