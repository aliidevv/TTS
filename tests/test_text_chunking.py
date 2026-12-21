from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from text_chunking import split_text


def test_empty_text():
    assert split_text("   ") == []


def test_sentence_boundaries_and_limit():
    text = "This is sentence one. This is sentence two! Here is sentence three?"
    chunks = split_text(text, max_chars=30)
    assert chunks
    assert all(len(chunk) <= 30 for chunk in chunks)


def test_long_unbroken_token_is_split():
    text = "x" * 500
    chunks = split_text(text, max_chars=140)
    assert all(len(chunk) <= 140 for chunk in chunks)
    assert "".join(chunks) == text


def test_long_script_is_fully_preserved():
    text = "A useful sentence for testing. " * 1000
    chunks = split_text(text, max_chars=140)
    assert all(len(chunk) <= 140 for chunk in chunks)
    assert " ".join(chunks) == " ".join(text.split())
