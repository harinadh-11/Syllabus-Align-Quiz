import sys
import pytest
sys.path.insert(0, r"D:\Syllabus-Align-Quiz\extracted\backend")
from app.services.tokenization import tokenize, render_bpe_piece

def test_render_bpe_piece():
    assert render_bpe_piece(b"\xe0") == "bytes:e0"
    assert render_bpe_piece(b"\x80\x80") == "bytes:80 80"
    print("test_render_bpe_piece PASSED")

def test_bpe_telugu():
    pytest.importorskip("tiktoken")
    result = tokenize("తెలుగు భาษ", "bpe", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    assert all(isinstance(t["piece"], str) and t["piece"] for t in result["tokens"])
    print("test_bpe_telugu PASSED")

def test_token_preview_paginates():
    pytest.importorskip("tiktoken")
    text = "hello " * 100
    first = tokenize(text, "bpe", 1, 10)
    second = tokenize(text, "bpe", 2, 10)
    assert first["token_count"] == second["token_count"]
    assert len(first["tokens"]) == len(second["tokens"]) == 10
    print("test_token_preview_paginates PASSED")

if __name__ == "__main__":
    test_render_bpe_piece()
    test_bpe_telugu()
    test_token_preview_paginates()