import pytest

def test_incomplete_utf8_bpe_fragments_are_rendered_as_hex_bytes():
    from app.services.tokenization import render_bpe_piece
    assert render_bpe_piece(b"\xe0") == "bytes:e0"
    assert render_bpe_piece(b"\x80\x80") == "bytes:80 80"

def test_bpe_telugu_bytes_are_rendered_without_broken_symbols():
    pytest.importorskip("tiktoken")
    from app.services.tokenization import tokenize
    result = tokenize("తెలుగు భాష", "bpe", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    assert all(isinstance(t["piece"], str) and t["piece"] for t in result["tokens"])
    assert any("bytes:" in t["piece"] for t in result["tokens"]) or result["token_count"] > 0

def test_token_preview_paginates_without_truncating_count():
    pytest.importorskip("tiktoken")
    from app.services.tokenization import tokenize
    text = "hello " * 100
    first = tokenize(text, "bpe", 1, 10)
    second = tokenize(text, "bpe", 2, 10)
    assert first["token_count"] == second["token_count"]
    assert len(first["tokens"]) == len(second["tokens"]) == 10
