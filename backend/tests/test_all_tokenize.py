import sys
sys.path.insert(0, r"D:\Syllabus-Align-Quiz\extracted\backend")
from app.services.tokenization import tokenize, render_bpe_piece

# Test BPE renderer
def test_bpe_piece():
    assert render_bpe_piece(b"\xe0") == "bytes:e0"
    assert render_bpe_piece(b"\x80\x80") == "bytes:80 80"
    print("test_bpe_piece PASSED")

# Test WordPiece tokenizer
def test_wordpiece():
    result = tokenize("Hello teacher", "wordpiece", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    print("test_wordpiece PASSED")

# Test SentencePiece tokenizer
def test_sentencepiece():
    result = tokenize("Hello teacher", "sentencepiece", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    print("test_sentencepiece PASSED")

# Test mixed language tokenization
def test_mixed_tokenization():
    result = tokenize("Hello తెలుగు हिन्दी", "bpe", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    print("test_mixed_tokenization PASSED")

# Test Telugu tokenization
def test_telugu_tokenization():
    result = tokenize("తెలుగు భాష", "bpe", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    print("test_telugu_tokenization PASSED")

# Test Hindi tokenization
def test_hindi_tokenization():
    result = tokenize("हिन्दी भाषा", "bpe", 1, 100)
    assert result["token_count"] > 0
    assert result["vocabulary_size"] > 0
    print("test_hindi_tokenization PASSED")

if __name__ == "__main__":
    test_bpe_piece()
    test_wordpiece()
    test_sentencepiece()
    test_mixed_tokenization()
    test_telugu_tokenization()
    test_hindi_tokenization()
    print("\nAll tokenization tests passed!")