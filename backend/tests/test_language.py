from app.services.language import detect_language

def test_english(): assert detect_language("Hello teacher") == "en"
def test_telugu(): assert detect_language("తెలుగు భాష") == "te"
def test_hindi(): assert detect_language("हिन्दी भाषा") == "hi"
def test_mixed(): assert detect_language("Hello తెలుగు हिन्दी") == "mixed"
