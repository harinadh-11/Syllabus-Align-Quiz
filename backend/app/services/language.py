import unicodedata

def detect_language(text: str) -> str:
    counts = {"en": 0, "te": 0, "hi": 0}
    for ch in text:
        cp = ord(ch)
        if 0x0C00 <= cp <= 0x0C7F: counts["te"] += 1
        elif 0x0900 <= cp <= 0x097F: counts["hi"] += 1
        elif "LATIN" in unicodedata.name(ch, ""): counts["en"] += 1
    active = [k for k, v in counts.items() if v]
    if len(active) > 1: return "mixed"
    return active[0] if active else "en"
