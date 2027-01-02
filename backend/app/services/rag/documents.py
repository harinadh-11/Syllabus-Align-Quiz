import unicodedata
import regex


def clean(text):
    return regex.sub(r"\s+", " ", unicodedata.normalize("NFC", text).replace("\x00", "")).strip()


def sections(doc):
    edited = doc["edited_text"]
    if edited != doc["original_text"] or not doc.get("segments"):
        yield "Edited text" if edited != doc["original_text"] else "Document", clean(edited)
        return
    for segment in doc["segments"]:
        yield segment["location"], clean(segment["text"])


def windows(doc, tokenizer, size, overlap):
    # Pack short transcript segments together and retain the source range.
    parts, spans = [], []
    cursor = 0
    for label, text in sections(doc):
        if text:
            spans.append((cursor, cursor + len(text), label))
            parts.append(text)
            cursor += len(text) + 1
    body = " ".join(parts)
    offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True,
                        verbose=False)["offset_mapping"]
    for start in range(0, len(offsets), size - overlap):
        window = offsets[start:start + size]
        a, b = window[0][0], window[-1][1]
        labels = [label for left, right, label in spans if left < b and right > a]
        yield {"text": body[a:b], "location": " through ".join(dict.fromkeys([labels[0], labels[-1]]))}
        if start + size >= len(offsets):
            break
