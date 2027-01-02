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
