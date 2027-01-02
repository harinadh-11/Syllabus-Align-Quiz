from pathlib import Path
import subprocess
import fitz
from PIL import Image
import pytesseract
from ..config import settings

SUPPORTED = {".pdf", ".png", ".jpg", ".jpeg", ".mp4", ".mov", ".mkv", ".webm"}

def validate_upload(path: Path, size: int):
    ext = path.suffix.lower()
    if ext not in SUPPORTED: raise ValueError("Unsupported file type")
    limits = {".pdf": settings.max_pdf_mb, ".png": settings.max_image_mb, ".jpg": settings.max_image_mb, ".jpeg": settings.max_image_mb, ".mp4": settings.max_video_mb, ".mov": settings.max_video_mb, ".mkv": settings.max_video_mb, ".webm": settings.max_video_mb}
    if size > limits[ext] * 1024 * 1024: raise ValueError(f"File exceeds {limits[ext]} MB limit")
    if ext == ".pdf":
        with fitz.open(path) as doc:
            if len(doc) > settings.max_pdf_pages: raise ValueError(f"PDF exceeds {settings.max_pdf_pages} pages")
    if ext in {".mp4", ".mov", ".mkv", ".webm"}:
        probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)], capture_output=True, text=True)
        if probe.returncode != 0: raise ValueError("Unable to inspect video duration; ffprobe is required")
        if float(probe.stdout.strip() or 0) > settings.max_video_minutes * 60: raise ValueError("Video exceeds 10-minute limit")

def extract_file(path: Path, sources=None) -> str:
    sources = [] if sources is None else sources
    ext = path.suffix.lower()
    if ext == ".pdf":
        chunks = []
        with fitz.open(path) as doc:
            for page in doc:
                text = page.get_text().strip()
                if len(text) < 20:
                    pix = page.get_pixmap(dpi=200)
                    import io
                    image = Image.open(io.BytesIO(pix.tobytes("png")))
                    text = pytesseract.image_to_string(image, lang="eng+tel+hin")
                chunks.append(text)
                sources.append({"location": f"Page {page.number + 1}", "text": text})
        return "\n\n".join(chunks).strip()
    if ext in {".png", ".jpg", ".jpeg"}:
        return pytesseract.image_to_string(Image.open(path), lang="eng+tel+hin").strip()
    if ext in {".mp4", ".mov", ".mkv", ".webm"}:
        from faster_whisper import WhisperModel
        model = WhisperModel("small", device="cpu", compute_type="int8", download_root="model_cache/faster-whisper")
        segments, _ = model.transcribe(str(path), vad_filter=True)
        for s in segments:
            sources.append({"location": f"{s.start:.1f}-{s.end:.1f}s", "text": s.text.strip()})
        return " ".join(s["text"] for s in sources).strip()
    raise ValueError("Unsupported file type")
