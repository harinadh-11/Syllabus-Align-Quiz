# Syllabus Align Quiz — Module 1

A teacher-facing content intake and tokenization workspace. Module 1 covers PDF/image/video extraction, editable extracted text, language detection, tokenizer comparison, token economics, model reference data, and AI concept explainers. Lesson-plan and quiz generation are intentionally out of scope.

## Architecture
- `frontend/`: React + TypeScript + Vite dashboard.
- `backend/`: FastAPI routes, extraction/tokenization/cost services, MongoDB persistence.
- `backend/app/data/model_config.json`: sole source of model metadata and pricing.
- MongoDB collections: `materials`, `extracted_contents`, `extraction_jobs`. Token arrays and model configurations are not persisted.

## Requirements
- Python 3.11+
- Node.js 20+
- MongoDB
- Tesseract OCR with `eng`, `tel`, and `hin` language packs
- FFmpeg / ffprobe

## Run

### Bash (WSL / Linux)
```bash
cp .env.example .env
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

### PowerShell (Windows)
```powershell
copy-item .env.example .env
& python -m venv .venv
& .\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
uvicorn app.main:app --app-dir backend --reload --host 0.0.0.0 --port 8000
```

In another terminal:
```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. API docs: http://localhost:8000/docs.

## Tests

### Bash
```bash
PYTHONPATH=backend pytest backend/tests -q
cd frontend && npm run build
```

### PowerShell
```powershell
$env:PYTHONPATH="backend"
python -m pytest backend/tests -q
cd frontend
npm run build
```

## Extraction behavior
File extraction is queued as a FastAPI background task and exposes `pending`, `processing`, `done`, and `failed` states. The dashboard polls the materials list. Failed jobs can be retried through `POST /api/materials/{id}/retry`.

## Tokenization
Tokenization is request-scoped and never saved to MongoDB. The service tokenizes the full input, reports the full token count, and returns a page of token pieces. Special tokens are excluded. BPE fragments that are not valid standalone UTF-8 are shown as `bytes:xx xx`.

## Limits
PDF 20 MB / 50 pages; image 10 MB; video 200 MB / 10 minutes. Configure limits through environment variables documented in `.env.example`.

## Model data
Model data is stored only in `backend/app/data/model_config.json`. `date_checked` is surfaced with each estimate. Verify pricing and rate limits against the linked provider documentation before production use; the sample model entries are reference estimates, not guaranteed account entitlements.
