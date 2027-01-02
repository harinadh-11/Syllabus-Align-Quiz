# Syllabus Align Quiz — Modules 1-3

A college Generative AI project workspace.

- **Module 1:** Content intake & tokenization (PDF/image/video extraction, editable extracted text, language detection, tokenizer comparison, token economics, model reference data, AI concept explainers).
- **Module 2:** Foundations of Generative Models (next-token probability viewer & autoregressive stepping, decoding playground comparing temperature / top-k / top-p, educational self-attention & multi-head attention viewer, Transformer block explainers with interactive positional encoding & LayerNorm demos, BERT vs GPT vs T5 comparison/demos, and scaling / pre-training / fine-tuning / alignment / limitations explainers).

- **Module 3** builds lesson plans and quizzes with local retrieval and cited generation. See [the classroom guide](MODULE3.md).

## Architecture
- `frontend/`: React + TypeScript + Vite dashboard (Modules 1-3).
- `backend/`: FastAPI routes, extraction/tokenization/cost services (Module 1), CPU model runtime/generation/attention/architecture services (Module 2), and MongoDB persistence (Modules 1 and 3).
- `backend/app/data/model_config.json`: sole source of Module 1 model metadata and pricing.
- MongoDB collections (Module 1): `materials`, `extracted_contents`, `extraction_jobs`. Token arrays and model configurations are not persisted.

## Module 2 Local CPU Models & Language Scope
Module 2 uses small local CPU checkpoints configured via environment variables (see `.env.example`):
- `distilgpt2` (decoder-only GPT) — next-token prediction, autoregressive stepping, decoding comparison, and continuation demo.
- `bert-base-uncased` (encoder-only BERT) — masked token prediction demo.
- `t5-small` (encoder–decoder T5) — text-to-text demo.

> **Important:** These three demo models are **English-focused**. Performance on non-English or code-mixed text may be unreliable. Attention visualisations use transparent educational NumPy calculations and are explicitly labeled as demonstrations (not extracted weights from a loaded model).

When Python packages (`transformers`, `torch`, `sentencepiece`) or cached model files are unavailable, Module 2 API endpoints return descriptive `503` errors with instructions.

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
