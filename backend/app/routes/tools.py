from fastapi import APIRouter, HTTPException
from ..schemas.material import TokenizeIn, CostEstimateIn
from ..services.tokenization import tokenize
from ..services.cost import load_models, estimate
from ..services.language import detect_language

router = APIRouter(prefix="/api", tags=["tools"])

@router.post("/tokenize")
def tokenize_text(payload: TokenizeIn):
    language = detect_language(payload.text) if payload.language == "auto" else payload.language
    try: return {**tokenize(payload.text, payload.tokenizer, payload.page, payload.page_size), "detected_language": detect_language(payload.text), "language": language}
    except Exception as exc: raise HTTPException(400, str(exc))

@router.get("/tokenizers")
def tokenizers():
    return [{"id":"bpe", "label":"BPE / cl100k_base"}, {"id":"wordpiece", "label":"WordPiece / bert-base-multilingual-cased"}, {"id":"sentencepiece", "label":"SentencePiece / xlm-roberta-base"}]

@router.get("/models")
def models(): return load_models()

@router.post("/cost/estimate")
def cost(payload: CostEstimateIn):
    try: return estimate(payload.model_id, payload.input_tokens, payload.expected_output_tokens)
    except ValueError as exc: raise HTTPException(400, str(exc))
