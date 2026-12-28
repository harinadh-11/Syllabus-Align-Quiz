import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "data" / "model_config.json"

def load_models(): return json.loads(CONFIG.read_text(encoding="utf-8"))

def estimate(model_id: str, input_tokens: int, output_tokens: int):
    model = next((m for m in load_models()["models"] if m["id"] == model_id), None)
    if not model: raise ValueError("Unknown model id")
    context = model["context_limit"]
    max_output = model["max_output_tokens"]
    errors = []
    if input_tokens + output_tokens > context: errors.append("Input plus expected output exceeds context limit")
    if output_tokens > max_output: errors.append("Expected output exceeds model output limit")
    price = model["pricing_usd_per_million_tokens"]
    cost = input_tokens * price["input"] / 1_000_000 + output_tokens * price["output"] / 1_000_000
    return {"model_id": model_id, "input_tokens": input_tokens, "expected_output_tokens": output_tokens, "estimated_cost_usd": round(cost, 8), "valid": not errors, "errors": errors, "price_date": model["date_checked"], "currency": "USD", "pricing_note": "Estimate only; provider billing tokenization may differ."}
