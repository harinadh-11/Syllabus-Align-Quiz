from __future__ import annotations

from typing import Any

import numpy as np

from ..config import settings
from .generation import softmax_np
from .model_runtime import load_bert_model, load_gpt_model, load_t5_model


def get_architecture_comparison() -> dict[str, Any]:
    return {
        "language_scope": "English-focused",
        "architectures": [
            {
                "family": "bert",
                "name": "BERT",
                "type": "Encoder-only",
                "local_model": settings.module2_bert_model,
                "attention": "Bidirectional self-attention (every token sees left and right context)",
                "pretraining_objective": "Masked Language Modeling (MLM) + Next Sentence Prediction (NSP)",
                "best_for": [
                    "Classification & sentiment analysis",
                    "Named-entity recognition & span extraction",
                    "Semantic similarity & embeddings",
                ],
                "demo_hint": "Include [MASK] in an English sentence, e.g. 'Transformers use [MASK] to relate words.'",
                "default_prompt": "Transformers use [MASK] to relate words in a sentence.",
            },
            {
                "family": "gpt",
                "name": "GPT",
                "type": "Decoder-only",
                "local_model": settings.module2_gpt_model,
                "attention": "Causal (masked) self-attention (each token only attends to previous tokens)",
                "pretraining_objective": "Autoregressive next-token prediction",
                "best_for": [
                    "Text continuation & open-ended generation",
                    "Instruction following & chat assistants",
                    "Few-shot prompting",
                ],
                "demo_hint": "Provide a short English prompt to continue.",
                "default_prompt": "In machine learning, a decoder-only Transformer predicts",
            },
            {
                "family": "t5",
                "name": "T5",
                "type": "Encoder-decoder",
                "local_model": settings.module2_t5_model,
                "attention": "Bidirectional encoder self-attention + causal decoder + cross-attention",
                "pretraining_objective": "Span corruption (text-to-text denoising)",
                "best_for": [
                    "Summarisation",
                    "Translation & paraphrasing",
                    "Structured text-to-text tasks",
                ],
                "demo_hint": "Use a task prefix such as 'summarize:' or 'translate English to French:'.",
                "default_prompt": "translate English to French: Deep learning models learn useful patterns from data.",
            },
        ],
    }


def _demo_bert(text: str) -> dict[str, Any]:
    import torch

    tokenizer, model = load_bert_model()
    if tokenizer.mask_token not in text:
        raise ValueError(
            f"BERT masked-LM demo requires the '{tokenizer.mask_token}' token in the input text."
        )
    inputs = tokenizer(text, return_tensors="pt")
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        raise ValueError(f"Could not locate '{tokenizer.mask_token}' after tokenization.")
    mask_idx = int(mask_positions[0].item())

    with torch.no_grad():
        logits = model(**inputs).logits[0, mask_idx].cpu().numpy().astype(np.float64)
    probs = softmax_np(logits)
    top_ids = np.argsort(probs)[::-1][:6]
    predictions = [
        {
            "token": tokenizer.decode([int(i)]).strip(),
            "token_id": int(i),
            "probability": round(float(probs[i]), 5),
        }
        for i in top_ids
    ]
    return {
        "family": "bert",
        "model": settings.module2_bert_model,
        "language_scope": "English-focused",
        "input": text,
        "output": predictions[0]["token"] if predictions else "",
        "predictions": predictions,
    }


def _demo_gpt(text: str, max_new_tokens: int) -> dict[str, Any]:
    import torch

    tokenizer, model = load_gpt_model()
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    continuation_ids = generated[0, inputs["input_ids"].shape[1] :]
    continuation = tokenizer.decode(continuation_ids, skip_special_tokens=True)
    return {
        "family": "gpt",
        "model": settings.module2_gpt_model,
        "language_scope": "English-focused",
        "input": text,
        "output": continuation,
        "full_text": text + continuation,
    }


def _demo_t5(text: str, max_new_tokens: int) -> dict[str, Any]:
    import torch

    tokenizer, model = load_t5_model()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    output_text = tokenizer.decode(generated[0], skip_special_tokens=True)
    return {
        "family": "t5",
        "model": settings.module2_t5_model,
        "language_scope": "English-focused",
        "input": text,
        "output": output_text,
    }


def run_architecture_demo(family: str, text: str, max_new_tokens: int = 16) -> dict[str, Any]:
    if family == "bert":
        return _demo_bert(text)
    if family == "gpt":
        return _demo_gpt(text, max_new_tokens)
    if family == "t5":
        return _demo_t5(text, max_new_tokens)
    raise ValueError(f"Unsupported architecture family: {family}")
