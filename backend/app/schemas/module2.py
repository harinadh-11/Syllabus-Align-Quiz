from typing import Literal
from pydantic import BaseModel, Field


class NextTokenRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=10, ge=1, le=25)
    temperature: float = Field(default=1.0, gt=0.0, le=3.0)


class GenerateStepRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1500)
    strategy: Literal["greedy", "temperature", "top_k", "top_p"] = "temperature"
    temperature: float = Field(default=1.0, gt=0.0, le=3.0)
    top_k: int = Field(default=10, ge=1, le=50)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    seed: int | None = None
    top_n_candidates: int = Field(default=8, ge=1, le=20)


class DecodeCompareConfig(BaseModel):
    label: str = Field(min_length=1, max_length=40)
    temperature: float = Field(default=1.0, gt=0.0, le=3.0)
    top_k: int = Field(default=0, ge=0, le=100)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)


class DecodeCompareRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    max_new_tokens: int = Field(default=12, ge=1, le=32)
    seed: int = Field(default=42, ge=0, le=2_000_000)
    configs: list[DecodeCompareConfig] | None = None


class AttentionDemoRequest(BaseModel):
    text: str = Field(min_length=1, max_length=240)
    num_heads: int = Field(default=2, ge=1, le=4)
    causal_mask: bool = False
    d_model: int = Field(default=8, ge=4, le=16)


class ArchitectureDemoRequest(BaseModel):
    family: Literal["bert", "gpt", "t5"]
    text: str = Field(min_length=1, max_length=500)
    max_new_tokens: int = Field(default=16, ge=1, le=40)
