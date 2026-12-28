from pydantic import BaseModel, Field
from typing import Literal

class TextMaterialIn(BaseModel):
    filename: str = "pasted-text.txt"
    text: str = Field(min_length=1)
    language: Literal["auto", "en", "te", "hi", "mixed"] = "auto"

class TextEditIn(BaseModel):
    text: str = Field(min_length=1)
    language: Literal["en", "te", "hi", "mixed"]

class TokenizeIn(BaseModel):
    text: str = Field(min_length=1)
    tokenizer: Literal["bpe", "wordpiece", "sentencepiece"]
    language: Literal["auto", "en", "te", "hi", "mixed"] = "auto"
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=50, ge=1, le=200)

class CostEstimateIn(BaseModel):
    model_id: str
    input_tokens: int = Field(ge=0)
    expected_output_tokens: int = Field(ge=0)
