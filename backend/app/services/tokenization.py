from functools import lru_cache

@lru_cache(maxsize=3)
def load_tokenizer(name: str):
    if name == "bpe":
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    if name == "wordpiece":
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("bert-base-multilingual-cased", cache_dir="model_cache/huggingface")
    if name == "sentencepiece":
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained("xlm-roberta-base", cache_dir="model_cache/huggingface")
    raise ValueError("Unknown tokenizer")

def render_bpe_piece(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "bytes:" + raw.hex(" ")

def tokenize(text: str, name: str, page: int = 1, page_size: int = 50):
    tokenizer = load_tokenizer(name)
    if name == "bpe":
        ids = tokenizer.encode(text, disallowed_special=())
        # Byte fragments are rendered as explicit hex when they are not standalone UTF-8.
        tokens = []
        for token_id in ids:
            raw = tokenizer.decode_single_token_bytes(token_id)
            piece = render_bpe_piece(raw)
            tokens.append({"id": token_id, "piece": piece})
        vocab_size = tokenizer.n_vocab
    else:
        ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = tokenizer.convert_ids_to_tokens(ids)
        tokens = [{"id": i, "piece": p} for i, p in zip(ids, pieces)]
        vocab_size = tokenizer.vocab_size
    start = (page - 1) * page_size
    return {"tokenizer": name, "vocabulary_size": vocab_size, "token_count": len(ids), "page": page, "page_size": page_size, "total_pages": max(1, (len(ids) + page_size - 1) // page_size), "tokens": tokens[start:start + page_size], "special_tokens_excluded": True}
