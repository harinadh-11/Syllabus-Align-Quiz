from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_database: str = "syllabus_align_quiz"
    upload_dir: str = "uploads"
    max_pdf_mb: int = 20
    max_pdf_pages: int = 50
    max_image_mb: int = 10
    max_video_mb: int = 200
    max_video_minutes: int = 10
    module2_cache_dir: str = "model_cache/huggingface"
    module2_gpt_model: str = "distilgpt2"
    module2_bert_model: str = "bert-base-uncased"
    module2_t5_model: str = "t5-small"
    module2_max_new_tokens: int = 24
    module2_local_files_only: bool = False
    embedding_model: str = "intfloat/multilingual-e5-small"
    chroma_dir: str = ".chroma"
    ollama_model: str = "qwen2.5:3b"
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
