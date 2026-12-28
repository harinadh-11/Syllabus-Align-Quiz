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
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
