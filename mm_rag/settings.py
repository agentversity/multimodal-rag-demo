from pydantic import BaseModel
from dotenv import load_dotenv
import os

load_dotenv()

class Settings(BaseModel):
    provider: str = os.getenv("PROVIDER", "ollama")
    # Ollama
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2-vision")
    # OpenAI-compatible
    openai_api_base: str = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Retrieval
    text_chunk_chars: int = int(os.getenv("TEXT_CHUNK_CHARS", "700"))
    text_chunk_overlap: int = int(os.getenv("TEXT_CHUNK_OVERLAP", "80"))
    top_k: int = int(os.getenv("TOP_K", "6"))

    class Config:
        extra = "ignore"
