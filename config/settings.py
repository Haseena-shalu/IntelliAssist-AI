"""
Configuration and settings module for IntelliAssist AI.
Manages application paths, model configurations, chunking parameters, and API keys.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Base Project Directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTOR_STORE_DIR = DATA_DIR / "vector_store"
SAMPLES_DIR = DATA_DIR / "samples"
DOCS_DIR = BASE_DIR / "docs"

# Ensure runtime directories exist
for directory in [UPLOADS_DIR, VECTOR_STORE_DIR, SAMPLES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Load environment variables from .env file if available
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()


class Settings:
    """Central configuration class for IntelliAssist AI."""
    
    # LLM Settings
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini").lower()
    GEMINI_API_KEY: Optional[str] = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    
    # Embedding Configuration
    EMBEDDING_MODEL_NAME: str = os.getenv(
        "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Text Chunking Settings
    DEFAULT_CHUNK_SIZE: int = int(os.getenv("DEFAULT_CHUNK_SIZE", "700"))
    DEFAULT_CHUNK_OVERLAP: int = int(os.getenv("DEFAULT_CHUNK_OVERLAP", "150"))
    MIN_CHUNK_SIZE: int = 100
    MAX_CHUNK_SIZE: int = 2000
    
    # Vector Search & RAG Settings
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "4"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.20"))
    
    # Supported File Extensions
    SUPPORTED_EXTENSIONS: tuple = (".pdf", ".docx", ".txt")
    MAX_FILE_SIZE_MB: int = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    
    # App UI Branding
    APP_TITLE: str = "IntelliAssist AI"
    APP_TAGLINE: str = "Smart Document AI Assistant"
    APP_VERSION: str = "1.0.0"
    
    @classmethod
    def get_api_key(cls, provider: Optional[str] = None) -> Optional[str]:
        """Retrieve API key for the active or requested provider."""
        prov = (provider or cls.LLM_PROVIDER).lower()
        if prov == "gemini":
            return cls.GEMINI_API_KEY
        elif prov == "openai":
            return cls.OPENAI_API_KEY
        return ""
    
    @classmethod
    def is_api_configured(cls, provider: Optional[str] = None) -> bool:
        """Check if the designated API provider has an active key."""
        key = cls.get_api_key(provider)
        return bool(key and key.strip() and not key.startswith("your_"))


settings = Settings()
