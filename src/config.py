"""
Configuration module for the AI Research Agent.
Loads environment variables and provides centralized settings.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Config:
    """Centralized configuration for the research agent."""

    # API Keys
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    TAVILY_API_KEY: str = os.getenv("TAVILY_API_KEY", "")

    # Model settings
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
    TEMPERATURE: float = 0.0  # Deterministic for tool-calling reliability

    # Agent settings
    MAX_ITERATIONS: int = int(os.getenv("MAX_ITERATIONS", "5"))
    MAX_SEARCH_RESULTS: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))

    # Memory settings
    CHECKPOINT_DB_PATH: str = os.getenv("CHECKPOINT_DB_PATH", "checkpoints/agent_memory.db")
    MAX_CONVERSATION_HISTORY: int = 20  # Max messages before summarization

    # Report settings
    REPORTS_DIR: str = "reports"

    @classmethod
    def validate(cls) -> list[str]:
        """Validate that required configuration is present. Returns list of errors."""
        errors = []
        if not cls.GEMINI_API_KEY or cls.GEMINI_API_KEY == "your_gemini_api_key_here":
            errors.append("GEMINI_API_KEY is not set. Get one at https://aistudio.google.com/apikey")
        if not cls.TAVILY_API_KEY or cls.TAVILY_API_KEY == "your_tavily_api_key_here":
            errors.append("TAVILY_API_KEY is not set. Get one at https://tavily.com")
        return errors

    @classmethod
    def ensure_dirs(cls):
        """Create necessary directories."""
        os.makedirs(cls.REPORTS_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(cls.CHECKPOINT_DB_PATH), exist_ok=True)
