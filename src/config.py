"""Central configuration module for ResearchGraph AI.
Loads settings from environment variables or .env file with sensible defaults and validation.
"""

import os
from typing import Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# Load environment variables from .env if present
load_dotenv()


class AppConfig(BaseModel):
    """Configuration settings for database, LLM, and application services."""

    # Neo4j Settings
    neo4j_uri: str = Field(
        default_factory=lambda: os.getenv("NEO4J_URI", "neo4j+s://your-instance.databases.neo4j.io")
    )
    neo4j_username: str = Field(
        default_factory=lambda: os.getenv("NEO4J_USERNAME", "neo4j")
    )
    neo4j_password: str = Field(
        default_factory=lambda: os.getenv("NEO4J_PASSWORD", "")
    )
    neo4j_database: str = Field(
        default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j")
    )

    # Gemini LLM Settings
    gemini_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    )

    # Fallback / Execution mode
    use_mock_fallback: bool = Field(
        default_factory=lambda: os.getenv("USE_MOCK_FALLBACK", "false").lower() in ("true", "1", "yes")
    )

    # Local Ollama LLM Settings
    ollama_base_url: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    )
    ollama_model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:4b")
    )
    ollama_connect_timeout: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "5.0"))
    )
    ollama_inference_timeout: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_INFERENCE_TIMEOUT", "45.0"))
    )
    ollama_temperature: float = Field(
        default_factory=lambda: float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
    )
    answer_engine: str = Field(
        default_factory=lambda: os.getenv("ANSWER_ENGINE", "deterministic")
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )

    @property
    def has_neo4j_credentials(self) -> bool:
        """Check if real Neo4j credentials are provided."""
        return bool(
            self.neo4j_uri
            and "your-instance" not in self.neo4j_uri
            and self.neo4j_password
            and self.neo4j_password != "your_neo4j_password_here"
        )

    @property
    def has_gemini_credentials(self) -> bool:
        """Check if a real Gemini API key is configured."""
        return bool(
            self.gemini_api_key
            and self.gemini_api_key != "your_gemini_api_key_here"
            and len(self.gemini_api_key) > 8
        )


_config: Optional[AppConfig] = None


def get_config(reload: bool = False) -> AppConfig:
    """Return the global configuration instance, optionally reloading from environment."""
    global _config
    if _config is None or reload:
        load_dotenv(override=True)
        _config = AppConfig()
    return _config
