"""Abstract Base Class and exceptions for modular local LLM providers."""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional


class LLMProviderError(Exception):
    """Base exception for all LLM provider failures."""
    pass


class LLMConnectionError(LLMProviderError):
    """Raised when the LLM service cannot be reached (e.g. Ollama daemon down)."""
    pass


class LLMTimeoutError(LLMProviderError):
    """Raised when an inference or connection request times out."""
    pass


class LLMModelNotFoundError(LLMProviderError):
    """Raised when the requested model is not downloaded or accessible."""
    pass


class LLMResponseParseError(LLMProviderError):
    """Raised when model output fails to parse into valid JSON or match schema."""
    pass


class BaseLLMProvider(ABC):
    """Abstract interface for local language models."""

    @abstractmethod
    def health_check(self) -> Dict[str, Any]:
        """Perform a liveness and readiness probe on the LLM backend."""
        pass

    @abstractmethod
    def list_available_models(self) -> List[str]:
        """Return list of model identifiers available locally."""
        pass

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        """Generate structured JSON output according to a schema."""
        pass

    @abstractmethod
    def model_metadata(self) -> Dict[str, Any]:
        """Return provider and active model metadata."""
        pass
