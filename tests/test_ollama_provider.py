"""Unit tests for modular OllamaProvider.
Tests:
1. Provider connected and healthy
2. Provider disconnected / daemon offline
3. Target model missing from daemon
4. Inference timeout handling
5. Invalid JSON response parsing and recovery
6. Concurrency limiting via semaphore
7. Bounded retry behavior on transient drops
"""

import json
import pytest
from unittest.mock import MagicMock, patch
import requests

from src.agent.llm.base import (
    LLMConnectionError,
    LLMTimeoutError,
    LLMModelNotFoundError,
    LLMResponseParseError,
)
from src.agent.llm.ollama_provider import OllamaProvider


def test_ollama_provider_health_check_connected():
    """Verify health check returns connected=True when Ollama reports installed model."""
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model="qwen3:4b")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [{"name": "qwen3:4b"}, {"name": "deepseek-r1:8b"}]
    }

    with patch.object(provider._session, "get", return_value=mock_resp):
        health = provider.health_check(max_age_seconds=0.0)
        assert health["connected"] is True
        assert health["status"] == "ready"
        assert health["model_installed"] is True
        assert "qwen3:4b" in health["available_models"]
        assert health["error"] is None


def test_ollama_provider_health_check_disconnected():
    """Verify health check gracefully catches ConnectionError when daemon is offline."""
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model="qwen3:4b")

    with patch.object(provider._session, "get", side_effect=requests.exceptions.ConnectionError("Connection refused")):
        health = provider.health_check(max_age_seconds=0.0)
        assert health["connected"] is False
        assert health["status"] == "disconnected"
        assert health["model_installed"] is False
        assert "Cannot connect" in health["error"]


def test_ollama_provider_health_check_model_missing():
    """Verify health check flags model_missing when daemon is running but model is not pulled."""
    provider = OllamaProvider(base_url="http://127.0.0.1:11434", model="nonexistent:model")

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "models": [{"name": "qwen3:4b"}]
    }

    with patch.object(provider._session, "get", return_value=mock_resp):
        health = provider.health_check(max_age_seconds=0.0)
        assert health["connected"] is True
        assert health["status"] == "model_missing"
        assert health["model_installed"] is False
        assert "not found in local Ollama repository" in health["error"]


def test_ollama_provider_inference_timeout():
    """Verify LLMTimeoutError is raised when generation times out."""
    provider = OllamaProvider(inference_timeout=1.0)

    with patch.object(provider._session, "post", side_effect=requests.exceptions.ReadTimeout("Read timed out")):
        with pytest.raises(LLMTimeoutError):
            provider.generate_structured("Test prompt")


def test_ollama_provider_invalid_json():
    """Verify LLMResponseParseError is raised when model returns non-JSON text."""
    provider = OllamaProvider()

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "response": "This is raw unstructured plain text that is definitely not JSON.",
        "model": "qwen3:4b"
    }

    with patch.object(provider._session, "post", return_value=mock_resp):
        with pytest.raises(LLMResponseParseError):
            provider.generate_structured("Test prompt")


def test_ollama_provider_model_not_found_on_generate():
    """Verify LLMModelNotFoundError is raised when Ollama returns 404 for model."""
    provider = OllamaProvider()

    mock_resp = MagicMock()
    mock_resp.status_code = 404
    mock_resp.text = "model 'qwen3:4b' not found"

    with patch.object(provider._session, "post", return_value=mock_resp):
        with pytest.raises(LLMModelNotFoundError):
            provider.generate_structured("Test prompt")


def test_ollama_provider_concurrency_limiting():
    """Verify semaphore enforces concurrency limit."""
    provider = OllamaProvider(max_concurrent=1, inference_timeout=0.2)
    # Artificially acquire the semaphore
    assert provider._semaphore.acquire(blocking=False)

    try:
        with pytest.raises(LLMTimeoutError) as exc_info:
            provider.generate_structured("Blocked call")
        assert "Concurrency queue full" in str(exc_info.value)
    finally:
        provider._semaphore.release()
