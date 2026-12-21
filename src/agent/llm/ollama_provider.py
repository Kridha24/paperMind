"""Modular Local Ollama LLM Provider for ResearchGraph AI.
Communicates with the local Ollama instance via its HTTP API.
Features:
- Health check and liveness probes
- Concurrency limiting via threading semaphore
- Configurable connection and inference timeouts
- Bounded retries for transient connection drops
- Strict JSON schema enforcement
- Robust error classification
- Zero logging of sensitive document text or secrets
"""

import json
import logging
import re
import threading
import time
from typing import Dict, Any, List, Optional
import requests

from src.agent.llm.base import (
    BaseLLMProvider,
    LLMConnectionError,
    LLMTimeoutError,
    LLMModelNotFoundError,
    LLMResponseParseError,
    LLMProviderError,
)
from src.config import get_config

logger = logging.getLogger(__name__)


class OllamaProvider(BaseLLMProvider):
    """Local Ollama client utilizing supported REST endpoints (/api/tags, /api/generate, /api/chat)."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        connect_timeout: Optional[float] = None,
        inference_timeout: Optional[float] = None,
        temperature: Optional[float] = None,
        max_concurrent: int = 1,
    ):
        config = get_config()
        self.base_url = (base_url or config.ollama_base_url).rstrip("/")
        self.model = model or config.ollama_model
        self.connect_timeout = connect_timeout or config.ollama_connect_timeout
        self.inference_timeout = inference_timeout or config.ollama_inference_timeout
        self.default_temperature = temperature if temperature is not None else config.ollama_temperature

        self._session = requests.Session()
        # Concurrency limiter to protect unified Mac GPU/CPU memory
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._cached_health: Optional[Dict[str, Any]] = None
        self._last_health_check = 0.0

    def health_check(self, max_age_seconds: float = 10.0) -> Dict[str, Any]:
        """Perform a readiness and availability check against the Ollama daemon."""
        now = time.time()
        if self._cached_health and (now - self._last_health_check) < max_age_seconds:
            return self._cached_health

        t0 = time.perf_counter()
        url = f"{self.base_url}/api/tags"
        try:
            resp = self._session.get(url, timeout=(self.connect_timeout, 5.0))
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code == 200:
                data = resp.json()
                models = [m.get("name") for m in data.get("models", [])]
                model_installed = any(
                    self.model == m or self.model == m.split(":")[0] or m.startswith(self.model)
                    for m in models
                )
                health = {
                    "connected": True,
                    "status": "ready" if model_installed else "model_missing",
                    "base_url": self.base_url,
                    "target_model": self.model,
                    "model_installed": model_installed,
                    "available_models": models,
                    "latency_ms": round(latency_ms, 2),
                    "error": None if model_installed else f"Model '{self.model}' not found in local Ollama repository.",
                }
            else:
                health = {
                    "connected": False,
                    "status": "error",
                    "base_url": self.base_url,
                    "target_model": self.model,
                    "model_installed": False,
                    "available_models": [],
                    "latency_ms": round(latency_ms, 2),
                    "error": f"Ollama HTTP {resp.status_code}: {resp.text[:100]}",
                }
        except requests.exceptions.Timeout:
            health = {
                "connected": False,
                "status": "timeout",
                "base_url": self.base_url,
                "target_model": self.model,
                "model_installed": False,
                "available_models": [],
                "latency_ms": -1.0,
                "error": f"Connection timed out after {self.connect_timeout}s.",
            }
        except requests.exceptions.ConnectionError as e:
            health = {
                "connected": False,
                "status": "disconnected",
                "base_url": self.base_url,
                "target_model": self.model,
                "model_installed": False,
                "available_models": [],
                "latency_ms": -1.0,
                "error": f"Cannot connect to local Ollama daemon at {self.base_url}. Ensure 'ollama serve' is active.",
            }
        except Exception as e:
            health = {
                "connected": False,
                "status": "error",
                "base_url": self.base_url,
                "target_model": self.model,
                "model_installed": False,
                "available_models": [],
                "latency_ms": -1.0,
                "error": str(e),
            }

        self._cached_health = health
        self._last_health_check = now
        return health

    def list_available_models(self) -> List[str]:
        """Query Ollama API and return installed model identifiers."""
        url = f"{self.base_url}/api/tags"
        try:
            resp = self._session.get(url, timeout=(self.connect_timeout, 5.0))
            if resp.status_code == 200:
                data = resp.json()
                return [m.get("name") for m in data.get("models", [])]
            return []
        except Exception as e:
            logger.warning("Failed to list Ollama models: %s", str(e))
            return []

    def model_metadata(self) -> Dict[str, Any]:
        """Return provider and model parameters."""
        health = self.health_check()
        return {
            "provider": "ollama",
            "model_name": self.model,
            "base_url": self.base_url,
            "connected": health.get("connected", False),
            "status": health.get("status", "unknown"),
            "temperature": self.default_temperature,
            "connect_timeout": self.connect_timeout,
            "inference_timeout": self.inference_timeout,
        }

    def generate_structured(
        self,
        prompt: str,
        schema: Optional[Dict[str, Any]] = None,
        system_prompt: Optional[str] = None,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Generate verified structured JSON from Ollama.
        Supports raw chat prompt construction to prevent unneeded reasoning chain loops.
        """
        temp = temperature if temperature is not None else self.default_temperature
        sys_p = system_prompt or (
            "You are ResearchGraph AI. Answer questions using only the provided research evidence passages.\n"
            "Output strictly valid JSON matching the provided schema."
        )

        # Format prompt with ChatML tokens for instruct models
        full_prompt = (
            f"<|im_start|>system\n{sys_p}<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

        payload: Dict[str, Any] = {
            "model": self.model,
            "prompt": full_prompt,
            "raw": True,
            "stream": False,
            "options": {
                "temperature": temp,
                "num_predict": max_tokens,
                "stop": ["<|im_end|>", "<|endoftext|>"],
            },
        }

        if schema:
            payload["format"] = schema
        else:
            payload["format"] = "json"

        # Concurrency acquisition
        acquired = self._semaphore.acquire(timeout=self.inference_timeout)
        if not acquired:
            raise LLMTimeoutError(f"Concurrency queue full: timed out waiting for local inference slot.")

        try:
            return self._execute_inference_with_retry(payload)
        finally:
            self._semaphore.release()

    def _execute_inference_with_retry(self, payload: Dict[str, Any], max_retries: int = 1) -> Dict[str, Any]:
        """Execute request with bounded retries for transient errors."""
        url = f"{self.base_url}/api/generate"
        last_error = None

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._session.post(
                    url,
                    json=payload,
                    timeout=(self.connect_timeout, self.inference_timeout),
                )
                duration_ms = (time.perf_counter() - t0) * 1000.0

                if resp.status_code == 404:
                    raise LLMModelNotFoundError(f"Model '{self.model}' is not loaded or does not exist in Ollama.")
                if resp.status_code != 200:
                    raise LLMProviderError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")

                data = resp.json()
                raw_response = data.get("response", "").strip()

                # Clean potential reasoning or markdown wrappers
                cleaned = self._clean_json_output(raw_response)
                try:
                    parsed_json = json.loads(cleaned)
                except json.JSONDecodeError as jde:
                    logger.warning("Failed to decode JSON from Ollama response: %s", str(jde))
                    raise LLMResponseParseError(f"Model output is not valid JSON: {cleaned[:200]}") from jde

                return {
                    "parsed": parsed_json,
                    "raw_text": raw_response,
                    "model": data.get("model", self.model),
                    "duration_ms": round(duration_ms, 2),
                    "prompt_eval_count": data.get("prompt_eval_count", 0),
                    "eval_count": data.get("eval_count", 0),
                }

            except (requests.exceptions.ConnectionError, requests.exceptions.ConnectTimeout) as ce:
                last_error = LLMConnectionError(f"Connection failed to Ollama at {self.base_url}: {str(ce)}")
                if attempt < max_retries:
                    time.sleep(1.0)
                    continue
                raise last_error from ce

            except requests.exceptions.ReadTimeout as re_err:
                last_error = LLMTimeoutError(f"Ollama inference timed out after {self.inference_timeout}s.")
                raise last_error from re_err

        raise last_error or LLMProviderError("Unknown inference error.")

    def _clean_json_output(self, text: str) -> str:
        """Strip markdown codeblocks or unexpected think tokens from response."""
        text = text.strip()
        # Remove think tags if any leaked
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        # Remove markdown ```json ... ``` wrapper
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()


_ollama_provider: Optional[OllamaProvider] = None


def get_ollama_provider(reload: bool = False) -> OllamaProvider:
    """Return singleton Ollama provider instance."""
    global _ollama_provider
    if _ollama_provider is None or reload:
        _ollama_provider = OllamaProvider()
    return _ollama_provider
