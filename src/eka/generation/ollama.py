"""
Ollama LLM provider.

Calls a locally-running Ollama instance via its REST API.
Ollama exposes an OpenAI-compatible interface at http://localhost:11434.

Why Ollama for development?
  - Completely free and runs on a laptop CPU
  - No API key required
  - llama3.2:3b is fast enough (~5-20s per query on CPU)
  - Same interface as OpenAI — swapping to Bedrock in M6 is trivial

Why httpx instead of the openai SDK?
  - httpx is already installed (FastAPI test dependency)
  - Zero new dependencies
  - The Ollama API is simple enough that a direct POST is cleaner

Interview talking point:
    "I call Ollama directly with httpx rather than adding the openai SDK.
    The openai SDK would add a dependency for a 3-line HTTP call. If we
    switch to Bedrock in M6, we swap the whole provider class anyway —
    the SDK choice doesn't matter at the interface level."
"""

import json
import logging

import httpx

from eka.generation.base import LLMProvider

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """
    Raised when the LLM provider is unreachable or returns an error.

    Route handlers catch this and return HTTP 500 with a clean message.
    Using a custom exception type instead of letting httpx exceptions
    bubble up keeps the API contract predictable.
    """


class OllamaProvider(LLMProvider):
    """
    LLM provider backed by a local Ollama instance.

    Args:
        model:    Ollama model name (e.g. 'llama3.2:3b'). Must be pulled
                  before use: `ollama pull llama3.2:3b`.
        base_url: Ollama server URL. Default: http://localhost:11434
        timeout:  Request timeout in seconds. Ollama on CPU can be slow
                  for longer prompts — 120s is a safe default.
    """

    _GENERATE_ENDPOINT = "/api/generate"

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        timeout: int = 120,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def generate(self, prompt: str) -> str:
        """
        Send a prompt to Ollama and return the generated text.

        Ollama streams responses by default; we request a non-streaming
        response (`stream: false`) and parse the single JSON object returned.

        Args:
            prompt: The fully-constructed RAG prompt.

        Returns:
            The model's response text.

        Raises:
            LLMError: If Ollama is unreachable, times out, or returns
                      a non-200 HTTP status.
        """
        url = f"{self._base_url}{self._GENERATE_ENDPOINT}"
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,  # single JSON response, not a stream
        }

        logger.debug("Calling Ollama model '%s' at %s", self._model, url)

        try:
            response = httpx.post(
                url,
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMError(
                f"Could not connect to Ollama at '{self._base_url}'. "
                "Is Ollama running? Try: ollama serve"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMError(
                f"Ollama request timed out after {self._timeout}s. "
                "Try a smaller model or increase LLM_TIMEOUT in your .env."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Ollama returned HTTP {exc.response.status_code}: " f"{exc.response.text[:200]}"
            ) from exc

        try:
            data = response.json()
            text: str = data.get("response", "")
        except (json.JSONDecodeError, KeyError) as exc:
            raise LLMError(f"Unexpected Ollama response format: {response.text[:200]}") from exc

        logger.debug(
            "Ollama '%s' response: %d chars",
            self._model,
            len(text),
        )
        return text
