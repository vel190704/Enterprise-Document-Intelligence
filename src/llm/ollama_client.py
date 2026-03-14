"""
Ollama LLM client module for Enterprise Document Intelligence.

Provides an async HTTP client for the Ollama REST API with support for
both streaming and non-streaming text generation. Includes retry logic
with exponential backoff and connection health checking.
"""

import asyncio
from typing import AsyncGenerator

import httpx

from src.config.settings import get_settings
from src.utils.logger import logger

# Retry configuration
MAX_RETRIES: int = 3
BASE_BACKOFF_SECONDS: float = 1.0


class OllamaClient:
    """
    Async client for the Ollama REST API.

    Wraps httpx.AsyncClient to communicate with a locally running Ollama
    instance. Supports both streaming and non-streaming generation modes
    with automatic retry on transient failures.
    """

    def __init__(self) -> None:
        """
        Initialize the Ollama client with settings from environment.

        Configures the base URL, model name, and HTTP client timeouts.
        """
        settings = get_settings()
        self._base_url: str = settings.OLLAMA_BASE_URL.rstrip("/")
        self._model: str = settings.OLLAMA_MODEL
        self._generate_url: str = f"{self._base_url}/api/generate"
        self._tags_url: str = f"{self._base_url}/api/tags"

        logger.info(
            "OllamaClient initialized | base_url={} model={}",
            self._base_url,
            self._model,
        )

    @property
    def model(self) -> str:
        """
        Return the configured Ollama model name.

        Returns:
            The model name string (e.g., 'mistral').
        """
        return self._model

    async def health_check(self) -> bool:
        """
        Check if the Ollama server is reachable and responding.

        Sends a GET request to the Ollama tags endpoint to verify
        connectivity.

        Returns:
            True if the server responds with HTTP 200, False otherwise.
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(self._tags_url)
                is_healthy = response.status_code == 200

                if is_healthy:
                    logger.debug("Ollama health check passed")
                else:
                    logger.warning(
                        "Ollama health check failed | status_code={}",
                        response.status_code,
                    )

                return is_healthy

        except httpx.ConnectError:
            logger.warning(
                "Ollama is not reachable | url={}", self._base_url
            )
            return False
        except Exception as e:
            logger.warning("Ollama health check error | error={}", str(e))
            return False

    async def generate(self, prompt: str) -> str:
        """
        Generate a non-streaming text response from Ollama.

        Sends the prompt to the configured model and collects the full
        response. Retries up to MAX_RETRIES times with exponential backoff
        on transient failures.

        Args:
            prompt: The input prompt string to send to the LLM.

        Returns:
            The complete generated text response.

        Raises:
            RuntimeError: If all retry attempts fail or Ollama is unreachable.
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        payload: dict = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
        }

        last_error: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    logger.debug(
                        "Sending generate request | model={} attempt={}/{}",
                        self._model,
                        attempt,
                        MAX_RETRIES,
                    )

                    response = await client.post(
                        self._generate_url,
                        json=payload,
                    )
                    response.raise_for_status()

                    data = response.json()
                    answer = data.get("response", "")

                    logger.info(
                        "Generation complete | model={} response_length={}",
                        self._model,
                        len(answer),
                    )

                    return answer

            except httpx.ConnectError as e:
                last_error = e
                logger.error(
                    "Ollama connection failed | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )
            except httpx.HTTPStatusError as e:
                last_error = e
                logger.error(
                    "Ollama returned error status | attempt={}/{} status={} error={}",
                    attempt,
                    MAX_RETRIES,
                    e.response.status_code,
                    str(e),
                )
            except httpx.TimeoutException as e:
                last_error = e
                logger.error(
                    "Ollama request timed out | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )
            except Exception as e:
                last_error = e
                logger.error(
                    "Unexpected error during generation | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )

            # Exponential backoff before next retry
            if attempt < MAX_RETRIES:
                backoff = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.debug("Retrying in {} seconds...", backoff)
                await asyncio.sleep(backoff)

        raise RuntimeError(
            f"Ollama generation failed after {MAX_RETRIES} attempts. "
            f"Ensure Ollama is running at {self._base_url} with model "
            f"'{self._model}' available. Last error: {last_error}"
        )

    async def generate_stream(self, prompt: str) -> AsyncGenerator[str, None]:
        """
        Generate a streaming text response from Ollama.

        Sends the prompt with stream=True and yields text tokens as they
        arrive. Retries the initial connection up to MAX_RETRIES times
        with exponential backoff.

        Args:
            prompt: The input prompt string to send to the LLM.

        Yields:
            Individual text tokens as they are generated by the model.

        Raises:
            RuntimeError: If all retry attempts fail or Ollama is unreachable.
        """
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        payload: dict = {
            "model": self._model,
            "prompt": prompt,
            "stream": True,
        }

        last_error: Exception | None = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                async with httpx.AsyncClient(timeout=120.0) as client:
                    logger.debug(
                        "Sending streaming request | model={} attempt={}/{}",
                        self._model,
                        attempt,
                        MAX_RETRIES,
                    )

                    async with client.stream(
                        "POST",
                        self._generate_url,
                        json=payload,
                    ) as response:
                        response.raise_for_status()

                        async for line in response.aiter_lines():
                            if not line.strip():
                                continue

                            import json
                            try:
                                data = json.loads(line)
                            except json.JSONDecodeError:
                                logger.warning(
                                    "Failed to parse streaming chunk | line={}",
                                    line[:100],
                                )
                                continue

                            token = data.get("response", "")
                            if token:
                                yield token

                            # Check if generation is complete
                            if data.get("done", False):
                                logger.info(
                                    "Streaming generation complete | model={}",
                                    self._model,
                                )
                                return

                    # If we reach here without error, streaming completed
                    return

            except httpx.ConnectError as e:
                last_error = e
                logger.error(
                    "Ollama connection failed (stream) | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )
            except httpx.HTTPStatusError as e:
                last_error = e
                logger.error(
                    "Ollama returned error status (stream) | attempt={}/{} status={} error={}",
                    attempt,
                    MAX_RETRIES,
                    e.response.status_code,
                    str(e),
                )
            except httpx.TimeoutException as e:
                last_error = e
                logger.error(
                    "Ollama request timed out (stream) | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )
            except Exception as e:
                last_error = e
                logger.error(
                    "Unexpected error during streaming | attempt={}/{} error={}",
                    attempt,
                    MAX_RETRIES,
                    str(e),
                )

            # Exponential backoff before next retry
            if attempt < MAX_RETRIES:
                backoff = BASE_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.debug("Retrying stream in {} seconds...", backoff)
                await asyncio.sleep(backoff)

        raise RuntimeError(
            f"Ollama streaming failed after {MAX_RETRIES} attempts. "
            f"Ensure Ollama is running at {self._base_url} with model "
            f"'{self._model}' available. Last error: {last_error}"
        )


def get_ollama_client() -> OllamaClient:
    """
    Create a new OllamaClient instance.

    Factory function providing a clean interface for obtaining
    the Ollama client throughout the application.

    Returns:
        A new OllamaClient instance configured from environment settings.
    """
    return OllamaClient()
