"""Send OpenAI-compatible text embedding requests through one connection pool, retaining per-item failures for batches."""

from __future__ import annotations

from typing import Self, overload

from ..config import EmbeddingConfig, embedding_concurrency, embedding_config
from ..execution import collect_concurrently, redact_api_key
from .results import EmbeddingError


class EmbeddingClient:
    """Use as a context manager to close the shared connection pool after the last batch."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        from openai import OpenAI

        try:
            self._config = config or embedding_config()
        except ValueError as error:
            raise EmbeddingError(str(error)) from error
        self._client = OpenAI(
            api_key=self._config.api_key,
            base_url=self._config.base_url,
            timeout=60,
            max_retries=2,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self._client.close()

    @overload
    def embed(self, text: str) -> list[float]: ...

    @overload
    def embed(
        self, text: list[str]
    ) -> tuple[dict[str, list[float]], dict[str, str]]: ...

    def embed(
        self, text: str | list[str]
    ) -> list[float] | tuple[dict[str, list[float]], dict[str, str]]:
        """A list never raises for individual texts: each distinct text is requested once, and failures come back as messages beside the successful vectors."""
        if isinstance(text, list):
            if not text:
                return {}, {}
            jobs = {item: item for item in text}
            vectors, failures = collect_concurrently(
                jobs, self.embed, max_workers=embedding_concurrency(len(jobs))
            )
            return (
                {item: vectors[item] for item in jobs if item in vectors},
                {item: str(failures[item]) for item in jobs if item in failures},
            )

        from openai import APIError

        try:
            response = self._client.embeddings.create(
                model=self._config.model,
                input=text,
                dimensions=self._config.dimensions,
                encoding_format="float",
            )
            values = response.data[0].embedding if response.data else None
            if not isinstance(values, list):
                raise EmbeddingError("Embedding response did not include values")
            if not values:
                raise EmbeddingError("Embedding request returned an empty vector")
            return [float(value) for value in values]
        except (APIError, ValueError) as error:
            raise EmbeddingError(redact_api_key(error, self._config.api_key)) from error
