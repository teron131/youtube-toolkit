"""A chat model on any OpenAI-compatible Chat Completions API, set up by the LLM_* settings."""

from __future__ import annotations

from typing import overload

from openai import AsyncOpenAI, OpenAI, OpenAIError, omit
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessageParam,
    ParsedChatCompletion,
)
from openai.types.shared import ReasoningEffort
from pydantic import BaseModel, ValidationError

from .config import LLMConfig
from .execution import redact_api_key

REQUEST_TIMEOUT_SECONDS = 120


class CutReplyError(RuntimeError):
    pass


class ChatModel:
    """Unset generation options use the host defaults. Sync calls can share a pool across threads, while async calls must share the event loop the pool first used."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        reasoning_effort: ReasoningEffort = None,
        temperature: float | None = None,
    ) -> None:
        self._config = config
        self._reasoning_effort = omit if reasoning_effort is None else reasoning_effort
        self._temperature = omit if temperature is None else temperature
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=3,
        )
        self._async_client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=3,
        )

    @overload
    def invoke(self, system: str, user: str) -> str: ...
    @overload
    def invoke[Reply: BaseModel](
        self, system: str, user: str, *, schema: type[Reply]
    ) -> Reply: ...
    def invoke(
        self,
        system: str,
        user: str,
        *,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        """A text reply can be empty. A length or content filter cutoff raises CutReplyError.

        With `schema`, the reply must parse as that model. Request and structured reply failures raise RuntimeError.
        """
        messages = _messages(system, user)
        try:
            if schema is not None:
                return _parsed(
                    self._client.chat.completions.parse(
                        model=self._config.model,
                        messages=messages,
                        reasoning_effort=self._reasoning_effort,
                        temperature=self._temperature,
                        response_format=schema,
                    )
                )
            response = self._client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                reasoning_effort=self._reasoning_effort,
                temperature=self._temperature,
            )
        except (OpenAIError, ValidationError) as error:
            raise self._request_error(error) from error
        return _reply(response)

    @overload
    async def ainvoke(self, system: str, user: str) -> str: ...
    @overload
    async def ainvoke[Reply: BaseModel](
        self, system: str, user: str, *, schema: type[Reply]
    ) -> Reply: ...
    async def ainvoke(
        self,
        system: str,
        user: str,
        *,
        schema: type[BaseModel] | None = None,
    ) -> str | BaseModel:
        """`invoke` on the async client."""
        messages = _messages(system, user)
        try:
            if schema is not None:
                return _parsed(
                    await self._async_client.chat.completions.parse(
                        model=self._config.model,
                        messages=messages,
                        reasoning_effort=self._reasoning_effort,
                        temperature=self._temperature,
                        response_format=schema,
                    )
                )
            response = await self._async_client.chat.completions.create(
                model=self._config.model,
                messages=messages,
                reasoning_effort=self._reasoning_effort,
                temperature=self._temperature,
            )
        except (OpenAIError, ValidationError) as error:
            raise self._request_error(error) from error
        return _reply(response)

    def _request_error(self, error: Exception) -> RuntimeError:
        reason = redact_api_key(error, self._config.api_key)
        return RuntimeError(f"{self._config.host} chat request failed: {reason}")


def _messages(system: str, user: str) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _reply(response: ChatCompletion) -> str:
    if not response.choices:
        return ""
    choice = response.choices[0]
    if choice.finish_reason in ("length", "content_filter"):
        raise CutReplyError(
            f"The model's reply was cut before its end ({choice.finish_reason})"
        )
    return choice.message.content or ""


def _parsed[Reply: BaseModel](response: ParsedChatCompletion[Reply]) -> Reply:
    parsed = response.choices[0].message.parsed if response.choices else None
    if parsed is None:
        raise RuntimeError("The model refused or sent no reply that fits the schema")
    return parsed
