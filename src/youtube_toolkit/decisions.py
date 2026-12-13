"""Convert questions and file inputs to TypeSafe System One requests and keep the answers in request order.

Vercel AI Gateway and OpenRouter both accept images in the System One format, so DECISION_BASE_URL alone picks the host. Vercel's native /v1/evaluate endpoint is not used because it accepts image assets but silently ignores them.
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Annotated

from pydantic import AliasPath, BaseModel, Field, TypeAdapter, ValidationError
from typesafe_sdk import (
    Answer,
    Asset,
    Box,
    Choice,
    Content,
    ContentValue,
    JSONContent,
    JSONValue,
    Noul,
    Question,
    RetryPolicy,
    Score,
    SystemOneResponse,
    TypeSafeClient,
    TypeSafeError,
    Usage,
)

from .config import DecisionConfig
from .execution import collect_concurrently, redact_api_key

# A decision model answers in one forward pass within a few seconds, so a request still unanswered by then has stalled at the provider and its retry goes through.
REQUEST_TIMEOUT_SECONDS = 20
# A larger fan-out can exhaust the shared rate window, leaving a long run waiting on 429 retries.
MAX_WORKERS = 64
MAX_RETRIES = 4
# Overload comes in spells, partly from the fan-out itself, so requests still failing get one more round once the first has ended, a few at a time.
RETRY_WORKERS = 4
# TypeSafe's opt-in for image assets; Vercel AI Gateway rejects image requests without it, and the SDK never sends it.
IMAGES_HEADER = {"TypeSafe-Danger-Zone-Images": "true"}
# Only directory expansion uses file extensions. The upload format comes from the bytes.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
IMAGE_KEY = "image"
IMAGE_SIGNATURES = {b"\xff\xd8\xff": "jpg", b"\x89PNG\r\n\x1a\n": "png"}
QUESTION = TypeAdapter(
    Annotated[Noul | Choice | Score | Box, Field(discriminator="type")]
)


class DecisionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Token counts, cost, and provider time are None when the host does not report them."""

    answers: dict[str, Answer]
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    # The gateway's calls to model providers, summed over its attempts; the trip to the gateway and its own work are left out.
    provider_seconds: float | None


def parse_questions(text: str, source: str) -> dict[str, Question]:
    """Parse a JSON object naming each question in the SDK's dictionary form, such as `{"type": "noul", "instructions": "..."}`. ValueError identifies the first question the SDK rejects."""
    try:
        named = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{source} is not JSON: {error}") from error
    if not isinstance(named, dict) or not named:
        raise ValueError(
            f'{source} must be a JSON object naming each question, such as {{"NAME": {{"type": "noul", "instructions": "..."}}}}'
        )
    questions: dict[str, Question] = {}
    for name, question in named.items():
        try:
            questions[name] = QUESTION.validate_python(question)
        except ValidationError as error:
            problems = "; ".join(
                ": ".join(
                    filter(None, [".".join(map(str, problem["loc"])), problem["msg"]])
                )
                for problem in error.errors()
            )
            raise ValueError(f"{source} question {name!r}: {problems}") from error
    return questions


def read_requests(paths: Iterable[Path]) -> list[Content]:
    """Expand JSON lists and image folders in argument order, sorting each folder by filename."""
    requests: list[Content] = []
    for ref in paths:
        if ref.suffix.lower() == ".json":
            requests += parse_requests(ref.read_text(encoding="utf-8"), str(ref))
        else:
            requests += [[Asset(image.absolute())] for image in _images(ref)]
    return requests


def _images(ref: Path) -> list[Path]:
    if ref.is_dir():
        found = sorted(
            path for path in ref.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not found:
            raise ValueError(f"{ref} holds no JPEG or PNG images")
        return found
    if not ref.is_file():
        raise ValueError(f"{ref} is neither a file nor a folder")
    return [ref]


def parse_requests(text: str, source: str) -> list[Content]:
    """Parse a nonempty list of request states. An object containing only `{"image": PATH}` refers to a file whose bytes are read at send time.

    An invalid request or missing image raises ValueError with its source.
    """

    def image(
        value: dict[str, JSONValue | None],
    ) -> Mapping[str, JSONValue | None] | Asset:
        if value.keys() != {IMAGE_KEY} or not isinstance(name := value[IMAGE_KEY], str):
            return value
        if not (file := Path(name)).is_file():
            raise ValueError(f"{source} names {name}, which is not a file")
        return Asset(file.absolute())

    try:
        listed = json.loads(text, object_hook=image)
    except json.JSONDecodeError as error:
        raise ValueError(f"{source} is not JSON: {error}") from error
    if not isinstance(listed, list) or not listed:
        raise ValueError(
            f'{source} must be a JSON list of requests, such as [["TEXT", {{"{IMAGE_KEY}": "PATH"}}]]'
        )
    for number, request in enumerate(listed, 1):
        if request is None or isinstance(request, int | float):
            raise ValueError(
                f"{source} request {number} must be text, a JSON object, or a list"
            )
    return listed


def request_json(request: Content) -> JSONContent:
    """Restore file references in the form accepted by parse_requests."""
    return _swap_images(request, lambda image: {IMAGE_KEY: str(image.data)})


def answer_record(
    request: Content, row: DecisionResult | DecisionError
) -> dict[str, object]:
    """Include the input even for failed requests so saved rows remain identifiable."""
    source = request_json(request)
    if isinstance(row, DecisionError):
        return {"input": source, "error": str(row)}
    return {
        "input": source,
        "answers": {
            name: answer.model_dump(mode="json") for name, answer in row.answers.items()
        },
        "cost_usd": row.cost_usd,
    }


def decide(
    config: DecisionConfig,
    *,
    questions: Mapping[str, Question],
    requests: Sequence[Content],
) -> list[DecisionResult | DecisionError]:
    """Return one result or DecisionError per request in input order.

    Use Asset objects for images. A reference embedded in text alone does not upload the image.
    OpenRouter rejects multipart uploads, so images travel as base64 in the request body.
    A mixed batch retries its failed requests once after the SDK retries. An entirely failed batch stops immediately.
    """
    with TypeSafeClient(
        api_key=config.api_key,
        model=config.model,
        base_url=config.base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        headers=IMAGES_HEADER,
        # The SDK's default 30-second retry budget leaves at most one retry after an attempt that timed out.
        retry=RetryPolicy(max_retries=MAX_RETRIES, timeout=None),
        # The SDK compresses bodies with zstd on Python 3.14+, which OpenRouter does not document accepting.
        compression=False,
    ) as client:

        def ask(request: Content) -> DecisionResult:
            assets: dict[str, dict[str, str]] = {}

            def reference(image: Asset) -> str:
                assets[str(image)] = _base64_asset(image)
                return str(image)

            state = _swap_images(request, reference)
            try:
                reply = client.system_one(
                    state,
                    questions,
                    extra_body={"assets": assets} if assets else None,
                    response_model=_Reply,
                )
            except TypeSafeError as error:
                raise DecisionError(
                    f"{config.host} decision request failed: {redact_api_key(error, config.api_key)}"
                ) from error
            return reply.result()

        jobs = dict(enumerate(requests))
        completed, failures = collect_concurrently(jobs, ask, max_workers=MAX_WORKERS)
        if completed and failures:
            retried, failures = collect_concurrently(
                {index: jobs[index] for index in failures},
                ask,
                max_workers=RETRY_WORKERS,
            )
            completed |= retried
    rows: list[DecisionResult | DecisionError] = []
    for index in range(len(requests)):
        if index in completed:
            rows.append(completed[index])
            continue
        error = failures[index]
        if not isinstance(error, DecisionError):
            raise error
        rows.append(error)
    return rows


def _swap_images(content: Content, swap: Callable[[Asset], JSONContent]) -> JSONContent:
    if isinstance(content, Asset):
        return swap(content)
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return {key: _swap_value(value, swap) for key, value in content.items()}
    return [_swap_value(item, swap) for item in content]


def _swap_value(
    value: ContentValue | None, swap: Callable[[Asset], JSONContent]
) -> JSONValue | None:
    if value is None or isinstance(value, int | float):
        return value
    return _swap_images(value, swap)


def _base64_asset(image: Asset) -> dict[str, str]:
    source = image.data
    if isinstance(source, os.PathLike):
        name, data = os.fspath(source), Path(source).read_bytes()
    else:
        name, data = "an image", bytes(source)
    for signature, image_format in IMAGE_SIGNATURES.items():
        if data.startswith(signature):
            return {
                "type": "image",
                "format": image_format,
                "data_base64": base64.b64encode(data).decode("ascii"),
            }
    raise DecisionError(f"{name} is not a JPEG or PNG image")


class _VercelProviderAttempt(BaseModel):
    startTime: float
    endTime: float


class _VercelModelAttempt(BaseModel):
    providerAttempts: list[_VercelProviderAttempt]


class _VercelRouting(BaseModel):
    modelAttempts: list[_VercelModelAttempt]


class _VercelGateway(BaseModel):
    """Unlike the SDK's strict models, this accepts the decimal string Vercel sends as cost."""

    cost: float
    routing: _VercelRouting

    @property
    def provider_seconds(self) -> float:
        return (
            sum(
                attempt.endTime - attempt.startTime
                for model in self.routing.modelAttempts
                for attempt in model.providerAttempts
            )
            / 1000
        )


class _Usage(Usage):
    cost: float | None = None


class _Reply(SystemOneResponse):
    """Vercel reports cost and provider time in its gateway metadata. OpenRouter adds cost to usage."""

    usage: _Usage
    vercel: _VercelGateway | None = Field(
        None, validation_alias=AliasPath("provider_metadata", "gateway")
    )

    def result(self) -> DecisionResult:
        vercel = self.vercel
        return DecisionResult(
            self.answers,
            self.usage.input_tokens,
            self.usage.output_tokens,
            self.usage.cost if vercel is None else vercel.cost,
            None if vercel is None else vercel.provider_seconds,
        )
