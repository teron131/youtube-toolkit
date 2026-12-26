"""List the languages of a video's YouTube captions, pick a track, and turn it into a timed transcript document without SponsorBlock segments.

Language preference and the speech-to-text fallback belong to the transcript workflow that calls this adapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
import html
import json
import re
import urllib.error
from urllib.parse import urlparse
import urllib.request

from ..execution import retry_transient
from ..schemas import (
    TranscriptDocument,
    TranscriptSegment,
    TranscriptSource,
    VideoMetadata,
)

CAPTION_HOST = "youtube.com"
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
CAPTION_REQUEST_ATTEMPTS = 3
CAPTION_RETRY_BACKOFF_SECONDS = 1.0
# YouTube auto-captions English almost always and Chinese rarely, and yt-dlp only reports a spoken language from auto captions, so a video with none is taken to be Chinese.
UNCAPTIONED_LANGUAGE = "zh"
CHINESE_LANGUAGES = frozenset({"zh", "yue"})
CHINESE_NAMES = frozenset({"chinese", "cantonese", "mandarin"})
# YouTube lists the spoken track twice, as `en` and `en-orig`.
ORIGINAL_MARK = "-orig"

type CaptionCandidate = tuple[TranscriptSource, str, list[dict]]


class Closeness(IntEnum):
    """How well a track fits the language asked for. `zh` is SAME as `zh`, has `zh-Hant` as a VARIANT, and is RELATED to `yue`."""

    SAME = 0
    VARIANT = 1
    RELATED = 2


class CaptionTranscriptUnavailable(RuntimeError):
    """Only this failure triggers the transcript workflow's speech-to-text fallback; a failed caption download raises a plain RuntimeError instead."""


def fetch_caption_transcript(
    metadata_payload: dict,
    *,
    languages: Sequence[str],
    chosen: str | None,
    auto_first: bool,
) -> TranscriptDocument:
    metadata = VideoMetadata.from_yt_dlp(metadata_payload)
    caption_url, language, caption_source = select_caption_track(
        metadata_payload, languages, chosen=chosen, auto_first=auto_first
    )
    caption_payload = fetch_caption_payload(caption_url)
    segments = extract_timed_segments(caption_payload)
    segments = remove_sponsorblock_segments(
        segments,
        extract_sponsorblock_intervals(metadata_payload),
    )
    if not segments:
        raise CaptionTranscriptUnavailable(
            f"The video's captions ({language}) are empty"
        )

    return TranscriptDocument(
        metadata=metadata,
        language=language,
        source=caption_source,
        segments=segments,
    )


def select_caption_track(
    metadata: dict,
    languages: Sequence[str],
    *,
    chosen: str | None = None,
    auto_first: bool,
) -> tuple[str, str, TranscriptSource]:
    """The first of `languages` is taken whenever the video has it, even from a dub's automatic captions, then the language spoken, then subtitles in the other `languages`.

    `chosen`, a language's code or English name, takes only its captions.
    Within a language, `auto_first` tries the automatic captions before the subtitles.
    The language comes back without ORIGINAL_MARK, so `en-orig` and `en` count as one language to whatever compares or names by it.
    """
    manual = metadata.get("subtitles") or {}
    automatic = metadata.get("automatic_captions") or {}
    if chosen is None:
        candidates = _default_candidates(
            metadata.get("language"), manual, automatic, languages, auto_first
        )
    else:
        candidates = _chosen_candidates(
            chosen, manual, automatic, languages, auto_first
        )
    for source_name, key, tracks in candidates:
        url = _track_url(tracks)
        if url is not None:
            return url, key.removesuffix(ORIGINAL_MARK), source_name

    choices = " and ".join(
        f"{source.replace('_', ' ')} in {list_languages(names)}"
        for source, names in caption_languages(metadata).items()
        if names
    )
    if choices:
        raise CaptionTranscriptUnavailable(
            f"The video has no captions in {chosen}, but has {choices}"
            if chosen is not None
            else f"The video has {choices}, which only --captions takes"
        )
    available = ", ".join(sorted({*manual, *automatic}))
    raise CaptionTranscriptUnavailable(
        f"The video has no usable captions, only {available}"
        if available
        else "The video has no captions"
    )


def caption_languages(metadata: dict) -> dict[str, dict[str, str]]:
    """The languages that can be chosen, as code and English name, for `subtitles` and then `automatic_captions`."""
    return {
        source: _language_names(metadata.get(source) or {})
        for source in ("subtitles", "automatic_captions")
    }


def list_languages(languages: dict[str, str]) -> str:
    """`{"zh-Hant": "Chinese (Traditional)", "en": "English"}` → `Chinese (Traditional) [zh-Hant], English [en]`."""
    return ", ".join(f"{name} [{code}]" for code, name in languages.items())


def _language_names(captions: dict) -> dict[str, str]:
    return {
        key: _track_name(tracks) or key
        for key, tracks in captions.items()
        if _track_url(tracks) is not None
        and not (
            key.endswith(ORIGINAL_MARK) and key.removesuffix(ORIGINAL_MARK) in captions
        )
    }


def _default_candidates(
    spoken: object,
    manual: dict,
    automatic: dict,
    languages: Sequence[str],
    auto_first: bool,
) -> list[CaptionCandidate]:
    if not isinstance(spoken, str) or not spoken:
        spoken = None
    family = _family(spoken)
    # The language spoken need not be a preferred one, so all its subtitles count, the exact variant before others.
    own_languages = [
        *(name for name in languages if _family(name) == family),
        *sorted(
            (key for key in manual if _family(key) == family),
            key=lambda key: key != spoken,
        ),
    ]
    subtitles = _subtitle_candidates(own_languages, manual)
    recognized: list[CaptionCandidate] = [
        ("automatic_captions", key, automatic[key])
        for key in _original_language_keys(spoken, automatic)
    ]
    own = [*recognized, *subtitles] if auto_first else [*subtitles, *recognized]
    preferred = _chosen_candidates(
        languages[0], manual, automatic, languages, auto_first
    )
    others = _subtitle_candidates(languages, manual)
    # An English video can have both `en-US` and `en` captions, and the variant spoken holds its own words.
    if family == _family(languages[0]):
        return [*own, *preferred, *others]
    return [*preferred, *own, *others]


def _chosen_candidates(
    chosen: str,
    manual: dict,
    automatic: dict,
    languages: Sequence[str],
    auto_first: bool,
) -> list[CaptionCandidate]:
    """Every track that is the language or a variant of it comes before one that is only related, and equally close tracks go in the preferred order, so `zh` takes `zh-Hant` before `zh-Hans`."""
    sources: list[tuple[TranscriptSource, dict]] = [
        ("subtitles", manual),
        ("automatic_captions", automatic),
    ]
    if auto_first:
        sources.reverse()
    ranked = []
    for order, (source, captions) in enumerate(sources):
        for key, tracks in captions.items():
            closeness = _closeness(chosen, key, _track_name(tracks))
            if closeness is None:
                continue
            preference = languages.index(key) if key in languages else len(languages)
            rank = (closeness is Closeness.RELATED, order, closeness, preference)
            ranked.append((rank, (source, key, tracks)))
    return [candidate for _, candidate in sorted(ranked, key=lambda entry: entry[0])]


def _closeness(chosen: str, key: str, name: str) -> Closeness | None:
    words, code, label = _words(chosen), _words(key), _words(name)
    if not words:
        return None
    if words in (code, label):
        return Closeness.SAME
    if code[: len(words)] == words or set(words) <= set(label):
        return Closeness.VARIANT
    # Names say the language last and labels first, so `British English` is related to `English (United States)`.
    family = "zh" if CHINESE_NAMES.intersection(words) else _family(words[0])
    if _family(key) == family or label[:1] == words[-1:]:
        return Closeness.RELATED
    return None


def _words(text: str) -> list[str]:
    """`zh_TW` → `zh`, `tw`, and `Chinese (Traditional)` → `chinese`, `traditional`."""
    return re.findall(r"[^\W_]+", text.casefold())


def _track_name(tracks: list[dict]) -> str:
    return next((track["name"] for track in tracks if track.get("name")), "")


def fetch_caption_payload(url: str) -> dict:
    _check_caption_url(url)
    request = urllib.request.Request(  # noqa: S310 - caption URLs are scheme/host validated above.
        url,
        headers={"User-Agent": USER_AGENT},
    )

    def request_payload() -> dict:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            data = response.read().decode("utf-8")
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise RuntimeError("Caption track returned a non-object JSON payload")
        return payload

    try:
        return retry_transient(
            request_payload,
            attempts=CAPTION_REQUEST_ATTEMPTS,
            backoff_seconds=CAPTION_RETRY_BACKOFF_SECONDS,
            retryable_errors=(urllib.error.URLError, json.JSONDecodeError),
        )
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Failed to download caption track ({error.code}): {error.reason}"
        ) from error
    except (urllib.error.URLError, json.JSONDecodeError) as error:
        detail = (
            "Caption track was not valid JSON"
            if isinstance(error, json.JSONDecodeError)
            else f"Failed to download caption track: {error}"
        )
        raise RuntimeError(detail) from error


def extract_timed_segments(caption_payload: dict) -> list[TranscriptSegment]:
    last_text = ""
    segments: list[TranscriptSegment] = []
    for event in caption_payload.get("events", []):
        segs = event.get("segs") or []
        if not segs:
            continue
        text = normalize_caption_segment("".join(seg.get("utf8", "") for seg in segs))
        if not text or text == last_text:
            continue
        start_seconds = float(event.get("tStartMs", 0)) / 1000
        duration_seconds = float(event.get("dDurationMs") or 0) / 1000
        segments.append(
            TranscriptSegment(
                start_seconds=start_seconds,
                end_seconds=start_seconds + duration_seconds,
                text=text,
            )
        )
        last_text = text
    return segments


def normalize_caption_segment(raw_text: str) -> str:
    text = html.unescape(raw_text.replace("\n", " "))
    return " ".join(text.split())


def extract_sponsorblock_intervals(metadata: dict) -> list[tuple[float, float]]:
    """Reads the chapters yt-dlp adds under `--sponsorblock-mark`, so metadata fetched without that flag yields no intervals."""
    intervals: list[tuple[float, float]] = []
    for chapter in metadata.get("sponsorblock_chapters") or []:
        try:
            start_time = float(chapter["start_time"])
            end_time = float(chapter["end_time"])
        except (KeyError, TypeError, ValueError):
            continue
        if end_time > start_time:
            intervals.append((start_time, end_time))
    return intervals


def remove_sponsorblock_segments(
    segments: list[TranscriptSegment],
    intervals: list[tuple[float, float]],
) -> list[TranscriptSegment]:
    if not intervals:
        return segments

    filtered: list[TranscriptSegment] = []
    for segment in segments:
        effective_end = (
            segment.end_seconds
            if segment.end_seconds > segment.start_seconds
            else segment.start_seconds + 0.001
        )
        overlaps_skip = any(
            segment.start_seconds < interval_end and effective_end > interval_start
            for interval_start, interval_end in intervals
        )
        if not overlaps_skip:
            filtered.append(segment)
    return filtered


def _check_caption_url(url: str) -> None:
    """CAPTION_HOST's subdomains pass too."""
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme or 'missing'}")
    hostname = parsed.hostname or ""
    if hostname != CAPTION_HOST and not hostname.endswith(f".{CAPTION_HOST}"):
        raise ValueError(f"Unsupported URL host: {hostname or 'missing'}")


def _subtitle_candidates(
    languages: Sequence[str], manual: dict
) -> list[CaptionCandidate]:
    return [
        ("subtitles", key, manual[key])
        for language in languages
        for key in _language_keys(language, manual)
    ]


def _family(language: str | None) -> str:
    base = (language or UNCAPTIONED_LANGUAGE).partition("-")[0]
    return "zh" if base in CHINESE_LANGUAGES else base


def _language_keys(language: str, captions: dict) -> list[str]:
    variants = [key for key in captions if key.startswith(f"{language}-")]
    return [*([language] if language in captions else []), *variants]


def _original_language_keys(language: str | None, automatic: dict) -> list[str]:
    """Dubbed videos mark one original track per audio language, so the video's language decides; without it, only a single original mark or a single remaining language is trusted."""
    if language is None:
        marked = [key for key in automatic if key.endswith(ORIGINAL_MARK)]
        unambiguous = marked or list(automatic)
        return unambiguous if len(unambiguous) == 1 else []
    base = language.partition("-")[0]
    candidates = (
        f"{language}{ORIGINAL_MARK}",
        language,
        f"{base}{ORIGINAL_MARK}",
        base,
    )
    return [key for key in dict.fromkeys(candidates) if key in automatic]


def _track_url(tracks: list[dict]) -> str | None:
    # Only JSON3 can be parsed, so a language without it counts as unavailable and leaves room for the speech-to-text fallback.
    return next(
        (
            track["url"]
            for track in tracks
            if track.get("ext") == "json3" and track.get("url")
        ),
        None,
    )
