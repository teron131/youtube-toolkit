"""Parse user references, match single-video replies to requests, and recover channel identities from yt-dlp's alternative fields."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any
from urllib.parse import parse_qs, urlparse

type ChannelRef = str
type VideoRef = str

ALLOWED_VIDEO_HOSTS = {
    "youtu.be",
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}
ALLOWED_CHANNEL_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
}
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
# Channel IDs are always UC plus 22 characters, so a short name such as UCLA stays a handle.
CHANNEL_ID_PATTERN = re.compile(r"^UC[A-Za-z0-9_-]{22}$")
VIDEO_PATH_PREFIXES = ("/shorts/", "/embed/", "/live/", "/v/")
CHANNEL_PREFIXES = ("/@", "/channel/", "/user/", "/c/")
# As a fallback, find a watch, short or embedded link inside pasted text. `See youtu.be/JpSHyEIZ_bo!` → `JpSHyEIZ_bo`.
VIDEO_ID_URL_PATTERNS = (
    re.compile(r"[?&]v=([A-Za-z0-9_-]{11})"),
    re.compile(r"youtu\.be/([A-Za-z0-9_-]{11})"),
    re.compile(r"/(?:shorts|embed|live|v)/([A-Za-z0-9_-]{11})"),
)


@dataclass(frozen=True, slots=True)
class ChannelIdentity:
    youtube_channel_id: str | None
    channel_handle: str | None

    def has_identity(self) -> bool:
        return self.youtube_channel_id is not None or self.channel_handle is not None


def is_video_id(value: str) -> bool:
    return bool(VIDEO_ID_PATTERN.fullmatch(value.strip()))


def is_channel_id(value: str) -> bool:
    return bool(CHANNEL_ID_PATTERN.fullmatch(value.strip()))


def extract_video_id(video_ref: VideoRef) -> str | None:
    candidate = video_ref.strip()
    if is_video_id(candidate):
        return candidate

    parsed = urlparse(candidate)
    hostname = (parsed.hostname or "").lower()
    query = parse_qs(parsed.query)
    path_parts = [part for part in parsed.path.split("/") if part]

    if hostname == "youtu.be" and path_parts and is_video_id(path_parts[0]):
        return path_parts[0]

    if hostname in ALLOWED_VIDEO_HOSTS:
        query_video_id = query.get("v", [""])[0]
        if is_video_id(query_video_id):
            return query_video_id

        normalized_path = f"/{'/'.join(path_parts)}" if path_parts else ""
        for prefix in VIDEO_PATH_PREFIXES:
            if normalized_path.startswith(prefix):
                path_video_id = normalized_path[len(prefix) :].split("/", 1)[0]
                if is_video_id(path_video_id):
                    return path_video_id

    for pattern in VIDEO_ID_URL_PATTERNS:
        match = pattern.search(candidate)
        if match:
            return match.group(1)
    return None


def normalize_youtube_url(video_ref: VideoRef) -> str:
    return video_url(require_video_id(video_ref))


def video_url(video_id: str) -> str:
    """Build a watch link for an ID already extracted from a reference, listing or saved folder."""
    return f"https://www.youtube.com/watch?v={video_id}"


def require_video_id(video_ref: VideoRef) -> str:
    video_id = extract_video_id(video_ref)
    if video_id is None:
        raise ValueError(f"Could not find a YouTube video ID in {video_ref!r}")
    return video_id


def require_matching_video_id(metadata: dict[str, Any], video_id: str) -> None:
    returned = metadata.get("id")
    if returned == video_id:
        return
    if isinstance(returned, str) and VIDEO_ID_PATTERN.fullmatch(returned):
        raise ValueError(
            f"yt-dlp returned video {returned} for requested video {video_id}"
        )
    raise ValueError(
        f"yt-dlp returned no valid video ID for requested video {video_id}"
    )


def parse_video_ids(video_refs: list[VideoRef]) -> list[str]:
    """The distinct video IDs in the order given; every reference must be a video."""
    return list(dict.fromkeys(map(require_video_id, video_refs)))


def parse_channel_ref(channel_ref: ChannelRef) -> ChannelIdentity:
    """Resolve durable channel IDs and handles only. A name that needs a lookup stays unresolved."""
    channel_handle = normalize_handle(channel_ref)
    if channel_handle is not None:
        return ChannelIdentity(
            youtube_channel_id=None,
            channel_handle=channel_handle,
        )

    stripped_channel_ref = channel_ref.strip()
    if stripped_channel_ref.startswith(("http://", "https://")):
        parsed_url = urlparse(stripped_channel_ref)
        path_parts = [
            path_part for path_part in parsed_url.path.split("/") if path_part
        ]
        if len(path_parts) >= 2 and path_parts[0] == "channel":
            return ChannelIdentity(
                youtube_channel_id=extract_channel_id(path_parts[1]),
                channel_handle=None,
            )
        return ChannelIdentity(
            youtube_channel_id=None,
            channel_handle=None,
        )

    return ChannelIdentity(
        youtube_channel_id=extract_channel_id(stripped_channel_ref),
        channel_handle=None,
    )


def extract_channel_id(channel_ref: str) -> str | None:
    channel_id = normalize_channel_id(channel_ref)
    if channel_id is None or not is_channel_id(channel_id):
        return None
    return channel_id


def normalize_channel_url(channel_ref: ChannelRef) -> str:
    """Build the uploads URL for yt-dlp. Bare names become handles, e.g. `UCLA` → `https://www.youtube.com/@UCLA/videos`."""
    candidate = channel_ref.strip()
    if not candidate:
        raise ValueError("Expected a non-empty YouTube channel reference")

    parsed = urlparse(candidate)
    if parsed.scheme in {"https", "http"}:
        hostname = (parsed.hostname or "").lower()
        if hostname not in ALLOWED_CHANNEL_HOSTS:
            raise ValueError(f"Unsupported YouTube host: {hostname or 'missing'}")
        path = parsed.path.rstrip("/")
    else:
        stripped_candidate = candidate.lstrip("/")
        if candidate.startswith("@"):
            path = f"/{candidate}"
        elif stripped_candidate.startswith(("channel/", "user/", "c/")):
            path = f"/{stripped_candidate}"
        elif is_channel_id(stripped_candidate):
            path = f"/channel/{stripped_candidate}"
        else:
            path = f"/@{stripped_candidate.lstrip('@')}"

    base_path = path[: -len("/videos")] if path.endswith("/videos") else path
    if not any(base_path.startswith(prefix) for prefix in CHANNEL_PREFIXES):
        raise ValueError("Expected a YouTube channel URL, handle, or channel ID")
    return f"https://www.youtube.com{base_path}/videos"


def extract_channel_identity(
    metadata: dict[str, Any],
    *,
    fallback_channel_id: str | None = None,
    fallback_channel_handle: str | None = None,
) -> ChannelIdentity:
    youtube_channel_id = (
        normalize_channel_id(metadata.get("channel_id")) or fallback_channel_id
    )
    handle_candidates = (
        metadata.get("channel_handle"),
        metadata.get("uploader_id"),
        metadata.get("channel_url"),
        metadata.get("uploader_url"),
        metadata.get("webpage_url"),
        fallback_channel_handle,
    )
    channel_handle = next(
        (
            handle
            for handle in (
                normalize_handle(candidate) for candidate in handle_candidates
            )
            if handle
        ),
        None,
    )
    return ChannelIdentity(
        youtube_channel_id=youtube_channel_id,
        channel_handle=channel_handle,
    )


def normalize_handle(handle: Any) -> str | None:
    if not isinstance(handle, str):
        return None
    stripped_handle = handle.strip()
    if not stripped_handle:
        return None
    if stripped_handle.startswith(("http://", "https://")):
        return extract_handle_from_url(stripped_handle)
    if stripped_handle.startswith("@"):
        return stripped_handle
    if (
        stripped_handle.startswith("UC")
        or "/" in stripped_handle
        or " " in stripped_handle
    ):
        return None
    return f"@{stripped_handle}"


def normalize_channel_id(channel_id: Any) -> str | None:
    if not isinstance(channel_id, str):
        return None
    stripped_channel_id = channel_id.strip()
    return stripped_channel_id or None


def extract_handle_from_url(url: str) -> str | None:
    parsed_url = urlparse(url)
    for path_part in parsed_url.path.split("/"):
        if path_part.startswith("@"):
            return path_part
    return None
