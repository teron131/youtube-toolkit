"""Define the arguments shared with the terminal form. Each subcommand records the handler to run with its parsed namespace."""

from __future__ import annotations

import argparse
from difflib import get_close_matches
import re
from typing import Any, NoReturn, override

from ..config import (
    DEFAULT_LOCAL_STT_MODEL,
    DEFAULT_VISION_COLUMNS,
    DEFAULT_VISION_MAX_FRAMES,
    DEFAULT_VISION_MIN_GAP_SECONDS,
    DEFAULT_VISION_RESOLUTION,
    DEFAULT_VISION_ROWS,
    MAX_VISION_COLUMNS,
    MAX_VISION_FRAMES,
    MAX_VISION_ROWS,
    VISION_RESOLUTIONS,
)
from ..download import DEFAULT_DOWNLOAD_QUALITY, DOWNLOAD_SIZES
from ..identity import extract_video_id, is_video_id
from ..search import DEFAULT_CHANNEL_SEARCH_LIMIT, DEFAULT_YOUTUBE_SEARCH_LIMIT
from ..youtube import DEFAULT_COMMENT_LIMIT, DEFAULT_LAST_VIDEOS, MAX_COMMENT_LIMIT
from . import commands
from .health import run_doctor
from .options import DEFAULT_MIN_VIEWS, EVERY_CHANGE, any_of
from .setup import run_setup

EXAMPLES = """\
  get help on a command     youtube video -h
  read what a video says    youtube video URL --transcript
  find videos on a topic    youtube search "TOPIC"
  list a channel's latest   youtube channel @HANDLE
  ask about images or text  youtube decide QUESTIONS.json IMAGE
  see what is set up        youtube doctor"""
VIDEO_EXAMPLES = """\
  its facts                 youtube video URL
  what it says              youtube video URL --transcript
  a summary of it           youtube video URL --summary
  what it shows             youtube video URL --vision
  the video                 youtube video URL --download
  its sound                 youtube video URL --download audio
  a clip of it              youtube video URL --download --start 1:15 --end 2:30
  many clips from a list    youtube video --download --quality 2160p --batch clips.csv
  the frames at two times   youtube video URL --download frames --at 1:15 4:02
  a frame every 10 seconds  youtube video URL --download frames --every 10
  a frame per change        youtube video URL --download frames --every change
  comments that mention X   youtube video URL --comments X
  several videos at once    youtube video URL URL --transcript --summary"""
SEARCH_EXAMPLES = """\
  on all of YouTube         youtube search "QUERY" --limit 5
  several queries at once   youtube search "QUERY" "QUERY"
  in some channels          youtube search "QUERY" --in-channels @HANDLE @HANDLE
  the newest in a channel   youtube search --in-channels @HANDLE --days 30
  short or little seen      youtube search "QUERY" --min-duration 0 --min-views 0
  what is said, by meaning  youtube search "QUERY" --semantic chunk"""
CHANNEL_EXAMPLES = """\
  its latest 5 uploads      youtube channel @HANDLE --last 5
  everything from a week    youtube channel @HANDLE --days 7"""
DECIDE_EXAMPLES = """\
  some images               youtube decide QUESTIONS.json IMAGE IMAGE
  a video's frames          youtube decide QUESTIONS.json FRAMES_FOLDER
  images and text together  youtube decide QUESTIONS.json REQUESTS.json
  questions piped in        youtube decide - IMAGE < QUESTIONS.json"""
# How alike a mistyped option and a real one must be for the error to suggest it: difflib's default of 0.6 offers --comments for --screenshots.
SIMILAR_OPTION = 0.75
# Split IDs, handles and times on commas or whitespace. `1:00, 2:30` → `1:00`, `2:30`.
VALUE_SEPARATORS = re.compile(r"[\s,]+")


class StoreOnce(argparse.Action):
    """Stores like argparse's own action, except that it refuses an option given again, where argparse silently keeps only the last value."""

    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        if self.option_strings and getattr(namespace, self.dest) is not self.default:
            raise argparse.ArgumentError(self, "given more than once")
        setattr(namespace, self.dest, values)


class ExtendValues(argparse.Action):
    """Extends with values such as IDs, handles, and times, which never hold a space or comma, so one argument can give several; text such as a title filter keeps argparse's `extend`."""

    @override
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        split = [
            value
            for argument in values
            for value in VALUE_SEPARATORS.split(argument)
            if value
        ]
        # Nothing given leaves an optional positional empty, while given values that are all blank are a mistake.
        if values and not split:
            raise argparse.ArgumentError(self, "expected at least one value")
        setattr(namespace, self.dest, [*(getattr(namespace, self.dest) or []), *split])


class HelpFormatter(argparse.HelpFormatter):
    """Wraps a description's paragraphs but leaves an indented one, the examples, as written."""

    @override
    def _fill_text(self, text: str, width: int, indent: str) -> str:
        return "\n\n".join(
            paragraph
            if paragraph.startswith("  ")
            else super(HelpFormatter, self)._fill_text(paragraph, width, indent)
            for paragraph in text.split("\n\n")
        )


class YoutubeArgumentParser(argparse.ArgumentParser):
    """Normalize untyped strings and report invalid options in the context of their subcommand."""

    def __init__(self, *args, **kwargs):
        super().__init__(
            *args, formatter_class=HelpFormatter, allow_abbrev=False, **kwargs
        )
        self.register("action", None, StoreOnce)
        self.register("action", "store", StoreOnce)

    def add_argument(self, *args, **kwargs):
        action = kwargs.get("action", "store")
        if "type" not in kwargs and action in {
            "store",
            "append",
            "extend",
            ExtendValues,
        }:
            kwargs["type"] = normalize_arg_string
        return super().add_argument(*args, **kwargs)

    def parse_known_args(self, args=None, namespace=None):
        """Refuses unknown arguments itself rather than leave them to the top-level parser, so that the error can name the command's own options."""
        if args is not None and self._subparsers is None:
            # argparse reads an argument that starts with a space as a value, whatever follows.
            args = [f" {arg}" if self._is_dashed_id(arg) else arg for arg in args]
        parsed, unknown = super().parse_known_args(args, namespace)
        # The url may be left out only for --batch, whose rows name the videos, which argparse cannot express.
        if (
            getattr(parsed, "video_refs", None) == []
            and getattr(parsed, "batch", None) is None
        ):
            message = "the following arguments are required: url"
            if not self.exit_on_error:
                raise argparse.ArgumentError(None, message)
            self.error(message)
        if unknown:
            message = self._unrecognized(unknown)
            if not self.exit_on_error:
                raise argparse.ArgumentError(None, message)
            self.error(message)
        return parsed, unknown

    @override
    def error(self, message: str) -> NoReturn:
        # An option such as --at takes the video after it as one more value, so argparse only sees that the video is missing.
        if message.startswith("the following arguments are required") and any(
            action.option_strings and action.nargs in ("?", "*", "+")
            for action in self._actions
        ):
            message += "; put it before the options, since one that takes values reads what follows it as its own"
        super().error(message)

    @override
    def _check_value(self, action: argparse.Action, value: Any) -> None:
        """An option whose choice may be left out, such as --transcript, takes a video after it for that choice."""
        try:
            super()._check_value(action, value)
        except argparse.ArgumentError as error:
            if extract_video_id(value) is None:
                raise
            raise argparse.ArgumentError(
                action, self._before_options(error.message)
            ) from error

    def _is_dashed_id(self, argument: str) -> bool:
        """One video ID in 64 starts with a dash; `-transcript` is as long as an ID, but a dash short of an option."""
        return (
            argument.startswith("-")
            and not argument.startswith("--")
            and is_video_id(argument.partition(",")[0])
            and f"-{argument}" not in self._option_string_actions
        )

    def _unrecognized(self, arguments: list[str]) -> str:
        message = f"unrecognized arguments: {' '.join(arguments)}"
        # argparse keeps its options only on private attributes.
        options = self._option_string_actions
        similar = []
        for argument in arguments:
            name = argument.partition("=")[0]
            # The start of a long option is too unlike the whole of it for the cutoff.
            similar += [
                option
                for option in options
                if name.strip("-") and option.startswith(name)
            ] or get_close_matches(name, options, n=1, cutoff=SIMILAR_OPTION)
        if similar:
            return f"{message}; did you mean {any_of(similar)}?"
        if any(argument.startswith("-") for argument in arguments):
            return message
        return self._before_options(message)

    def _before_options(self, message: str) -> str:
        for action in self._actions:
            if not action.option_strings and action.nargs in ("*", "+"):
                return f"{message}; give every {action.metavar} together, before the options"
        return message


def normalize_arg_string(value: str) -> str:
    # Strip whitespace and one layer of matching quotes that can survive the shell. `  "VALUE" ` → `VALUE`.
    candidate = str(value).strip()
    if (
        len(candidate) >= 2
        and candidate[0] == candidate[-1]
        and candidate[0] in {"'", '"'}
    ):
        return candidate[1:-1].strip()
    return candidate


def build_parser() -> argparse.ArgumentParser:
    parser = YoutubeArgumentParser(
        prog="youtube",
        description=f"Transcript-first YouTube toolkit. Run without a command in a terminal to choose one in an interactive form.\n\n{EXAMPLES}",
    )
    subparsers = parser.add_subparsers(
        dest="command", parser_class=YoutubeArgumentParser
    )
    _add_video_command(subparsers)
    _add_search_command(subparsers)
    _add_channel_command(subparsers)
    _add_decide_command(subparsers)
    _add_setup_command(subparsers)
    _add_stt_check_command(subparsers)
    _add_doctor_command(subparsers)
    return parser


def _add_video_command(subparsers: argparse._SubParsersAction) -> None:
    video_parser = subparsers.add_parser(
        "video",
        help="Fetch a video's metadata, transcript, comments, or screenshots, or download it",
        description=f"Fetch parts of a video, each with its own flag: --transcript, --summary, --vision, --download, --comments, and --metadata, any mix of them in one call.\n\n{VIDEO_EXAMPLES}\n\nEverything is saved in the video's own folder, .youtube-toolkit/videos/TITLE_ID/ in the working directory: what people read or send in results/, the JSON it is made from in sources/, and each screenshot alone in frames/, every file named for the video. The output gives each part's path and a few facts, keyed by part; with no part flag, the output holds the metadata alone. Transcripts, summaries, screenshots, and downloads made earlier with the same options are reused, which `reused` reports. Options for a part require its flag; --stt, --captions, --no-auto-captions, and --translate also work with --summary, and --start and --end with --vision.",
    )
    video_parser.add_argument(
        "video_refs",
        nargs="*",
        action=ExtendValues,
        metavar="url",
        help="YouTube video URLs or IDs, one or several, apart by spaces, commas, or lines, before the options; several come back as a list, each with its own parts or error, and the command fails if any of them did. Left out with --batch, whose rows name the videos",
    )
    transcript = video_parser.add_argument_group("transcript")
    transcript.add_argument(
        "--transcript",
        nargs="?",
        const="md",
        choices=("md", "txt", "json"),
        help="Captions, or speech-to-text when configured and there are none, saved as Markdown; with txt, the same page as plain text, without the Markdown marks; with json, only the data both are made from, each caption line with its start and end in seconds",
    )
    transcript.add_argument(
        "--timestamps",
        action="store_true",
        default=None,
        help="Start each caption line with its time instead of giving each sentence its own line",
    )
    transcript.add_argument(
        "--stt",
        action="store_true",
        default=None,
        help="Transcribe the audio with speech-to-text even when captions exist",
    )
    transcript.add_argument(
        "--captions",
        metavar="LANGUAGE",
        help="Take the captions in LANGUAGE, a code or English name in any case, such as zh, zh-TW, or Chinese, instead of the default, which is English when the video has it and otherwise the language spoken; when the video has none in it, the error lists the languages it has, as --metadata does",
    )
    transcript.add_argument(
        "--auto-captions",
        action=argparse.BooleanOptionalAction,
        help="Take YouTube's automatic captions before the uploader's subtitles in the same language (default: on); --no-auto-captions takes the subtitles first",
    )
    transcript.add_argument(
        "--refine",
        action="store_true",
        default=None,
        help="Clean up the transcript with the model saved by `youtube setup --llm`: each caption line corrected on its own timestamps with --timestamps, otherwise paragraphs of complete sentences under the video's chapter titles",
    )
    transcript.add_argument(
        "--translate",
        nargs="?",
        const="en",
        metavar="LANGUAGE",
        help="Translate the transcript into English, or into LANGUAGE in any wording the model understands, such as zh-TW or Japanese, with the model saved by `youtube setup --llm`: each caption line translated on its own timestamps with --timestamps, otherwise paragraphs of complete sentences; a transcript whose language code matches comes back as it is unless --refine is given",
    )
    summary = video_parser.add_argument_group("summary")
    summary.add_argument(
        "--summary",
        nargs="?",
        const="",
        metavar="LANGUAGE",
        help="A Markdown summary of the transcript by the model saved by `youtube setup --llm`, written in LANGUAGE, else the --translate language, else the transcript's own; the transcript itself is given only with --transcript",
    )
    vision = video_parser.add_argument_group("vision")
    vision.add_argument(
        "--vision",
        action="store_true",
        help="Timestamped screenshot collages, ranked against the transcript when a model is set up",
    )
    vision.add_argument(
        "--max-frames",
        type=int,
        metavar="N",
        help=f"Most screenshots to keep (1-{MAX_VISION_FRAMES}; default: {DEFAULT_VISION_MAX_FRAMES}), chosen from the whole video or range whatever the number",
    )
    vision.add_argument(
        "--rows",
        type=int,
        metavar="N",
        help=f"Rows of screenshots on each collage page (1-{MAX_VISION_ROWS}; default: {DEFAULT_VISION_ROWS})",
    )
    vision.add_argument(
        "--columns",
        type=int,
        metavar="N",
        help=f"Screenshots in each collage row (1-{MAX_VISION_COLUMNS}; default: {DEFAULT_VISION_COLUMNS})",
    )
    vision.add_argument(
        "--resolution",
        choices=list(VISION_RESOLUTIONS),
        help=f"Screenshot resolution (default: {DEFAULT_VISION_RESOLUTION}); 360p saves image tokens but loses small text and digits, and 720p decodes the picked frames again from the 720p download",
    )
    vision.add_argument(
        "--timestamp-annotation",
        action=argparse.BooleanOptionalAction,
        help="Print each screenshot's time beneath it in the collages (default: on); each screenshot is also saved alone, without its time, at the image_path listed under frames in the JSON at vision's path",
    )
    vision.add_argument(
        "--min-similarity",
        type=float,
        metavar="COSINE",
        help="How closely a frame must match what is said around it, from -1 to 1, when embeddings rank the frames (default: the cutoff measured for the ranking model)",
    )
    vision.add_argument(
        "--min-gap",
        type=float,
        metavar="SECONDS",
        help=f"Fewest seconds between two screenshots (default: none with the decision model, which already keeps one screenshot of each thing shown; otherwise {DEFAULT_VISION_MIN_GAP_SECONDS:g})",
    )
    vision.add_argument(
        "--local-models-only",
        action="store_true",
        default=None,
        help="Skip the decision model, Gemini, and speech-to-text: rank against captions with the local embedding model when installed, otherwise pick evenly spaced frames; the video and captions still come from YouTube",
    )
    vision.add_argument(
        "--keep-work-files",
        action="store_true",
        default=None,
        help="Keep the downloaded video and the frames it chose from, in the video's work/ folder, instead of deleting them after picking",
    )
    download = video_parser.add_argument_group("download")
    download.add_argument(
        "--download",
        nargs="?",
        const="video",
        choices=("video", "audio", "frames", "keyframes"),
        help="Save in the video's own folder, each file named for the title, then quality, range, or time: the video with its sound as an mp4 in results/; with audio, the sound alone as an m4a there; with frames, the JPEGs that --at or --every chooses; with keyframes, a folder of every keyframe, such as keyframes_1080p/. What is already there for the same request comes back as it is, which `reused` reports",
    )
    download.add_argument(
        "--quality",
        choices=list(DOWNLOAD_SIZES),
        help=f"Largest video resolution, and the size of frames (default: {DEFAULT_DOWNLOAD_QUALITY}); the video is VP9 where YouTube has it at that size, which QuickTime may not open; the sound is the same at every level",
    )
    download.add_argument(
        "--at",
        nargs="+",
        action=ExtendValues,
        metavar="TIME",
        help="With --download frames, save the first frame at or after each TIME, keyframe or not, as its own JPEG in results/, named by its time, instead of a folder",
    )
    download.add_argument(
        "--every",
        metavar=f"{EVERY_CHANGE}|TIME",
        help=f"With --download frames, save a folder of JPEGs named by time, such as frames_1080p/ or frames_360p_every10s/, from --start to --end: {EVERY_CHANGE} keeps one frame per visible change, caught finished, which downloads that part of the video; a TIME such as 10 or 0.5 seconds keeps the first frame at or after every such interval, keyframe or not, fetching little more than those frames, and a rerun fetches only the ones missing or no longer full size",
    )
    download.add_argument(
        "--output",
        metavar="PATH",
        help="With --download video or audio for one video, save to PATH, ending in .mp4 or .m4a as the kind does, instead of in the video's own folder; a file already there that holds the range comes back as it is, so the name should change with the video, quality, and range",
    )
    download.add_argument(
        "--batch",
        metavar="FILE",
        help="With --download video or audio, download every range a CSV lists, from FILE or from standard input for -, instead of a url: its header names video and any of start, end, and output, one row per range, an empty cell meaning the whole video or the usual name. A video in several rows is looked up once, and the output is a list in row order, each with its download or error",
    )
    span = video_parser.add_argument_group("range")
    span.add_argument(
        "--start",
        metavar="TIME",
        help="Keep the video only from this time, as seconds, MM:SS, or HH:MM:SS, with a fraction if needed such as 1:15.25, for --download or --vision; a download opens on the first frame at or after it",
    )
    span.add_argument(
        "--end",
        metavar="TIME",
        help="Keep the video only up to this time (default: the end of the video)",
    )
    comments = video_parser.add_argument_group("comments")
    comments.add_argument(
        "--comments",
        nargs="?",
        const="",
        metavar="QUERY",
        type=normalize_arg_string,
        help="Top-level comments containing QUERY as a case-insensitive literal; without QUERY, the whole sample. Results alternate between YouTube's Top order and highest likes; replies are excluded.",
    )
    comments.add_argument(
        "--comment-limit",
        type=int,
        metavar="N",
        help=f"Top-level comments to fetch before filtering (1-{MAX_COMMENT_LIMIT}; default: {DEFAULT_COMMENT_LIMIT})",
    )
    metadata = video_parser.add_argument_group("metadata")
    metadata.add_argument(
        "--metadata",
        action="store_true",
        help="Video facts, including the description, chapters, and caption languages",
    )
    video_parser.add_argument(
        "--fresh",
        action="store_true",
        default=None,
        help="Make every part of this call afresh instead of reusing what an earlier run saved: fetch the transcript again, rewrite and summarize it again, pick screenshots again, and download again; requires --transcript, --summary, --vision, or --download",
    )
    video_parser.set_defaults(handler=commands.video)


def _add_search_command(subparsers: argparse._SubParsersAction) -> None:
    search_parser = subparsers.add_parser(
        "search",
        help="Search videos or transcript chunks across YouTube or within channels",
        description=f"Search videos across YouTube or within channels, or what is said in them.\n\n{SEARCH_EXAMPLES}\n\nShort, very long, and little-seen videos are left out by default. A date filter or recency sort is slower, since it looks up each video.",
    )
    search_parser.add_argument(
        "queries",
        nargs="*",
        metavar="query",
        help="Search query; give several to interleave their results",
    )
    search_parser.add_argument(
        "--semantic",
        choices=("chunk", "video"),
        help="Rank captions by meaning with embeddings, in chunks, overlapping stretches of a few sentences, and return the chunks or their videos",
    )
    search_parser.add_argument(
        "--in-channels",
        dest="channels",
        nargs="+",
        action=ExtendValues,
        default=[],
        metavar="CHANNEL",
        help="Search only these channels' uploads; URLs, handles, or IDs",
    )
    search_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help=f"Maximum results (default: {DEFAULT_YOUTUBE_SEARCH_LIMIT}, or {DEFAULT_CHANNEL_SEARCH_LIMIT} inside channels)",
    )
    search_parser.add_argument(
        "--sort",
        choices=("relevance", "recency", "popularity"),
        default=None,
        help="Result order (default: relevance, or recency inside channels without --semantic); a search across YouTube without --semantic cannot sort by recency",
    )
    search_parser.add_argument(
        "--min-views",
        type=int,
        metavar="N",
        help=f"Only include videos with at least N views (default: {DEFAULT_MIN_VIEWS:,} when neither view bound is supplied)",
    )
    search_parser.add_argument(
        "--max-views",
        type=int,
        metavar="N",
        help="Only include videos with at most N views",
    )
    search_parser.add_argument(
        "--min-duration",
        default="3:00",
        metavar="TIME",
        help="Only include videos at least this long, as seconds, MM:SS, or HH:MM:SS (default: %(default)s)",
    )
    search_parser.add_argument(
        "--max-duration",
        default="8:00:00",
        metavar="TIME",
        help="Only include videos at most this long (default: %(default)s)",
    )
    search_parser.add_argument(
        "--uploaded-after",
        default=None,
        metavar="DATE",
        help="Only include videos uploaded on or after DATE, as YYYY-MM-DD or a number of days ago",
    )
    search_parser.add_argument(
        "--uploaded-before",
        metavar="DATE",
        help="Only include videos uploaded on or before DATE, as YYYY-MM-DD or a number of days ago",
    )
    search_parser.add_argument(
        "--days",
        dest="uploaded_within_days",
        type=int,
        metavar="N",
        default=None,
        help="Only include videos uploaded within the last N days",
    )
    search_parser.add_argument(
        "--include-channel-names",
        dest="include_channel",
        nargs="+",
        action="extend",
        default=[],
        metavar="TEXT",
        help="Keep videos whose channel name or handle contains every TEXT",
    )
    search_parser.add_argument(
        "--exclude-channel-names",
        dest="exclude_channel",
        nargs="+",
        action="extend",
        default=[],
        metavar="TEXT",
        help="Drop videos whose channel name or handle contains any TEXT",
    )
    search_parser.add_argument(
        "--include-titles",
        dest="include_title",
        nargs="+",
        action="extend",
        default=[],
        metavar="TEXT",
        help="Keep videos whose title contains every TEXT",
    )
    search_parser.add_argument(
        "--exclude-titles",
        dest="exclude_title",
        nargs="+",
        action="extend",
        default=[],
        metavar="TEXT",
        help="Drop videos whose title contains any TEXT",
    )
    search_parser.set_defaults(handler=commands.search)


def _add_channel_command(subparsers: argparse._SubParsersAction) -> None:
    channel_parser = subparsers.add_parser(
        "channel",
        help="List recent videos from a YouTube channel",
        description=f"List a channel's recent videos.\n\n{CHANNEL_EXAMPLES}",
    )
    channel_parser.add_argument(
        "channel_ref",
        metavar="channel",
        help="YouTube channel URL, handle, or channel ID",
    )
    channel_parser.add_argument(
        "--last",
        type=int,
        default=DEFAULT_LAST_VIDEOS,
        metavar="N",
        help="Return the latest N videos (default: %(default)s)",
    )
    channel_parser.add_argument(
        "--days",
        type=int,
        metavar="N",
        help="Return every video uploaded in the last N days instead",
    )
    channel_parser.set_defaults(handler=commands.channel)


def _add_decide_command(subparsers: argparse._SubParsersAction) -> None:
    decide_parser = subparsers.add_parser(
        "decide",
        help="TypeSafe's decision SDK as a command: ask a decision model your own questions about images and text",
        description=f"TypeSafe's decision SDK as a command: ask the decision model saved by `youtube setup --decisions` your own questions about each request, an image alone or the SDK's state of text and images together, and save each request's answers in the SDK's own form with their cost under .youtube-toolkit/decisions/ in the working directory; the output gives the file's path, how many requests failed, and the total cost. For a video, download its frames first with `youtube video URL --download frames --every TIME` and pass their folder.\n\n{DECIDE_EXAMPLES}",
    )
    decide_parser.add_argument(
        "questions",
        metavar="QUESTIONS",
        help='A JSON file, or - for standard input, naming each question in the decision SDK\'s dictionary form, as {"NAME": {"type": "noul", "instructions": "..."}}. A noul question asks yes or no and answers the probability of yes; a choice question needs criteria naming its labels, as {"LABEL": "what it means" or null}, and answers the likeliest label with each label\'s probability; a score question needs criteria listing its rubric levels from the lowest and answers the expected level; a box question locates what its instructions describe, as fractions of the image\'s height and width, on the models that offer it',
    )
    decide_parser.add_argument(
        "inputs",
        nargs="+",
        metavar="INPUT",
        help='An image, asked about alone; a folder, whose JPEG and PNG images are each asked about alone in name order, which for downloaded frames is time order; or a JSON file listing requests, each the SDK\'s state as text, a JSON object, or a list, with each image written as {"image": "PATH"} from the working directory, as in [["FIRST frame:", {"image": "A.jpg"}, "SECOND frame:", {"image": "B.jpg"}], "TEXT"]. Images go as they are, JPEG or PNG, so smaller ones cost less',
    )
    decide_parser.set_defaults(handler=commands.decide)


def _add_setup_command(subparsers: argparse._SubParsersAction) -> None:
    setup_parser = subparsers.add_parser(
        "setup", help="Save API keys and settings for YouTube Toolkit only"
    )
    setup_parser.add_argument(
        "--embeddings", action="store_true", help="Configure embedding settings only"
    )
    setup_parser.add_argument(
        "--decisions",
        action="store_true",
        help="Configure decision model settings only",
    )
    setup_parser.add_argument(
        "--stt", action="store_true", help="Configure speech-to-text settings only"
    )
    setup_parser.add_argument(
        "--llm",
        action="store_true",
        help="Configure LLM settings only",
    )
    setup_parser.set_defaults(handler=run_setup)


def _add_stt_check_command(subparsers: argparse._SubParsersAction) -> None:
    check_parser = subparsers.add_parser(
        "stt-check",
        help=f"Report the speech-to-text setup; download the Hugging Face ASR model named by STT_LOCAL_MODEL (default: {DEFAULT_LOCAL_STT_MODEL}) and check that it runs",
    )
    check_parser.add_argument(
        "--cloud-test",
        action="store_true",
        help="Also send a two-second test recording to the cloud provider (a real request, billed by the provider)",
    )
    check_parser.set_defaults(handler=commands.stt_check)


def _add_doctor_command(subparsers: argparse._SubParsersAction) -> None:
    doctor_parser = subparsers.add_parser(
        "doctor", help="Check runtime, artifact path, and optional capabilities"
    )
    doctor_parser.set_defaults(handler=run_doctor)
