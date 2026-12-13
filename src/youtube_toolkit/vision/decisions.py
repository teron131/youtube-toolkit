"""Pick frames by asking a decision model what each shows, then comparing neighbouring views and likely repeats.

The picture questions never see the speech, so a narrator naming a title card cannot raise its picture score.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import io
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image
from typesafe_sdk import Answer, Asset, Content, Noul, NoulAnswer

from ..config import DecisionConfig
from ..decisions import DecisionError, DecisionResult, decide
from ..execution import step
from ..usage_utils import sum_reported
from .candidates import Pick, StoredFrame, select_ranked_frames
from .pixels import builds_on, edges, small_gray
from .text import SOUND_ANNOTATION

if TYPE_CHECKING:
    from pathlib import Path

    from ..schemas import TranscriptDocument, TranscriptSegment

CONTEXT_SECONDS = 30
MARKER = "[THE FRAME APPEARS HERE]"
# Single-frame questions can use smaller images. Further shrinking them obscures text, while shrinking pairs can split views of one item.
ALONE_SIZE = (480, 270)
COMPARED_SIZE = (640, 360)
# Pillow releases the GIL while decoding and encoding, so threads speed this up.
ASSET_WORKERS = 4
# Applied to the combined score, so speech can lift a frame over it but never push one under.
MIN_SCORE = 0.30
# Several uncertain answers can clear MIN_SCORE on a blank frame. Require a positive answer as well.
YES = 0.5
# Catches the logos, outros, and fading frames the model says yes to in a video whose frames mostly score far higher. Lower cuts ordinary frames of a video whose scores spread widely; higher keeps more of those outliers.
OUTLIER_SPREADS = 4.0
# So a video whose scores barely differ loses nothing to a spread near zero.
OUTLIER_MIN_DISTANCE = 0.1
# A lower threshold can chain distinct scenes into one item. A higher one can split a single scene.
SAME_ITEM = 0.8
# Colour shortlisting biases comparisons toward a match, so require a confident answer before suppressing a distant scene.
REPEAT = 0.8
# Each additional colour neighbour costs about one comparison per item.
LOOKALIKES = 1
CONTEXT_WEIGHT = 0.25
# The share of its score an item loses at the same moment as a ranked one. Higher lets a weak frame far from every pick outrank a strong one near a pick.
NEARNESS_WEIGHT = 0.25
# A few missing comparisons leave other frames of an item available. Stop when a single step loses too many responses.
MAX_FAILED_SHARE = 0.1
FRAME_QUESTIONS = {
    "has_information": Noul(
        instructions="Does the frame show specific information a viewer could read or study, shown in full rather than still being written, typed, or drawn? Counts: slides and title cards with readable text; code, terminals, and app, web, or document screens; charts, tables, and figures with numbers; equations and labeled diagrams; posts, articles, and on-screen lists. Does not count: subtitles or captions of the speech, a speaker's name or channel caption, logos and watermarks, decorative or background text, a blank or loading page whose only text is the window, tabs, or toolbar around it, menus, pickers, and lists of titles or links for choosing what to open next, and text too small, blurred, or partial to read."
    ),
    "visual": Noul(
        instructions="Is the frame a moment worth pausing on for what it shows, where something new has fully appeared and the shot holds on it? Counts: a complete scene, illustration, or animation at its finished state; a reveal of a new place, object, or idea; a finished artwork, photograph, product shot, or generated result; a demo showing its outcome. Does not count: an earlier step still being drawn, written, built, or assembled; transitions such as cuts, fades, swirls, zooms, morphs, or motion blur; people as the main subject, such as talking heads, face close-ups, reactions, or someone walking or working; blank, dark, logo, end, or loading screens."
    ),
    "impressive": Noul(
        instructions="Looking at the main content and ignoring the app window around it and any small webcam inset, is it a visually impressive view: a striking, detailed render, scene, artwork, or result, shown fully and clearly? Does not count: main content partly covered by an open settings panel, menu, dialog, or tooltip; plain text, posts, tables, or code; blurry, dark, or half-loaded views."
    ),
    # The questions above judge what is shown, so a split view whose second pane never loaded scores like a finished one; only this one sees the missing pane.
    "loaded": Noul(
        instructions="Ignoring the app window around the main content, including its toolbars, sidebars, empty side columns, and any small webcam inset, has every pane of the main content finished loading? Counts: a single view, or a split or grid view where every pane shows its content, even when that finished content is dark, a night scene, or a sparse page. Does not count: a split or grid view where a pane is still blank, empty, a plain color, or a loading screen, so only some of the compared results show."
    ),
}
# Any view of one item counts as the same, since a scrolled page, a rotated 3D scene, and a webcam toggled on change most pixels while showing nothing new.
SAME_ITEM_QUESTIONS = {
    "same_item": Noul(
        instructions="Do the FIRST and SECOND frames show the same item, so one screenshot of it would do? The item is the thing being shown: one post, article, page, chart, table, prompt and its result, comparison, product, or scene. Counts as the same item: any other view of it, such as scrolled, zoomed, panned, rotated, seen from another camera angle, highlighted, or with a panel, menu, stats bar, cursor, or webcam added or removed. Does not count: a different post, page, chart, prompt, result, or scene, even in the same app or layout."
    )
}
CONTEXT_QUESTIONS = {
    "illustrative": Noul(
        instructions=f"Does the frame show the specific thing the narrator describes around {MARKER}? Counts: the actual object, product, device, place, experiment, demo, or process being talked about, or a close view of it. Does not count: generic or stock footage that only sets a mood, a person talking to the camera, or a shot unrelated to the words."
    )
}


@dataclass(frozen=True, slots=True)
class FrameAssets:
    alone: Asset
    compared: Asset


@dataclass(frozen=True, slots=True)
class FrameDecision:
    """illustrative is None when no speech is near the frame or its request failed, and the picture alone then scores it."""

    score: float
    has_information: float
    visual: float
    impressive: float
    loaded: float
    illustrative: float | None


@dataclass(frozen=True, slots=True)
class DecisionUsage:
    """Totals over successful responses only, each None when any of them omitted it."""

    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None
    # Concurrent requests overlap, so summed provider time can exceed wall time.
    provider_seconds: float | None


class DecisionRequests:
    """Accumulate usage across ranking steps. A step exceeding MAX_FAILED_SHARE aborts ranking, while smaller losses produce a warning describing their effect."""

    def __init__(self, config: DecisionConfig) -> None:
        self._config = config
        self._results: list[DecisionResult] = []
        self._warnings: list[str] = []

    def ask(
        self,
        questions: dict[str, Noul],
        requests: list[Content],
        noun: str,
        consequence: str,
    ) -> list[dict[str, float] | None]:
        """Each request's answers as probabilities, None where it failed."""
        if not requests:
            return []
        step("sending %s requests to %s: %d", noun, self._config.model, len(requests))
        rows = decide(self._config, questions=questions, requests=requests)
        errors = [row for row in rows if isinstance(row, DecisionError)]
        if len(errors) > MAX_FAILED_SHARE * len(rows):
            raise DecisionError(
                f"{len(errors)} of {len(rows)} {noun} requests failed; first: {errors[0]}"
            ) from errors[0]
        if errors:
            self._warnings.append(
                f"{len(errors)} of {len(rows)} {noun} requests failed after repeated decision host errors, {consequence}."
            )
        self._results.extend(row for row in rows if isinstance(row, DecisionResult))
        return [
            _probabilities(row.answers, questions)
            if isinstance(row, DecisionResult)
            else None
            for row in rows
        ]

    @property
    def usage(self) -> DecisionUsage:
        provider_seconds = sum_reported(
            [result.provider_seconds for result in self._results]
        )
        return DecisionUsage(
            sum_reported([result.input_tokens for result in self._results]),
            sum_reported([result.output_tokens for result in self._results]),
            sum_reported([result.cost_usd for result in self._results]),
            None if provider_seconds is None else round(provider_seconds, 3),
        )

    @property
    def warning(self) -> str | None:
        return " ".join(self._warnings) or None


def rank_by_decisions(
    candidates: list[StoredFrame],
    document: TranscriptDocument | None,
    config: DecisionConfig,
    *,
    duration: float,
    max_frames: int,
    min_gap_seconds: float,
) -> tuple[list[Pick], DecisionRequests]:
    """Return picks in rank order with the usage and warnings accumulated across ranking steps."""
    requests = DecisionRequests(config)
    assets = frame_assets(candidates)
    pictures = judge_pictures(requests, assets)
    illustrations = judge_speech(requests, candidates, assets, pictures, document)
    passing = score_frames(pictures, illustrations)
    items = join_neighbours(requests, candidates, assets, passing)
    repeats = find_repeats(requests, candidates, assets, items)
    order = rank_items(
        items, passing, candidates, even_gap_seconds=duration / max_frames
    )
    picks = select_ranked_frames(
        candidates,
        order,
        max_frames=max_frames,
        min_gap_seconds=min_gap_seconds,
        repeats=repeats,
    )
    return [
        (frame, {"selection_rank": rank, **asdict(passing[index])})
        for rank, (index, frame) in enumerate(picks, start=1)
    ], requests


def frame_assets(frames: list[StoredFrame]) -> list[FrameAssets]:
    with ThreadPoolExecutor(ASSET_WORKERS) as executor:
        return list(executor.map(_assets, [frame.image_path for frame in frames]))


def judge_pictures(
    requests: DecisionRequests, assets: list[FrameAssets]
) -> list[dict[str, float] | None]:
    """FRAME_QUESTIONS for each frame alone, None where its request failed, which leaves the frame out."""
    return requests.ask(
        FRAME_QUESTIONS,
        [[asset.alone] for asset in assets],
        "frame",
        "so those frames were left out of the ranking",
    )


def judge_speech(
    requests: DecisionRequests,
    frames: list[StoredFrame],
    assets: list[FrameAssets],
    pictures: list[dict[str, float] | None],
    document: TranscriptDocument | None,
) -> dict[int, dict[str, float] | None]:
    """Ask only where nearby speech could help a frame pass. Results are keyed by frame index.

    Without a document there are no speech requests. Failed requests leave the picture score unchanged.
    """
    speech: dict[int, str] = {}
    if document is not None:
        spoken = [
            segment
            for segment in document.segments
            if SOUND_ANNOTATION.sub("", segment.text).strip()
        ]
        for index, picture in enumerate(pictures):
            timestamp = frames[index].timestamp_seconds
            # A sure yes is the most speech can add.
            if (
                picture is not None
                and _passes(_decision(picture, {"illustrative": 1.0}))
                and (lines := _nearby(spoken, timestamp))
            ):
                speech[index] = _context(document, timestamp, lines)
    illustrations = requests.ask(
        CONTEXT_QUESTIONS,
        [[text, assets[index].alone] for index, text in speech.items()],
        "speech",
        "so those frames were scored by their picture alone",
    )
    return dict(zip(speech, illustrations, strict=True))


def score_frames(
    pictures: list[dict[str, float] | None],
    illustrations: dict[int, dict[str, float] | None],
) -> dict[int, FrameDecision]:
    """Keep passing frames in time order. Score the stronger of information and visual interest, plus the weighted speech match.

    The frame must clear MIN_SCORE, be fully loaded and have at least one positive answer about the picture or its connection to speech.
    A strong speech match exempts a frame from the low-score outlier filter because its contribution alone is close to the minimum.
    """
    decisions = (
        (index, _decision(picture, illustrations.get(index)))
        for index, picture in enumerate(pictures)
        if picture is not None
    )
    passing = {index: decision for index, decision in decisions if _passes(decision)}
    if not passing:
        return passing
    scores = np.array([decision.score for decision in passing.values()])
    median = np.median(scores)
    floor = median - max(
        OUTLIER_SPREADS * np.median(np.abs(scores - median)), OUTLIER_MIN_DISTANCE
    )
    return {
        index: decision
        for index, decision in passing.items()
        if decision.score >= floor or (decision.illustrative or 0.0) >= YES
    }


@dataclass(frozen=True, slots=True)
class Items:
    """Items in time order, each a run of neighbouring frames that show one thing.

    frames holds each item's chosen frame as a candidate index; ties[n] is the same_item answer between item n and item n + 1, None when their frames are not neighbours or the request failed.
    """

    frames: list[int]
    ties: list[float | None]


def join_neighbours(
    requests: DecisionRequests,
    frames: list[StoredFrame],
    assets: list[FrameAssets],
    passing: dict[int, FrameDecision],
) -> Items:
    """Neighbouring frames that both stay join one item when the later one builds on the earlier, or else when same_item answers SAME_ITEM or more; a failed request keeps its pair apart.

    Each item keeps its best-scored frame, leaving out any frame the next one builds on, since the model scores every stage of a build alike, so a half-drawn one would otherwise often stand for it.
    """
    neighbours = [(index - 1, index) for index in passing if index - 1 in passing]
    paired = sorted({index for pair in neighbours for index in pair})
    with ThreadPoolExecutor(ASSET_WORKERS) as executor:
        drawings = executor.map(_drawing, (frames[index] for index in paired))
        # Adjacent results can straddle a rejected frame. Only consecutive candidate indices form a neighbour pair.
        builds = {
            (first, second)
            for (first, before), (second, after) in pairwise(
                zip(paired, drawings, strict=True)
            )
            if second == first + 1 and builds_on(before, after)
        }
    pairs = [pair for pair in neighbours if pair not in builds]
    answers = requests.ask(
        SAME_ITEM_QUESTIONS,
        [_pair(assets[first], assets[second]) for first, second in pairs],
        "same-item",
        "so those neighbours were kept as separate items",
    )
    ties = {
        pair: answer["same_item"]
        for pair, answer in zip(pairs, answers, strict=True)
        if answer is not None
    }
    items: list[list[int]] = []
    for index in passing:
        pair = (index - 1, index)
        if pair in builds or ties.get(pair, 0.0) >= SAME_ITEM:
            items[-1].append(index)
        else:
            items.append([index])
    stages = {first for first, _ in builds}
    return Items(
        [
            max(
                (index for index in item if index not in stages),
                key=lambda index: passing[index].score,
            )
            for item in items
        ],
        [ties.get((before[-1], after[0])) for before, after in pairwise(items)],
    )


def find_repeats(
    requests: DecisionRequests,
    frames: list[StoredFrame],
    assets: list[FrameAssets],
    items: Items,
) -> frozenset[tuple[int, int]]:
    """Pairs of chosen frames, lower index first, that show one item again far apart: same_item at REPEAT or more for each item and its LOOKALIKES closest items in colour, unless join_neighbours compared them."""
    compared = {
        (number, number + 1) for number, tie in enumerate(items.ties) if tie is not None
    }
    lookalikes = _lookalikes(
        [frames[index].image_path for index in items.frames], compared
    )
    answers = requests.ask(
        SAME_ITEM_QUESTIONS,
        [
            _pair(assets[items.frames[first]], assets[items.frames[second]])
            for first, second in lookalikes
        ],
        "lookalike",
        "so those lookalikes were both kept",
    )
    return frozenset(
        (items.frames[first], items.frames[second])
        for (first, second), answer in zip(lookalikes, answers, strict=True)
        if answer is not None and answer["same_item"] >= REPEAT
    )


def rank_items(
    items: Items,
    passing: dict[int, FrameDecision],
    frames: list[StoredFrame],
    *,
    even_gap_seconds: float,
) -> list[int]:
    """The chosen frames' indexes, best first: items rank one at a time by score, lowered by how surely same_item ties them to an item already ranked and, by up to NEARNESS_WEIGHT, by how near in time they are to one, so things not yet shown and stretches not yet covered come first.

    even_gap_seconds is the gap that evenly spread picks would leave, and is how far a ranked item's nearness reaches.
    A tie across several items is the weakest one on the way, since a repeat needs every step between them to be one.
    The answer and the gap are the weights, so no cutoff decides what counts as a repeat or as too close.
    """
    scores = np.array([passing[index].score for index in items.frames], dtype=float)
    ties = np.array([tie or 0.0 for tie in items.ties])
    times = np.array(
        [frames[index].timestamp_seconds for index in items.frames], dtype=float
    )
    novelty = np.ones(len(scores))
    spread = np.ones(len(scores))
    ranked = np.zeros(len(scores), dtype=bool)
    order: list[int] = []
    for _ in items.frames:
        worth = scores * novelty * spread
        worth[ranked] = -np.inf
        # argmax breaks ties in time order.
        best = int(worth.argmax())
        ranked[best] = True
        order.append(items.frames[best])
        # Walk outwards on each side of the pick, carrying the weakest tie so far.
        left = np.minimum.accumulate(ties[:best][::-1])[::-1]
        right = np.minimum.accumulate(ties[best:])
        novelty[:best] = np.minimum(novelty[:best], 1 - left)
        novelty[best + 1 :] = np.minimum(novelty[best + 1 :], 1 - right)
        nearness = np.maximum(0.0, 1 - np.abs(times - times[best]) / even_gap_seconds)
        spread = np.minimum(spread, 1 - NEARNESS_WEIGHT * nearness)
    return order


def _drawing(frame: StoredFrame) -> np.ndarray:
    return edges(small_gray(frame.load().image))


def _assets(path: Path) -> FrameAssets:
    with Image.open(path) as image:
        original = image.convert("RGB")
    return FrameAssets(_jpeg(original, ALONE_SIZE), _jpeg(original, COMPARED_SIZE))


def _jpeg(image: Image.Image, size: tuple[int, int]) -> Asset:
    small = image.copy()
    small.thumbnail(size)
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=85)
    return Asset(buffer.getvalue())


def _pair(first: FrameAssets, second: FrameAssets) -> Content:
    return ["FIRST frame:", first.compared, "SECOND frame:", second.compared]


def _lookalikes(
    paths: list[Path], compared: set[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Pairs of positions in paths, lower first, joining each to its LOOKALIKES most similar in colour that compared does not hold."""
    if not paths:
        return []
    with ThreadPoolExecutor(ASSET_WORKERS) as executor:
        shares = np.sqrt(np.stack(list(executor.map(_colours, paths))))
    # Bhattacharyya overlap of the colour histograms, 1 for identical colours.
    similarity = shares @ shares.T
    np.fill_diagonal(similarity, -np.inf)
    for first, second in compared:
        similarity[first, second] = similarity[second, first] = -np.inf
    pairs: set[tuple[int, int]] = set()
    for item, row in enumerate(similarity):
        for _ in range(LOOKALIKES):
            other = int(row.argmax())
            if row[other] == -np.inf:
                break
            pairs.add((min(item, other), max(item, other)))
            row[other] = -np.inf
    return sorted(pairs)


def _colours(path: Path) -> np.ndarray:
    """The share of pixels in each of 512 colour bins."""
    with Image.open(path) as image:
        levels = np.asarray(image.convert("RGB").resize((160, 90))) // 32
    # Eight levels per channel make one bin: (255, 0, 64) -> 7 * 64 + 0 * 8 + 2 = 450.
    bins = levels[..., 0].astype(int) * 64 + levels[..., 1] * 8 + levels[..., 2]
    return np.bincount(bins.ravel(), minlength=512) / bins.size


def _decision(
    picture: dict[str, float], context: dict[str, float] | None
) -> FrameDecision:
    illustrative = None if context is None else context["illustrative"]
    return FrameDecision(
        max(picture["has_information"], picture["visual"])
        + CONTEXT_WEIGHT * (illustrative or 0.0),
        picture["has_information"],
        picture["visual"],
        picture["impressive"],
        picture["loaded"],
        illustrative,
    )


def _passes(decision: FrameDecision) -> bool:
    return (
        decision.score >= MIN_SCORE
        and max(decision.has_information, decision.visual, decision.illustrative or 0.0)
        >= YES
        and decision.loaded >= YES
    )


def _probabilities(
    answers: dict[str, Answer], questions: dict[str, Noul]
) -> dict[str, float]:
    # A missing answer counts as no.
    return {
        name: answer.noul
        if isinstance(answer := answers.get(name), NoulAnswer)
        else 0.0
        for name in questions
    }


def _context(
    document: TranscriptDocument, timestamp: float, lines: list[TranscriptSegment]
) -> str:
    """The marker sits between the lines that start before the frame and those that start after it."""
    spoken = [segment.text for segment in lines if segment.start_seconds <= timestamp]
    spoken.append(MARKER)
    spoken += [segment.text for segment in lines if segment.start_seconds > timestamp]
    chapter = next(
        (
            chapter.title
            for chapter in reversed(document.metadata.chapters)
            if chapter.start_seconds <= timestamp
        ),
        None,
    )
    header = f"Chapter: {chapter}\n" if chapter else ""
    return (
        f"{header}Transcript around a frame from a YouTube video:\n{' '.join(spoken)}"
    )


def _nearby(
    segments: list[TranscriptSegment], timestamp: float
) -> list[TranscriptSegment]:
    return [
        segment
        for segment in segments
        if segment.start_seconds - CONTEXT_SECONDS
        <= timestamp
        <= segment.end_seconds + CONTEXT_SECONDS
    ]
