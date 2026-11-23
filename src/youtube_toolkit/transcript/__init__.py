"""Transcripts of a video: fetched from captions or speech-to-text and saved for reuse, regrouped into sentences, and searched for the names a model should spell right."""

from .fetch import fetch_transcript
from .names import repeated_names
from .sentences import split_sentences

__all__ = [
    "fetch_transcript",
    "repeated_names",
    "split_sentences",
]
