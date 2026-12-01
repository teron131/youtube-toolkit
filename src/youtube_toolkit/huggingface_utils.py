"""Hugging Face plumbing shared by local speech-to-text and local embeddings.

Availability checks do not import model libraries; callers must check their extra before inspecting the model cache or selecting a device.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path


def local_embedding_installed() -> bool:
    """Installing the libraries is what switches the local route on; the model itself has a default."""
    try:
        return all(
            find_spec(module) is not None
            for module in ("sentence_transformers", "torch")
        )
    except (ImportError, ValueError):
        return False


def model_downloaded(model: str) -> bool:
    """A local directory counts as downloaded, and a model ID counts once its config.json is in the Hugging Face cache."""
    if Path(model).is_dir():
        return True
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(model, "config.json"), str)


def torch_device() -> str:
    """Prefer an Nvidia GPU, then the Apple GPU, then the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def quiet_transformers(*, downloaded: bool) -> None:
    """Library chatter would pollute the CLI's JSON and error output, so only progress for a download, which can take minutes, still shows."""
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    if downloaded:
        transformers_logging.disable_progress_bar()
