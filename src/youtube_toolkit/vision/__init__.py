"""Frame selection for two outputs. Vision ranks candidates and renders collages. Frame downloads use the same extraction and JPEG writing routines."""

from .candidates import collect_candidates, save_frame
from .workflow import sample_vision

__all__ = [
    "collect_candidates",
    "sample_vision",
    "save_frame",
]
