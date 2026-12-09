"""Temporal post-processing modules for causal and non-causal source counting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from muse_toolbox.models.source_counting.postprocessors.base_postprocessor import (
    BasePostProcessor,
    IdentityPostProcessor,
    PostProcessOutput,
    format_float_tag,
    resolve_frame_shift_s,
    sanitize_postprocessor_tag,
)
from muse_toolbox.models.source_counting.postprocessors.cascade import (
    CascadePostProcessor,
    instantiate_postprocessor_item,
)
from muse_toolbox.models.source_counting.postprocessors.hysteresis import (
    CausalHysteresisPostProcessor,
)
from muse_toolbox.models.source_counting.postprocessors.markov import (
    MarkovPostProcessor,
)
from muse_toolbox.models.source_counting.postprocessors.smoothing import (
    TemporalSmoothingPostProcessor,
)
from muse_toolbox.utils.dsp import STFTtransform


def resolve_postprocessor(
    spec: Any,
    transform: STFTtransform | None = None,
    frame_shift_s: float = 0.01,
) -> BasePostProcessor:
    """Resolves a Hydra config, partial, list, or instance into a :class:`BasePostProcessor`.

    Args:
        spec (Any): Post-processor instance, Hydra ``DictConfig``/dict, list of stages
            (auto-wrapped in :class:`CascadePostProcessor`), ``functools.partial``, or
            ``None`` (resolved to disabled :class:`IdentityPostProcessor`).
        transform (STFTtransform | None, optional): Optional STFT transform providing
            ``frame_shift``. Defaults to ``None``.
        frame_shift_s (float, optional): Fallback frame shift in seconds.
            Defaults to ``0.01``.

    Returns:
        BasePostProcessor: Resolved post-processor instance.
    """
    resolved_shift = resolve_frame_shift_s(frame_shift_s=frame_shift_s, transform=transform)
    if spec is None:
        return IdentityPostProcessor(
            enabled=False, frame_shift_s=resolved_shift, transform=transform
        )
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        return CascadePostProcessor(
            steps=list(spec), frame_shift_s=resolved_shift, transform=transform
        )
    return instantiate_postprocessor_item(
        spec, transform=transform, frame_shift_s=resolved_shift
    )


__all__ = [
    "BasePostProcessor",
    "CascadePostProcessor",
    "CausalHysteresisPostProcessor",
    "IdentityPostProcessor",
    "MarkovPostProcessor",
    "PostProcessOutput",
    "TemporalSmoothingPostProcessor",
    "format_float_tag",
    "resolve_frame_shift_s",
    "resolve_postprocessor",
    "sanitize_postprocessor_tag",
]
