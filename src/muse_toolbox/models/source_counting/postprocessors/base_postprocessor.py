"""Abstract base interfaces and data contracts for temporal post-processing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
import logging
import re
from typing import Any

import torch

from muse_toolbox.utils.dsp import STFTtransform

log = logging.getLogger(__name__)


def sanitize_postprocessor_tag(raw: str) -> str:
    """Converts a post-processor tag into a portable filesystem directory name.

    Args:
        raw (str): Raw tag string (e.g. ``"causal_hmm_stay0.995"``).

    Returns:
        str: Sanitized folder-safe identifier containing only ``[A-Za-z0-9_.-]``.
    """
    cleaned = re.sub(r"[\s/\\]+", "_", str(raw).strip())
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "", cleaned)
    return cleaned or "postprocessor"


def format_float_tag(value: float, precision: int = 4) -> str:
    """Formats a floating-point parameter compactly for folder tags (``0.995 -> 0p995``).

    Args:
        value (float): Numeric scalar to format.
        precision (int, optional): Maximum significant decimal digits. Defaults to ``4``.

    Returns:
        str: Compact string with ``.`` replaced by ``p`` and trailing zeros stripped.
    """
    text = f"{float(value):.{precision}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace("-", "m").replace(".", "p")


def resolve_frame_shift_s(
    frame_shift_s: float = 0.01,
    transform: STFTtransform | None = None,
) -> float:
    """Resolves STFT frame shift in seconds from an optional transform object.

    Args:
        frame_shift_s (float, optional): Fallback frame shift in seconds.
            Defaults to ``0.01``.
        transform (STFTtransform | None, optional): Optional STFT transform whose
            ``frame_shift`` or ``hop_length / fs`` overrides ``frame_shift_s``.

    Returns:
        float: Strictly positive frame shift duration in seconds.

    Raises:
        ValueError: If the resolved frame shift is not strictly positive.
    """
    resolved = float(frame_shift_s)
    if transform is not None:
        fs_attr = getattr(transform, "frame_shift", None)
        if isinstance(fs_attr, (int, float)) and fs_attr > 0:
            resolved = float(fs_attr)
        else:
            hop = getattr(transform, "hop_length", None)
            sr = getattr(transform, "fs", None)
            if isinstance(hop, (int, float)) and isinstance(sr, (int, float)) and sr > 0:
                resolved = float(hop) / float(sr)
    if resolved <= 0.0:
        raise ValueError(f"frame_shift_s must be > 0, got {resolved}.")
    return resolved


@dataclass
class PostProcessOutput:
    """Standardized output container emitted by all temporal post-processors.

    Separating ``soft_logits`` from ``decision_logits`` ensures threshold-free metrics
    (such as ``AveragePrecision``) continue receiving well-calibrated continuous scores
    when discrete path decoders (such as Sticky Viterbi) adjust hard frame decisions.

    Attributes:
        soft_logits (torch.Tensor): Continuous float32 logits/log-posteriors of shape
            ``(T, C)`` consumed by probability-based metrics (e.g., ``AveragePrecision``).
        decision_logits (torch.Tensor): Float32 logits/scores of shape ``(T, C)`` whose
            ``argmax(dim=-1)`` equals ``counts`` identically.
        counts (torch.Tensor): Int64 discrete source counts of shape ``(T,)``.
        metadata (dict[str, Any]): Optional per-recording diagnostic metadata.
    """

    soft_logits: torch.Tensor
    decision_logits: torch.Tensor
    counts: torch.Tensor
    metadata: dict[str, Any] = field(default_factory=dict)


class BasePostProcessor(ABC):
    """Abstract base class for online causal and offline non-causal post-processors."""

    def __init__(
        self,
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes base post-processor timing and naming metadata.

        Args:
            frame_shift_s (float, optional): Frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform overriding
                ``frame_shift_s``. Defaults to ``None``.
            tag (str | None, optional): Optional explicit output directory tag overriding
                auto-generated parameter tags. Defaults to ``None``.
        """
        self.frame_shift_s: float = resolve_frame_shift_s(
            frame_shift_s=frame_shift_s,
            transform=transform,
        )
        self._explicit_tag: str | None = tag

    @property
    def is_enabled(self) -> bool:
        """Whether this post-processor modifies outputs (``False`` only for disabled no-op)."""
        return True

    @property
    @abstractmethod
    def is_causal(self) -> bool:
        """Whether outputs at frame ``t`` depend strictly on frames ``<= t``."""

    @property
    @abstractmethod
    def lookahead_frames(self) -> int:
        """Future look-ahead frames required (``0`` if causal, ``-1`` if full recording)."""

    @property
    def lookahead_s(self) -> float | None:
        """Future look-ahead in seconds, or ``None`` if full recording is required."""
        la = self.lookahead_frames
        if la < 0:
            return None
        return float(la) * self.frame_shift_s

    @property
    @abstractmethod
    def produces_soft_scores(self) -> bool:
        """Whether this stage outputs updated continuous logits/log-posteriors."""

    @property
    @abstractmethod
    def requires_full_recording(self) -> bool:
        """Whether decoding cannot stream chunk-by-chunk and needs the full recording."""

    @property
    def needs_val_fit(self) -> bool:
        """Whether statistics (e.g., class priors/transitions) should be fitted on val."""
        return False

    @abstractmethod
    def _build_default_tag(self) -> str:
        """Builds a descriptive canonical identifier encoding key hyperparameters."""

    @property
    def resolved_tag(self) -> str:
        """Filesystem-safe folder identifier for saving post-processed results."""
        raw = self._explicit_tag if self._explicit_tag else self._build_default_tag()
        return sanitize_postprocessor_tag(raw)

    @abstractmethod
    def get_config(self) -> dict[str, Any]:
        """Returns a complete JSON/YAML-serializable configuration dictionary."""

    def fit_from_validation(
        self, recordings: Iterable[dict[str, Any]]
    ) -> dict[str, Any]:
        """Optional hook to fit empirical parameters strictly on validation recordings.

        Args:
            recordings (Iterable[dict[str, Any]]): Stream of validation recording dicts.

        Returns:
            dict[str, Any]: Summary of fitted statistics (empty if not applicable).
        """
        _ = recordings
        return {}

    @staticmethod
    def _validate_logits_tensor(
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Validates 2D ``(T, C)`` shapes and returns float32 ``(logits, soft)`` tensors."""
        if logits.ndim != 2:
            raise ValueError(
                f"Expected 2D frame logits tensor (T, C), got shape {tuple(logits.shape)}."
            )
        logits_f = logits.detach().to(dtype=torch.float32)
        if prev_soft_logits is not None:
            if prev_soft_logits.shape != logits_f.shape:
                raise ValueError(
                    f"prev_soft_logits shape {tuple(prev_soft_logits.shape)} "
                    f"does not match logits shape {tuple(logits_f.shape)}."
                )
            soft_f = prev_soft_logits.detach().to(dtype=torch.float32)
        else:
            soft_f = logits_f
        return logits_f, soft_f

    @abstractmethod
    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Applies temporal post-processing to one complete recording's frame logits.

        Args:
            logits (torch.Tensor): Input frame logits of shape ``(T, C)``.
            prev_soft_logits (torch.Tensor | None, optional): Optional upstream
                continuous logits of shape ``(T, C)`` preserved for ``AveragePrecision``.

        Returns:
            PostProcessOutput: Processed soft/decision logits, discrete counts, and metadata.
        """

    def init_state(
        self,
        num_classes: int,
        device: torch.device | None = None,
    ) -> Any:
        """Initializes causal streaming state for ``step()`` chunk execution.

        Args:
            num_classes (int): Number of speaker-count classes ``C``.
            device (torch.device | None, optional): Target tensor device.

        Returns:
            Any: Opaque per-recording state object.
        """
        _ = num_classes, device
        if self.requires_full_recording:
            raise RuntimeError(
                f"{self.__class__.__name__} ({self.resolved_tag}) requires full recording "
                "context and cannot run incrementally via step()."
            )
        return None

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, Any]:
        """Processes one causal chunk incrementally given ``state``.

        Args:
            logits_chunk (torch.Tensor): Chunk frame logits of shape ``(T_chunk, C)``.
            state (Any, optional): Per-recording state from previous ``step()`` call.
            prev_soft_chunk (torch.Tensor | None, optional): Optional upstream continuous
                chunk logits preserved for ``AveragePrecision``.

        Returns:
            tuple[PostProcessOutput, Any]: ``(chunk_output, updated_state)``.
        """
        _ = logits_chunk, state, prev_soft_chunk
        raise RuntimeError(
            f"{self.__class__.__name__} ({self.resolved_tag}) does not support streaming step()."
        )


class IdentityPostProcessor(BasePostProcessor):
    """Disabled pass-through post-processor preserving raw neural decisions."""

    def __init__(
        self,
        enabled: bool = False,
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes the pass-through identity post-processor.

        Args:
            enabled (bool, optional): Keep ``False`` (default) to disable post-processing
                callbacks/folders cleanly; set ``True`` to explicitly emit ``raw`` copies.
            frame_shift_s (float, optional): Frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform.
            tag (str | None, optional): Optional explicit output directory tag.
        """
        super().__init__(frame_shift_s=frame_shift_s, transform=transform, tag=tag)
        self._enabled = bool(enabled)

    @property
    def is_enabled(self) -> bool:
        """Returns whether post-processing artifact generation is enabled."""
        return self._enabled

    @property
    def is_causal(self) -> bool:
        """Pass-through requires zero look-ahead."""
        return True

    @property
    def lookahead_frames(self) -> int:
        """Zero future frames required."""
        return 0

    @property
    def produces_soft_scores(self) -> bool:
        """Emits incoming continuous logits unchanged."""
        return True

    @property
    def requires_full_recording(self) -> bool:
        """Pass-through works frame-by-frame without full-recording buffering."""
        return False

    def _build_default_tag(self) -> str:
        """Returns ``"none"`` when disabled or ``"raw"`` when explicitly enabled."""
        return "raw" if self._enabled else "none"

    def get_config(self) -> dict[str, Any]:
        """Returns serializable configuration dictionary."""
        return {
            "class": self.__class__.__name__,
            "enabled": self._enabled,
            "frame_shift_s": self.frame_shift_s,
            "is_causal": self.is_causal,
            "lookahead_frames": self.lookahead_frames,
            "lookahead_s": self.lookahead_s,
            "tag": self.resolved_tag,
        }

    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Returns raw logits and argmax counts untouched."""
        logits_f, soft_f = self._validate_logits_tensor(logits, prev_soft_logits)
        counts = (
            torch.argmax(logits_f, dim=-1).to(dtype=torch.int64)
            if logits_f.shape[0] > 0
            else torch.zeros((0,), dtype=torch.int64, device=logits_f.device)
        )
        return PostProcessOutput(
            soft_logits=soft_f,
            decision_logits=logits_f,
            counts=counts,
        )

    def init_state(
        self,
        num_classes: int,
        device: torch.device | None = None,
    ) -> None:
        """Pass-through carries no recurrent state."""
        _ = num_classes, device
        return None

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, None]:
        """Returns chunk pass-through output with ``None`` state."""
        _ = state
        return self.process_recording(logits_chunk, prev_soft_logits=prev_soft_chunk), None
