"""Strictly causal dwell-time / confidence-margin hysteresis filter."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

try:
    from numba import njit as _numba_njit

    def _njit(fn: Any) -> Any:
        """Compiles numeric frame kernels with Numba disk caching enabled."""
        return _numba_njit(cache=True)(fn)

except ImportError:  # pragma: no cover

    def _njit(fn: Any) -> Any:
        """Pure-Python fallback decorator when Numba is unavailable."""
        return fn


from muse_toolbox.models.source_counting.postprocessors.base_postprocessor import (
    BasePostProcessor,
    PostProcessOutput,
    format_float_tag,
)
from muse_toolbox.utils.dsp import STFTtransform

log = logging.getLogger(__name__)


@_njit
def _hysteresis_kernel(
    arr: np.ndarray,
    dwell: int,
    margin: float,
    has_committed: bool,
    committed_in: int,
    candidate_in: int,
    streak_in: int,
) -> tuple[np.ndarray, int, int, int]:
    """Compiled causal minimum-dwell / probability-margin confirmation loop.

    Args:
        arr (np.ndarray): Contiguous ``(T, C)`` float32 or float64 logit matrix.
        dwell (int): Required consecutive confirmation frames ``>= 1``.
        margin (float): Minimum softmax probability excess ``p(cand) - p(curr)``.
        has_committed (bool): Whether prior state already has a committed class.
        committed_in (int): Prior committed class index.
        candidate_in (int): Prior candidate class index.
        streak_in (int): Prior consecutive confirmation frame count.

    Returns:
        tuple[np.ndarray, int, int, int]:
            ``(counts_np, committed_out, candidate_out, streak_out)``.
    """
    t_len, num_classes = arr.shape
    counts_np = np.empty(t_len, dtype=np.int64)
    committed = committed_in
    candidate = candidate_in
    streak = streak_in
    is_init = has_committed

    for t in range(t_len):
        m = float(arr[t, 0])
        k_obs = 0
        for k in range(1, num_classes):
            v = float(arr[t, k])
            if v > m:
                m = v
                k_obs = k

        if not is_init:
            committed = k_obs
            candidate = k_obs
            streak = 0
            is_init = True
        elif k_obs != committed:
            if margin <= 0.0:
                passes_margin = True
            else:
                denom = 0.0
                for k in range(num_classes):
                    denom += math.exp(float(arr[t, k]) - m)
                p_obs = math.exp(float(arr[t, k_obs]) - m) / denom
                p_com = math.exp(float(arr[t, committed]) - m) / denom
                passes_margin = (p_obs - p_com) >= margin

            if passes_margin:
                if k_obs == candidate:
                    streak += 1
                else:
                    candidate = k_obs
                    streak = 1
                if streak >= dwell:
                    committed = candidate
                    streak = 0
            else:
                candidate = committed
                streak = 0
        else:
            candidate = committed
            streak = 0

        counts_np[t] = committed

    return counts_np, committed, candidate, streak


class CausalHysteresisPostProcessor(BasePostProcessor):
    """Causal minimum-dwell confirmation filter suppressing short boundary flickers.

    A predicted speaker-count change triggers a state transition only after the new
    candidate class remains top-ranked for ``min_dwell_frames`` consecutive frames
    (optionally exceeding ``min_prob_margin`` over the currently committed class).
    """

    def __init__(
        self,
        min_dwell_frames: int | None = None,
        min_dwell_ms: float = 100.0,
        min_prob_margin: float = 0.0,
        preserve_soft_scores_for_ap: bool = True,
        decision_margin: float = 20.0,
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes the causal hysteresis post-processor.

        Args:
            min_dwell_frames (int | None, optional): Consecutive confirmation frames
                required before switching state. If ``None``, resolved from ``min_dwell_ms``.
            min_dwell_ms (float, optional): Confirmation dwell duration in milliseconds
                (used when ``min_dwell_frames`` is ``None``). Defaults to ``100.0``.
            min_prob_margin (float, optional): Optional minimum probability excess
                ``p(cand) - p(curr) >= min_prob_margin`` required per confirmation step.
                Defaults to ``0.0``.
            preserve_soft_scores_for_ap (bool, optional): Preserve incoming continuous
                logits in ``soft_logits`` for ``AveragePrecision``. Defaults to ``True``.
            decision_margin (float, optional): Logit scale encoding committed counts in
                ``decision_logits``. Defaults to ``20.0``.
            frame_shift_s (float, optional): Frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform.
            tag (str | None, optional): Optional explicit output directory tag.

        Raises:
            ValueError: If dwell duration is invalid or probability margin is outside ``[0, 1]``.
        """
        super().__init__(frame_shift_s=frame_shift_s, transform=transform, tag=tag)
        if min_dwell_frames is not None:
            dwell = int(min_dwell_frames)
        else:
            dwell = max(1, int(round((float(min_dwell_ms) / 1000.0) / self.frame_shift_s)))
        if dwell < 1:
            raise ValueError(f"min_dwell_frames must be >= 1, got {dwell}.")
        if not (0.0 <= float(min_prob_margin) <= 1.0):
            raise ValueError(
                f"min_prob_margin must be in [0, 1], got {min_prob_margin}."
            )

        self.min_dwell_frames: int = dwell
        self.min_dwell_ms: float = float(dwell) * self.frame_shift_s * 1000.0
        self.min_prob_margin: float = float(min_prob_margin)
        self.preserve_soft_scores_for_ap: bool = bool(preserve_soft_scores_for_ap)
        self.decision_margin: float = float(decision_margin)

    @property
    def is_causal(self) -> bool:
        """Requires zero future look-ahead."""
        return True

    @property
    def lookahead_frames(self) -> int:
        """Zero future frames required."""
        return 0

    @property
    def produces_soft_scores(self) -> bool:
        """Hysteresis outputs discrete committed count paths rather than probabilities."""
        return False

    @property
    def requires_full_recording(self) -> bool:
        """Supports frame-by-frame online chunk streaming."""
        return False

    def _build_default_tag(self) -> str:
        """Builds readable default identifier."""
        dur_ms = int(round(self.min_dwell_ms))
        if self.min_prob_margin > 0.0:
            return f"causal_hysteresis_d{dur_ms}ms_m{format_float_tag(self.min_prob_margin, 2)}"
        return f"causal_hysteresis_d{dur_ms}ms"

    def get_config(self) -> dict[str, Any]:
        """Returns full JSON/YAML-serializable configuration dictionary."""
        return {
            "class": self.__class__.__name__,
            "min_dwell_frames": self.min_dwell_frames,
            "min_dwell_ms": self.min_dwell_ms,
            "min_prob_margin": self.min_prob_margin,
            "preserve_soft_scores_for_ap": self.preserve_soft_scores_for_ap,
            "decision_margin": self.decision_margin,
            "frame_shift_s": self.frame_shift_s,
            "is_causal": self.is_causal,
            "lookahead_frames": self.lookahead_frames,
            "lookahead_s": self.lookahead_s,
            "produces_soft_scores": self.produces_soft_scores,
            "requires_full_recording": self.requires_full_recording,
            "tag": self.resolved_tag,
        }

    def init_state(
        self,
        num_classes: int,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        """Initializes causal dwell state."""
        _ = num_classes, device
        return {"committed": None, "candidate": None, "streak": 0}

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, dict[str, Any]]:
        """Applies causal minimum-dwell confirmation incrementally over one chunk."""
        logits_f, soft_f = self._validate_logits_tensor(logits_chunk, prev_soft_chunk)
        t_len, num_classes = logits_f.shape
        if state is None:
            state = self.init_state(num_classes=num_classes, device=logits_f.device)
        if t_len == 0:
            empty_c = torch.zeros((0,), dtype=torch.int64, device=logits_f.device)
            empty_f = torch.zeros((0, num_classes), dtype=torch.float32, device=logits_f.device)
            return (
                PostProcessOutput(
                    soft_logits=empty_f, decision_logits=empty_f, counts=empty_c
                ),
                state,
            )

        arr = np.ascontiguousarray(logits_f.detach().cpu().numpy())
        committed_prev: int | None = state["committed"]
        candidate_prev: int | None = state["candidate"]
        streak_prev = int(state["streak"])

        counts_np, committed, candidate, streak = _hysteresis_kernel(
            arr,
            int(self.min_dwell_frames),
            float(self.min_prob_margin),
            committed_prev is not None,
            int(committed_prev) if committed_prev is not None else 0,
            int(candidate_prev) if candidate_prev is not None else 0,
            streak_prev,
        )

        counts_t = torch.from_numpy(counts_np).to(logits_f.device)
        decision_logits = (
            F.one_hot(counts_t.clamp(min=0, max=max(0, num_classes - 1)), num_classes=num_classes)
            .to(dtype=torch.float32)
            * self.decision_margin
        )
        out_soft = soft_f if self.preserve_soft_scores_for_ap else decision_logits
        return (
            PostProcessOutput(
                soft_logits=out_soft,
                decision_logits=decision_logits,
                counts=counts_t,
            ),
            {"committed": committed, "candidate": candidate, "streak": streak},
        )

    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Applies causal hysteresis filtering across one complete recording."""
        logits_f, soft_f = self._validate_logits_tensor(logits, prev_soft_logits)
        num_classes = int(logits_f.shape[1])
        out, _ = self.step(
            logits_f,
            state=self.init_state(num_classes=num_classes, device=logits_f.device),
            prev_soft_chunk=soft_f,
        )
        return out
