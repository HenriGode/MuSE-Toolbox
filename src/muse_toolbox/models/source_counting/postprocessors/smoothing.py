"""Temporal moving-average (Boxcar) and exponential moving-average (EMA) smoothers."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import torch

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


def _logsumexp_np(arr: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Computes numerically stable log-sum-exp in ``float64``."""
    m = np.max(arr, axis=axis, keepdims=True)
    lse = m + np.log(np.sum(np.exp(arr - m), axis=axis, keepdims=True))
    return lse if keepdims else np.squeeze(lse, axis=axis)


@_njit
def _ema_causal_kernel(
    x_chunk: np.ndarray,
    alpha: float,
    has_prev: bool,
    prev_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled strictly causal exponential moving-average frame loop.

    Args:
        x_chunk (np.ndarray): Contiguous ``(T, C)`` float64 domain sequence.
        alpha (float): EMA smoothing gain in ``(0, 1]``.
        has_prev (bool): Whether ``prev_in`` carries initialized recursive state.
        prev_in (np.ndarray): ``(C,)`` float64 prior recursive state.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(smoothed_chunk, final_state)``.
    """
    t_len, num_classes = x_chunk.shape
    smoothed = np.empty((t_len, num_classes), dtype=np.float64)
    prev = np.empty(num_classes, dtype=np.float64)
    if t_len == 0 or num_classes == 0:
        for k in range(num_classes):
            prev[k] = prev_in[k]
        return smoothed, prev

    if alpha >= 1.0 - 1e-12:
        for t in range(t_len):
            for k in range(num_classes):
                smoothed[t, k] = x_chunk[t, k]
        for k in range(num_classes):
            prev[k] = x_chunk[t_len - 1, k]
        return smoothed, prev

    one_minus = 1.0 - alpha
    if has_prev:
        for k in range(num_classes):
            prev[k] = prev_in[k]

    for t in range(t_len):
        if t == 0 and not has_prev:
            for k in range(num_classes):
                val = x_chunk[0, k]
                prev[k] = val
                smoothed[0, k] = val
        else:
            for k in range(num_classes):
                val = one_minus * prev[k] + alpha * x_chunk[t, k]
                prev[k] = val
                smoothed[t, k] = val
    return smoothed, prev


@_njit
def _ema_bidir_kernel(x: np.ndarray, alpha: float) -> np.ndarray:
    """Compiled zero-phase forward-backward exponential moving-average kernel.

    Args:
        x (np.ndarray): Contiguous ``(T, C)`` float64 domain sequence.
        alpha (float): EMA smoothing gain in ``(0, 1]``.

    Returns:
        np.ndarray: Symmetric ``0.5 * (fwd + bwd)`` smoothed ``(T, C)`` sequence.
    """
    t_len, num_classes = x.shape
    out = np.empty((t_len, num_classes), dtype=np.float64)
    if t_len == 0 or num_classes == 0:
        return out

    one_minus = 1.0 - alpha
    cur = np.empty(num_classes, dtype=np.float64)
    for k in range(num_classes):
        cur[k] = x[0, k]
        out[0, k] = cur[k]
    for t in range(1, t_len):
        for k in range(num_classes):
            val = one_minus * cur[k] + alpha * x[t, k]
            cur[k] = val
            out[t, k] = val

    for k in range(num_classes):
        cur[k] = x[t_len - 1, k]
        out[t_len - 1, k] = 0.5 * (out[t_len - 1, k] + cur[k])
    for t in range(t_len - 2, -1, -1):
        for k in range(num_classes):
            val = one_minus * cur[k] + alpha * x[t, k]
            cur[k] = val
            out[t, k] = 0.5 * (out[t, k] + val)
    return out


class TemporalSmoothingPostProcessor(BasePostProcessor):
    """Unified Boxcar and Exponential Moving Average temporal post-processor.

    Supports both strictly frame-causal streaming (``causal=True``, zero look-ahead)
    and bidirectional non-causal centered smoothing (``causal=False``), operating over
    either unnormalized logits (``domain="logits"``) or softmax posterior probabilities
    (``domain="probs"``).
    """

    def __init__(
        self,
        mode: str = "boxcar",
        causal: bool = True,
        domain: str = "probs",
        window_frames: int | None = None,
        window_ms: float | None = 510.0,
        alpha: float | None = None,
        tau_ms: float | None = 150.0,
        temperature: float = 1.0,
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes the temporal smoother.

        Args:
            mode (str, optional): Smoothing filter family (``"boxcar"`` or ``"ema"``).
                Defaults to ``"boxcar"``.
            causal (bool, optional): If ``True``, strictly trailing causal filtering with
                zero future look-ahead. If ``False``, centered symmetric Boxcar or
                zero-phase forward-backward EMA. Defaults to ``True``.
            domain (str, optional): Filtering domain (``"probs"`` or ``"logits"``). When
                ``"probs"``, smoothed posteriors are converted back to normalized
                log-posteriors so ``softmax`` recovers exact smoothed probabilities.
                Defaults to ``"probs"``.
            window_frames (int | None, optional): Explicit Boxcar window size in frames.
                If ``None``, resolved from ``window_ms``. Defaults to ``None``.
            window_ms (float | None, optional): Boxcar window duration in milliseconds
                (used when ``window_frames`` is ``None``). Defaults to ``510.0``.
            alpha (float | None, optional): Explicit EMA update gain ``(0, 1]`` where
                ``s_t = (1 - alpha) * s_{t-1} + alpha * x_t``. If ``None``, resolved from
                ``tau_ms``. Defaults to ``None``.
            tau_ms (float | None, optional): EMA time constant in milliseconds
                (``alpha = 1 - exp(-frame_shift_s / (tau_ms / 1000))``). Defaults to ``150.0``.
            temperature (float, optional): Positive temperature scaling applied to raw
                logits before smoothing. Defaults to ``1.0``.
            frame_shift_s (float, optional): Frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform overriding
                ``frame_shift_s``. Defaults to ``None``.
            tag (str | None, optional): Optional explicit output directory tag.

        Raises:
            ValueError: If parameters fall outside valid ranges.
        """
        super().__init__(frame_shift_s=frame_shift_s, transform=transform, tag=tag)
        norm_mode = mode.strip().lower()
        if norm_mode not in {"boxcar", "ema"}:
            raise ValueError(f"Unsupported smoothing mode='{mode}'. Expected 'boxcar' or 'ema'.")
        norm_domain = domain.strip().lower()
        if norm_domain not in {"probs", "logits"}:
            raise ValueError(
                f"Unsupported smoothing domain='{domain}'. Expected 'probs' or 'logits'."
            )
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")

        self.mode: str = norm_mode
        self._requested_causal: bool = bool(causal)
        self.domain: str = norm_domain
        self.temperature: float = float(temperature)
        self.window_ms: float | None = float(window_ms) if window_ms is not None else None
        self.tau_ms: float | None = float(tau_ms) if tau_ms is not None else None

        if self.mode == "boxcar":
            if window_frames is not None:
                w_frames = int(window_frames)
            elif self.window_ms is not None:
                w_frames = max(1, int(round((self.window_ms / 1000.0) / self.frame_shift_s)))
            else:
                raise ValueError("Either window_frames or window_ms must be set for mode='boxcar'.")
            if w_frames < 1:
                raise ValueError(f"window_frames must be >= 1, got {w_frames}.")
            if not self._requested_causal and w_frames % 2 == 0:
                w_frames += 1
                log.info(
                    f"Centered Boxcar requires odd window length; adjusted even window to {w_frames} frames."
                )
            self.window_frames: int = w_frames
            self.alpha: float = 1.0
        else:
            if alpha is not None:
                resolved_alpha = float(alpha)
            elif self.tau_ms is not None:
                if self.tau_ms <= 0.0:
                    resolved_alpha = 1.0
                else:
                    resolved_alpha = 1.0 - math.exp(
                        -self.frame_shift_s / (self.tau_ms / 1000.0)
                    )
            else:
                raise ValueError("Either alpha or tau_ms must be set for mode='ema'.")
            if not (0.0 < resolved_alpha <= 1.0):
                raise ValueError(f"EMA alpha must be in (0, 1], got {resolved_alpha}.")
            self.alpha = resolved_alpha
            self.window_frames = 1

    @property
    def is_causal(self) -> bool:
        """Whether smoothing requires zero future frames."""
        if self.mode == "boxcar" and self.window_frames == 1:
            return True
        if self.mode == "ema" and self.alpha >= 1.0 - 1e-12:
            return True
        return self._requested_causal

    @property
    def lookahead_frames(self) -> int:
        """Number of future frames accessed (``0`` if causal, ``-1`` if bi-dir EMA)."""
        if self.is_causal:
            return 0
        if self.mode == "boxcar":
            return (self.window_frames - 1) // 2
        return -1

    @property
    def produces_soft_scores(self) -> bool:
        """Returns ``True`` since continuous smoothed logits/posteriors are emitted."""
        return True

    @property
    def requires_full_recording(self) -> bool:
        """Non-causal centered Boxcar and forward-backward EMA require full recordings."""
        return not self.is_causal

    def _build_default_tag(self) -> str:
        """Builds readable default identifier encoding mode, window/tau, causality, domain."""
        caus_str = "causal" if self.is_causal else "center"
        if self.mode == "boxcar":
            dur_ms = int(round(self.window_frames * self.frame_shift_s * 1000.0))
            return f"boxcar_w{dur_ms}ms_{caus_str}_{self.domain}"
        if self.tau_ms is not None and self.alpha < 1.0:
            tau_str = f"t{format_float_tag(self.tau_ms, 1)}ms"
        else:
            tau_str = f"a{format_float_tag(self.alpha, 4)}"
        return f"ema_{tau_str}_{caus_str}_{self.domain}"

    def get_config(self) -> dict[str, Any]:
        """Returns full JSON/YAML-serializable configuration dictionary."""
        return {
            "class": self.__class__.__name__,
            "mode": self.mode,
            "causal": self.is_causal,
            "domain": self.domain,
            "window_frames": self.window_frames if self.mode == "boxcar" else None,
            "window_ms": (
                self.window_frames * self.frame_shift_s * 1000.0
                if self.mode == "boxcar"
                else None
            ),
            "alpha": self.alpha if self.mode == "ema" else None,
            "tau_ms": self.tau_ms if self.mode == "ema" else None,
            "temperature": self.temperature,
            "frame_shift_s": self.frame_shift_s,
            "lookahead_frames": self.lookahead_frames,
            "lookahead_s": self.lookahead_s,
            "produces_soft_scores": self.produces_soft_scores,
            "requires_full_recording": self.requires_full_recording,
            "tag": self.resolved_tag,
        }

    def _to_domain(self, logits_np: np.ndarray) -> np.ndarray:
        """Maps float64 logits ``(T, C)`` to target smoothing domain."""
        scaled = logits_np / self.temperature
        if self.domain == "logits":
            return scaled
        shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)

    def _from_domain(
        self, smoothed_np: np.ndarray, device: torch.device
    ) -> torch.Tensor:
        """Maps smoothed array ``(T, C)`` back to float32 logits/log-posteriors."""
        if self.domain == "logits":
            return torch.from_numpy(smoothed_np.astype(np.float32)).to(device)
        clipped = np.clip(smoothed_np, 1e-12, 1.0)
        log_probs = np.log(clipped)
        log_probs = log_probs - _logsumexp_np(log_probs, axis=-1, keepdims=True)
        return torch.from_numpy(log_probs.astype(np.float32)).to(device)

    @staticmethod
    def _empty_output(num_classes: int, device: torch.device) -> PostProcessOutput:
        """Creates valid empty ``(0, C)`` tensors for empty recordings."""
        empty_f = torch.zeros((0, num_classes), dtype=torch.float32, device=device)
        empty_c = torch.zeros((0,), dtype=torch.int64, device=device)
        return PostProcessOutput(
            soft_logits=empty_f,
            decision_logits=empty_f,
            counts=empty_c,
        )

    def init_state(
        self,
        num_classes: int,
        device: torch.device | None = None,
    ) -> dict[str, Any]:
        """Initializes causal streaming state for trailing Boxcar or IIR EMA."""
        _ = device
        if self.requires_full_recording:
            raise RuntimeError(
                f"{self.__class__.__name__} ({self.resolved_tag}) is non-causal "
                "and requires full-recording context."
            )
        if self.mode == "boxcar":
            return {"tail_x": np.zeros((0, num_classes), dtype=np.float64)}
        return {"prev_s": None}

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, dict[str, Any]]:
        """Incrementally smooths one causal chunk and updates streaming state."""
        _ = prev_soft_chunk
        logits_f, _ = self._validate_logits_tensor(logits_chunk)
        t_len, num_classes = logits_f.shape
        if state is None:
            state = self.init_state(num_classes=num_classes, device=logits_f.device)
        if t_len == 0:
            return self._empty_output(num_classes, logits_f.device), state

        x_chunk = self._to_domain(logits_f.cpu().numpy().astype(np.float64, copy=False))
        if self.mode == "boxcar":
            w = self.window_frames
            tail_x: np.ndarray = state["tail_x"]
            hist_len = int(tail_x.shape[0])
            cat = (
                np.concatenate([tail_x, x_chunk], axis=0)
                if hist_len > 0
                else x_chunk
            )
            cs = np.vstack(
                [
                    np.zeros((1, num_classes), dtype=np.float64),
                    np.cumsum(cat, axis=0),
                ]
            )
            idx = np.arange(hist_len, hist_len + t_len, dtype=np.int64)
            lo = np.maximum(0, idx - w + 1)
            hi = idx + 1
            smoothed = (cs[hi] - cs[lo]) / (hi - lo)[:, None].astype(np.float64)
            keep = max(0, w - 1)
            new_tail = cat[-keep:].copy() if keep > 0 else cat[:0]
            new_state = {"tail_x": new_tail}
        else:
            prev_s: np.ndarray | None = state["prev_s"]
            has_prev = prev_s is not None
            prev_buf = (
                np.ascontiguousarray(prev_s, dtype=np.float64)
                if prev_s is not None
                else np.zeros(num_classes, dtype=np.float64)
            )
            smoothed, final_s = _ema_causal_kernel(
                np.ascontiguousarray(x_chunk, dtype=np.float64),
                self.alpha,
                has_prev,
                prev_buf,
            )
            new_state = {"prev_s": final_s.copy()}

        out_logits = self._from_domain(smoothed, device=logits_f.device)
        counts = torch.argmax(out_logits, dim=-1).to(dtype=torch.int64)
        return (
            PostProcessOutput(
                soft_logits=out_logits,
                decision_logits=out_logits,
                counts=counts,
            ),
            new_state,
        )

    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Applies causal or non-causal smoothing across one full recording."""
        _ = prev_soft_logits
        logits_f, _ = self._validate_logits_tensor(logits)
        t_len, num_classes = logits_f.shape
        if t_len == 0:
            return self._empty_output(num_classes, logits_f.device)

        if self.is_causal:
            out, _ = self.step(logits_f, state=self.init_state(num_classes, logits_f.device))
            return out

        x = self._to_domain(logits_f.cpu().numpy().astype(np.float64, copy=False))
        if self.mode == "boxcar":
            radius = (self.window_frames - 1) // 2
            cs = np.vstack(
                [
                    np.zeros((1, num_classes), dtype=np.float64),
                    np.cumsum(x, axis=0),
                ]
            )
            idx = np.arange(t_len, dtype=np.int64)
            lo = np.maximum(0, idx - radius)
            hi = np.minimum(t_len, idx + radius + 1)
            smoothed = (cs[hi] - cs[lo]) / (hi - lo)[:, None].astype(np.float64)
        else:
            smoothed = _ema_bidir_kernel(
                np.ascontiguousarray(x, dtype=np.float64),
                self.alpha,
            )

        out_logits = self._from_domain(smoothed, device=logits_f.device)
        counts = torch.argmax(out_logits, dim=-1).to(dtype=torch.int64)
        return PostProcessOutput(
            soft_logits=out_logits,
            decision_logits=out_logits,
            counts=counts,
        )
