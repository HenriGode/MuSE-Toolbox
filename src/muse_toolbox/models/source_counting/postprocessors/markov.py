"""Log-space Markov / HMM forward filtering and Viterbi sequence decoders."""

from __future__ import annotations

from collections.abc import Iterable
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


def _logsumexp_1d(vec: np.ndarray) -> float:
    """Computes numerically stable scalar log-sum-exp on a 1D float64 array."""
    m = float(np.max(vec))
    return m + float(np.log(np.sum(np.exp(vec - m))))


def _row_log_normalize(mat: np.ndarray) -> np.ndarray:
    """Log-normalizes each row of a 2D float64 transition log-matrix."""
    row_max = np.max(mat, axis=-1, keepdims=True)
    lse = row_max + np.log(np.sum(np.exp(mat - row_max), axis=-1, keepdims=True))
    return mat - lse


@_njit
def _compute_log_emissions_kernel(
    logits: np.ndarray,
    inv_temp: float,
    has_prior: bool,
    prior_exponent: float,
    prior_log: np.ndarray,
) -> np.ndarray:
    """Fused temperature-scaled and optional prior-adjusted row log-softmax kernel.

    Args:
        logits (np.ndarray): Contiguous ``(T, C)`` float32 or float64 logit matrix.
        inv_temp (float): Reciprocal softmax temperature ``1.0 / temperature``.
        has_prior (bool): Whether class-prior log-division is active.
        prior_exponent (float): Exponent weighting ``prior_log``.
        prior_log (np.ndarray): ``(C,)`` float64 log class priors.

    Returns:
        np.ndarray: Normalized ``(T, C)`` float64 log-emission matrix.
    """
    t_len, num_classes = logits.shape
    out = np.empty((t_len, num_classes), dtype=np.float64)
    if t_len == 0 or num_classes == 0:
        return out

    row_buf = np.empty(num_classes, dtype=np.float64)
    for t in range(t_len):
        m1 = float(logits[t, 0]) * inv_temp
        row_buf[0] = m1
        for k in range(1, num_classes):
            v = float(logits[t, k]) * inv_temp
            row_buf[k] = v
            if v > m1:
                m1 = v
        s1 = 0.0
        for k in range(num_classes):
            s1 += math.exp(row_buf[k] - m1)
        lse1 = m1 + math.log(s1)

        if not has_prior:
            for k in range(num_classes):
                out[t, k] = row_buf[k] - lse1
        else:
            m2 = (row_buf[0] - lse1) - prior_exponent * prior_log[0]
            row_buf[0] = m2
            for k in range(1, num_classes):
                v2 = (row_buf[k] - lse1) - prior_exponent * prior_log[k]
                row_buf[k] = v2
                if v2 > m2:
                    m2 = v2
            s2 = 0.0
            for k in range(num_classes):
                s2 += math.exp(row_buf[k] - m2)
            lse2 = m2 + math.log(s2)
            for k in range(num_classes):
                out[t, k] = row_buf[k] - lse2
    return out


@_njit
def _forward_filter_kernel(
    log_e: np.ndarray,
    log_a: np.ndarray,
    has_prev: bool,
    prev_in: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiled log-space causal HMM forward-filtering loop.

    Args:
        log_e (np.ndarray): ``(T, C)`` float64 log-emission matrix.
        log_a (np.ndarray): ``(C, C)`` float64 log-transition matrix.
        has_prev (bool): Whether ``prev_in`` carries prior chunk belief state.
        prev_in (np.ndarray): ``(C,)`` float64 previous normalized log-belief vector.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(log_alpha_seq, final_log_alpha)``.
    """
    t_len, num_classes = log_e.shape
    log_alpha_seq = np.empty((t_len, num_classes), dtype=np.float64)
    prev = np.empty(num_classes, dtype=np.float64)
    if t_len == 0 or num_classes == 0:
        for k in range(num_classes):
            prev[k] = prev_in[k]
        return log_alpha_seq, prev

    unnorm = np.empty(num_classes, dtype=np.float64)
    init_log_prior = -math.log(float(num_classes if num_classes > 1 else 1))
    if has_prev:
        for k in range(num_classes):
            prev[k] = prev_in[k]

    for t in range(t_len):
        if t == 0 and not has_prev:
            for k in range(num_classes):
                unnorm[k] = init_log_prior + log_e[0, k]
        else:
            for k in range(num_classes):
                m = prev[0] + log_a[0, k]
                for j in range(1, num_classes):
                    cand = prev[j] + log_a[j, k]
                    if cand > m:
                        m = cand
                acc = 0.0
                for j in range(num_classes):
                    acc += math.exp((prev[j] + log_a[j, k]) - m)
                unnorm[k] = log_e[t, k] + (m + math.log(acc))

        mu = unnorm[0]
        for k in range(1, num_classes):
            if unnorm[k] > mu:
                mu = unnorm[k]
        su = 0.0
        for k in range(num_classes):
            su += math.exp(unnorm[k] - mu)
        lse_u = mu + math.log(su)
        for k in range(num_classes):
            val = unnorm[k] - lse_u
            prev[k] = val
            log_alpha_seq[t, k] = val

    return log_alpha_seq, prev


@_njit
def _viterbi_kernel(log_e: np.ndarray, log_a: np.ndarray) -> np.ndarray:
    """Compiled full-recording log-space Viterbi dynamic-programming decoder.

    Args:
        log_e (np.ndarray): ``(T, C)`` float64 log-emission matrix.
        log_a (np.ndarray): ``(C, C)`` float64 log-transition matrix.

    Returns:
        np.ndarray: Optimal ``(T,)`` int64 discrete state path.
    """
    t_len, num_classes = log_e.shape
    counts_np = np.empty(t_len, dtype=np.int64)
    if t_len == 0 or num_classes == 0:
        return counts_np

    init_log_prior = -math.log(float(num_classes if num_classes > 1 else 1))
    v_curr = np.empty(num_classes, dtype=np.float64)
    v_next = np.empty(num_classes, dtype=np.float64)
    backptr = np.zeros((t_len, num_classes), dtype=np.int16)

    for k in range(num_classes):
        v_curr[k] = init_log_prior + log_e[0, k]

    for t in range(1, t_len):
        for k in range(num_classes):
            best_j = 0
            best_sc = v_curr[0] + log_a[0, k]
            for j in range(1, num_classes):
                sc = v_curr[j] + log_a[j, k]
                if sc > best_sc:
                    best_sc = sc
                    best_j = j
            backptr[t, k] = np.int16(best_j)
            v_next[k] = log_e[t, k] + best_sc
        for k in range(num_classes):
            v_curr[k] = v_next[k]

    k_best = 0
    best_final = v_curr[0]
    for k in range(1, num_classes):
        if v_curr[k] > best_final:
            best_final = v_curr[k]
            k_best = k

    counts_np[t_len - 1] = k_best
    for t in range(t_len - 1, 0, -1):
        k_best = int(backptr[t, k_best])
        counts_np[t - 1] = k_best
    return counts_np


@_njit
def _fixed_lag_viterbi_kernel(
    log_e: np.ndarray,
    log_a: np.ndarray,
    delta: int,
) -> np.ndarray:
    """Compiled bounded-lag online Viterbi decoder emitting frame ``t - delta`` at ``t``.

    Args:
        log_e (np.ndarray): ``(T, C)`` float64 log-emission matrix.
        log_a (np.ndarray): ``(C, C)`` float64 log-transition matrix.
        delta (int): Non-negative fixed look-ahead lag in frames.

    Returns:
        np.ndarray: Decoded ``(T,)`` int64 discrete state path.
    """
    t_len, num_classes = log_e.shape
    counts_np = np.empty(t_len, dtype=np.int64)
    if t_len == 0 or num_classes == 0:
        return counts_np

    init_log_prior = -math.log(float(num_classes if num_classes > 1 else 1))
    v_curr = np.empty(num_classes, dtype=np.float64)
    v_next = np.empty(num_classes, dtype=np.float64)
    backptr = np.zeros((t_len, num_classes), dtype=np.int16)

    for k in range(num_classes):
        v_curr[k] = init_log_prior + log_e[0, k]

    for t in range(t_len):
        if t > 0:
            for k in range(num_classes):
                best_j = 0
                best_sc = v_curr[0] + log_a[0, k]
                for j in range(1, num_classes):
                    sc = v_curr[j] + log_a[j, k]
                    if sc > best_sc:
                        best_sc = sc
                        best_j = j
                backptr[t, k] = np.int16(best_j)
                v_next[k] = log_e[t, k] + best_sc
            for k in range(num_classes):
                v_curr[k] = v_next[k]

        if t >= delta:
            k_best = 0
            best_sc = v_curr[0]
            for k in range(1, num_classes):
                if v_curr[k] > best_sc:
                    best_sc = v_curr[k]
                    k_best = k
            for s in range(t, t - delta, -1):
                k_best = int(backptr[s, k_best])
            counts_np[t - delta] = k_best

    tau_start = t_len - delta
    if tau_start < 0:
        tau_start = 0
    if tau_start < t_len:
        k_tail = 0
        best_tail = v_curr[0]
        for k in range(1, num_classes):
            if v_curr[k] > best_tail:
                best_tail = v_curr[k]
                k_tail = k
        for s in range(t_len - 1, tau_start - 1, -1):
            counts_np[s] = k_tail
            if s > tau_start:
                k_tail = int(backptr[s, k_tail])
    return counts_np


class MarkovPostProcessor(BasePostProcessor):
    """Unified HMM forward filter and Viterbi decoder in numerically stable log-space.

    Supports three decoding regimes:
      - ``"forward_filter"``: Strictly STFT-frame causal recursive filtering
        (``is_causal=True``, ``lookahead_frames=0``) producing calibrated filtered
        log-posteriors for both threshold-free ``AP`` and hard frame decisions.
      - ``"fixed_lag_viterbi"``: Bounded look-ahead online Viterbi decoding emitting
        frame ``t`` after observing up to ``t + lookahead_frames``.
      - ``"viterbi"``: Full-recording non-causal global MAP state sequence decoding.
    """

    def __init__(
        self,
        decoding_mode: str = "forward_filter",
        transition_mode: str = "sticky",
        stay_prob: float = 0.995,
        transition_penalty: float = 6.0,
        proportional_step_cost: bool = False,
        multi_step_eps: float = 1e-4,
        lookahead_frames: int | None = None,
        lookahead_ms: float | None = 200.0,
        temperature: float = 1.0,
        prior_exponent: float = 0.0,
        empirical_smoothing_alpha: float = 1.0,
        empirical_stickiness_boost: float = 0.0,
        preserve_soft_scores_for_ap: bool = True,
        decision_margin: float = 20.0,
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes the Markov sequence post-processor.

        Args:
            decoding_mode (str, optional): Decoder algorithm (``"forward_filter"``,
                ``"viterbi"``, or ``"fixed_lag_viterbi"``). Defaults to ``"forward_filter"``.
            transition_mode (str, optional): Transition model (``"sticky"``,
                ``"single_step_sticky"``, ``"step_penalized"``, or ``"empirical"``).
                Defaults to ``"sticky"``.
            stay_prob (float, optional): Self-transition probability used by ``"sticky"``
                and ``"single_step_sticky"``. Defaults to ``0.995``.
            transition_penalty (float, optional): Positive log-odds penalty per off-diagonal
                transition for ``"step_penalized"``. Defaults to ``6.0``.
            proportional_step_cost (bool, optional): If ``True`` under
                ``"step_penalized"``, off-diagonal cost scales linearly with
                ``|j - k|``. Defaults to ``False``.
            multi_step_eps (float, optional): Small residual off-diagonal probability mass
                allocated to jumps ``|j - k| > 1`` in ``"single_step_sticky"``.
                Defaults to ``1e-4``.
            lookahead_frames (int | None, optional): Fixed-lag Viterbi look-ahead in
                frames. If ``None``, resolved from ``lookahead_ms``. Defaults to ``None``.
            lookahead_ms (float | None, optional): Fixed-lag Viterbi look-ahead in ms.
                Defaults to ``200.0``.
            temperature (float, optional): Softmax emission temperature scaling logits.
                Defaults to ``1.0``.
            prior_exponent (float, optional): Exponent weighting validation class-prior
                division ``log p_t - gamma * log pi`` (``0.0`` disables prior adjustment).
                Defaults to ``0.0``.
            empirical_smoothing_alpha (float, optional): Laplace pseudocount added when
                ``transition_mode="empirical"``. Defaults to ``1.0``.
            empirical_stickiness_boost (float, optional): Extra log-odds added to the
                diagonal of empirical transitions. Defaults to ``0.0``.
            preserve_soft_scores_for_ap (bool, optional): For discrete Viterbi modes,
                keep incoming continuous logits in ``soft_logits`` so ``AveragePrecision``
                stays calibrated. Defaults to ``True``.
            decision_margin (float, optional): Magnitude used to encode discrete Viterbi
                states in ``decision_logits``. Defaults to ``20.0``.
            frame_shift_s (float, optional): Frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform overriding
                ``frame_shift_s``. Defaults to ``None``.
            tag (str | None, optional): Optional explicit output directory tag.

        Raises:
            ValueError: If any hyperparameter is invalid.
        """
        super().__init__(frame_shift_s=frame_shift_s, transform=transform, tag=tag)
        dec = decoding_mode.strip().lower()
        if dec not in {"forward_filter", "viterbi", "fixed_lag_viterbi"}:
            raise ValueError(
                f"Unsupported decoding_mode='{decoding_mode}'. "
                "Expected 'forward_filter', 'viterbi', or 'fixed_lag_viterbi'."
            )
        t_mode = transition_mode.strip().lower()
        if t_mode not in {"sticky", "single_step_sticky", "step_penalized", "empirical"}:
            raise ValueError(
                f"Unsupported transition_mode='{transition_mode}'. "
                "Expected 'sticky', 'single_step_sticky', 'step_penalized', or 'empirical'."
            )
        if not (0.0 < float(stay_prob) < 1.0):
            raise ValueError(f"stay_prob must be in (0, 1), got {stay_prob}.")
        if float(transition_penalty) < 0.0:
            raise ValueError(
                f"transition_penalty must be >= 0, got {transition_penalty}."
            )
        if float(temperature) <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if not (0.0 <= float(multi_step_eps) < 1.0):
            raise ValueError(f"multi_step_eps must be in [0, 1), got {multi_step_eps}.")

        self.decoding_mode: str = dec
        self.transition_mode: str = t_mode
        self.stay_prob: float = float(stay_prob)
        self.transition_penalty: float = float(transition_penalty)
        self.proportional_step_cost: bool = bool(proportional_step_cost)
        self.multi_step_eps: float = float(multi_step_eps)
        self.temperature: float = float(temperature)
        self.prior_exponent: float = float(prior_exponent)
        self.empirical_smoothing_alpha: float = float(empirical_smoothing_alpha)
        self.empirical_stickiness_boost: float = float(empirical_stickiness_boost)
        self.preserve_soft_scores_for_ap: bool = bool(preserve_soft_scores_for_ap)
        self.decision_margin: float = float(decision_margin)

        if self.decoding_mode == "fixed_lag_viterbi":
            if lookahead_frames is not None:
                lag_f = int(lookahead_frames)
            elif lookahead_ms is not None:
                lag_f = max(0, int(round((float(lookahead_ms) / 1000.0) / self.frame_shift_s)))
            else:
                raise ValueError(
                    "Either lookahead_frames or lookahead_ms must be set for 'fixed_lag_viterbi'."
                )
            if lag_f < 0:
                raise ValueError(f"lookahead_frames must be >= 0, got {lag_f}.")
            self._fixed_lag_frames: int = lag_f
        else:
            self._fixed_lag_frames = 0

        self._fitted_log_A: np.ndarray | None = None
        self._fitted_class_priors: np.ndarray | None = None
        self._fit_summary: dict[str, Any] = {}

    @property
    def is_causal(self) -> bool:
        """True only for ``forward_filter`` or zero-lag ``fixed_lag_viterbi``."""
        if self.decoding_mode == "forward_filter":
            return True
        if self.decoding_mode == "fixed_lag_viterbi" and self._fixed_lag_frames == 0:
            return True
        return False

    @property
    def lookahead_frames(self) -> int:
        """``0`` for forward filter, fixed lag frames, or ``-1`` for full-sequence Viterbi."""
        if self.decoding_mode == "forward_filter":
            return 0
        if self.decoding_mode == "fixed_lag_viterbi":
            return self._fixed_lag_frames
        return -1

    @property
    def produces_soft_scores(self) -> bool:
        """Forward filter yields continuous log-posteriors; Viterbi yields discrete paths."""
        return self.decoding_mode == "forward_filter"

    @property
    def requires_full_recording(self) -> bool:
        """Viterbi modes require full-recording DP; forward filtering is chunk-streamable."""
        return self.decoding_mode != "forward_filter"

    @property
    def needs_val_fit(self) -> bool:
        """True when empirical transitions or non-zero class-prior adjustment are active."""
        return self.transition_mode == "empirical" or abs(self.prior_exponent) > 1e-12

    def _build_default_tag(self) -> str:
        """Builds readable default directory name capturing mode and transition settings."""
        if self.decoding_mode == "forward_filter":
            base = "causal_hmm"
        elif self.decoding_mode == "fixed_lag_viterbi":
            lag_ms = int(round(self._fixed_lag_frames * self.frame_shift_s * 1000.0))
            base = f"fixed_lag_{lag_ms}ms_viterbi"
        else:
            base = "sticky_viterbi"

        if self.transition_mode == "sticky":
            trans_tok = f"stay{format_float_tag(self.stay_prob, 4)}"
        elif self.transition_mode == "single_step_sticky":
            trans_tok = f"step1_stay{format_float_tag(self.stay_prob, 4)}"
        elif self.transition_mode == "step_penalized":
            prefix = "linpen" if self.proportional_step_cost else "pen"
            trans_tok = f"{prefix}{format_float_tag(self.transition_penalty, 2)}"
        else:
            trans_tok = f"emp_boost{format_float_tag(self.empirical_stickiness_boost, 2)}"

        parts = [base, trans_tok]
        if abs(self.temperature - 1.0) > 1e-6:
            parts.append(f"T{format_float_tag(self.temperature, 2)}")
        if abs(self.prior_exponent) > 1e-6:
            parts.append(f"pri{format_float_tag(self.prior_exponent, 2)}")
        return "_".join(parts)

    def get_config(self) -> dict[str, Any]:
        """Returns full JSON/YAML-serializable configuration and optional fitted stats."""
        cfg: dict[str, Any] = {
            "class": self.__class__.__name__,
            "decoding_mode": self.decoding_mode,
            "transition_mode": self.transition_mode,
            "stay_prob": self.stay_prob,
            "transition_penalty": self.transition_penalty,
            "proportional_step_cost": self.proportional_step_cost,
            "multi_step_eps": self.multi_step_eps,
            "fixed_lag_frames": (
                self._fixed_lag_frames if self.decoding_mode == "fixed_lag_viterbi" else None
            ),
            "fixed_lag_ms": (
                self._fixed_lag_frames * self.frame_shift_s * 1000.0
                if self.decoding_mode == "fixed_lag_viterbi"
                else None
            ),
            "temperature": self.temperature,
            "prior_exponent": self.prior_exponent,
            "empirical_smoothing_alpha": self.empirical_smoothing_alpha,
            "empirical_stickiness_boost": self.empirical_stickiness_boost,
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
        if self._fit_summary:
            cfg["fitted_validation_stats"] = self._fit_summary
        return cfg

    def fit_from_validation(
        self, recordings: Iterable[dict[str, Any]]
    ) -> dict[str, Any]:
        """Estimates empirical class priors and transition matrix strictly from validation."""
        num_classes: int | None = None
        class_counts: np.ndarray | None = None
        trans_counts: np.ndarray | None = None
        total_frames = 0
        total_recordings = 0

        for rec in recordings:
            logits = rec.get("logits")
            targets = rec.get("targets")
            if logits is None or targets is None:
                continue
            c_dim = int(logits.shape[1]) if logits.ndim == 2 else 0
            if c_dim <= 0 or len(targets) == 0:
                continue
            if num_classes is None:
                num_classes = c_dim
                class_counts = np.zeros((num_classes,), dtype=np.float64)
                trans_counts = np.zeros((num_classes, num_classes), dtype=np.float64)
            elif c_dim != num_classes:
                raise ValueError(
                    f"Inconsistent class counts in validation fit: {c_dim} vs {num_classes}."
                )

            assert class_counts is not None and trans_counts is not None
            tgt = np.clip(np.asarray(targets, dtype=np.int64).reshape(-1), 0, num_classes - 1)
            class_counts += np.bincount(tgt, minlength=num_classes).astype(np.float64)
            if tgt.size >= 2:
                pair_idx = tgt[:-1] * num_classes + tgt[1:]
                trans_counts += (
                    np.bincount(pair_idx, minlength=num_classes * num_classes)
                    .reshape(num_classes, num_classes)
                    .astype(np.float64)
                )
            total_frames += int(tgt.size)
            total_recordings += 1

        if num_classes is None or class_counts is None or trans_counts is None or total_frames == 0:
            log.warning(
                f"{self.__class__.__name__}: no valid target sequences available to fit validation priors/transitions."
            )
            return {}

        priors = (class_counts + 1.0) / float(class_counts.sum() + num_classes)
        self._fitted_class_priors = priors

        trans_prob = trans_counts + max(1e-6, self.empirical_smoothing_alpha)
        trans_prob = trans_prob / np.sum(trans_prob, axis=-1, keepdims=True)
        log_a = np.log(np.clip(trans_prob, 1e-30, 1.0))
        if self.empirical_stickiness_boost != 0.0:
            np.fill_diagonal(log_a, np.diag(log_a) + self.empirical_stickiness_boost)
        self._fitted_log_A = _row_log_normalize(log_a)

        self._fit_summary = {
            "num_classes": num_classes,
            "num_recordings": total_recordings,
            "total_frames": total_frames,
            "class_priors": [round(float(x), 6) for x in priors.tolist()],
        }
        return self._fit_summary

    def _get_log_transition_matrix(self, num_classes: int) -> np.ndarray:
        """Constructs ``(C, C)`` log transition matrix matching active ``transition_mode``."""
        if num_classes <= 1:
            return np.zeros((1, 1), dtype=np.float64)

        if self.transition_mode == "sticky":
            off_val = (1.0 - self.stay_prob) / float(num_classes - 1)
            mat = np.full((num_classes, num_classes), off_val, dtype=np.float64)
            np.fill_diagonal(mat, self.stay_prob)
            return np.log(np.clip(mat, 1e-30, 1.0))

        if self.transition_mode == "single_step_sticky":
            mat = np.zeros((num_classes, num_classes), dtype=np.float64)
            off_mass = 1.0 - self.stay_prob
            for j in range(num_classes):
                neighbors = [k for k in range(num_classes) if abs(k - j) == 1]
                far = [k for k in range(num_classes) if abs(k - j) > 1]
                mat[j, j] = self.stay_prob
                if far and self.multi_step_eps > 0.0:
                    near_mass = off_mass * (1.0 - self.multi_step_eps)
                    far_mass = off_mass * self.multi_step_eps
                    for k in far:
                        mat[j, k] = far_mass / float(len(far))
                else:
                    near_mass = off_mass
                for k in neighbors:
                    mat[j, k] = near_mass / float(len(neighbors))
            return np.log(np.clip(mat, 1e-30, 1.0))

        if self.transition_mode == "step_penalized":
            idx = np.arange(num_classes, dtype=np.int64)
            dist = np.abs(idx[:, None] - idx[None, :])
            if self.proportional_step_cost:
                raw_log = -self.transition_penalty * dist.astype(np.float64)
            else:
                raw_log = np.where(dist == 0, 0.0, -self.transition_penalty).astype(
                    np.float64
                )
            if self.decoding_mode == "forward_filter":
                return _row_log_normalize(raw_log)
            return raw_log

        if self._fitted_log_A is None:
            raise RuntimeError(
                "MarkovPostProcessor(transition_mode='empirical') requires fit_from_validation() "
                "before inference."
            )
        if int(self._fitted_log_A.shape[0]) != num_classes:
            raise ValueError(
                f"Fitted empirical transition matrix shape {self._fitted_log_A.shape} "
                f"does not match C={num_classes}."
            )
        return self._fitted_log_A

    def _compute_log_emissions(self, logits_arr: np.ndarray) -> np.ndarray:
        """Converts raw logits ``(T, C)`` into temperature/prior-adjusted log-emissions."""
        arr_c = np.ascontiguousarray(logits_arr)
        c_dim = int(arr_c.shape[1])
        has_prior = abs(self.prior_exponent) > 1e-12
        if has_prior:
            if self._fitted_class_priors is None:
                raise RuntimeError(
                    "MarkovPostProcessor(prior_exponent != 0) requires fit_from_validation() "
                    "to estimate validation class priors first."
                )
            if int(self._fitted_class_priors.shape[0]) != c_dim:
                raise ValueError(
                    f"Fitted prior length {self._fitted_class_priors.shape[0]} != C={c_dim}."
                )
            prior_log = np.ascontiguousarray(
                np.log(np.clip(self._fitted_class_priors, 1e-12, 1.0)),
                dtype=np.float64,
            )
        else:
            prior_log = np.zeros(max(1, c_dim), dtype=np.float64)

        return _compute_log_emissions_kernel(
            arr_c,
            1.0 / self.temperature,
            has_prior,
            self.prior_exponent,
            prior_log,
        )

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
        """Initializes causal forward-filter state for incremental chunk stepping."""
        _ = device
        if self.requires_full_recording:
            raise RuntimeError(
                f"{self.__class__.__name__} (decoding_mode='{self.decoding_mode}') "
                "requires full-recording backtracking and cannot run via step()."
            )
        return {
            "num_classes": int(num_classes),
            "prev_log_alpha": None,
        }

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, dict[str, Any]]:
        """Runs causal HMM forward filtering on one chunk and returns updated belief state."""
        _ = prev_soft_chunk
        logits_f, _ = self._validate_logits_tensor(logits_chunk)
        t_len, num_classes = logits_f.shape
        if state is None:
            state = self.init_state(num_classes=num_classes, device=logits_f.device)
        if t_len == 0:
            return self._empty_output(num_classes, logits_f.device), state

        log_a = np.ascontiguousarray(
            self._get_log_transition_matrix(num_classes), dtype=np.float64
        )
        log_e = self._compute_log_emissions(logits_f.detach().cpu().numpy())
        prev_log_alpha: np.ndarray | None = state["prev_log_alpha"]
        has_prev = prev_log_alpha is not None
        prev_buf = (
            np.ascontiguousarray(prev_log_alpha, dtype=np.float64)
            if prev_log_alpha is not None
            else np.zeros(num_classes, dtype=np.float64)
        )
        log_alpha_seq, final_prev = _forward_filter_kernel(
            log_e, log_a, has_prev, prev_buf
        )

        out_logits = torch.from_numpy(log_alpha_seq.astype(np.float32)).to(logits_f.device)
        counts = torch.argmax(out_logits, dim=-1).to(dtype=torch.int64)
        new_state = {
            "num_classes": num_classes,
            "prev_log_alpha": final_prev.copy(),
        }
        return (
            PostProcessOutput(
                soft_logits=out_logits,
                decision_logits=out_logits,
                counts=counts,
            ),
            new_state,
        )

    def _encode_discrete_output(
        self,
        counts_np: np.ndarray,
        soft_f: torch.Tensor,
        num_classes: int,
    ) -> PostProcessOutput:
        """Encodes discrete Viterbi path while preserving upstream continuous soft scores."""
        device = soft_f.device
        counts_t = torch.from_numpy(counts_np.astype(np.int64, copy=False)).to(device)
        decision_logits = (
            F.one_hot(counts_t.clamp(min=0, max=max(0, num_classes - 1)), num_classes=num_classes)
            .to(dtype=torch.float32)
            * self.decision_margin
        )
        out_soft = soft_f if self.preserve_soft_scores_for_ap else decision_logits
        return PostProcessOutput(
            soft_logits=out_soft,
            decision_logits=decision_logits,
            counts=counts_t,
        )

    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Decodes one complete recording using forward filtering, Viterbi, or fixed-lag Viterbi."""
        logits_f, soft_f = self._validate_logits_tensor(logits, prev_soft_logits)
        t_len, num_classes = logits_f.shape
        if t_len == 0:
            return self._empty_output(num_classes, logits_f.device)

        if self.decoding_mode == "forward_filter":
            out, _ = self.step(
                logits_f,
                state=self.init_state(num_classes=num_classes, device=logits_f.device),
            )
            return out

        log_a = np.ascontiguousarray(
            self._get_log_transition_matrix(num_classes), dtype=np.float64
        )
        log_e = self._compute_log_emissions(logits_f.detach().cpu().numpy())

        if self.decoding_mode == "viterbi":
            counts_np = _viterbi_kernel(log_e, log_a)
            return self._encode_discrete_output(counts_np, soft_f, num_classes)

        counts_np = _fixed_lag_viterbi_kernel(
            log_e, log_a, int(self._fixed_lag_frames)
        )
        return self._encode_discrete_output(counts_np, soft_f, num_classes)
