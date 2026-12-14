import logging
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from muse_toolbox.metrics.base_metric import BaseMetric
from muse_toolbox.utils import STFTtransform

log = logging.getLogger(__name__)


def _match_event_lists_optimal(
    recording_id: str,
    event_type: str,
    pred_events: list[dict[str, Any]],
    true_events: list[dict[str, Any]],
    past_tolerance: int,
    future_tolerance: int,
    frame_shift: float,
    build_rows: bool = True,
) -> tuple[int, int, int, list[float], list[dict[str, Any]]]:
    """Solves minimum-distance 1D bipartite matching within asymmetric frame bounds.

    Args:
        recording_id (str): Identifier of the continuous recording.
        event_type (str): Event category (``"act"`` or ``"deact"``).
        pred_events (list[dict[str, Any]]): Extracted predicted elementary events.
        true_events (list[dict[str, Any]]): Extracted ground-truth elementary events.
        past_tolerance (int): Maximum allowed frames before ground truth.
        future_tolerance (int): Maximum allowed frames at or after ground truth.
        frame_shift (float): Frame shift duration in seconds.
        build_rows (bool, optional): Whether to materialize per-event ``TP``/``FN``/``FP``
            row dictionaries for DataFrame export. Set ``False`` during fast scalar-only
            hyperparameter sweeps. Defaults to ``True``.

    Returns:
        tuple[int, int, int, list[float], list[dict[str, Any]]]:
            ``(tp, fp, fn, matched_delays_s, event_rows)``.
    """
    n_pred = len(pred_events)
    n_true = len(true_events)
    if not build_rows:
        if n_pred == 0 or n_true == 0:
            return 0, n_pred, n_true, [], []
        forbidden_cost = 1e9
        p_frames = np.fromiter(
            (int(pe["frame"]) for pe in pred_events), dtype=np.int64, count=n_pred
        )
        t_frames = np.fromiter(
            (int(te["frame"]) for te in true_events), dtype=np.int64, count=n_true
        )
        p_ks = np.fromiter(
            (int(pe["k_from"]) for pe in pred_events), dtype=np.int64, count=n_pred
        )
        t_ks = np.fromiter(
            (int(te["k_from"]) for te in true_events), dtype=np.int64, count=n_true
        )
        delta = p_frames[:, None] - t_frames[None, :]
        valid = (delta >= -past_tolerance) & (delta <= future_tolerance)
        if not np.any(valid):
            return 0, n_pred, n_true, [], []
        cost = np.where(
            valid,
            np.abs(delta).astype(np.float64)
            + 1e-4 * np.abs(p_ks[:, None] - t_ks[None, :]).astype(np.float64),
            forbidden_cost,
        )
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_deltas = delta[row_ind, col_ind]
        keep = (matched_deltas >= -past_tolerance) & (
            matched_deltas <= future_tolerance
        )
        valid_r = row_ind[keep]
        valid_c = col_ind[keep]
        tp_fast = int(valid_r.size)
        delays_fast = (
            (p_frames[valid_r] * frame_shift) - (t_frames[valid_c] * frame_shift)
        ).tolist()
        return tp_fast, n_pred - tp_fast, n_true - tp_fast, delays_fast, []

    event_rows: list[dict[str, Any]] = []
    delays_s: list[float] = []
    matched_pred: set[int] = set()
    matched_true: set[int] = set()

    if n_pred > 0 and n_true > 0:
        forbidden_cost = 1e9
        p_frames = np.fromiter(
            (int(pe["frame"]) for pe in pred_events), dtype=np.int64, count=n_pred
        )
        t_frames = np.fromiter(
            (int(te["frame"]) for te in true_events), dtype=np.int64, count=n_true
        )
        p_ks = np.fromiter(
            (int(pe["k_from"]) for pe in pred_events), dtype=np.int64, count=n_pred
        )
        t_ks = np.fromiter(
            (int(te["k_from"]) for te in true_events), dtype=np.int64, count=n_true
        )
        delta = p_frames[:, None] - t_frames[None, :]
        valid = (delta >= -past_tolerance) & (delta <= future_tolerance)
        cost = np.where(
            valid,
            np.abs(delta).astype(np.float64)
            + 1e-4 * np.abs(p_ks[:, None] - t_ks[None, :]).astype(np.float64),
            forbidden_cost,
        )

        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            pe = pred_events[r]
            te = true_events[c]
            delta_frames = int(pe["frame"]) - int(te["frame"])
            if -past_tolerance <= delta_frames <= future_tolerance:
                matched_pred.add(r)
                matched_true.add(c)
                t_frame = int(te["frame"])
                p_frame = int(pe["frame"])
                t_time = t_frame * frame_shift
                p_time = p_frame * frame_shift
                delay = p_time - t_time
                delays_s.append(delay)
                row_entry: dict[str, Any] = {
                    "recording_id": recording_id,
                    "event_type": event_type,
                    "status": "TP",
                    "true_frame": t_frame,
                    "pred_frame": p_frame,
                    "true_time_s": t_time,
                    "pred_time_s": p_time,
                    "delay_s": delay,
                    "true_step": te["step"],
                    "true_raw_jump": te["raw_jump"],
                    "pred_step": pe["step"],
                    "pred_raw_jump": pe["raw_jump"],
                }
                if "num_mics" in te or "num_mics" in pe:
                    row_entry["num_mics"] = te.get("num_mics", pe.get("num_mics"))
                if "dataset" in te or "dataset" in pe:
                    row_entry["dataset"] = te.get("dataset", pe.get("dataset"))
                event_rows.append(row_entry)

    for j, te in enumerate(true_events):
        if j not in matched_true:
            t_frame = int(te["frame"])
            row_entry = {
                "recording_id": recording_id,
                "event_type": event_type,
                "status": "FN",
                "true_frame": t_frame,
                "pred_frame": None,
                "true_time_s": t_frame * frame_shift,
                "pred_time_s": np.nan,
                "delay_s": np.nan,
                "true_step": te["step"],
                "true_raw_jump": te["raw_jump"],
                "pred_step": None,
                "pred_raw_jump": None,
            }
            if "num_mics" in te:
                row_entry["num_mics"] = te["num_mics"]
            if "dataset" in te:
                row_entry["dataset"] = te["dataset"]
            event_rows.append(row_entry)

    for i, pe in enumerate(pred_events):
        if i not in matched_pred:
            p_frame = int(pe["frame"])
            row_entry = {
                "recording_id": recording_id,
                "event_type": event_type,
                "status": "FP",
                "true_frame": None,
                "pred_frame": p_frame,
                "true_time_s": np.nan,
                "pred_time_s": p_frame * frame_shift,
                "delay_s": np.nan,
                "true_step": None,
                "true_raw_jump": None,
                "pred_step": pe["step"],
                "pred_raw_jump": pe["raw_jump"],
            }
            if "num_mics" in pe:
                row_entry["num_mics"] = pe["num_mics"]
            if "dataset" in pe:
                row_entry["dataset"] = pe["dataset"]
            event_rows.append(row_entry)

    tp = len(matched_pred)
    fp = n_pred - tp
    fn = n_true - tp
    return tp, fp, fn, delays_s, event_rows


def _summarize_abs_delay_std(delays: list[float]) -> torch.Tensor:
    """Computes population standard deviation of absolute detection delay in seconds.

    Args:
        delays (list[float]): Signed detection delays ``pred_time_s - true_time_s``.

    Returns:
        torch.Tensor: Scalar float32 standard deviation of ``|delay|`` across events.
    """
    if not delays:
        return torch.tensor(0.0, dtype=torch.float32)
    arr = torch.tensor(delays, dtype=torch.float32).abs()
    return arr.std(unbiased=False)


def _summarize_delay_list(
    delays: list[float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes mean, median, IQR, and mean-absolute detection delay in seconds.

    Args:
        delays (list[float]): Signed detection delays ``pred_time_s - true_time_s``.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: Scalar float32
            tensors ``(mean, median, iqr, abs_mean)``.
    """
    if not delays:
        zero = torch.tensor(0.0, dtype=torch.float32)
        return zero, zero, zero, zero
    arr = torch.tensor(delays, dtype=torch.float32)
    mean_val = arr.mean()
    median_val = arr.median()
    q75 = torch.quantile(arr, 0.75)
    q25 = torch.quantile(arr, 0.25)
    iqr_val = q75 - q25
    abs_mean_val = arr.abs().mean()
    return mean_val, median_val, iqr_val, abs_mean_val


def _build_event_summary_tensors(
    tp_act: int,
    fp_act: int,
    fn_act: int,
    tp_deact: int,
    fp_deact: int,
    fn_deact: int,
    delays_act: list[float],
    delays_deact: list[float],
    suffix_prefix: str = "",
) -> dict[str, torch.Tensor]:
    """Builds precision, recall, F1, and delay scalar tensors for one matching mode.

    Args:
        tp_act (int): Activation true positives.
        fp_act (int): Activation false positives.
        fn_act (int): Activation false negatives.
        tp_deact (int): Deactivation true positives.
        fp_deact (int): Deactivation false positives.
        fn_deact (int): Deactivation false negatives.
        delays_act (list[float]): Matched activation signed delays in seconds.
        delays_deact (list[float]): Matched deactivation signed delays in seconds.
        suffix_prefix (str, optional): Sub-key prefix before ``act`` / ``deact`` /
            ``overall`` (e.g., ``""`` or ``"exact_"``). Defaults to ``""``.

    Returns:
        dict[str, torch.Tensor]: Dictionary of scalar float32 metric tensors.
    """
    results: dict[str, torch.Tensor] = {}
    for name, tp_i, fp_i, fn_i in (
        ("act", tp_act, fp_act, fn_act),
        ("deact", tp_deact, fp_deact, fn_deact),
        (
            "overall",
            tp_act + tp_deact,
            fp_act + fp_deact,
            fn_act + fn_deact,
        ),
    ):
        tp_t = torch.tensor(float(tp_i), dtype=torch.float32)
        fp_t = torch.tensor(float(fp_i), dtype=torch.float32)
        fn_t = torch.tensor(float(fn_i), dtype=torch.float32)
        prec = tp_t / (tp_t + fp_t + 1e-6)
        rec = tp_t / (tp_t + fn_t + 1e-6)
        f1 = 2.0 * (prec * rec) / (prec + rec + 1e-6)
        tag = f"{suffix_prefix}{name}"
        results[f"precision_{tag}"] = prec
        results[f"recall_{tag}"] = rec
        results[f"F1score_{tag}"] = f1

    for name, d_list in (
        ("act", delays_act),
        ("deact", delays_deact),
        ("overall", delays_act + delays_deact),
    ):
        d_mean, d_med, d_iqr, d_abs = _summarize_delay_list(d_list)
        tag = f"{suffix_prefix}{name}"
        results[f"delay_mean_{tag}"] = d_mean
        results[f"delay_median_{tag}"] = d_med
        results[f"delay_iqr_{tag}"] = d_iqr
        results[f"delay_abs_mean_{tag}"] = d_abs
        results[f"delay_abs_std_{tag}"] = _summarize_abs_delay_std(d_list)

    return results


def _group_events_by_step(events: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Groups elementary event dictionaries by their exact unit transition string."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for ev in events:
        grouped.setdefault(str(ev["step"]), []).append(ev)
    return grouped


def recompute_exact_events_from_relative_df(
    events_df: pd.DataFrame,
    past_tolerance_frames: int,
    future_tolerance_frames: int,
    frame_shift_s: float = 0.01,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Re-matches an existing direction-matched events DataFrame under exact-step rules.

    Because relative ``act``/``deact`` bipartite matching is a 1-to-1 pairing on ``TP``
    rows, ``TP + FN`` reconstructs the exact multiset of ground-truth elementary steps
    and ``TP + FP`` reconstructs the exact multiset of predicted elementary steps for
    each recording without re-running model inference.

    Args:
        events_df (pd.DataFrame): DataFrame produced by ``get_events_dataframe()`` or
            loaded from ``test_events.csv`` / ``val_events.csv``.
        past_tolerance_frames (int): Allowed frames before true event (e.g., ``0``
            for causal evaluation or ``100`` for symmetric ``1.0 s`` non-causal).
        future_tolerance_frames (int): Allowed frames at or after true event.
        frame_shift_s (float, optional): Frame shift in seconds. Defaults to ``0.01``.

    Returns:
        tuple[dict[str, float], pd.DataFrame]: Tuple of ``(exact_scalar_metrics, exact_events_df)``.
    """
    if events_df.empty:
        empty_metrics = {
            k: float(v.item())
            for k, v in _build_event_summary_tensors(
                0, 0, 0, 0, 0, 0, [], [], suffix_prefix="exact_"
            ).items()
        }
        return empty_metrics, pd.DataFrame()

    has_dataset_col = "dataset" in events_df.columns
    has_num_mics_col = "num_mics" in events_df.columns

    tp_act = fp_act = fn_act = 0
    tp_deact = fp_deact = fn_deact = 0
    delays_act: list[float] = []
    delays_deact: list[float] = []
    all_exact_rows: list[dict[str, Any]] = []

    group_cols = ["dataset", "recording_id"] if has_dataset_col else ["recording_id"]
    for group_key, rec_df in events_df.groupby(group_cols, sort=False):
        if has_dataset_col:
            ds_name, rec_id = str(group_key[0]), str(group_key[1])
        else:
            ds_name, rec_id = None, str(group_key)

        nm_val: int | None = None
        if has_num_mics_col:
            valid_nm = rec_df["num_mics"].dropna()
            if not valid_nm.empty:
                nm_val = int(valid_nm.iloc[0])

        for ev_type in ("act", "deact"):
            sub_df = rec_df[rec_df["event_type"] == ev_type]
            if sub_df.empty:
                continue

            t_rows = sub_df[sub_df["status"].isin(["TP", "FN"])]
            p_rows = sub_df[sub_df["status"].isin(["TP", "FP"])]

            t_by_step: dict[str, list[dict[str, Any]]] = {}
            for fr, st, rj in zip(
                t_rows["true_frame"].tolist(),
                t_rows["true_step"].tolist(),
                t_rows["true_raw_jump"].tolist(),
            ):
                if pd.isna(fr) or pd.isna(st):
                    continue
                step_str = str(st)
                ev: dict[str, Any] = {
                    "frame": int(round(float(fr))),
                    "k_from": int(step_str.split("->", 1)[0]),
                    "step": step_str,
                    "raw_jump": str(rj) if not pd.isna(rj) else step_str,
                }
                if nm_val is not None or has_num_mics_col:
                    ev["num_mics"] = nm_val
                if ds_name is not None:
                    ev["dataset"] = ds_name
                t_by_step.setdefault(step_str, []).append(ev)

            p_by_step: dict[str, list[dict[str, Any]]] = {}
            for fr, st, rj in zip(
                p_rows["pred_frame"].tolist(),
                p_rows["pred_step"].tolist(),
                p_rows["pred_raw_jump"].tolist(),
            ):
                if pd.isna(fr) or pd.isna(st):
                    continue
                step_str = str(st)
                ev = {
                    "frame": int(round(float(fr))),
                    "k_from": int(step_str.split("->", 1)[0]),
                    "step": step_str,
                    "raw_jump": str(rj) if not pd.isna(rj) else step_str,
                }
                if nm_val is not None or has_num_mics_col:
                    ev["num_mics"] = nm_val
                if ds_name is not None:
                    ev["dataset"] = ds_name
                p_by_step.setdefault(step_str, []).append(ev)

            for step_str in sorted(set(t_by_step.keys()) | set(p_by_step.keys())):
                t_list = sorted(t_by_step.get(step_str, []), key=lambda x: x["frame"])
                p_list = sorted(p_by_step.get(step_str, []), key=lambda x: x["frame"])
                m_tp, m_fp, m_fn, m_del, m_rows = _match_event_lists_optimal(
                    recording_id=rec_id,
                    event_type=ev_type,
                    pred_events=p_list,
                    true_events=t_list,
                    past_tolerance=past_tolerance_frames,
                    future_tolerance=future_tolerance_frames,
                    frame_shift=frame_shift_s,
                )
                if ev_type == "act":
                    tp_act += m_tp
                    fp_act += m_fp
                    fn_act += m_fn
                    delays_act.extend(m_del)
                else:
                    tp_deact += m_tp
                    fp_deact += m_fp
                    fn_deact += m_fn
                    delays_deact.extend(m_del)
                all_exact_rows.extend(m_rows)

    summary_tensors = _build_event_summary_tensors(
        tp_act,
        fp_act,
        fn_act,
        tp_deact,
        fp_deact,
        fn_deact,
        delays_act,
        delays_deact,
        suffix_prefix="exact_",
    )
    summary_floats = {k: float(v.item()) for k, v in summary_tensors.items()}
    exact_df = pd.DataFrame(all_exact_rows) if all_exact_rows else pd.DataFrame()
    if not exact_df.empty and has_dataset_col and "dataset" in exact_df.columns:
        cols = ["dataset"] + [c for c in exact_df.columns if c != "dataset"]
        exact_df = exact_df[cols]
    return summary_floats, exact_df


class TolerantEventF1(BaseMetric):
    """Full-recording Tolerant Event-Based F1 and Detection Delay metric.

    Accumulates stitched frame sequences per ``recording_id``, extracts
    multiplicity-aware elementary source activation and deactivation transitions,
    solves optimal 1D minimum-distance bipartite matching within
    ``tolerance_time`` under both:
      1. **Direction-matched pools** (``act`` vs. ``deact``, capturing speaker
         entries/exits even under a baseline count offset), and
      2. **Exact-step matching** (strictly ``a->b`` against ground-truth ``a->b``),
    and exposes both per-event DataFrames alongside stratified detection delays.
    """

    is_differentiable = False
    higher_is_better = True
    full_state_update = False
    requires_reference = True

    def __init__(
        self,
        transform: STFTtransform,
        tolerance_time: float = 1.0,
        past_tolerance_time: float = 0.0,
        future_tolerance_time: float | None = None,
        causal_mode: bool | str = "auto",
        estimator_causal: bool = False,
        compute_exact_step_metrics: bool = True,
        store_event_rows: bool = True,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Initializes the TolerantEventF1 metric.

        Supports symmetric matching for non-causal models
        (``[-tolerance_time, +tolerance_time]``) and asymmetric causal matching
        for strictly causal models (``[-past_tolerance_time, +future_tolerance_time]``,
        defaulting to ``[0.0, +1.0] s`` so premature transitions before true onsets
        cannot be paired with future ground-truth events).

        Args:
            transform (STFTtransform): STFT transform used for frame/time conversions.
            tolerance_time (float, optional): Symmetric / default future tolerance
                window in seconds. Defaults to ``1.0``.
            past_tolerance_time (float, optional): Allowed look-ahead tolerance before
                a true event when ``is_causal_eval=True`` (in seconds). Defaults to
                ``0.0``.
            future_tolerance_time (float | None, optional): Optional explicit future
                tolerance window in seconds overriding ``tolerance_time``. Defaults to
                ``None``.
            causal_mode (bool | str, optional): Evaluation matching mode
                (``"auto"``, ``"causal"``/``True``, or ``"non_causal"``/``False``).
                When ``"auto"``, resolves from ``estimator_causal``. Defaults to
                ``"auto"``.
            estimator_causal (bool, optional): Underlying estimator causality flag
                forwarded by ``OSCmodule`` when ``causal_mode="auto"``. Defaults to
                ``False``.
            compute_exact_step_metrics (bool, optional): If ``True``, also computes
                exact transition-label (``a->b == a->b``) Precision, Recall, F1, Delay,
                and exact per-event logs alongside direction-matched ``act``/``deact``
                metrics. Defaults to ``True``.
            store_event_rows (bool, optional): Materialize per-event row dictionaries
                and cached DataFrames. Set ``False`` during validation tuning sweeps
                when only scalar metrics are needed. Defaults to ``True``.
            *args (Any): Variable length arguments passed to ``BaseMetric``.
            **kwargs (Any): Arbitrary keyword arguments passed to ``BaseMetric``.

        Raises:
            ValueError: If ``causal_mode`` is invalid or any tolerance is negative.
        """
        super().__init__(*args, requires_numpy=False, **kwargs)
        if isinstance(causal_mode, bool):
            self.is_causal_eval = causal_mode
        elif isinstance(causal_mode, str):
            mode_norm = causal_mode.strip().lower()
            if mode_norm == "auto":
                self.is_causal_eval = bool(estimator_causal)
            elif mode_norm in {"causal", "true"}:
                self.is_causal_eval = True
            elif mode_norm in {"non_causal", "noncausal", "false"}:
                self.is_causal_eval = False
            else:
                raise ValueError(
                    f"Unsupported causal_mode='{causal_mode}'. "
                    "Expected bool, 'auto', 'causal', or 'non_causal'."
                )
        else:
            raise ValueError(
                f"Unsupported causal_mode='{causal_mode}'. "
                "Expected bool, 'auto', 'causal', or 'non_causal'."
            )

        self.causal_mode = causal_mode
        self.transform = transform
        self.compute_exact_step_metrics = bool(compute_exact_step_metrics)
        self.store_event_rows = bool(store_event_rows)
        self.future_tolerance_time = (
            float(future_tolerance_time)
            if future_tolerance_time is not None
            else float(tolerance_time)
        )
        self.tolerance_time = self.future_tolerance_time
        self.past_tolerance_time = (
            float(past_tolerance_time)
            if self.is_causal_eval
            else self.future_tolerance_time
        )
        if self.future_tolerance_time < 0.0 or self.past_tolerance_time < 0.0:
            raise ValueError(
                "TolerantEventF1 tolerance windows must be non-negative, got "
                f"past_tolerance_time={self.past_tolerance_time}, "
                f"future_tolerance_time={self.future_tolerance_time}."
            )

        self.future_tolerance = int(
            self.transform.times2frames(self.future_tolerance_time).item()
        )
        self.past_tolerance = int(
            self.transform.times2frames(self.past_tolerance_time).item()
        )
        self.tolerance = self.future_tolerance
        self.frame_shift = float(self.transform.frame_shift)

        self._recording_preds: dict[str, list[torch.Tensor]] = {}
        self._recording_targets: dict[str, list[torch.Tensor]] = {}
        self._recording_num_mics: dict[str, int | None] = {}
        self._recording_reverb_cond: dict[str, str | None] = {}
        self._recording_order: list[str] = []

        self._cache_dirty: bool = True
        self._cached_results: dict[str, torch.Tensor] | None = None
        self._cached_events_df: pd.DataFrame | None = None
        self._cached_exact_events_df: pd.DataFrame | None = None
        self._cached_fp_gt_ratios: tuple[float | None, float | None] = (None, None)

    @staticmethod
    def _extract_elementary_events(
        count_sequence: torch.Tensor | np.ndarray,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extracts multiplicity-aware unit activation and deactivation events.

        A transition ``a -> b`` at frame ``t`` of step magnitude ``|b - a|`` expands
        into ``|b - a|`` elementary unit transitions sharing timestamp ``t`` and
        preserving both their unit transition label (``k -> k+1`` or ``k -> k-1``)
        and parent raw jump label (``a -> b``). Frame ``t = 0`` is never counted as a
        transition because differences compare ``t`` against ``t - 1`` for ``t >= 1``.

        Args:
            count_sequence (torch.Tensor | np.ndarray): 1D integer source-count
                sequence ``(T,)``.

        Returns:
            tuple[list[dict[str, Any]], list[dict[str, Any]]]: Tuple of
                ``(activation_events, deactivation_events)``.
        """
        act_events: list[dict[str, Any]] = []
        deact_events: list[dict[str, Any]] = []
        if isinstance(count_sequence, torch.Tensor):
            if count_sequence.numel() <= 1:
                return act_events, deact_events
            arr = count_sequence.detach().cpu().numpy().reshape(-1)
        else:
            arr = np.asarray(count_sequence).reshape(-1)
            if arr.size <= 1:
                return act_events, deact_events

        change_indices = np.flatnonzero(arr[1:] != arr[:-1]) + 1
        if change_indices.size == 0:
            return act_events, deact_events

        frames_list = change_indices.tolist()
        prev_list = arr[change_indices - 1].tolist()
        next_list = arr[change_indices].tolist()

        for frame_idx, k_prev_raw, k_next_raw in zip(frames_list, prev_list, next_list):
            k_prev = int(k_prev_raw)
            k_next = int(k_next_raw)
            raw_jump = f"{k_prev}->{k_next}"
            if k_next > k_prev:
                for k in range(k_prev, k_next):
                    act_events.append(
                        {
                            "frame": int(frame_idx),
                            "k_from": k,
                            "step": f"{k}->{k + 1}",
                            "raw_jump": raw_jump,
                        }
                    )
            elif k_next < k_prev:
                for k in range(k_prev, k_next, -1):
                    deact_events.append(
                        {
                            "frame": int(frame_idx),
                            "k_from": k,
                            "step": f"{k}->{k - 1}",
                            "raw_jump": raw_jump,
                        }
                    )

        return act_events, deact_events

    def _match_events_optimal(
        self,
        recording_id: str,
        event_type: str,
        pred_events: list[dict[str, Any]],
        true_events: list[dict[str, Any]],
        build_rows: bool | None = None,
    ) -> tuple[int, int, int, list[float], list[dict[str, Any]]]:
        """Solves minimum-distance 1D bipartite matching within configured frame bounds."""
        use_rows = self.store_event_rows if build_rows is None else bool(build_rows)
        return _match_event_lists_optimal(
            recording_id=recording_id,
            event_type=event_type,
            pred_events=pred_events,
            true_events=true_events,
            past_tolerance=self.past_tolerance,
            future_tolerance=self.future_tolerance,
            frame_shift=self.frame_shift,
            build_rows=use_rows,
        )

    @staticmethod
    def _summarize_delays(
        delays: list[float],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Computes mean, median, IQR, and mean-absolute detection delay in seconds."""
        return _summarize_delay_list(delays)

    def update(
        self,
        preds: list[torch.Tensor] | torch.Tensor,
        targets: list[torch.Tensor] | torch.Tensor,
        meta: dict[str, Any],
        dataloader_idx: int,
    ) -> None:
        """Accumulates stitched frame predictions and ground-truth counts by ``recording_id``.

        Args:
            preds (list[torch.Tensor] | torch.Tensor): Prediction logit or class tensors.
            targets (list[torch.Tensor] | torch.Tensor): Ground-truth count tensors.
            meta (dict[str, Any]): Metadata dictionary containing ``recording_id`` or
                ``scenario_id``.
            dataloader_idx (int): Active dataloader index.
        """
        if self.requires_reference and targets is None:
            return

        pred_list = [preds] if isinstance(preds, torch.Tensor) else list(preds)
        target_list = [targets] if isinstance(targets, torch.Tensor) else list(targets)
        if not pred_list:
            return

        raw_rec_ids = meta.get("recording_id") or meta.get("scenario_id")
        if isinstance(raw_rec_ids, list) and len(raw_rec_ids) == len(pred_list):
            rec_ids = [str(rid) for rid in raw_rec_ids]
        else:
            rec_ids = [f"rec_{dataloader_idx}_{i}" for i in range(len(pred_list))]

        for idx, (p, t, rec_id) in enumerate(zip(pred_list, target_list, rec_ids)):
            pred_count = torch.argmax(p, dim=-1) if p.ndim >= 2 else p
            p_cpu = pred_count.detach().reshape(-1).to(dtype=torch.int64, device="cpu")
            t_cpu = t.detach().reshape(-1).to(dtype=torch.int64, device="cpu")
            min_len = min(int(p_cpu.numel()), int(t_cpu.numel()))
            if min_len <= 0:
                continue

            if rec_id not in self._recording_preds:
                self._recording_preds[rec_id] = []
                self._recording_targets[rec_id] = []
                self._recording_order.append(rec_id)
                self._recording_num_mics[rec_id] = self._extract_item_num_mics(
                    meta, idx
                )
                self._recording_reverb_cond[rec_id] = (
                    self._extract_item_reverb_condition(meta, idx)
                )

            self._recording_preds[rec_id].append(p_cpu[:min_len])
            self._recording_targets[rec_id].append(t_cpu[:min_len])

        self._cache_dirty = True

    @staticmethod
    def _extract_item_num_mics(meta: dict[str, Any], idx: int) -> int | None:
        """Extracts integer ``num_mics`` for batch item ``idx`` if present."""
        if not isinstance(meta, dict):
            return None
        val: Any = None
        top_mics = meta.get("num_mics")
        if isinstance(top_mics, list) and idx < len(top_mics):
            val = top_mics[idx]
        elif isinstance(top_mics, torch.Tensor) and idx < top_mics.numel():
            val = int(top_mics.reshape(-1)[idx].item())
        else:
            sp_list = meta.get("scenario_params")
            if isinstance(sp_list, list) and idx < len(sp_list) and isinstance(sp_list[idx], dict):
                val = sp_list[idx].get("num_mics")
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _extract_item_reverb_condition(meta: dict[str, Any], idx: int) -> str | None:
        """Extracts string ``reverb_condition`` for batch item ``idx`` if present."""
        if not isinstance(meta, dict):
            return None
        val: Any = None
        top_rev = meta.get("reverb_condition")
        if isinstance(top_rev, list) and idx < len(top_rev):
            val = top_rev[idx]
        elif isinstance(top_rev, str):
            val = top_rev
        if val is None:
            sp_list = meta.get("scenario_params")
            if isinstance(sp_list, list) and idx < len(sp_list) and isinstance(sp_list[idx], dict):
                val = sp_list[idx].get("reverb_condition")
        if val is None:
            return None
        s_val = str(val).strip()
        return None if s_val.lower() in {"", "none", "nan"} else s_val

    def _compute_for_recording_ids(
        self, recording_ids: list[str]
    ) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]], list[dict[str, Any]]]:
        """Computes direction-matched and optional exact-step F1, Delay, and event rows."""
        tp_act = fp_act = fn_act = 0
        tp_deact = fp_deact = fn_deact = 0
        delays_act: list[float] = []
        delays_deact: list[float] = []
        all_rows: list[dict[str, Any]] = []

        ex_tp_act = ex_fp_act = ex_fn_act = 0
        ex_tp_deact = ex_fp_deact = ex_fn_deact = 0
        ex_delays_act: list[float] = []
        ex_delays_deact: list[float] = []
        all_exact_rows: list[dict[str, Any]] = []

        for rec_id in recording_ids:
            full_pred = torch.cat(self._recording_preds[rec_id], dim=0)
            full_true = torch.cat(self._recording_targets[rec_id], dim=0)
            nm = self._recording_num_mics.get(rec_id)

            pred_acts, pred_deacts = self._extract_elementary_events(full_pred)
            true_acts, true_deacts = self._extract_elementary_events(full_true)

            a_tp, a_fp, a_fn, a_del, a_rows = self._match_events_optimal(
                rec_id, "act", pred_acts, true_acts
            )
            d_tp, d_fp, d_fn, d_del, d_rows = self._match_events_optimal(
                rec_id, "deact", pred_deacts, true_deacts
            )
            for row in a_rows:
                row["num_mics"] = nm
            for row in d_rows:
                row["num_mics"] = nm

            tp_act += a_tp
            fp_act += a_fp
            fn_act += a_fn
            tp_deact += d_tp
            fp_deact += d_fp
            fn_deact += d_fn
            delays_act.extend(a_del)
            delays_deact.extend(d_del)
            all_rows.extend(a_rows)
            all_rows.extend(d_rows)

            if self.compute_exact_step_metrics:
                p_act_steps = _group_events_by_step(pred_acts)
                t_act_steps = _group_events_by_step(true_acts)
                for step_lbl in sorted(set(p_act_steps.keys()) | set(t_act_steps.keys())):
                    s_tp, s_fp, s_fn, s_del, s_rows = self._match_events_optimal(
                        rec_id,
                        "act",
                        p_act_steps.get(step_lbl, []),
                        t_act_steps.get(step_lbl, []),
                    )
                    for row in s_rows:
                        row["num_mics"] = nm
                    ex_tp_act += s_tp
                    ex_fp_act += s_fp
                    ex_fn_act += s_fn
                    ex_delays_act.extend(s_del)
                    all_exact_rows.extend(s_rows)

                p_deact_steps = _group_events_by_step(pred_deacts)
                t_deact_steps = _group_events_by_step(true_deacts)
                for step_lbl in sorted(
                    set(p_deact_steps.keys()) | set(t_deact_steps.keys())
                ):
                    s_tp, s_fp, s_fn, s_del, s_rows = self._match_events_optimal(
                        rec_id,
                        "deact",
                        p_deact_steps.get(step_lbl, []),
                        t_deact_steps.get(step_lbl, []),
                    )
                    for row in s_rows:
                        row["num_mics"] = nm
                    ex_tp_deact += s_tp
                    ex_fp_deact += s_fp
                    ex_fn_deact += s_fn
                    ex_delays_deact.extend(s_del)
                    all_exact_rows.extend(s_rows)

        results = _build_event_summary_tensors(
            tp_act,
            fp_act,
            fn_act,
            tp_deact,
            fp_deact,
            fn_deact,
            delays_act,
            delays_deact,
            suffix_prefix="",
        )
        if self.compute_exact_step_metrics:
            results.update(
                _build_event_summary_tensors(
                    ex_tp_act,
                    ex_fp_act,
                    ex_fn_act,
                    ex_tp_deact,
                    ex_fp_deact,
                    ex_fn_deact,
                    ex_delays_act,
                    ex_delays_deact,
                    suffix_prefix="exact_",
                )
            )

        dir_gt = tp_act + fn_act + tp_deact + fn_deact
        dir_fp = fp_act + fp_deact
        ex_gt = ex_tp_act + ex_fn_act + ex_tp_deact + ex_fn_deact
        ex_fp = ex_fp_act + ex_fp_deact
        self._last_fp_gt_ratios: tuple[float | None, float | None] = (
            float(dir_fp / dir_gt) if dir_gt > 0 else None,
            float(ex_fp / ex_gt)
            if (self.compute_exact_step_metrics and ex_gt > 0)
            else None,
        )

        return results, all_rows, all_exact_rows

    def _evaluate_all(self) -> None:
        """Concatenates recordings and computes idempotent F1, Delay, and event tables."""
        if not self._cache_dirty and self._cached_results is not None:
            return

        results, all_rows, all_exact_rows = self._compute_for_recording_ids(
            self._recording_order
        )
        self._cached_results = results
        self._cached_fp_gt_ratios = self._last_fp_gt_ratios
        self._cached_events_df = (
            pd.DataFrame(all_rows) if (self.store_event_rows and all_rows) else None
        )
        self._cached_exact_events_df = (
            pd.DataFrame(all_exact_rows)
            if (
                self.store_event_rows
                and self.compute_exact_step_metrics
                and all_exact_rows
            )
            else None
        )
        self._cache_dirty = False

    def get_fp_to_gt_ratios(self) -> tuple[float | None, float | None]:
        """Returns ``(fp_to_gt_ratio, exact_fp_to_gt_ratio)`` without building DataFrames.

        Returns:
            tuple[float | None, float | None]: Direction-matched and exact-step
                false-positive-to-ground-truth event ratios.
        """
        self._evaluate_all()
        return self._cached_fp_gt_ratios

    def compute_by_num_mics(self) -> dict[int, dict[str, float]]:
        """Computes event F1 and detection delay metrics stratified by ``num_mics``.

        Returns:
            dict[int, dict[str, float]]: Sorted mapping ``{num_mics: metrics_dict}``.
        """
        grouped: dict[int, list[str]] = {}
        for rec_id in self._recording_order:
            nm = self._recording_num_mics.get(rec_id)
            if nm is None:
                continue
            grouped.setdefault(nm, []).append(rec_id)

        out: dict[int, dict[str, float]] = {}
        for nm in sorted(grouped.keys()):
            res, _, _ = self._compute_for_recording_ids(grouped[nm])
            out[nm] = {k: float(v.item()) for k, v in res.items()}
        return out

    def compute_by_reverb_condition(self) -> dict[str, dict[str, float]]:
        """Computes event F1 and detection delay metrics stratified by ``reverb_condition``.

        Returns:
            dict[str, dict[str, float]]: Ordered mapping ``{reverb_condition: metrics_dict}``.
        """
        grouped: dict[str, list[str]] = {}
        for rec_id in self._recording_order:
            rev = self._recording_reverb_cond.get(rec_id)
            if not rev:
                continue
            grouped.setdefault(rev, []).append(rec_id)

        rev_order = {"low": 0, "medium": 1, "high": 2}
        out: dict[str, dict[str, float]] = {}
        for rev in sorted(grouped.keys(), key=lambda x: (rev_order.get(x, 99), x)):
            res, _, _ = self._compute_for_recording_ids(grouped[rev])
            out[rev] = {k: float(v.item()) for k, v in res.items()}
        return out

    def compute(self) -> dict[str, torch.Tensor]:
        """Computes aggregated precision, recall, F1, and detection delay metrics.

        Returns:
            dict[str, torch.Tensor]: Direction-matched and optional exact-step Event F1
                and delay summary scalar tensors.
        """
        self._evaluate_all()
        assert self._cached_results is not None
        return dict(self._cached_results)

    def get_dataframe(self) -> pd.DataFrame | None:
        """Returns ``None`` so chunk-level ``test_metrics.csv`` aligns with frame metrics.

        Per-event and transition-stratified delay records are exposed separately via
        ``get_events_dataframe()`` and ``get_exact_events_dataframe()``.

        Returns:
            pd.DataFrame | None: Always ``None``.
        """
        return None

    def get_events_dataframe(self) -> pd.DataFrame | None:
        """Returns the direction-matched per-event log and detection delays.

        Returns:
            pd.DataFrame | None: DataFrame with columns ``recording_id``, ``event_type``,
                ``status``, ``true_frame``, ``pred_frame``, ``true_time_s``,
                ``pred_time_s``, ``delay_s``, ``true_step``, ``true_raw_jump``,
                ``pred_step``, and ``pred_raw_jump``, or ``None`` if no events occurred.
        """
        self._evaluate_all()
        if self._cached_events_df is None or self._cached_events_df.empty:
            return None
        return self._cached_events_df.copy()

    def get_exact_events_dataframe(self) -> pd.DataFrame | None:
        """Returns the exact-step (``a->b == a->b``) per-event log and detection delays.

        Returns:
            pd.DataFrame | None: Exact-step matched events DataFrame, or ``None`` if
                disabled or no events occurred.
        """
        self._evaluate_all()
        if not self.compute_exact_step_metrics:
            return None
        if self._cached_exact_events_df is None or self._cached_exact_events_df.empty:
            return None
        return self._cached_exact_events_df.copy()

    def reset(self) -> None:
        """Resets accumulated recording buffers and cached event evaluations."""
        super().reset()
        self._recording_preds = {}
        self._recording_targets = {}
        self._recording_num_mics = {}
        self._recording_reverb_cond = {}
        self._recording_order = []
        self._cache_dirty = True
        self._cached_results = None
        self._cached_events_df = None
        self._cached_exact_events_df = None
        self._cached_fp_gt_ratios = (None, None)
