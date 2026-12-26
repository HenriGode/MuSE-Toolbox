"""Unified evaluation and persistence runner shared by live callbacks and offline CLI."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any, cast

import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import torch
import yaml

from muse_toolbox.metrics.source_counting.average_precision import AveragePrecision
from muse_toolbox.metrics.source_counting.confusionMatrix import (
    compute_classification_metrics_from_cm,
)
from muse_toolbox.metrics.source_counting.eventF1 import (
    TolerantEventF1,
    _build_event_summary_tensors,
    _group_events_by_step,
    _match_event_lists_optimal,
)
from muse_toolbox.models.source_counting.postprocessors.base_postprocessor import (
    BasePostProcessor,
)
from muse_toolbox.utils.dsp import STFTtransform

log = logging.getLogger(__name__)


def _to_json_safe(val: Any) -> Any:
    """Recursively converts NumPy/Path values to plain JSON-serializable Python types."""
    if isinstance(val, dict):
        return {str(k): _to_json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_safe(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (np.floating, np.integer)):
        item = val.item()
        return None if (isinstance(item, float) and not np.isfinite(item)) else item
    if isinstance(val, float) and not np.isfinite(val):
        return None
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def _extract_balanced_accuracy(cm: np.ndarray | None) -> float | None:
    """Computes unweighted macro-average of per-class recalls from confusion matrix."""
    if cm is None or cm.size == 0:
        return None
    cm_f = cm.astype(np.float64)
    row_sums = cm_f.sum(axis=1)
    valid = row_sums > 0
    if not np.any(valid):
        return None
    recalls = np.diag(cm_f)[valid] / row_sums[valid]
    return float(np.mean(recalls))


def _resolve_transform_from_cfg(cfg: DictConfig) -> STFTtransform:
    """Instantiates :class:`STFTtransform` cleanly from a Hydra run config."""
    tf_cfg = cfg.get("transform", {}) or {}
    return STFTtransform(
        frame_length=float(tf_cfg.get("frame_length", 0.025)),
        frame_shift=float(tf_cfg.get("frame_shift", 0.010)),
        sampling_frequency=int(tf_cfg.get("sampling_frequency", 16000)),
        window_type=str(tf_cfg.get("window_type", "hann")),
    )


def resolve_run_eval_metadata(run_dir: Path) -> dict[str, Any]:
    """Reads run config, latency profile, and event tolerances from a run directory.

    Args:
        run_dir (Path): Timestamped run directory.

    Returns:
        dict[str, Any]: Dictionary containing ``transform``, ``model_is_causal``,
            ``max_sources``, ``event_f1_kwargs``, ``model_lookahead_s``,
            ``model_end_to_end_latency_s``, and ``dataset_name``.

    Raises:
        FileNotFoundError: If ``logging/.hydra/config.yaml`` is missing.
    """
    cfg_path = run_dir / "logging" / ".hydra" / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing Hydra config in run directory: {cfg_path}")

    cfg = cast(DictConfig, OmegaConf.load(cfg_path))
    transform = _resolve_transform_from_cfg(cfg)
    est_cfg = cfg.model.get("source_count_estimator", {}) or {}
    model_is_causal = bool(est_cfg.get("causal", False))
    ds_cfg = cfg.get("dataset", {}) or {}
    gen_cfg = ds_cfg.get("generation_config", {}) or {}
    max_sources = int(
        est_cfg.get("max_sources", gen_cfg.get("max_sources", 4)) or 4
    )
    dataset_name = str(ds_cfg.get("id", "eval"))

    metrics_test_cfg = cfg.model.get("metrics_test", {}) or {}
    tef_cfg = metrics_test_cfg.get("TolerantEventF1", {}) or {}
    event_f1_kwargs: dict[str, Any] = {
        "tolerance_time": float(tef_cfg.get("tolerance_time", 1.0)),
        "past_tolerance_time": float(tef_cfg.get("past_tolerance_time", 0.0)),
        "future_tolerance_time": (
            float(tef_cfg["future_tolerance_time"])
            if tef_cfg.get("future_tolerance_time") is not None
            else None
        ),
        "causal_mode": tef_cfg.get("causal_mode", "auto"),
        "compute_exact_step_metrics": True,
    }

    model_lookahead_s: float | None = None
    model_end_to_end_s: float | None = None
    for prof_cand in (
        run_dir / "train" / "results" / "system_profile.json",
        run_dir / "test" / "results" / "system_profile.json",
        run_dir / "val" / "results" / "system_profile.json",
    ):
        if prof_cand.is_file():
            try:
                prof = json.loads(prof_cand.read_text(encoding="utf-8"))
                caus = prof.get("causality_and_latency", {}) or {}
                if caus.get("lookahead_s") is not None:
                    model_lookahead_s = float(caus["lookahead_s"])
                if caus.get("end_to_end_latency_s") is not None:
                    model_end_to_end_s = float(caus["end_to_end_latency_s"])
                elif caus.get("combined_end_to_end_latency_s") is not None:
                    model_end_to_end_s = float(caus["combined_end_to_end_latency_s"])
                break
            except Exception as exc:
                log.warning(f"Could not read latency metadata from {prof_cand}: {exc}")

    return {
        "cfg": cfg,
        "transform": transform,
        "model_is_causal": model_is_causal,
        "max_sources": max_sources,
        "dataset_name": dataset_name,
        "event_f1_kwargs": event_f1_kwargs,
        "model_lookahead_s": model_lookahead_s,
        "model_end_to_end_latency_s": model_end_to_end_s,
    }


def _resolve_event_eval_causal_flag(
    model_is_causal: bool,
    postprocessor: BasePostProcessor,
    event_eval_causal_mode: str = "auto",
) -> bool:
    """Resolves whether TolerantEventF1 uses causal asymmetric matching window."""
    mode = str(event_eval_causal_mode).strip().lower()
    if mode == "auto":
        return bool(model_is_causal and postprocessor.is_causal)
    if mode == "model":
        return bool(model_is_causal)
    if mode in {"causal", "true"}:
        return True
    if mode in {"non_causal", "noncausal", "false"}:
        return False
    raise ValueError(
        f"Unsupported event_eval_causal_mode='{event_eval_causal_mode}'. "
        "Expected 'auto', 'model', 'causal', or 'non_causal'."
    )


def _compute_fp_gt_ratios(events_df: pd.DataFrame | None) -> float | None:
    """Computes ``FP / (TP + FN)`` ratio from an events DataFrame."""
    if events_df is None or events_df.empty or "status" not in events_df.columns:
        return None
    statuses = events_df["status"]
    tp = int((statuses == "TP").sum())
    fp = int((statuses == "FP").sum())
    fn = int((statuses == "FN").sum())
    gt = tp + fn
    return float(fp / gt) if gt > 0 else None


def _compute_cm_from_arrays(
    preds_list: list[np.ndarray],
    targets_list: list[np.ndarray],
    min_classes: int,
) -> np.ndarray:
    """Accumulates exact integer confusion matrix across recording arrays."""
    max_obs = max(0, min_classes - 1)
    for p, t in zip(preds_list, targets_list):
        if p.size > 0:
            max_obs = max(max_obs, int(p.max()))
        if t.size > 0:
            max_obs = max(max_obs, int(t.max()))
    n_cls = max_obs + 1
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for p, t in zip(preds_list, targets_list):
        if p.size == 0 or t.size == 0:
            continue
        flat = t.astype(np.int64, copy=False) * n_cls + p.astype(np.int64, copy=False)
        cm += np.bincount(flat, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    return cm


def _metrics_dict_to_float_row(
    dataset_label: str,
    ap_dict: dict[str, torch.Tensor],
    ef1_dict: dict[str, torch.Tensor],
    mae: float,
    mse: float,
    acc: float,
    loss: float | None = None,
    cm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Builds a scalar summary row matching :class:`SaveTestResultsCallback` order."""
    row: dict[str, Any] = {"dataset": dataset_label}
    for k, v in ap_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim == 0:
            row[k] = float(v.item())
    for k, v in ef1_dict.items():
        if isinstance(v, torch.Tensor) and v.ndim == 0:
            row[k] = float(v.item())
    if cm is not None:
        row.update(compute_classification_metrics_from_cm(cm))
    row["MAE"] = float(mae)
    row["MSE"] = float(mse)
    row["Accuracy"] = float(acc)
    if loss is not None and np.isfinite(loss):
        row["loss"] = float(loss)
    return row


@dataclass(frozen=True)
class PreparedTuningRecording:
    """Pre-converted validation recording stream for rapid hyperparameter sweeps."""

    recording_id: str
    logits_t: torch.Tensor
    targets_np: np.ndarray


@dataclass(frozen=True)
class PreparedGroundTruthEvents:
    """Cached ground-truth elementary transitions for one pooled ``recording_id``."""

    recording_id: str
    true_acts: list[dict[str, Any]]
    true_deacts: list[dict[str, Any]]
    true_act_steps: dict[str, list[dict[str, Any]]]
    true_deact_steps: dict[str, list[dict[str, Any]]]


@dataclass(frozen=True)
class PreparedTuningSplit:
    """Cached validation split bundle reusing pre-extracted ground-truth transitions."""

    recordings: list[PreparedTuningRecording]
    pooled_gt_events: list[PreparedGroundTruthEvents]
    unique_recording_ids: bool
    min_classes: int
    max_target_obs: int
    total_frames: int
    transform: STFTtransform
    model_is_causal: bool
    event_f1_kwargs: dict[str, Any]
    event_eval_causal_mode: str


def prepare_tuning_split(
    dataset_streams: dict[str, Iterable[dict[str, Any]]],
    transform: STFTtransform,
    dataset_max_sources: dict[str, int] | None = None,
    model_is_causal: bool = False,
    event_f1_kwargs: dict[str, Any] | None = None,
    event_eval_causal_mode: str = "auto",
) -> PreparedTuningSplit:
    """Pre-extracts validation tensors and ground-truth events once per run.

    Args:
        dataset_streams (dict[str, Iterable[dict[str, Any]]]): Validation recording
            streams keyed by dataset name.
        transform (STFTtransform): STFT configuration transform.
        dataset_max_sources (dict[str, int] | None, optional): Per-dataset ``max_sources``.
        model_is_causal (bool, optional): Causality flag of underlying estimator.
        event_f1_kwargs (dict[str, Any] | None, optional): Event-F1 tolerance settings.
        event_eval_causal_mode (str, optional): Event window causality mode.

    Returns:
        PreparedTuningSplit: Immutable cached validation split ready for fast grid scoring.

    Raises:
        ValueError: If ``dataset_streams`` is empty or yields 0 valid frames.
    """
    if not dataset_streams:
        raise ValueError("dataset_streams cannot be empty.")

    ds_max_map = dict(dataset_max_sources or {})
    recs: list[PreparedTuningRecording] = []
    gt_seq_by_rec: dict[str, list[np.ndarray]] = {}
    rec_order: list[str] = []
    seen_ids: set[str] = set()
    unique_ids = True
    pooled_max_sources = 4
    max_tgt = 0
    total_frames = 0

    for ds_name, rec_iter in dataset_streams.items():
        inferred_ms = ds_max_map.get(ds_name)
        for rec in rec_iter:
            rec_id = str(rec["recording_id"])
            raw_logits_np = np.ascontiguousarray(rec["logits"], dtype=np.float32)
            targets_raw = rec.get("targets")
            if targets_raw is None or raw_logits_np.size == 0:
                continue
            if inferred_ms is None:
                inferred_ms = max(1, int(raw_logits_np.shape[1]) - 1)
            pooled_max_sources = max(pooled_max_sources, inferred_ms)

            tgt_full = np.ascontiguousarray(
                np.asarray(targets_raw, dtype=np.int64).reshape(-1)
            )
            n_frames = min(int(raw_logits_np.shape[0]), int(tgt_full.size))
            if n_frames <= 0:
                continue

            logits_slice = torch.from_numpy(raw_logits_np[:n_frames])
            tgt_slice = tgt_full[:n_frames]
            max_tgt = max(max_tgt, int(tgt_slice.max()))
            total_frames += n_frames
            recs.append(
                PreparedTuningRecording(
                    recording_id=rec_id,
                    logits_t=logits_slice,
                    targets_np=tgt_slice,
                )
            )

            if rec_id in seen_ids:
                unique_ids = False
                gt_seq_by_rec[rec_id].append(tgt_slice)
            else:
                seen_ids.add(rec_id)
                rec_order.append(rec_id)
                gt_seq_by_rec[rec_id] = [tgt_slice]

    if total_frames == 0:
        raise ValueError("Validation dataset streams yielded 0 valid evaluation frames.")

    pooled_gt: list[PreparedGroundTruthEvents] = []
    for rec_id in rec_order:
        parts = gt_seq_by_rec[rec_id]
        full_tgt = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        t_acts, t_deacts = TolerantEventF1._extract_elementary_events(full_tgt)
        pooled_gt.append(
            PreparedGroundTruthEvents(
                recording_id=rec_id,
                true_acts=t_acts,
                true_deacts=t_deacts,
                true_act_steps=_group_events_by_step(t_acts),
                true_deact_steps=_group_events_by_step(t_deacts),
            )
        )

    ef1_cfg = dict(event_f1_kwargs or {})
    ef1_cfg["compute_exact_step_metrics"] = True
    return PreparedTuningSplit(
        recordings=recs,
        pooled_gt_events=pooled_gt,
        unique_recording_ids=unique_ids,
        min_classes=pooled_max_sources + 1,
        max_target_obs=max_tgt,
        total_frames=total_frames,
        transform=transform,
        model_is_causal=model_is_causal,
        event_f1_kwargs=ef1_cfg,
        event_eval_causal_mode=event_eval_causal_mode,
    )


def score_postprocessor_on_prepared_split(
    prepared: PreparedTuningSplit,
    postprocessor: BasePostProcessor,
) -> dict[str, Any]:
    """Evaluates scalar tuning metrics on a :class:`PreparedTuningSplit` without AP/DataFrames.

    Matches ``evaluate_postprocessor_on_dataset_streams(..., compute_ap=False)["summary_scalars"]``
    identically while reusing pre-extracted ground-truth transitions and skipping
    per-event DataFrame materialization and ``AveragePrecision`` curve sorting.

    Args:
        prepared (PreparedTuningSplit): Pre-extracted validation split cache.
        postprocessor (BasePostProcessor): Candidate post-processor to evaluate.

    Returns:
        dict[str, Any]: Pooled scalar metrics dictionary (``Accuracy``,
            ``Balanced_Accuracy``, ``MAE``, ``MSE``, ``F1score_overall``,
            ``F1score_exact_overall``, delays, ``fp_to_gt_ratio``,
            ``exact_fp_to_gt_ratio``).
    """
    eff_causal = _resolve_event_eval_causal_flag(
        model_is_causal=prepared.model_is_causal,
        postprocessor=postprocessor,
        event_eval_causal_mode=prepared.event_eval_causal_mode,
    )
    ef1_hdr = TolerantEventF1(
        transform=prepared.transform,
        tolerance_time=float(prepared.event_f1_kwargs.get("tolerance_time", 1.0)),
        past_tolerance_time=float(
            prepared.event_f1_kwargs.get("past_tolerance_time", 0.0)
        ),
        future_tolerance_time=prepared.event_f1_kwargs.get(
            "future_tolerance_time", None
        ),
        causal_mode=prepared.event_f1_kwargs.get("causal_mode", "auto"),
        estimator_causal=eff_causal,
        compute_exact_step_metrics=True,
        store_event_rows=False,
    )
    past_tol = ef1_hdr.past_tolerance
    fut_tol = ef1_hdr.future_tolerance
    f_shift = ef1_hdr.frame_shift

    mae_sum = 0.0
    mse_sum = 0.0
    correct_sum = 0.0
    max_obs = max(max(0, prepared.min_classes - 1), prepared.max_target_obs)
    preds_list: list[np.ndarray] = []

    for rec in prepared.recordings:
        pp_out = postprocessor.process_recording(rec.logits_t)
        n_f = int(rec.targets_np.size)
        pred_np = pp_out.counts[:n_f].detach().cpu().numpy().astype(np.int64, copy=False)
        if pred_np.size > 0:
            p_max = int(pred_np.max())
            if p_max > max_obs:
                max_obs = p_max
        diff = pred_np.astype(np.float64) - rec.targets_np.astype(np.float64)
        mae_sum += float(np.sum(np.abs(diff)))
        mse_sum += float(np.sum(np.square(diff)))
        correct_sum += float(np.sum(pred_np == rec.targets_np))
        preds_list.append(pred_np)

    n_cls = max_obs + 1
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for pred_np, rec in zip(preds_list, prepared.recordings):
        if pred_np.size == 0:
            continue
        flat = rec.targets_np * n_cls + pred_np
        cm += np.bincount(flat, minlength=n_cls * n_cls).reshape(n_cls, n_cls)

    if prepared.unique_recording_ids:
        pooled_preds = preds_list
    else:
        grouped_p: dict[str, list[np.ndarray]] = {}
        for pred_np, rec in zip(preds_list, prepared.recordings):
            grouped_p.setdefault(rec.recording_id, []).append(pred_np)
        pooled_preds = [
            (
                grouped_p[gt.recording_id][0]
                if len(grouped_p[gt.recording_id]) == 1
                else np.concatenate(grouped_p[gt.recording_id], axis=0)
            )
            for gt in prepared.pooled_gt_events
        ]

    tp_act = fp_act = fn_act = 0
    tp_deact = fp_deact = fn_deact = 0
    delays_act: list[float] = []
    delays_deact: list[float] = []

    ex_tp_act = ex_fp_act = ex_fn_act = 0
    ex_tp_deact = ex_fp_deact = ex_fn_deact = 0
    ex_delays_act: list[float] = []
    ex_delays_deact: list[float] = []

    for pred_seq, gt_ev in zip(pooled_preds, prepared.pooled_gt_events):
        p_acts, p_deacts = TolerantEventF1._extract_elementary_events(pred_seq)
        a_tp, a_fp, a_fn, a_del, _ = _match_event_lists_optimal(
            gt_ev.recording_id,
            "act",
            p_acts,
            gt_ev.true_acts,
            past_tol,
            fut_tol,
            f_shift,
            build_rows=False,
        )
        d_tp, d_fp, d_fn, d_del, _ = _match_event_lists_optimal(
            gt_ev.recording_id,
            "deact",
            p_deacts,
            gt_ev.true_deacts,
            past_tol,
            fut_tol,
            f_shift,
            build_rows=False,
        )
        tp_act += a_tp
        fp_act += a_fp
        fn_act += a_fn
        tp_deact += d_tp
        fp_deact += d_fp
        fn_deact += d_fn
        delays_act.extend(a_del)
        delays_deact.extend(d_del)

        p_act_steps = _group_events_by_step(p_acts)
        for step_lbl in sorted(
            set(p_act_steps.keys()) | set(gt_ev.true_act_steps.keys())
        ):
            s_tp, s_fp, s_fn, s_del, _ = _match_event_lists_optimal(
                gt_ev.recording_id,
                "act",
                p_act_steps.get(step_lbl, []),
                gt_ev.true_act_steps.get(step_lbl, []),
                past_tol,
                fut_tol,
                f_shift,
                build_rows=False,
            )
            ex_tp_act += s_tp
            ex_fp_act += s_fp
            ex_fn_act += s_fn
            ex_delays_act.extend(s_del)

        p_deact_steps = _group_events_by_step(p_deacts)
        for step_lbl in sorted(
            set(p_deact_steps.keys()) | set(gt_ev.true_deact_steps.keys())
        ):
            s_tp, s_fp, s_fn, s_del, _ = _match_event_lists_optimal(
                gt_ev.recording_id,
                "deact",
                p_deact_steps.get(step_lbl, []),
                gt_ev.true_deact_steps.get(step_lbl, []),
                past_tol,
                fut_tol,
                f_shift,
                build_rows=False,
            )
            ex_tp_deact += s_tp
            ex_fp_deact += s_fp
            ex_fn_deact += s_fn
            ex_delays_deact.extend(s_del)

    ef1_tensors = _build_event_summary_tensors(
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
    ef1_tensors.update(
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

    scalars: dict[str, Any] = {
        k: float(v.item()) for k, v in ef1_tensors.items()
    }
    scalars["MAE"] = float(mae_sum / prepared.total_frames)
    scalars["MSE"] = float(mse_sum / prepared.total_frames)
    scalars["Accuracy"] = float(correct_sum / prepared.total_frames)
    scalars.update(compute_classification_metrics_from_cm(cm))

    dir_gt = tp_act + fn_act + tp_deact + fn_deact
    if dir_gt > 0:
        scalars["fp_to_gt_ratio"] = float((fp_act + fp_deact) / dir_gt)
    ex_gt = ex_tp_act + ex_fn_act + ex_tp_deact + ex_fn_deact
    if ex_gt > 0:
        scalars["exact_fp_to_gt_ratio"] = float((ex_fp_act + ex_fp_deact) / ex_gt)
    return scalars


def evaluate_postprocessor_on_dataset_streams(
    dataset_streams: dict[str, Iterable[dict[str, Any]]],
    postprocessor: BasePostProcessor,
    transform: STFTtransform,
    dataset_max_sources: dict[str, int] | None = None,
    model_is_causal: bool = False,
    event_f1_kwargs: dict[str, Any] | None = None,
    event_eval_causal_mode: str = "auto",
    compute_ap: bool = True,
    ap_device: str | torch.device = "cpu",
    include_details: bool = True,
) -> dict[str, Any]:
    """Evaluates a configured post-processor over one or more recording streams.

    Consumes uniform per-recording dictionaries produced either by
    :meth:`FrameOutputBuffer.iter_recordings` (live evaluation) or
    :func:`iter_recording_frame_outputs` (offline ``.npz`` archive), computing
    threshold-free ``AveragePrecision`` on ``soft_logits`` and frame/event/confusion
    metrics on ``decision_logits``.

    Args:
        dataset_streams (dict[str, Iterable[dict[str, Any]]]): Mapping from dataset name
            to recording dict iterable (each dict containing ``recording_id``, ``logits``,
            ``targets``, ``num_mics``).
        postprocessor (BasePostProcessor): Instantiated post-processor or cascade.
        transform (STFTtransform): STFT configuration transform.
        dataset_max_sources (dict[str, int] | None, optional): Per-dataset ``max_sources``.
            If ``None``, inferred dynamically from logits shape.
        model_is_causal (bool, optional): Causality flag of the underlying neural model.
            Defaults to ``False``.
        event_f1_kwargs (dict[str, Any] | None, optional): Tolerance configuration matching
            ``configs/model/osc.yaml``. Defaults to ``None``.
        event_eval_causal_mode (str, optional): Window mode for ``TolerantEventF1``:
            ``"auto"`` uses ``model_is_causal and postprocessor.is_causal``, ``"model"``
            uses ``model_is_causal``, ``"causal"`` forces asymmetric, ``"non_causal"``
            forces symmetric. Defaults to ``"auto"``.
        compute_ap (bool, optional): Compute threshold-free ``AveragePrecision``. Set
            ``False`` solely during fast tuning loops where ``AP`` is invariant.
            Defaults to ``True``.
        ap_device (str | torch.device, optional): Torch device used for corpus-level
            ``AveragePrecision`` sorting (e.g., ``"cpu"`` or ``"cuda:0"``).
            Defaults to ``"cpu"``.
        include_details (bool, optional): Materialize per-event DataFrames and
            ``num_mics`` stratifications. Defaults to ``True``.

    Returns:
        dict[str, Any]: Dictionary containing DataFrames (``summary_df``,
            ``num_mics_df``, ``per_recording_df``, ``events_df``, ``exact_events_df``,
            ``per_dataset_events_dfs``, ``per_dataset_exact_events_dfs``),
            ``confusion_matrices``, ``summary_scalars``, and ``causality``.
    """
    if not dataset_streams:
        raise ValueError("dataset_streams cannot be empty.")

    ef1_cfg = dict(event_f1_kwargs or {})
    ef1_cfg["compute_exact_step_metrics"] = True
    eff_causal = _resolve_event_eval_causal_flag(
        model_is_causal=model_is_causal,
        postprocessor=postprocessor,
        event_eval_causal_mode=event_eval_causal_mode,
    )
    multi_ds = len(dataset_streams) > 1
    ds_max_map = dict(dataset_max_sources or {})

    def _new_ap(ms: int) -> AveragePrecision:
        return AveragePrecision(max_sources=ms, compute_device=ap_device)

    def _new_ef1() -> TolerantEventF1:
        cfg_copy = dict(ef1_cfg)
        # Allow causal_mode="auto" in cfg to obey resolved eff_causal seamlessly
        return TolerantEventF1(
            transform=transform,
            tolerance_time=float(cfg_copy.get("tolerance_time", 1.0)),
            past_tolerance_time=float(cfg_copy.get("past_tolerance_time", 0.0)),
            future_tolerance_time=cfg_copy.get("future_tolerance_time", None),
            causal_mode=cfg_copy.get("causal_mode", "auto"),
            estimator_causal=eff_causal,
            compute_exact_step_metrics=True,
            store_event_rows=include_details,
        )

    all_preds: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    per_rec_rows: list[dict[str, Any]] = []
    per_ds_results: dict[str, dict[str, Any]] = {}
    per_ds_cms: dict[str, np.ndarray] = {}
    per_ds_events_dfs: dict[str, pd.DataFrame] = {}
    per_ds_exact_events_dfs: dict[str, pd.DataFrame] = {}

    pooled_ap: AveragePrecision | None = None
    pooled_ef1: TolerantEventF1 | None = _new_ef1() if multi_ds else None
    pooled_loss_sum = 0.0
    pooled_mae_sum = 0.0
    pooled_mse_sum = 0.0
    pooled_correct_sum = 0.0
    pooled_frames = 0
    pooled_max_sources = 4

    for ds_idx, (ds_name, rec_iter) in enumerate(dataset_streams.items()):
        ds_preds: list[np.ndarray] = []
        ds_targets: list[np.ndarray] = []
        ds_ap: AveragePrecision | None = None
        ds_ef1: TolerantEventF1 = _new_ef1()
        ds_loss_sum = 0.0
        ds_mae_sum = 0.0
        ds_mse_sum = 0.0
        ds_correct_sum = 0.0
        ds_frames = 0
        inferred_ms = ds_max_map.get(ds_name)

        # Track per-num_mics and optional per-reverb_condition accumulators directly
        nm_stats: dict[int, dict[str, Any]] = {}
        rev_stats: dict[str, dict[str, Any]] = {}

        for rec in rec_iter:
            rec_id = str(rec["recording_id"])
            raw_logits_np = np.asarray(rec["logits"], dtype=np.float32)
            targets_raw = rec.get("targets")
            if targets_raw is None or raw_logits_np.size == 0:
                continue
            if inferred_ms is None:
                inferred_ms = max(1, int(raw_logits_np.shape[1]) - 1)

            if compute_ap and ds_ap is None:
                ds_ap = _new_ap(inferred_ms)
            if compute_ap and multi_ds and pooled_ap is None:
                pooled_ap = _new_ap(max(inferred_ms, pooled_max_sources))
            pooled_max_sources = max(pooled_max_sources, inferred_ms)

            logits_t = torch.from_numpy(raw_logits_np)
            pp_out = postprocessor.process_recording(logits_t)

            targets_np = np.asarray(targets_raw, dtype=np.int64).reshape(-1)
            n_frames = min(int(pp_out.counts.numel()), int(targets_np.size))
            if n_frames <= 0:
                continue

            soft_slice = pp_out.soft_logits[:n_frames]
            dec_slice = pp_out.decision_logits[:n_frames]
            pred_np = pp_out.counts[:n_frames].detach().cpu().numpy().astype(np.int64)
            tgt_np = targets_np[:n_frames]
            tgt_t = torch.from_numpy(tgt_np).long()
            num_mics_val = int(rec.get("num_mics", -1))
            raw_mi = rec.get("mic_indices")
            mic_indices_val: list[int] | None = (
                [int(x) for x in raw_mi]
                if isinstance(raw_mi, (list, tuple)) and len(raw_mi) > 0
                else None
            )
            raw_ma = rec.get("microphone_array", "")
            mic_array_val = str(raw_ma).strip() if raw_ma is not None else ""
            if mic_array_val.lower() in {"none", "nan"}:
                mic_array_val = ""
            raw_rev = rec.get("reverb_condition", "")
            rev_cond_val = str(raw_rev).strip() if raw_rev is not None else ""
            if rev_cond_val.lower() in {"none", "nan"}:
                rev_cond_val = ""

            # Cross-entropy loss matching BaseLitModel (clamped to [0, C - 1])
            n_cls_logits = int(soft_slice.shape[1])
            tgt_clamped = tgt_t.clamp(min=0, max=max(0, n_cls_logits - 1))
            rec_ce = float(
                torch.nn.functional.cross_entropy(soft_slice, tgt_clamped).item()
            )

            diff = pred_np.astype(np.float64) - tgt_np.astype(np.float64)
            rec_abs_sum = float(np.sum(np.abs(diff)))
            rec_sq_sum = float(np.sum(np.square(diff)))
            rec_acc_sum = float(np.sum(pred_np == tgt_np))

            ds_loss_sum += rec_ce * n_frames
            ds_mae_sum += rec_abs_sum
            ds_mse_sum += rec_sq_sum
            ds_correct_sum += rec_acc_sum
            ds_frames += n_frames
            ds_preds.append(pred_np)
            ds_targets.append(tgt_np)

            pooled_loss_sum += rec_ce * n_frames
            pooled_mae_sum += rec_abs_sum
            pooled_mse_sum += rec_sq_sum
            pooled_correct_sum += rec_acc_sum
            pooled_frames += n_frames
            all_preds.append(pred_np)
            all_targets.append(tgt_np)

            rec_row: dict[str, Any] = {
                "dataset": ds_name,
                "recording_id": rec_id,
                "num_mics": num_mics_val if num_mics_val >= 0 else np.nan,
                "num_frames": n_frames,
                "MAE": rec_abs_sum / n_frames,
                "MSE": rec_sq_sum / n_frames,
                "Accuracy": rec_acc_sum / n_frames,
                "loss": rec_ce,
            }
            if rev_cond_val:
                rec_row["reverb_condition"] = rev_cond_val
            if mic_indices_val is not None:
                rec_row["mic_indices"] = mic_indices_val
            if mic_array_val:
                rec_row["microphone_array"] = mic_array_val
            per_rec_rows.append(rec_row)

            if num_mics_val >= 0:
                bucket = nm_stats.setdefault(
                    num_mics_val,
                    {
                        "rec_ids": set(),
                        "frames": 0,
                        "abs_sum": 0.0,
                        "sq_sum": 0.0,
                        "acc_sum": 0.0,
                    },
                )
                bucket["rec_ids"].add(rec_id)
                bucket["frames"] += n_frames
                bucket["abs_sum"] += rec_abs_sum
                bucket["sq_sum"] += rec_sq_sum
                bucket["acc_sum"] += rec_acc_sum

            if rev_cond_val:
                rev_bucket = rev_stats.setdefault(
                    rev_cond_val,
                    {
                        "rec_ids": set(),
                        "frames": 0,
                        "abs_sum": 0.0,
                        "sq_sum": 0.0,
                        "acc_sum": 0.0,
                    },
                )
                rev_bucket["rec_ids"].add(rec_id)
                rev_bucket["frames"] += n_frames
                rev_bucket["abs_sum"] += rec_abs_sum
                rev_bucket["sq_sum"] += rec_sq_sum
                rev_bucket["acc_sum"] += rec_acc_sum

            meta_item: dict[str, Any] = {
                "recording_id": [rec_id],
                "num_mics": [num_mics_val if num_mics_val >= 0 else None],
                "reverb_condition": [rev_cond_val if rev_cond_val else None],
                "dataset": [ds_name],
            }
            if compute_ap and ds_ap is not None:
                ds_ap.update([soft_slice], [tgt_t], meta_item, ds_idx)
            ds_ef1.update([dec_slice], [tgt_t], meta_item, ds_idx)
            if multi_ds:
                if compute_ap and pooled_ap is not None:
                    pooled_ap.update([soft_slice], [tgt_t], meta_item, ds_idx)
                assert pooled_ef1 is not None
                pooled_ef1.update([dec_slice], [tgt_t], meta_item, ds_idx)

        if ds_frames == 0:
            raise ValueError(f"Dataset '{ds_name}' yielded 0 valid evaluation frames.")

        ms_final = inferred_ms if inferred_ms is not None else 4
        ds_ap_dict = ds_ap.compute() if (compute_ap and ds_ap is not None) else {}
        ds_ef1_dict = ds_ef1.compute()
        ds_cm = _compute_cm_from_arrays(ds_preds, ds_targets, ms_final + 1)
        per_ds_cms[ds_name] = ds_cm

        ds_mae = ds_mae_sum / ds_frames
        ds_mse = ds_mse_sum / ds_frames
        ds_acc = ds_correct_sum / ds_frames
        ds_loss = ds_loss_sum / ds_frames

        ds_row = _metrics_dict_to_float_row(
            ds_name,
            ds_ap_dict,
            ds_ef1_dict,
            ds_mae,
            ds_mse,
            ds_acc,
            loss=ds_loss,
            cm=ds_cm,
        )
        ds_ev_df = ds_ef1.get_events_dataframe()
        ds_ex_ev_df = ds_ef1.get_exact_events_dataframe()
        if ds_ev_df is not None and not ds_ev_df.empty:
            if "dataset" not in ds_ev_df.columns:
                ds_ev_df.insert(0, "dataset", ds_name)
            per_ds_events_dfs[ds_name] = ds_ev_df
        if ds_ex_ev_df is not None and not ds_ex_ev_df.empty:
            if "dataset" not in ds_ex_ev_df.columns:
                ds_ex_ev_df.insert(0, "dataset", ds_name)
            per_ds_exact_events_dfs[ds_name] = ds_ex_ev_df

        ds_ap_by_nm = (
            ds_ap.compute_by_num_mics()
            if (include_details and compute_ap and ds_ap is not None)
            else {}
        )
        ds_ef1_by_nm = ds_ef1.compute_by_num_mics() if include_details else {}
        ds_ap_by_rev = (
            ds_ap.compute_by_reverb_condition()
            if (include_details and compute_ap and ds_ap is not None)
            else {}
        )
        ds_ef1_by_rev = (
            ds_ef1.compute_by_reverb_condition() if include_details else {}
        )
        per_ds_results[ds_name] = {
            "summary_row": ds_row,
            "ap_dict": ds_ap_dict,
            "ef1_dict": ds_ef1_dict,
            "ef1_fp_gt": ds_ef1.get_fp_to_gt_ratios(),
            "cm": ds_cm,
            "nm_stats": nm_stats,
            "ap_by_nm": ds_ap_by_nm,
            "ef1_by_nm": ds_ef1_by_nm,
            "rev_stats": rev_stats,
            "ap_by_rev": ds_ap_by_rev,
            "ef1_by_rev": ds_ef1_by_rev,
        }

    # Build summary_df matching SaveTestResultsCallback layout
    summary_rows: list[dict[str, Any]] = [
        per_ds_results[ds_name]["summary_row"] for ds_name in dataset_streams
    ]
    if multi_ds:
        assert pooled_ef1 is not None
        combined_cm = _compute_cm_from_arrays(
            all_preds, all_targets, pooled_max_sources + 1
        )
        pooled_ap_dict = pooled_ap.compute() if (compute_ap and pooled_ap is not None) else {}
        pooled_ef1_dict = pooled_ef1.compute()
        pooled_row = _metrics_dict_to_float_row(
            "overall_pooled",
            pooled_ap_dict,
            pooled_ef1_dict,
            pooled_mae_sum / pooled_frames,
            pooled_mse_sum / pooled_frames,
            pooled_correct_sum / pooled_frames,
            loss=pooled_loss_sum / pooled_frames,
            cm=combined_cm,
        )
        summary_rows.append(pooled_row)

        numeric_keys = [
            k for k in pooled_row.keys() if k != "dataset" and isinstance(pooled_row[k], float)
        ]
        macro_row: dict[str, Any] = {"dataset": "overall_macro"}
        for k in numeric_keys:
            vals = [
                per_ds_results[ds_name]["summary_row"][k]
                for ds_name in dataset_streams
                if k in per_ds_results[ds_name]["summary_row"]
            ]
            if vals:
                macro_row[k] = float(np.mean(vals))
        summary_rows.append(macro_row)

        combined_events_df = pooled_ef1.get_events_dataframe()
        combined_exact_events_df = pooled_ef1.get_exact_events_dataframe()
        direct_dir_fp_gt, direct_ex_fp_gt = pooled_ef1.get_fp_to_gt_ratios()
    else:
        only_ds = next(iter(dataset_streams))
        pooled_row = dict(per_ds_results[only_ds]["summary_row"])
        pooled_row["dataset"] = "overall_pooled"
        summary_rows.append(pooled_row)
        combined_cm = per_ds_results[only_ds]["cm"]
        combined_events_df = per_ds_events_dfs.get(only_ds)
        combined_exact_events_df = per_ds_exact_events_dfs.get(only_ds)
        direct_dir_fp_gt, direct_ex_fp_gt = per_ds_results[only_ds]["ef1_fp_gt"]

    summary_df = pd.DataFrame(summary_rows)

    # Build num_mics_df matching SaveTestResultsCallback
    nm_rows: list[dict[str, Any]] = []
    for ds_name, ds_res in per_ds_results.items():
        nm_keys = sorted(
            set(ds_res["nm_stats"].keys())
            | set(ds_res["ap_by_nm"].keys())
            | set(ds_res["ef1_by_nm"].keys())
        )
        for nm in nm_keys:
            row_nm: dict[str, Any] = {"dataset": ds_name, "num_mics": int(nm)}
            st = ds_res["nm_stats"].get(nm)
            if st is not None and st["frames"] > 0:
                row_nm["num_recordings"] = len(st["rec_ids"])
                row_nm["num_frames"] = int(st["frames"])
                row_nm["Accuracy"] = st["acc_sum"] / st["frames"]
                row_nm["MAE"] = st["abs_sum"] / st["frames"]
                row_nm["MSE"] = st["sq_sum"] / st["frames"]
            if nm in ds_res["ap_by_nm"]:
                row_nm.update(ds_res["ap_by_nm"][nm])
            if nm in ds_res["ef1_by_nm"]:
                row_nm.update(ds_res["ef1_by_nm"][nm])
            nm_rows.append(row_nm)
    num_mics_df = pd.DataFrame(nm_rows)

    rev_rows: list[dict[str, Any]] = []
    rev_order = {"low": 0, "medium": 1, "high": 2}
    for ds_name, ds_res in per_ds_results.items():
        rev_keys = sorted(
            set(ds_res["rev_stats"].keys())
            | set(ds_res["ap_by_rev"].keys())
            | set(ds_res["ef1_by_rev"].keys()),
            key=lambda x: (rev_order.get(x, 99), x),
        )
        if len(rev_keys) <= 1:
            continue
        for rev in rev_keys:
            row_rev: dict[str, Any] = {"dataset": ds_name, "reverb_condition": rev}
            st = ds_res["rev_stats"].get(rev)
            if st is not None and st["frames"] > 0:
                row_rev["num_recordings"] = len(st["rec_ids"])
                row_rev["num_frames"] = int(st["frames"])
                row_rev["Accuracy"] = st["acc_sum"] / st["frames"]
                row_rev["MAE"] = st["abs_sum"] / st["frames"]
                row_rev["MSE"] = st["sq_sum"] / st["frames"]
            if rev in ds_res["ap_by_rev"]:
                row_rev.update(ds_res["ap_by_rev"][rev])
            if rev in ds_res["ef1_by_rev"]:
                row_rev.update(ds_res["ef1_by_rev"][rev])
            rev_rows.append(row_rev)
    reverb_cond_df = pd.DataFrame(rev_rows)
    per_recording_df = pd.DataFrame(per_rec_rows)

    # Compute summary scalar bundle (including Balanced Accuracy & FP/GT chattering)
    pooled_scalars: dict[str, Any] = {
        k: v for k, v in pooled_row.items() if k != "dataset"
    }
    bacc = _extract_balanced_accuracy(combined_cm)
    if bacc is not None:
        pooled_scalars["Balanced_Accuracy"] = bacc
    dir_fp_gt = (
        _compute_fp_gt_ratios(combined_events_df)
        if combined_events_df is not None
        else direct_dir_fp_gt
    )
    if dir_fp_gt is not None:
        pooled_scalars["fp_to_gt_ratio"] = dir_fp_gt
    ex_fp_gt = (
        _compute_fp_gt_ratios(combined_exact_events_df)
        if combined_exact_events_df is not None
        else direct_ex_fp_gt
    )
    if ex_fp_gt is not None:
        pooled_scalars["exact_fp_to_gt_ratio"] = ex_fp_gt

    return {
        "summary_df": summary_df,
        "num_mics_df": num_mics_df,
        "reverb_cond_df": reverb_cond_df,
        "per_recording_df": per_recording_df,
        "events_df": combined_events_df,
        "exact_events_df": combined_exact_events_df,
        "per_dataset_events_dfs": per_ds_events_dfs if multi_ds else {},
        "per_dataset_exact_events_dfs": per_ds_exact_events_dfs if multi_ds else {},
        "confusion_matrices": {
            "combined": combined_cm,
            **(per_ds_cms if multi_ds else {}),
        },
        "summary_scalars": pooled_scalars,
        "event_eval_causal_used": eff_causal,
    }


def _write_confusion_matrix_files(
    cm: np.ndarray,
    results_dir: Path,
    prefix: str,
) -> None:
    """Writes ``.npy`` and ``.csv`` confusion matrix files matching ``save_results.py``."""
    npy_path = results_dir / f"{prefix}.npy"
    csv_path = results_dir / f"{prefix}.csv"
    np.save(npy_path, cm.astype(np.int64))
    n_cls = int(cm.shape[0])
    row_labels = [f"true_{idx}" for idx in range(n_cls)]
    col_labels = [f"pred_{idx}" for idx in range(n_cls)]
    pd.DataFrame(cm.astype(np.int64), index=row_labels, columns=col_labels).to_csv(
        csv_path
    )


def save_postprocessed_split_outputs(
    eval_bundle: dict[str, Any],
    postprocessor: BasePostProcessor,
    postprocessed_root: Path,
    split: str,
    model_is_causal: bool,
    model_lookahead_s: float | None = None,
    model_end_to_end_latency_s: float | None = None,
    raw_summary_csv: Path | None = None,
    raw_cm_npy: Path | None = None,
    tuning_grid_df: pd.DataFrame | None = None,
    overwrite: bool = True,
) -> Path:
    """Persists post-processed metrics and configs under ``<postprocessed_root>/<tag>/``.

    Never modifies raw ``<split>/results/`` or ``<split>/predictions/`` files.

    Args:
        eval_bundle (dict[str, Any]): Output of :func:`evaluate_postprocessor_on_dataset_streams`.
        postprocessor (BasePostProcessor): Evaluated post-processor instance.
        postprocessed_root (Path): Root ``<run_dir>/<split>/postprocessed`` directory.
        split (str): Evaluation split identifier (``"val"`` or ``"test"``).
        model_is_causal (bool): Causality flag of underlying estimator.
        model_lookahead_s (float | None, optional): Model future look-ahead in seconds.
        model_end_to_end_latency_s (float | None, optional): Model worst-case end-to-end
            sample-to-label latency in seconds.
        raw_summary_csv (Path | None, optional): Optional path to raw ``<split>_metrics_summary.csv``
            for computing ``delta_vs_raw`` in ``postprocessor_summary.json``.
        raw_cm_npy (Path | None, optional): Optional raw ``<split>_confusion_matrix.npy`` path
            to also compute Balanced Accuracy deltas.
        tuning_grid_df (pd.DataFrame | None, optional): Optional validation grid-search table
            written as ``val_tuning_grid.csv``.
        overwrite (bool, optional): Overwrite existing outputs in ``<tag>/``. Defaults to ``True``.

    Returns:
        Path: Target post-processor directory ``<postprocessed_root>/<tag>``.
    """
    tag = postprocessor.resolved_tag
    target_dir = postprocessed_root / tag
    results_dir = target_dir / "results"
    summary_json_path = target_dir / "postprocessor_summary.json"
    summary_csv_path = results_dir / f"{split}_metrics_summary.csv"

    if not overwrite and summary_json_path.is_file() and summary_csv_path.is_file():
        log.info(f"[{split}] Post-processed outputs already exist at {target_dir}; skipping.")
        return target_dir

    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Config YAML
    cfg_payload = _to_json_safe(postprocessor.get_config())
    (target_dir / "postprocessor_config.yaml").write_text(
        yaml.safe_dump(cfg_payload, sort_keys=False),
        encoding="utf-8",
    )

    # 2. Optional validation tuning table
    if tuning_grid_df is not None and not tuning_grid_df.empty:
        tuning_grid_df.to_csv(target_dir / "val_tuning_grid.csv", index=False)

    # 3. Result CSVs and Confusion Matrices matching `<split>/results/` 1:1
    eval_bundle["summary_df"].to_csv(summary_csv_path, index=False)

    nm_df: pd.DataFrame = eval_bundle["num_mics_df"]
    if nm_df is not None and not nm_df.empty:
        nm_df.to_csv(results_dir / f"{split}_metrics_by_num_mics.csv", index=False)

    rev_df: pd.DataFrame | None = eval_bundle.get("reverb_cond_df")
    if rev_df is not None and not rev_df.empty:
        rev_df.to_csv(
            results_dir / f"{split}_metrics_by_reverb_condition.csv", index=False
        )

    per_rec_df: pd.DataFrame = eval_bundle["per_recording_df"]
    if per_rec_df is not None and not per_rec_df.empty:
        per_rec_df.to_csv(results_dir / f"{split}_metrics.csv", index=False)

    ev_df: pd.DataFrame | None = eval_bundle.get("events_df")
    if ev_df is not None and not ev_df.empty:
        ev_df.to_csv(results_dir / f"{split}_events.csv", index=False)

    ex_ev_df: pd.DataFrame | None = eval_bundle.get("exact_events_df")
    if ex_ev_df is not None and not ex_ev_df.empty:
        ex_ev_df.to_csv(results_dir / f"{split}_events_exact.csv", index=False)

    for ds_name, ds_ev_df in eval_bundle.get("per_dataset_events_dfs", {}).items():
        if ds_ev_df is not None and not ds_ev_df.empty:
            ds_ev_df.to_csv(results_dir / f"{split}_events_{ds_name}.csv", index=False)

    for ds_name, ds_ex_df in eval_bundle.get("per_dataset_exact_events_dfs", {}).items():
        if ds_ex_df is not None and not ds_ex_df.empty:
            ds_ex_df.to_csv(
                results_dir / f"{split}_events_exact_{ds_name}.csv", index=False
            )

    cms: dict[str, np.ndarray] = eval_bundle.get("confusion_matrices", {})
    if "combined" in cms:
        _write_confusion_matrix_files(cms["combined"], results_dir, f"{split}_confusion_matrix")
    for ds_name, ds_cm in cms.items():
        if ds_name != "combined":
            _write_confusion_matrix_files(
                ds_cm, results_dir, f"{split}_confusion_matrix_{ds_name}"
            )

    # 4. Combined causality & latency accounting + delta vs raw
    pp_is_causal = bool(postprocessor.is_causal)
    pp_la_s = postprocessor.lookahead_s
    combined_is_causal = bool(model_is_causal and pp_is_causal)
    if model_lookahead_s is not None and pp_la_s is not None:
        combined_la_s: float | None = float(model_lookahead_s) + float(pp_la_s)
    elif pp_la_s is not None and model_is_causal:
        combined_la_s = float(pp_la_s)
    else:
        combined_la_s = None

    if model_end_to_end_latency_s is not None and pp_la_s is not None:
        combined_e2e_s: float | None = float(model_end_to_end_latency_s) + float(pp_la_s)
    else:
        combined_e2e_s = None

    deltas: dict[str, float] = {}
    pp_scalars: dict[str, Any] = dict(eval_bundle.get("summary_scalars", {}))
    if raw_summary_csv is not None and raw_summary_csv.is_file():
        try:
            raw_df = pd.read_csv(raw_summary_csv)
            raw_pooled = (
                raw_df[raw_df["dataset"] == "overall_pooled"]
                if "dataset" in raw_df.columns
                else raw_df
            )
            if raw_pooled.empty:
                raw_pooled = raw_df
            raw_row = raw_pooled.iloc[0].to_dict()
            if raw_cm_npy is not None and raw_cm_npy.is_file():
                raw_bacc = _extract_balanced_accuracy(np.load(raw_cm_npy))
                if raw_bacc is not None:
                    raw_row["Balanced_Accuracy"] = raw_bacc
            for key, pp_val in pp_scalars.items():
                if isinstance(pp_val, (int, float)) and key in raw_row and pd.notna(raw_row[key]):
                    raw_f = float(raw_row[key])
                    if np.isfinite(raw_f) and np.isfinite(float(pp_val)):
                        deltas[key] = float(pp_val) - raw_f
        except Exception as exc:
            log.warning(f"Could not compute delta_vs_raw from {raw_summary_csv}: {exc}")

    summary_payload = _to_json_safe(
        {
            "split": split,
            "tag": tag,
            "event_eval_causal_used": eval_bundle.get("event_eval_causal_used"),
            "causality": {
                "model_is_causal": model_is_causal,
                "postprocessor_is_causal": pp_is_causal,
                "combined_is_causal": combined_is_causal,
                "model_lookahead_s": model_lookahead_s,
                "postprocessor_lookahead_frames": postprocessor.lookahead_frames,
                "postprocessor_lookahead_s": pp_la_s,
                "combined_lookahead_s": combined_la_s,
                "model_end_to_end_latency_s": model_end_to_end_latency_s,
                "combined_end_to_end_latency_s": combined_e2e_s,
            },
            "metrics_overall_pooled": pp_scalars,
            "delta_vs_raw": deltas,
            "postprocessor_config": cfg_payload,
        }
    )
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    log.info(f"[{split}] Saved post-processed ({tag}) metrics and config to {target_dir}")
    return target_dir
