"""Callback for saving aggregated validation/test metrics and stitched frame outputs."""

import json
import logging
import math
import os
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.trainer.states import TrainerFn
from torchmetrics import MetricCollection

from muse_toolbox.callbacks.profile_utils import (
    log_summary_dict,
    sync_combined_end_to_end_latency,
)
from muse_toolbox.metrics.base_metric import BaseMetric
from muse_toolbox.models.base_model import BaseLitModel
from muse_toolbox.models.source_counting.postprocessors import BasePostProcessor
from muse_toolbox.models.source_counting.postprocessors.runner import (
    evaluate_postprocessor_on_dataset_streams,
    save_postprocessed_split_outputs,
)
from muse_toolbox.utils.dsp import STFTtransform
from muse_toolbox.utils.frame_outputs import FrameOutputBuffer

log = logging.getLogger(__name__)


def save_system_profile(
    trainer: Trainer,
    pl_module: LightningModule,
    out_dir: str,
    overwrite: bool = True,
) -> None:
    """Saves complexity, causality, and algorithmic latency metrics to JSON and CSV.

    Writes ``system_profile.json`` and a 1-row flat ``system_profile.csv`` inside
    ``out_dir``, and refreshes logger summary keys (such as training peak VRAM
    and combined end-to-end latency).

    Args:
        trainer (Trainer): Active PyTorch Lightning trainer.
        pl_module (LightningModule): Active PyTorch Lightning module.
        out_dir (str): Destination directory (e.g., ``<output_dir>/test/results``).
        overwrite (bool, optional): Whether to overwrite existing profile files.
            Defaults to ``True``.
    """
    comp = getattr(pl_module, "complexity_metrics", None)
    caus = getattr(pl_module, "causality_metrics", None)
    comp_dict = dict(comp) if isinstance(comp, dict) and comp else None
    caus_dict = dict(caus) if isinstance(caus, dict) and caus else None

    if comp_dict is None and caus_dict is None:
        return

    sync_combined_end_to_end_latency(pl_module)
    if isinstance(getattr(pl_module, "complexity_metrics", None), dict):
        comp_dict = dict(getattr(pl_module, "complexity_metrics"))
        log_summary_dict(trainer, "complexity", comp_dict)
    if isinstance(getattr(pl_module, "causality_metrics", None), dict):
        caus_dict = dict(getattr(pl_module, "causality_metrics"))
        log_summary_dict(trainer, "causality", caus_dict)

    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "system_profile.json")
    csv_path = os.path.join(out_dir, "system_profile.csv")
    if not overwrite and os.path.exists(json_path) and os.path.exists(csv_path):
        return

    model_name = str(getattr(pl_module, "model_name", pl_module.__class__.__name__))

    payload: dict[str, Any] = {
        "model_name": model_name,
        "complexity": comp_dict or {},
        "causality_and_latency": caus_dict or {},
    }
    if overwrite or not os.path.exists(json_path):
        with open(json_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)

    flat_row: dict[str, Any] = {"model_name": model_name}
    if caus_dict:
        for key, val in caus_dict.items():
            if isinstance(val, (bool, int, float, str)):
                flat_row[key] = val
    if comp_dict:
        for key, val in comp_dict.items():
            if isinstance(val, (bool, int, float, str)):
                flat_row[key] = val

    if overwrite or not os.path.exists(csv_path):
        pd.DataFrame([flat_row]).to_csv(csv_path, index=False)
    log.info(f"Saved system profile to {json_path} and {csv_path}")


def _extract_collection_dataframe(
    collection: MetricCollection, dataset_name: str | None = None
) -> pd.DataFrame | None:
    """Extracts and merges per-scenario DataFrames from all metrics in a collection.

    Args:
        collection (MetricCollection): Metric collection to extract DataFrames from.
        dataset_name (str | None, optional): Optional dataset identifier added as
            the leading ``"dataset"`` column.

    Returns:
        pd.DataFrame | None: Combined per-scenario DataFrame, or ``None`` if empty.
    """
    dataframes: list[pd.DataFrame] = []
    for metric in collection.values():
        if isinstance(metric, BaseMetric):
            df = metric.get_dataframe()
            if df is not None and not df.empty:
                dataframes.append(df.reset_index())

    if not dataframes:
        return None

    combined_df = pd.concat(dataframes, axis=1)
    combined_df = combined_df.loc[:, ~combined_df.columns.duplicated()].copy()
    if dataset_name is not None and "dataset" not in combined_df.columns:
        combined_df.insert(0, "dataset", dataset_name)
    return combined_df


def _extract_collection_events_dataframe(
    collection: MetricCollection,
    dataset_name: str | None = None,
    method_name: str = "get_events_dataframe",
) -> pd.DataFrame | None:
    """Extracts event-level and detection-delay DataFrames from metrics supporting them.

    Args:
        collection (MetricCollection): Metric collection to inspect.
        dataset_name (str | None, optional): Optional dataset identifier added as
            the leading ``"dataset"`` column.
        method_name (str, optional): Metric extraction method name
            (``"get_events_dataframe"`` or ``"get_exact_events_dataframe"``).
            Defaults to ``"get_events_dataframe"``.

    Returns:
        pd.DataFrame | None: Event-level DataFrame, or ``None`` if no events exist.
    """
    event_dfs: list[pd.DataFrame] = []
    for metric in collection.values():
        fn = getattr(metric, method_name, None)
        if callable(fn):
            df = fn()
            if df is not None and not df.empty:
                event_dfs.append(df.reset_index(drop=True))

    if not event_dfs:
        return None

    combined = pd.concat(event_dfs, axis=0, ignore_index=True)
    if dataset_name is not None and "dataset" not in combined.columns:
        combined.insert(0, "dataset", dataset_name)
    return combined


def _build_collection_num_mics_rows(
    collection: MetricCollection,
    ds_df: pd.DataFrame | None,
    dataset_name: str,
) -> list[dict[str, Any]]:
    """Computes per-``num_mics`` stratified metric summary rows for one dataset collection.

    Args:
        collection (MetricCollection): Evaluated metrics for one dataset.
        ds_df (pd.DataFrame | None): Per-chunk DataFrame containing ``num_mics`` and
            ``num_frames`` alongside frame metrics (Accuracy, MAE, MSE).
        dataset_name (str): Dataset label for the ``dataset`` column.

    Returns:
        list[dict[str, Any]]: Sorted summary rows keyed by ``(dataset, num_mics)``.
    """
    ap_by_nm: dict[int, dict[str, float]] = {}
    ef1_by_nm: dict[int, dict[str, float]] = {}
    for metric in collection.values():
        if hasattr(metric, "compute_by_num_mics"):
            res = metric.compute_by_num_mics()
            if isinstance(res, dict):
                if any("AP_" in k or k == "mAP" for v in res.values() for k in v):
                    ap_by_nm.update(res)
                if any("F1score_" in k for v in res.values() for k in v):
                    ef1_by_nm.update(res)

    df_by_nm: dict[int, dict[str, Any]] = {}
    if ds_df is not None and not ds_df.empty and "num_mics" in ds_df.columns:
        valid_df = ds_df.dropna(subset=["num_mics"]).copy()
        if not valid_df.empty:
            valid_df["num_mics_int"] = valid_df["num_mics"].astype(int)
            for nm, group in valid_df.groupby("num_mics_int"):
                nm_int = int(nm)
                row_stats: dict[str, Any] = {}
                if "recording_id" in group.columns:
                    row_stats["num_recordings"] = int(
                        group["recording_id"].dropna().nunique()
                    )
                if "num_frames" in group.columns:
                    weights = group["num_frames"].fillna(0.0).astype(float)
                    total_frames = float(weights.sum())
                    row_stats["num_frames"] = int(total_frames)
                    for col in ("Accuracy", "MAE", "MSE"):
                        if col in group.columns:
                            vals = group[col].astype(float)
                            if total_frames > 0.0:
                                row_stats[col] = float(
                                    (vals * weights).sum() / total_frames
                                )
                            else:
                                row_stats[col] = float(vals.mean())
                else:
                    for col in ("Accuracy", "MAE", "MSE"):
                        if col in group.columns:
                            row_stats[col] = float(group[col].astype(float).mean())
                df_by_nm[nm_int] = row_stats

    all_m_values = sorted(
        set(ap_by_nm.keys()) | set(ef1_by_nm.keys()) | set(df_by_nm.keys())
    )
    rows: list[dict[str, Any]] = []
    for nm in all_m_values:
        row: dict[str, Any] = {"dataset": dataset_name, "num_mics": int(nm)}
        if nm in df_by_nm:
            row.update(df_by_nm[nm])
        if nm in ap_by_nm:
            row.update(ap_by_nm[nm])
        if nm in ef1_by_nm:
            row.update(ef1_by_nm[nm])
        rows.append(row)
    return rows


def _build_collection_reverb_condition_rows(
    collection: MetricCollection,
    ds_df: pd.DataFrame | None,
    dataset_name: str,
) -> list[dict[str, Any]]:
    """Computes per-``reverb_condition`` stratified summary rows when > 1 conditions exist.

    Args:
        collection (MetricCollection): Evaluated metrics for one dataset.
        ds_df (pd.DataFrame | None): Per-chunk DataFrame containing optional
            ``reverb_condition`` and ``num_frames`` columns.
        dataset_name (str): Dataset label for the ``dataset`` column.

    Returns:
        list[dict[str, Any]]: Sorted summary rows keyed by
            ``(dataset, reverb_condition)``, or empty list if ``<= 1`` conditions exist.
    """
    ap_by_rev: dict[str, dict[str, float]] = {}
    ef1_by_rev: dict[str, dict[str, float]] = {}
    for metric in collection.values():
        if hasattr(metric, "compute_by_reverb_condition"):
            res = metric.compute_by_reverb_condition()
            if isinstance(res, dict):
                if any("AP_" in k or k == "mAP" for v in res.values() for k in v):
                    ap_by_rev.update(res)
                if any("F1score_" in k for v in res.values() for k in v):
                    ef1_by_rev.update(res)

    df_by_rev: dict[str, dict[str, Any]] = {}
    if ds_df is not None and not ds_df.empty and "reverb_condition" in ds_df.columns:
        valid_df = ds_df.dropna(subset=["reverb_condition"]).copy()
        valid_df["reverb_cond_str"] = valid_df["reverb_condition"].astype(str).str.strip()
        valid_df = valid_df[
            ~valid_df["reverb_cond_str"].str.lower().isin({"", "none", "nan"})
        ]
        if not valid_df.empty:
            for rev, group in valid_df.groupby("reverb_cond_str"):
                rev_str = str(rev)
                row_stats: dict[str, Any] = {}
                if "recording_id" in group.columns:
                    row_stats["num_recordings"] = int(
                        group["recording_id"].dropna().nunique()
                    )
                if "num_frames" in group.columns:
                    weights = group["num_frames"].fillna(0.0).astype(float)
                    total_frames = float(weights.sum())
                    row_stats["num_frames"] = int(total_frames)
                    for col in ("Accuracy", "MAE", "MSE"):
                        if col in group.columns:
                            vals = group[col].astype(float)
                            if total_frames > 0.0:
                                row_stats[col] = float(
                                    (vals * weights).sum() / total_frames
                                )
                            else:
                                row_stats[col] = float(vals.mean())
                else:
                    for col in ("Accuracy", "MAE", "MSE"):
                        if col in group.columns:
                            row_stats[col] = float(group[col].astype(float).mean())
                df_by_rev[rev_str] = row_stats

    rev_order = {"low": 0, "medium": 1, "high": 2}
    all_rev_values = sorted(
        set(ap_by_rev.keys()) | set(ef1_by_rev.keys()) | set(df_by_rev.keys()),
        key=lambda x: (rev_order.get(x, 99), x),
    )
    if len(all_rev_values) <= 1:
        return []

    rows: list[dict[str, Any]] = []
    for rev in all_rev_values:
        row: dict[str, Any] = {"dataset": dataset_name, "reverb_condition": rev}
        if rev in df_by_rev:
            row.update(df_by_rev[rev])
        if rev in ap_by_rev:
            row.update(ap_by_rev[rev])
        if rev in ef1_by_rev:
            row.update(ef1_by_rev[rev])
        rows.append(row)
    return rows


def _write_single_confusion_matrix(
    cm_tensor: torch.Tensor,
    out_dir: str,
    prefix: str,
    overwrite: bool = True,
) -> None:
    """Writes a single confusion matrix tensor to ``.npy`` and ``.csv`` files.

    Args:
        cm_tensor (torch.Tensor): Square confusion matrix count tensor ``(C, C)``.
        out_dir (str): Destination directory.
        prefix (str): Output filename prefix (e.g., ``"test_confusion_matrix"``).
        overwrite (bool, optional): Whether to overwrite existing files.
            Defaults to ``True``.
    """
    npy_path = os.path.join(out_dir, f"{prefix}.npy")
    csv_path = os.path.join(out_dir, f"{prefix}.csv")
    if not overwrite and os.path.exists(npy_path) and os.path.exists(csv_path):
        return

    cm_np = cm_tensor.detach().cpu().numpy().astype(np.int64)
    n_classes = cm_np.shape[0]
    row_labels = [f"true_{idx}" for idx in range(n_classes)]
    col_labels = [f"pred_{idx}" for idx in range(n_classes)]

    if overwrite or not os.path.exists(npy_path):
        np.save(npy_path, cm_np)
    if overwrite or not os.path.exists(csv_path):
        pd.DataFrame(cm_np, index=row_labels, columns=col_labels).to_csv(csv_path)
    log.info(f"Saved confusion matrix counts to {npy_path} and {csv_path}")


def _save_confusion_matrices(
    out_dir: str,
    split_folder: str,
    model: BaseLitModel,
    overwrite: bool = True,
) -> None:
    """Persists raw integer confusion matrices from active metric collections.

    Saves combined ``<split_folder>_confusion_matrix.{npy,csv}`` and, when
    multiple test datasets are evaluated, per-dataset
    ``<split_folder>_confusion_matrix_<ds_name>.{npy,csv}``.

    Args:
        out_dir (str): Output directory for result artifacts.
        split_folder (str): Active evaluation split (e.g., ``"test"`` or ``"val"``).
        model (BaseLitModel): Model holding metric collections.
        overwrite (bool, optional): Whether to overwrite existing files.
            Defaults to ``True``.
    """
    os.makedirs(out_dir, exist_ok=True)
    combined_cm: torch.Tensor | None = None

    if split_folder == "test" and getattr(model, "test_metric_collections", None):
        per_ds_cms: list[tuple[str, torch.Tensor]] = []
        for ds_name, collection in model.test_metric_collections.items():
            for metric in collection.values():
                if hasattr(metric, "get_confusion_matrix"):
                    cm_val = metric.get_confusion_matrix()
                    if cm_val is not None:
                        per_ds_cms.append((ds_name, cm_val))
                        break

        if per_ds_cms:
            max_c = max(cm.shape[0] for _, cm in per_ds_cms)
            pooled = torch.zeros((max_c, max_c), dtype=torch.int64)
            for ds_name, cm in per_ds_cms:
                c = cm.shape[0]
                pooled[:c, :c] += cm
                if len(model.test_metric_collections) > 1:
                    _write_single_confusion_matrix(
                        cm,
                        out_dir,
                        f"{split_folder}_confusion_matrix_{ds_name}",
                        overwrite=overwrite,
                    )
            combined_cm = pooled

    if combined_cm is None and split_folder in getattr(model, "metric_collections", {}):
        for metric in model.metric_collections[split_folder].values():
            if hasattr(metric, "get_confusion_matrix"):
                combined_cm = metric.get_confusion_matrix()
                if combined_cm is not None:
                    break

    if combined_cm is not None:
        _write_single_confusion_matrix(
            combined_cm,
            out_dir,
            f"{split_folder}_confusion_matrix",
            overwrite=overwrite,
        )


def _metrics_dict_to_scalar_row(
    dataset_label: str, metrics_dict: dict[str, Any]
) -> dict[str, Any]:
    """Converts a computed metric dictionary into a scalar summary row.

    Args:
        dataset_label (str): Dataset name or aggregate label (e.g. ``"overall_pooled"``).
        metrics_dict (dict[str, Any]): Output dictionary from ``MetricCollection.compute()``.

    Returns:
        dict[str, Any]: Row dictionary suitable for ``pd.DataFrame``.
    """
    row: dict[str, Any] = {"dataset": dataset_label}
    for key, val in metrics_dict.items():
        if key == "added_meta":
            continue
        if isinstance(val, torch.Tensor):
            if val.numel() == 1:
                row[key] = float(val.detach().cpu().item())
        elif isinstance(val, (int, float)):
            row[key] = float(val)
    return row


def _resolve_eval_loss(
    trainer: Trainer, model: BaseLitModel, key: str
) -> float | None:
    """Resolves finite stitched evaluation loss for ``key`` from model or trainer.

    Args:
        trainer (Trainer): Active PyTorch Lightning trainer.
        model (BaseLitModel): Evaluated model instance.
        key (str): Stage or dataset loss prefix (``"val"``, ``"test"``, or
            ``"test/<ds_name>"``).

    Returns:
        float | None: Finite scalar loss, or ``None`` if unavailable.
    """
    get_loss_fn = getattr(model, "get_stitched_eval_loss", None)
    if callable(get_loss_fn):
        model_loss = get_loss_fn(key)
        if isinstance(model_loss, (int, float)) and math.isfinite(float(model_loss)):
            return float(model_loss)

    cb_metrics = getattr(trainer, "callback_metrics", None)
    if isinstance(cb_metrics, dict):
        metric_key = key if key.endswith("/loss") else f"{key}/loss"
        raw_val = cb_metrics.get(metric_key)
        if isinstance(raw_val, torch.Tensor) and raw_val.numel() == 1:
            fval = float(raw_val.detach().cpu().item())
            if math.isfinite(fval):
                return fval
        elif isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
            fval = float(raw_val)
            if math.isfinite(fval):
                return fval
    return None


def _write_df_csv(
    df: pd.DataFrame,
    csv_path: str,
    overwrite: bool,
    description: str,
) -> None:
    """Writes a DataFrame to ``csv_path`` respecting ``overwrite``.

    Args:
        df (pd.DataFrame): DataFrame to write.
        csv_path (str): Destination CSV path.
        overwrite (bool): If ``False`` and ``csv_path`` exists, skips writing.
        description (str): Human-readable description for logging.
    """
    if not overwrite and os.path.exists(csv_path):
        return
    df.to_csv(csv_path, index=False)
    log.info(f"Saved {description} to {csv_path}")


class SaveTestResultsCallback(Callback):
    """Persists validation/test metric CSVs, confusion matrices, and stitched frame logits."""

    def __init__(
        self,
        save_dir: str | None = None,
        run_dir: str | None = None,
        save_val_results: bool = True,
        save_val_predictions: bool = True,
        save_test_predictions: bool = True,
        predictions_dtype: str = "float16",
        compress_predictions: bool = True,
        overwrite_existing_results: bool = True,
        overwrite_existing_predictions: bool = True,
    ) -> None:
        """Initializes the callback.

        Args:
            save_dir (str | None, optional): Optional explicit directory for result
                CSVs (used primarily in unit tests). When ``None``, resolves
                ``<base_dir>/<split>/results``. Defaults to ``None``.
            run_dir (str | None, optional): Optional explicit run root overriding
                Hydra's runtime output directory (used when backfilling archived
                runs). Defaults to ``None``.
            save_val_results (bool, optional): Whether to write ``val/results/*``
                during standalone post-training ``trainer.validate()``. Defaults to
                ``True``.
            save_val_predictions (bool, optional): Whether to write stitched
                ``val/predictions/val_frame_outputs.npz`` during standalone
                post-training ``trainer.validate()``. Defaults to ``True``.
            save_test_predictions (bool, optional): Whether to write stitched
                ``test/predictions/test_frame_outputs*.npz`` during ``trainer.test()``.
                Defaults to ``True``.
            predictions_dtype (str, optional): Logit storage dtype (``"float16"`` or
                ``"float32"``). Defaults to ``"float16"``.
            compress_predictions (bool, optional): Whether to compress ``.npz`` frame
                archives. Defaults to ``True``.
            overwrite_existing_results (bool, optional): Whether to overwrite existing
                CSV/JSON/NPY files in ``<split>/results/``. Defaults to ``True``.
            overwrite_existing_predictions (bool, optional): Whether to overwrite
                existing ``.npz`` files in ``<split>/predictions/``. Defaults to
                ``True``.
        """
        super().__init__()
        self.save_dir = save_dir
        self.run_dir = run_dir
        self.save_val_results = bool(save_val_results)
        self.save_val_predictions = bool(save_val_predictions)
        self.save_test_predictions = bool(save_test_predictions)
        self.predictions_dtype = str(predictions_dtype)
        self.compress_predictions = bool(compress_predictions)
        self.overwrite_existing_results = bool(overwrite_existing_results)
        self.overwrite_existing_predictions = bool(overwrite_existing_predictions)

        self._val_frame_buffer: FrameOutputBuffer = FrameOutputBuffer(
            dtype=self.predictions_dtype
        )
        self._test_frame_buffers: dict[str, FrameOutputBuffer] = {}
        self._active_test_model: BaseLitModel | None = None

    def _resolve_base_dir(self, trainer: Trainer) -> str:
        """Resolves the root run directory from ``run_dir``, Hydra, or ``trainer``."""
        if self.run_dir is not None:
            return str(self.run_dir)
        try:
            from hydra.core.hydra_config import HydraConfig

            return str(HydraConfig.get().runtime.output_dir)
        except Exception:
            return str(trainer.default_root_dir)

    def _resolve_results_dir(self, trainer: Trainer, split_folder: str) -> str:
        """Resolves the results directory from ``save_dir``, Hydra, or trainer root."""
        if self.save_dir is not None:
            return str(self.save_dir)
        return os.path.join(self._resolve_base_dir(trainer), split_folder, "results")

    def _resolve_predictions_dir(self, trainer: Trainer, split_folder: str) -> str:
        """Resolves the predictions directory for ``split_folder``."""
        if self.save_dir is not None:
            p = Path(self.save_dir)
            if p.name == "results":
                return str(p.parent / "predictions")
            return os.path.join(str(p), split_folder, "predictions")
        return os.path.join(
            self._resolve_base_dir(trainer), split_folder, "predictions"
        )

    @staticmethod
    def _resolve_frame_shift_s(pl_module: LightningModule) -> float:
        """Extracts the STFT frame shift in seconds from ``pl_module.transform``."""
        tf = getattr(pl_module, "transform", None)
        if tf is not None:
            fs_attr = getattr(tf, "frame_shift", None)
            if isinstance(fs_attr, (int, float)) and fs_attr > 0:
                return float(fs_attr)
            hop = getattr(tf, "hop_length", None)
            sr = getattr(tf, "fs", None)
            if (
                isinstance(hop, (int, float))
                and isinstance(sr, (int, float))
                and sr > 0
            ):
                return float(hop) / float(sr)
        return 0.01

    @staticmethod
    def _get_enabled_postprocessor(
        pl_module: LightningModule,
    ) -> BasePostProcessor | None:
        """Returns active :class:`BasePostProcessor` attached to ``pl_module``, or ``None``."""
        pp = getattr(pl_module, "post_processor", None)
        if isinstance(pp, BasePostProcessor) and pp.is_enabled:
            return pp
        return None

    def _resolve_postprocessed_base_dir(
        self, trainer: Trainer, split_folder: str
    ) -> str:
        """Resolves ``<run_dir>/<split>/postprocessed`` cleanly matching ``results``."""
        if self.save_dir is not None:
            p = Path(self.save_dir)
            if p.name == "results":
                return str(p.parent / "postprocessed")
            return os.path.join(str(p), split_folder, "postprocessed")
        return os.path.join(
            self._resolve_base_dir(trainer), split_folder, "postprocessed"
        )

    @staticmethod
    def _resolve_transform_for_eval(pl_module: LightningModule) -> STFTtransform:
        """Returns model STFTtransform or falls back to standard 25ms/10ms 16kHz config."""
        tf = getattr(pl_module, "transform", None)
        if isinstance(tf, STFTtransform):
            return tf
        return STFTtransform(
            frame_length=0.025,
            frame_shift=0.010,
            sampling_frequency=16000,
            window_type="hann",
        )

    @staticmethod
    def _extract_event_f1_kwargs(
        metrics_cfg: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Extracts TolerantEventF1 tolerances from model metrics configuration."""
        tef = (metrics_cfg or {}).get("TolerantEventF1", {}) or {}
        return {
            "tolerance_time": float(tef.get("tolerance_time", 1.0)),
            "past_tolerance_time": float(tef.get("past_tolerance_time", 0.0)),
            "future_tolerance_time": (
                float(tef["future_tolerance_time"])
                if tef.get("future_tolerance_time") is not None
                else None
            ),
            "causal_mode": tef.get("causal_mode", "auto"),
            "compute_exact_step_metrics": True,
        }

    def _run_split_postprocessing(
        self,
        trainer: Trainer,
        model: BaseLitModel,
        pp: BasePostProcessor,
        split_folder: str,
        dataset_streams: dict[str, Any],
        dataset_max_sources: dict[str, int],
        results_dir: str,
        metrics_cfg: dict[str, Any] | None,
        fit_on_stream: bool = False,
    ) -> None:
        """Runs configured post-processor over buffered split recordings and writes results."""
        if fit_on_stream and pp.needs_val_fit:
            only_stream = next(iter(dataset_streams.values()))
            pp.fit_from_validation(list(only_stream))
            # Re-materialize iterator if a one-shot generator was passed (FrameOutputBuffer is already iterable)

        caus_prof = getattr(model, "causality_metrics", None) or {}
        model_is_causal = bool(
            getattr(getattr(model, "source_count_estimator", None), "causal", False)
        )
        model_la_s = (
            float(caus_prof["lookahead_s"])
            if isinstance(caus_prof, dict) and caus_prof.get("lookahead_s") is not None
            else (0.0 if model_is_causal else None)
        )
        model_e2e_s = (
            float(caus_prof["end_to_end_latency_s"])
            if isinstance(caus_prof, dict)
            and caus_prof.get("end_to_end_latency_s") is not None
            else (
                float(caus_prof["combined_end_to_end_latency_s"])
                if isinstance(caus_prof, dict)
                and caus_prof.get("combined_end_to_end_latency_s") is not None
                else None
            )
        )

        eval_bundle = evaluate_postprocessor_on_dataset_streams(
            dataset_streams=dataset_streams,
            postprocessor=pp,
            transform=self._resolve_transform_for_eval(model),
            dataset_max_sources=dataset_max_sources,
            model_is_causal=model_is_causal,
            event_f1_kwargs=self._extract_event_f1_kwargs(metrics_cfg),
            event_eval_causal_mode="auto",
            compute_ap=True,
        )
        pp_root = Path(self._resolve_postprocessed_base_dir(trainer, split_folder))
        res_path = Path(results_dir)
        save_postprocessed_split_outputs(
            eval_bundle=eval_bundle,
            postprocessor=pp,
            postprocessed_root=pp_root,
            split=split_folder,
            model_is_causal=model_is_causal,
            model_lookahead_s=model_la_s,
            model_end_to_end_latency_s=model_e2e_s,
            raw_summary_csv=res_path / f"{split_folder}_metrics_summary.csv",
            raw_cm_npy=res_path / f"{split_folder}_confusion_matrix.npy",
            overwrite=self.overwrite_existing_results,
        )
        log_scalars = {
            k: v
            for k, v in eval_bundle.get("summary_scalars", {}).items()
            if isinstance(v, (int, float))
        }
        if log_scalars:
            log_summary_dict(
                trainer, f"{split_folder}_pp/{pp.resolved_tag}", log_scalars
            )

    @staticmethod
    def _is_standalone_validation(trainer: Trainer) -> bool:
        """Returns ``True`` only during explicit ``trainer.validate()`` (non-sanity)."""
        state = getattr(trainer, "state", None)
        fn = getattr(state, "fn", None)
        return bool(
            fn == TrainerFn.VALIDATING
            and not getattr(trainer, "sanity_checking", False)
        )

    @staticmethod
    def _resolve_val_dataset_name(trainer: Trainer, model: BaseLitModel) -> str:
        """Resolves the primary validation dataset name."""
        dm = getattr(trainer, "datamodule", None)
        dm_id = getattr(dm, "id", None) if dm is not None else None
        if isinstance(dm_id, str) and dm_id:
            return dm_id
        model_val_ds = getattr(model, "val_dataset_name", None)
        if isinstance(model_val_ds, str) and model_val_ds:
            return model_val_ds
        return "val"

    def record_eval_batch(
        self,
        step_type: str,
        dataloader_idx: int,
        estimates: list[torch.Tensor],
        targets: list[torch.Tensor],
        meta_dict: dict[str, Any],
    ) -> None:
        """Receives stitched per-batch logits and targets from ``BaseLitModel``.

        Args:
            step_type (str): Active evaluation split (``"val"`` or ``"test"``).
            dataloader_idx (int): Active dataloader index.
            estimates (list[torch.Tensor]): Stitched logit tensors ``(T_i, C)``.
            targets (list[torch.Tensor]): Stitched integer count tensors ``(T_i,)``.
            meta_dict (dict[str, Any]): Batch metadata dictionary.
        """
        if step_type == "val":
            if self.save_val_predictions:
                self._val_frame_buffer.update(
                    estimates, targets, meta_dict, dataloader_idx=dataloader_idx
                )
        elif step_type == "test":
            if self.save_test_predictions:
                if self._active_test_model is not None:
                    ds_key = self._active_test_model.get_test_dataset_name(
                        dataloader_idx
                    )
                else:
                    ds_key = f"dataset_{dataloader_idx}"
                buf = self._test_frame_buffers.get(ds_key)
                if buf is None:
                    buf = FrameOutputBuffer(dtype=self.predictions_dtype)
                    self._test_frame_buffers[ds_key] = buf
                buf.update(
                    estimates, targets, meta_dict, dataloader_idx=dataloader_idx
                )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Persists complexity and causality profile after training (covers test=False runs)."""
        out_dir = self._resolve_results_dir(trainer, split_folder="train")
        save_system_profile(
            trainer,
            pl_module,
            out_dir,
            overwrite=self.overwrite_existing_results,
        )

    def on_validation_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Activates frame-output capture only during standalone post-fit validation."""
        if not self._is_standalone_validation(trainer):
            setattr(pl_module, "_active_frame_output_sink", None)
            return

        self._val_frame_buffer.reset()
        pp = self._get_enabled_postprocessor(pl_module)
        if self.save_val_predictions or pp is not None:
            setattr(pl_module, "_active_frame_output_sink", self)
        else:
            setattr(pl_module, "_active_frame_output_sink", None)

    def on_validation_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Writes validation CSVs, confusion matrix, and ``val_frame_outputs.npz``."""
        setattr(pl_module, "_active_frame_output_sink", None)
        if not self._is_standalone_validation(trainer):
            return

        model = cast(BaseLitModel, pl_module)
        val_ds_name = self._resolve_val_dataset_name(trainer, model)

        if self.save_val_results and "val" in getattr(model, "metric_collections", {}):
            val_collection = model.metric_collections["val"]
            val_metrics = val_collection.compute()
            val_loss = _resolve_eval_loss(trainer, model, "val")

            out_dir = self._resolve_results_dir(trainer, split_folder="val")
            os.makedirs(out_dir, exist_ok=True)
            save_system_profile(
                trainer,
                pl_module,
                out_dir,
                overwrite=self.overwrite_existing_results,
            )

            # 1. Per-scenario DataFrame (val_metrics.csv)
            val_df = _extract_collection_dataframe(
                val_collection, dataset_name=val_ds_name
            )
            if val_df is not None and not val_df.empty:
                _write_df_csv(
                    val_df,
                    os.path.join(out_dir, "val_metrics.csv"),
                    overwrite=self.overwrite_existing_results,
                    description="validation metric results",
                )

                # 2. Stratified per-num_mics and optional per-reverb CSVs
                nm_rows = _build_collection_num_mics_rows(
                    val_collection, val_df, val_ds_name
                )
                if nm_rows:
                    _write_df_csv(
                        pd.DataFrame(nm_rows),
                        os.path.join(out_dir, "val_metrics_by_num_mics.csv"),
                        overwrite=self.overwrite_existing_results,
                        description="num_mics-stratified validation metrics",
                    )

                rev_rows = _build_collection_reverb_condition_rows(
                    val_collection, val_df, val_ds_name
                )
                if rev_rows:
                    _write_df_csv(
                        pd.DataFrame(rev_rows),
                        os.path.join(out_dir, "val_metrics_by_reverb_condition.csv"),
                        overwrite=self.overwrite_existing_results,
                        description="reverb_condition-stratified validation metrics",
                    )

            # 3. Event & detection-delay CSVs (val_events.csv and val_events_exact.csv)
            val_events_df = _extract_collection_events_dataframe(
                val_collection, dataset_name=val_ds_name
            )
            if val_events_df is not None and not val_events_df.empty:
                _write_df_csv(
                    val_events_df,
                    os.path.join(out_dir, "val_events.csv"),
                    overwrite=self.overwrite_existing_results,
                    description="validation event and detection-delay results",
                )

            val_exact_events_df = _extract_collection_events_dataframe(
                val_collection,
                dataset_name=val_ds_name,
                method_name="get_exact_events_dataframe",
            )
            if val_exact_events_df is not None and not val_exact_events_df.empty:
                _write_df_csv(
                    val_exact_events_df,
                    os.path.join(out_dir, "val_events_exact.csv"),
                    overwrite=self.overwrite_existing_results,
                    description="exact-step validation event and detection-delay results",
                )

            # 4. Summary CSV (val_metrics_summary.csv) matching test_metrics_summary.csv schema
            summary_rows: list[dict[str, Any]] = []
            for label in (
                [val_ds_name, "overall_pooled"]
                if val_ds_name != "overall_pooled"
                else ["overall_pooled"]
            ):
                row = _metrics_dict_to_scalar_row(label, val_metrics)
                if val_loss is not None:
                    row["loss"] = val_loss
                summary_rows.append(row)
            if summary_rows:
                _write_df_csv(
                    pd.DataFrame(summary_rows),
                    os.path.join(out_dir, "val_metrics_summary.csv"),
                    overwrite=self.overwrite_existing_results,
                    description="summary validation metrics",
                )

            # 5. Raw integer confusion matrix counts (.npy and .csv)
            _save_confusion_matrices(
                out_dir,
                "val",
                model,
                overwrite=self.overwrite_existing_results,
            )

        if self.save_val_predictions and self._val_frame_buffer.has_data:
            pred_dir = self._resolve_predictions_dir(trainer, split_folder="val")
            val_npz_path = os.path.join(pred_dir, "val_frame_outputs.npz")
            if self.overwrite_existing_predictions or not os.path.exists(val_npz_path):
                self._val_frame_buffer.save_npz(
                    out_path=val_npz_path,
                    dataset_name=val_ds_name,
                    split="val",
                    frame_shift_s=self._resolve_frame_shift_s(pl_module),
                    compress=self.compress_predictions,
                )
        pp = self._get_enabled_postprocessor(pl_module)
        if pp is not None and self._val_frame_buffer.has_data:
            val_results_dir = self._resolve_results_dir(trainer, split_folder="val")
            max_src = int(
                getattr(
                    getattr(model, "source_count_estimator", None),
                    "max_sources",
                    4,
                )
            )
            self._run_split_postprocessing(
                trainer=trainer,
                model=model,
                pp=pp,
                split_folder="val",
                dataset_streams={val_ds_name: self._val_frame_buffer.iter_recordings()},
                dataset_max_sources={val_ds_name: max_src},
                results_dir=val_results_dir,
                metrics_cfg=getattr(model, "metrics_val", None),
                fit_on_stream=True,
            )
        self._val_frame_buffer.reset()

    def on_test_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Activates frame-output capture at the start of ``trainer.test()``."""
        _ = trainer
        self._test_frame_buffers.clear()
        self._active_test_model = cast(BaseLitModel, pl_module)
        pp = self._get_enabled_postprocessor(pl_module)
        if self.save_test_predictions or pp is not None:
            setattr(pl_module, "_active_frame_output_sink", self)
        else:
            setattr(pl_module, "_active_frame_output_sink", None)

    def _flush_test_frame_buffers(
        self, trainer: Trainer, model: BaseLitModel, clear_buffers: bool = True
    ) -> None:
        """Writes buffered per-dataset stitched test frame outputs to ``.npz`` files."""
        if not self.save_test_predictions or not self._test_frame_buffers:
            if clear_buffers:
                self._test_frame_buffers.clear()
            return

        pred_dir = self._resolve_predictions_dir(trainer, split_folder="test")
        frame_shift_s = self._resolve_frame_shift_s(model)
        multi_ds = (
            len(getattr(model, "test_dataset_names", [])) > 1
            or len(self._test_frame_buffers) > 1
        )
        for ds_name, buf in self._test_frame_buffers.items():
            if buf.has_data:
                fname = (
                    f"test_frame_outputs_{ds_name}.npz"
                    if multi_ds
                    else "test_frame_outputs.npz"
                )
                npz_path = os.path.join(pred_dir, fname)
                if self.overwrite_existing_predictions or not os.path.exists(npz_path):
                    buf.save_npz(
                        out_path=npz_path,
                        dataset_name=ds_name,
                        split="test",
                        frame_shift_s=frame_shift_s,
                        compress=self.compress_predictions,
                    )
            if clear_buffers:
                buf.reset()
        if clear_buffers:
            self._test_frame_buffers.clear()

    def _finalize_test_postprocessing(
        self, trainer: Trainer, model: BaseLitModel, out_dir: str, split_folder: str
    ) -> None:
        """Evaluates optional post-processor on buffered test streams and frees buffers."""
        pp = self._get_enabled_postprocessor(model)
        if pp is not None and self._test_frame_buffers:
            streams = {
                ds_name: buf.iter_recordings()
                for ds_name, buf in self._test_frame_buffers.items()
                if buf.has_data
            }
            if streams:
                default_ms = int(
                    getattr(
                        getattr(model, "source_count_estimator", None),
                        "max_sources",
                        4,
                    )
                )
                ds_max_map = {
                    ds_name: int(
                        model.test_dataset_max_sources.get(ds_name) or default_ms
                    )
                    for ds_name in streams
                }
                self._run_split_postprocessing(
                    trainer=trainer,
                    model=model,
                    pp=pp,
                    split_folder=split_folder,
                    dataset_streams=streams,
                    dataset_max_sources=ds_max_map,
                    results_dir=out_dir,
                    metrics_cfg=getattr(model, "metrics_test", None),
                    fit_on_stream=False,
                )
        for buf in self._test_frame_buffers.values():
            buf.reset()
        self._test_frame_buffers.clear()

    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Aggregates per-dataset and combined test metrics, logs them, and writes CSVs + NPZs.

        Args:
            trainer (Trainer): PyTorch Lightning trainer.
            pl_module (LightningModule): The active PyTorch Lightning module.
        """
        setattr(pl_module, "_active_frame_output_sink", None)
        self._active_test_model = None
        model = cast(BaseLitModel, pl_module)
        summary = model.compute_test_metrics_summary()
        per_dataset: dict[str, dict[str, Any]] = summary["per_dataset"]
        overall_pooled: dict[str, Any] = summary["overall_pooled"]
        overall_macro: dict[str, Any] = summary["overall_macro"]

        # 1. Build logger payload: backward-compatible `test/<metric>`, per-dataset
        # `test/<ds_name>/<metric>`, and `test/overall_pooled/<metric>` + `test/overall_macro/<metric>`.
        prefixed_metrics: dict[str, Any] = {
            f"test/{k}": v for k, v in overall_pooled.items()
        }
        for ds_name, ds_metrics in per_dataset.items():
            for k, v in ds_metrics.items():
                prefixed_metrics[f"test/{ds_name}/{k}"] = v

        if len(per_dataset) > 1:
            for k, v in overall_pooled.items():
                prefixed_metrics[f"test/overall_pooled/{k}"] = v
            for k, v in overall_macro.items():
                prefixed_metrics[f"test/overall_macro/{k}"] = v

        pl_module.log_dict(
            prefixed_metrics, sync_dist=True, add_dataloader_idx=False
        )

        # 2. Resolve output directory and save system complexity/causality profile
        split_folder = "test"
        if getattr(trainer, "validating", False) is True:
            split_folder = "val"
        elif getattr(trainer, "training", False) is True:
            split_folder = "train"
        out_dir = self._resolve_results_dir(trainer, split_folder=split_folder)
        os.makedirs(out_dir, exist_ok=True)
        save_system_profile(
            trainer,
            pl_module,
            out_dir,
            overwrite=self.overwrite_existing_results,
        )

        # 3. Extract and save per-dataset and combined per-scenario DataFrames
        per_dataset_dfs: list[pd.DataFrame] = []
        for ds_name, collection in model.test_metric_collections.items():
            ds_df = _extract_collection_dataframe(
                collection, dataset_name=ds_name
            )
            if ds_df is not None and not ds_df.empty:
                per_dataset_dfs.append(ds_df)
                if len(model.test_metric_collections) > 1:
                    _write_df_csv(
                        ds_df,
                        os.path.join(out_dir, f"test_metrics_{ds_name}.csv"),
                        overwrite=self.overwrite_existing_results,
                        description=f"per-dataset metric results for '{ds_name}'",
                    )

        if per_dataset_dfs:
            combined_df: pd.DataFrame | None = pd.concat(
                per_dataset_dfs, axis=0, ignore_index=True
            )
        else:
            combined_df = _extract_collection_dataframe(
                model.metric_collections["test"]
            )

        # 3b. Extract and save transition-stratified per-event & detection-delay CSVs
        per_dataset_event_dfs: list[pd.DataFrame] = []
        for ds_name, collection in model.test_metric_collections.items():
            ev_df = _extract_collection_events_dataframe(
                collection, dataset_name=ds_name
            )
            if ev_df is not None and not ev_df.empty:
                per_dataset_event_dfs.append(ev_df)
                if len(model.test_metric_collections) > 1:
                    _write_df_csv(
                        ev_df,
                        os.path.join(out_dir, f"test_events_{ds_name}.csv"),
                        overwrite=self.overwrite_existing_results,
                        description=f"per-dataset event results for '{ds_name}'",
                    )

        if per_dataset_event_dfs:
            combined_events_df: pd.DataFrame | None = pd.concat(
                per_dataset_event_dfs, axis=0, ignore_index=True
            )
        else:
            combined_events_df = _extract_collection_events_dataframe(
                model.metric_collections["test"]
            )

        if combined_events_df is not None and not combined_events_df.empty:
            _write_df_csv(
                combined_events_df,
                os.path.join(out_dir, "test_events.csv"),
                overwrite=self.overwrite_existing_results,
                description="event and detection-delay results",
            )

        # 3c. Extract and save exact-step per-event & detection-delay CSVs
        per_dataset_exact_event_dfs: list[pd.DataFrame] = []
        for ds_name, collection in model.test_metric_collections.items():
            ex_ev_df = _extract_collection_events_dataframe(
                collection,
                dataset_name=ds_name,
                method_name="get_exact_events_dataframe",
            )
            if ex_ev_df is not None and not ex_ev_df.empty:
                per_dataset_exact_event_dfs.append(ex_ev_df)
                if len(model.test_metric_collections) > 1:
                    _write_df_csv(
                        ex_ev_df,
                        os.path.join(out_dir, f"test_events_exact_{ds_name}.csv"),
                        overwrite=self.overwrite_existing_results,
                        description=f"per-dataset exact-step event results for '{ds_name}'",
                    )

        if per_dataset_exact_event_dfs:
            combined_exact_events_df: pd.DataFrame | None = pd.concat(
                per_dataset_exact_event_dfs, axis=0, ignore_index=True
            )
        else:
            combined_exact_events_df = _extract_collection_events_dataframe(
                model.metric_collections["test"],
                method_name="get_exact_events_dataframe",
            )

        if (
            combined_exact_events_df is not None
            and not combined_exact_events_df.empty
        ):
            _write_df_csv(
                combined_exact_events_df,
                os.path.join(out_dir, "test_events_exact.csv"),
                overwrite=self.overwrite_existing_results,
                description="exact-step event and detection-delay results",
            )

        # 4. Save summary table CSV (per-dataset rows + overall_pooled + overall_macro)
        overall_loss = _resolve_eval_loss(trainer, model, "test")
        per_ds_losses: list[float] = []
        summary_rows: list[dict[str, Any]] = []
        for ds_name, ds_metrics in per_dataset.items():
            row = _metrics_dict_to_scalar_row(ds_name, ds_metrics)
            ds_loss = _resolve_eval_loss(trainer, model, f"test/{ds_name}")
            if ds_loss is None and len(per_dataset) == 1:
                ds_loss = overall_loss
            if ds_loss is not None:
                row["loss"] = ds_loss
                per_ds_losses.append(ds_loss)
            summary_rows.append(row)
        if overall_pooled:
            pooled_row = _metrics_dict_to_scalar_row("overall_pooled", overall_pooled)
            if overall_loss is not None:
                pooled_row["loss"] = overall_loss
            summary_rows.append(pooled_row)
        if len(per_dataset) > 1 and overall_macro:
            macro_row = _metrics_dict_to_scalar_row("overall_macro", overall_macro)
            if len(per_ds_losses) == len(per_dataset) and per_ds_losses:
                macro_row["loss"] = sum(per_ds_losses) / len(per_ds_losses)
            summary_rows.append(macro_row)
        if summary_rows:
            _write_df_csv(
                pd.DataFrame(summary_rows),
                os.path.join(out_dir, "test_metrics_summary.csv"),
                overwrite=self.overwrite_existing_results,
                description="summary test metrics",
            )

        # 4b. Flush stitched test frame outputs (.npz)
        self._flush_test_frame_buffers(trainer, model, clear_buffers=False)

        if combined_df is None or combined_df.empty:
            log.warning("No per-scenario dataframes to save from muse_toolbox.metrics.")
            _save_confusion_matrices(
                out_dir,
                split_folder,
                model,
                overwrite=self.overwrite_existing_results,
            )
            self._finalize_test_postprocessing(trainer, model, out_dir, split_folder)
            model.reset_test_metrics()
            return

        # 5. Save stratified per-num_mics summary CSV for multi-mic / subsampled datasets
        num_mics_rows: list[dict[str, Any]] = []
        if model.test_metric_collections:
            for ds_name, collection in model.test_metric_collections.items():
                ds_sub_df = (
                    combined_df[combined_df["dataset"] == ds_name]
                    if "dataset" in combined_df.columns
                    else combined_df
                )
                num_mics_rows.extend(
                    _build_collection_num_mics_rows(collection, ds_sub_df, ds_name)
                )
        else:
            num_mics_rows.extend(
                _build_collection_num_mics_rows(
                    model.metric_collections["test"], combined_df, "default"
                )
            )
        if num_mics_rows:
            _write_df_csv(
                pd.DataFrame(num_mics_rows),
                os.path.join(out_dir, "test_metrics_by_num_mics.csv"),
                overwrite=self.overwrite_existing_results,
                description="num_mics-stratified test metrics",
            )

        # 5b. Save stratified per-reverb_condition CSV when > 1 reverb conditions exist
        rev_cond_rows: list[dict[str, Any]] = []
        if model.test_metric_collections:
            for ds_name, collection in model.test_metric_collections.items():
                ds_sub_df = (
                    combined_df[combined_df["dataset"] == ds_name]
                    if "dataset" in combined_df.columns
                    else combined_df
                )
                rev_cond_rows.extend(
                    _build_collection_reverb_condition_rows(
                        collection, ds_sub_df, ds_name
                    )
                )
        else:
            rev_cond_rows.extend(
                _build_collection_reverb_condition_rows(
                    model.metric_collections["test"], combined_df, "default"
                )
            )
        if rev_cond_rows:
            _write_df_csv(
                pd.DataFrame(rev_cond_rows),
                os.path.join(out_dir, "test_metrics_by_reverb_condition.csv"),
                overwrite=self.overwrite_existing_results,
                description="reverb_condition-stratified test metrics",
            )

        # 6. Save combined per-scenario CSV
        _write_df_csv(
            combined_df,
            os.path.join(out_dir, "test_metrics.csv"),
            overwrite=self.overwrite_existing_results,
            description="metric results",
        )

        # 6b. Save raw integer confusion matrix counts (.npy and .csv)
        _save_confusion_matrices(
            out_dir,
            split_folder,
            model,
            overwrite=self.overwrite_existing_results,
        )

        # 6c. Run enabled post-processor over buffered stitched test streams
        self._finalize_test_postprocessing(trainer, model, out_dir, split_folder)

        # 7. Reset metrics
        model.reset_test_metrics()
