#!/usr/bin/env python3
"""Backfills and verifies stitched val/test frame-level logits for completed runs.

For already-trained run directories lacking ``val/results/*``,
``val/predictions/val_frame_outputs.npz``, ``test/predictions/test_frame_outputs.npz``,
or ``test/results/test_confusion_matrix.{npy,csv}``, this script:
  1. Resolves the local best checkpoint from ``checkpoints/last.ckpt`` (handling
     runs originally trained on remote paths such as ``rosa`` or ``nefarian``).
  2. Instantiates the exact model and DataModule from ``logging/.hydra/config.yaml``
     without retraining or mutating any existing archived files.
  3. Runs best-checkpoint validation and/or testing using padding-free
     recording-boundary batching to persist ``float16`` frame logits, ``int16``
     ground-truth targets, validation CSV summaries, and raw confusion matrices.
  4. Verifies every saved ``.npz`` archive against ``best_model_score`` (``val/loss``)
     and the original archived ``test/results/test_metrics_summary.csv``.

Usage examples:
    python scripts/extract_eval_outputs.py --exp J3_cornell_ami_baselines --gpus 0,1,2,3
    python scripts/extract_eval_outputs.py --exp J3_cornell_ami_baselines --verify-only
    python scripts/extract_eval_outputs.py --run-dir outputs/source_counting/.../2026-12-02_11-10-37
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fnmatch
import gc
import json
import logging
import math
import multiprocessing as mp_std
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterator, Sized, cast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _extract_early_cpu_threads(argv: list[str], default: int = 4) -> int:
    """Reads ``--cpu-threads`` before importing NumPy/PyTorch to cap OpenMP/MKL pools."""
    for idx, tok in enumerate(argv):
        if tok == "--cpu-threads" and idx + 1 < len(argv):
            try:
                return max(1, int(argv[idx + 1]))
            except ValueError:
                return default
        if tok.startswith("--cpu-threads="):
            try:
                return max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                return default
    return default


_EARLY_CPU_THREADS = _extract_early_cpu_threads(sys.argv[1:], default=4)
for _env_key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_key, str(_EARLY_CPU_THREADS))

if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

import hydra
from lightning.pytorch import LightningDataModule, LightningModule, Trainer
import numpy as np
from omegaconf import DictConfig, OmegaConf
import pandas as pd
import torch
import torch.multiprocessing as torch_mp
from torch.utils.data import DataLoader, Sampler
from torchmetrics.functional.classification import binary_average_precision

from muse_toolbox.callbacks.save_results import SaveTestResultsCallback
from muse_toolbox.data.components.collate import raw_audio_collate_fn
from muse_toolbox.metrics.source_counting.eventF1 import (
    _summarize_abs_delay_std,
    recompute_exact_events_from_relative_df,
)
from muse_toolbox.pipelines.source_counting_pipeline import resolve_test_datamodules
from muse_toolbox.utils.format_utils import register_hydra_resolvers
from muse_toolbox.utils.frame_outputs import load_frame_outputs

log = logging.getLogger("extract_eval_outputs")


class RecordingBoundaryBatchSampler(Sampler[list[int]]):
    """Batches consecutive evaluation chunks strictly within recording boundaries.

    Flushes multi-item batches right before ``is_last_chunk=True`` and emits each
    final trailing chunk (which may be shorter than ``eval_chunk_length_s``) as a
    singleton batch ``[idx]``. This guarantees zero time-padding and zero
    channel-padding across every batch while accelerating GPU inference by 5-15x
    over ``batch_size=1``.
    """

    def __init__(self, dataset: Any, max_batch_size: int = 8) -> None:
        """Initializes the recording-boundary batch sampler.

        Args:
            dataset (Any): Dataset exposing ``grid`` tuples ``(key, start_idx, is_last)``.
            max_batch_size (int, optional): Maximum batch size for full-length interior
                chunks. Defaults to ``8``.
        """
        super().__init__()
        self.len_ds = len(cast(Sized, dataset))
        self.max_batch_size = max(1, int(max_batch_size))
        grid = getattr(dataset, "grid", None)
        rec_overrides = getattr(dataset, "_grid_rec_id_override", None)

        batches: list[list[int]] = []
        if not isinstance(grid, list) or len(grid) != self.len_ds or self.max_batch_size == 1:
            batches = [[idx] for idx in range(self.len_ds)]
        else:
            current: list[int] = []
            current_rec: str | None = None
            for idx, entry in enumerate(grid):
                rec_key = (
                    str(rec_overrides[idx])
                    if isinstance(rec_overrides, list)
                    and idx < len(rec_overrides)
                    and rec_overrides[idx] is not None
                    else str(entry[0])
                )
                is_last = bool(entry[2])
                if is_last:
                    if current:
                        batches.append(current)
                        current = []
                        current_rec = None
                    batches.append([idx])
                else:
                    if current and (
                        rec_key != current_rec or len(current) >= self.max_batch_size
                    ):
                        batches.append(current)
                        current = []
                    current.append(idx)
                    current_rec = rec_key
            if current:
                batches.append(current)

        self._batches = batches

    def __iter__(self) -> Iterator[list[int]]:
        """Yields precomputed recording-aligned index batches."""
        return iter(self._batches)

    def __len__(self) -> int:
        """Returns total number of batches."""
        return len(self._batches)


def discover_completed_runs(
    outputs_root: Path,
    task: str,
    exp: str | None,
    explicit_run_dirs: list[str] | None,
    run_glob: str | None,
) -> list[Path]:
    """Discovers completed timestamped run folders containing checkpoints.

    Args:
        outputs_root (Path): Root ``outputs/`` directory.
        task (str): Task subdirectory (e.g., ``"source_counting"``).
        exp (str | None): Experiment name under ``outputs/<task>/``.
        explicit_run_dirs (list[str] | None): Optional explicit run paths.
        run_glob (str | None): Optional glob pattern filtering run names.

    Returns:
        list[Path]: Sorted list of discovered run directories.
    """
    if explicit_run_dirs:
        resolved = [Path(p).resolve() for p in explicit_run_dirs]
        for rdir in resolved:
            if not rdir.is_dir():
                raise FileNotFoundError(f"Run directory not found: {rdir}")
        return sorted(resolved)

    task_dir = outputs_root / task
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    exp_dirs = [task_dir / exp] if exp else sorted(p for p in task_dir.iterdir() if p.is_dir())
    found: list[Path] = []
    for exp_dir in exp_dirs:
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
        for run_name_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            if run_glob and not fnmatch.fnmatch(run_name_dir.name, run_glob):
                continue
            for ts_dir in sorted(p for p in run_name_dir.iterdir() if p.is_dir()):
                hydra_cfg = ts_dir / "logging" / ".hydra" / "config.yaml"
                ckpt_dir = ts_dir / "checkpoints"
                has_ckpts = ckpt_dir.is_dir() and any(ckpt_dir.glob("*.ckpt"))
                if hydra_cfg.is_file() and has_ckpts:
                    found.append(ts_dir.resolve())
    return found


def resolve_best_checkpoint(run_dir: Path) -> tuple[Path, float | None]:
    """Resolves the local best checkpoint file and recorded best ``val/loss``.

    Reads ``ModelCheckpoint`` state from ``checkpoints/last.ckpt`` and remaps
    remote machine prefixes onto ``run_dir / "checkpoints" / basename``.

    Args:
        run_dir (Path): Timestamped run directory.

    Returns:
        tuple[Path, float | None]: ``(local_best_ckpt_path, best_val_loss)``.

    Raises:
        FileNotFoundError: If no usable checkpoint exists in ``run_dir / "checkpoints"``.
    """
    ckpt_dir = run_dir / "checkpoints"
    last_ckpt = ckpt_dir / "last.ckpt"
    best_score: float | None = None

    if last_ckpt.is_file():
        payload = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        callbacks_state = payload.get("callbacks", {})
        if isinstance(callbacks_state, dict):
            for cb_key, cb_val in callbacks_state.items():
                if "ModelCheckpoint" in str(cb_key) and isinstance(cb_val, dict):
                    raw_best = str(cb_val.get("best_model_path", "") or "")
                    raw_score = cb_val.get("best_model_score", None)
                    if raw_score is not None:
                        try:
                            best_score = float(
                                raw_score.item()
                                if hasattr(raw_score, "item")
                                else raw_score
                            )
                        except (TypeError, ValueError):
                            best_score = None
                    if raw_best:
                        candidate = ckpt_dir / Path(raw_best).name
                        if candidate.is_file():
                            return candidate, best_score

    epoch_ckpts = sorted(p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt")
    if epoch_ckpts:
        return epoch_ckpts[-1], best_score
    if last_ckpt.is_file():
        return last_ckpt, best_score
    raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")


def _choose_effective_batch_size(cfg: DictConfig, requested_bs: int) -> int:
    """Chooses a safe padding-free inference batch size for 24 GB GPUs.

    Caps unsubsampled (``subsample=1``) 28-pair spatial Transformers at ``4`` so
    VRAM stays under 4 GiB, while expanding lightweight single-channel models up
    to ``32`` when ``requested_bs >= 8``.

    Args:
        cfg (DictConfig): Run Hydra configuration.
        requested_bs (int): User-requested batch size.

    Returns:
        int: Effective max batch size for :class:`RecordingBoundaryBatchSampler`.
    """
    if requested_bs <= 1:
        return 1
    est_cfg = cfg.model.get("source_count_estimator", {})
    subsample = int(est_cfg.get("subsample", 1) or 1)
    has_cond = cfg.model.get("cond_feature_extractor", None) is not None
    if not has_cond and requested_bs >= 8:
        return max(requested_bs, 32)
    if subsample <= 1 and has_cond:
        cond_cfg = cfg.model.get("cond_feature_extractor") or {}
        if str(cond_cfg.get("mode", "all")) == "all":
            return min(requested_bs, 4)
    return requested_bs


def _attach_archived_system_profile(run_dir: Path, model: LightningModule) -> None:
    """Copies archived ``system_profile.json`` dicts onto ``model`` if available."""
    for candidate in (
        run_dir / "test" / "results" / "system_profile.json",
        run_dir / "train" / "results" / "system_profile.json",
        run_dir / "val" / "results" / "system_profile.json",
    ):
        if candidate.is_file():
            try:
                prof = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(prof.get("complexity"), dict) and prof["complexity"]:
                    setattr(model, "complexity_metrics", dict(prof["complexity"]))
                if (
                    isinstance(prof.get("causality_and_latency"), dict)
                    and prof["causality_and_latency"]
                ):
                    setattr(
                        model,
                        "causality_metrics",
                        dict(prof["causality_and_latency"]),
                    )
                return
            except Exception as exc:
                log.warning(f"Could not load system profile from {candidate}: {exc}")


def _compute_metrics_from_npz(npz_path: Path, max_sources: int = 4) -> dict[str, Any]:
    """Recomputes loss, frame metrics, AP, and confusion matrix directly from ``.npz``.

    Args:
        npz_path (Path): Path to ``*_frame_outputs*.npz``.
        max_sources (int, optional): Maximum counted sources. Defaults to ``4``.

    Returns:
        dict[str, Any]: Recomputed metrics and integer confusion matrix.
    """
    data = load_frame_outputs(npz_path, as_probs=True)
    logits = data["logits"]
    probs = data["probs"]
    preds = data["preds"]
    targets = data["targets"]
    start_frames = data["start_frames"]
    num_frames = data["num_frames"]

    if logits.ndim != 2 or logits.shape[1] != max_sources + 1:
        raise ValueError(
            f"{npz_path}: unexpected logits shape {logits.shape} (expected (*, {max_sources + 1}))"
        )
    if not np.isfinite(logits).all():
        raise ValueError(f"{npz_path}: non-finite values detected in logits")
    if targets is None or targets.shape[0] != logits.shape[0]:
        raise ValueError(f"{npz_path}: missing or misaligned targets array")
    if int(num_frames.sum()) != int(logits.shape[0]):
        raise ValueError(
            f"{npz_path}: sum(num_frames)={int(num_frames.sum())} != total_frames={logits.shape[0]}"
        )
    if len(start_frames) > 0:
        expected_starts = np.concatenate([[0], np.cumsum(num_frames)[:-1]])
        if not np.array_equal(start_frames, expected_starts):
            raise ValueError(f"{npz_path}: CSR start_frames do not match cumulative num_frames")
    prob_sums = probs.sum(axis=-1)
    if not np.allclose(prob_sums, 1.0, atol=1e-4):
        raise ValueError(f"{npz_path}: softmax probabilities do not sum to 1.0")

    # Cross-entropy loss (clamping 4+ targets to max_sources as in BaseLitModel)
    logits_t = torch.from_numpy(logits.astype(np.float32))
    targets_t = torch.from_numpy(targets).long()
    ce_loss = float(
        torch.nn.functional.cross_entropy(
            logits_t, targets_t.clamp(min=0, max=max_sources)
        ).item()
    )

    acc = float((preds == targets).mean())
    mae = float(np.abs(preds - targets).mean())
    mse = float(np.square(preds - targets).mean())

    # Confusion matrix (matching MulticlassConfusionMatrix)
    n_cls = max(max_sources + 1, int(max(preds.max(), targets.max())) + 1)
    flat_idx = targets * n_cls + preds
    cm = np.bincount(flat_idx, minlength=n_cls * n_cls).reshape(n_cls, n_cls)

    # Corpus-pooled Average Precision (matching AveragePrecision metric)
    probs_t = torch.from_numpy(probs)
    aps: list[float] = []
    ap_per_class: dict[str, float] = {}
    for k in range(max_sources + 1):
        bin_t = (targets_t == k).to(torch.int64)
        if int(bin_t.sum().item()) > 0:
            ap_k = float(
                binary_average_precision(probs_t[:, k], bin_t, thresholds=None).item()
            )
            aps.append(ap_k)
        else:
            ap_k = 0.0
        ap_per_class[f"AP_{k}spk"] = ap_k
    m_ap = float(sum(aps) / len(aps)) if aps else 0.0

    osd_t = (targets_t >= 2).to(torch.int64)
    ap_osd = (
        float(
            binary_average_precision(
                probs_t[:, 2:].sum(dim=-1).clamp(0.0, 1.0), osd_t, thresholds=None
            ).item()
        )
        if int(osd_t.sum().item()) > 0
        else 0.0
    )

    return {
        "num_recordings": len(data["recording_ids"]),
        "total_frames": int(logits.shape[0]),
        "dtype": str(logits.dtype),
        "file_size_mb": round(npz_path.stat().st_size / (1024.0**2), 2),
        "loss": ce_loss,
        "Accuracy": acc,
        "MAE": mae,
        "MSE": mse,
        "mAP": m_ap,
        "AP_OSD": ap_osd,
        "confusion_matrix": cm,
        **ap_per_class,
    }


def verify_run_outputs(
    run_dir: Path,
    splits: list[str],
    best_val_loss: float | None = None,
) -> dict[str, Any]:
    """Verifies saved ``val`` and ``test`` archives against summary CSVs and checkpoint score.

    Args:
        run_dir (Path): Timestamped run directory.
        splits (list[str]): Splits to verify (subset of ``["val", "test"]``).
        best_val_loss (float | None, optional): ``best_model_score`` from ``last.ckpt``.

    Returns:
        dict[str, Any]: Verification report dictionary.

    Raises:
        FileNotFoundError: If required output artifacts are missing.
        AssertionError: If recomputed metrics diverge beyond numerical tolerance.
    """
    report: dict[str, Any] = {"run": f"{run_dir.parent.name}/{run_dir.name}"}

    if "val" in splits:
        val_npz = run_dir / "val" / "predictions" / "val_frame_outputs.npz"
        val_sum_csv = run_dir / "val" / "results" / "val_metrics_summary.csv"
        val_cm_npy = run_dir / "val" / "results" / "val_confusion_matrix.npy"
        for req in (val_npz, val_sum_csv, val_cm_npy):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required val artifact: {req}")

        v_recomp = _compute_metrics_from_npz(val_npz)
        v_df = pd.read_csv(val_sum_csv)
        v_row = v_df[v_df["dataset"] == "overall_pooled"].iloc[0]
        v_cm_saved = np.load(val_cm_npy)

        if not np.array_equal(v_recomp["confusion_matrix"], v_cm_saved):
            raise AssertionError(
                f"{run_dir.parent.name}: val_confusion_matrix.npy mismatch vs val_frame_outputs.npz"
            )
        for key, tol in (("Accuracy", 1e-4), ("MAE", 1e-4), ("MSE", 1e-4), ("mAP", 1e-3), ("AP_OSD", 1e-3)):
            diff = abs(float(v_recomp[key]) - float(v_row[key]))
            if diff > tol:
                raise AssertionError(
                    f"{run_dir.parent.name} val {key} mismatch: npz={v_recomp[key]:.6f} vs csv={float(v_row[key]):.6f} (diff={diff:.2e})"
                )
        if "loss" in v_row and pd.notna(v_row["loss"]):
            loss_diff = abs(float(v_recomp["loss"]) - float(v_row["loss"]))
            if loss_diff > 2e-3:
                raise AssertionError(
                    f"{run_dir.parent.name} val loss mismatch: npz={v_recomp['loss']:.6f} vs csv={float(v_row['loss']):.6f}"
                )
        ckpt_loss_diff: float | None = None
        if best_val_loss is not None and math.isfinite(best_val_loss):
            ckpt_loss_diff = abs(float(v_recomp["loss"]) - float(best_val_loss))
            if ckpt_loss_diff > 5e-3:
                raise AssertionError(
                    f"{run_dir.parent.name} val loss vs last.ckpt best_model_score mismatch: "
                    f"npz={v_recomp['loss']:.6f} vs ckpt={best_val_loss:.6f} (diff={ckpt_loss_diff:.2e})"
                )
        report["val"] = {
            "recordings": v_recomp["num_recordings"],
            "frames": v_recomp["total_frames"],
            "size_mb": v_recomp["file_size_mb"],
            "loss": round(v_recomp["loss"], 5),
            "ckpt_loss_diff": round(ckpt_loss_diff, 6) if ckpt_loss_diff is not None else None,
            "mAP": round(v_recomp["mAP"], 5),
            "Accuracy": round(v_recomp["Accuracy"], 5),
        }

    if "test" in splits:
        test_npz = run_dir / "test" / "predictions" / "test_frame_outputs.npz"
        test_sum_csv = run_dir / "test" / "results" / "test_metrics_summary.csv"
        test_cm_npy = run_dir / "test" / "results" / "test_confusion_matrix.npy"
        for req in (test_npz, test_sum_csv, test_cm_npy):
            if not req.is_file():
                raise FileNotFoundError(f"Missing required test artifact: {req}")

        t_recomp = _compute_metrics_from_npz(test_npz)
        t_df = pd.read_csv(test_sum_csv)
        t_row = t_df[t_df["dataset"] == "overall_pooled"].iloc[0]
        t_cm_saved = np.load(test_cm_npy)

        if not np.array_equal(t_recomp["confusion_matrix"], t_cm_saved):
            raise AssertionError(
                f"{run_dir.parent.name}: test_confusion_matrix.npy mismatch vs test_frame_outputs.npz"
            )
        # Compare recomputed metrics from backfilled .npz against original archived test_metrics_summary.csv
        max_metric_diff = 0.0
        for key, tol in (("Accuracy", 2.5e-3), ("MAE", 2.5e-3), ("MSE", 3.5e-3), ("mAP", 2.5e-3), ("AP_OSD", 2.5e-3)):
            diff = abs(float(t_recomp[key]) - float(t_row[key]))
            max_metric_diff = max(max_metric_diff, diff)
            if diff > tol:
                raise AssertionError(
                    f"{run_dir.parent.name} test {key} mismatch vs archived CSV: "
                    f"npz={t_recomp[key]:.6f} vs archived_csv={float(t_row[key]):.6f} (diff={diff:.2e})"
                )
        report["test"] = {
            "recordings": t_recomp["num_recordings"],
            "frames": t_recomp["total_frames"],
            "size_mb": t_recomp["file_size_mb"],
            "loss": round(t_recomp["loss"], 5),
            "mAP": round(t_recomp["mAP"], 5),
            "Accuracy": round(t_recomp["Accuracy"], 5),
            "max_diff_vs_archived_csv": round(max_metric_diff, 6),
        }

    return report


def _process_single_run(
    run_dir_str: str,
    device_spec: str,
    splits: list[str],
    batch_size: int,
    num_workers: int,
    cpu_threads: int,
    predictions_dtype: str,
    overwrite_predictions: bool,
    overwrite_results: bool,
    show_progress_bar: bool,
    verify_only: bool,
) -> dict[str, Any]:
    """Worker entrypoint extracting and verifying ``val``/``test`` outputs for one run."""
    t_start = time.perf_counter()
    os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
    torch.set_num_threads(max(1, int(cpu_threads)))
    try:
        torch.set_num_interop_threads(min(2, max(1, int(cpu_threads))))
    except RuntimeError:
        pass

    if "file_system" in torch_mp.get_all_sharing_strategies():
        torch_mp.set_sharing_strategy("file_system")
    register_hydra_resolvers()

    logging.basicConfig(
        level=logging.INFO,
        format=f"[%(asctime)s][GPU={device_spec}][%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    run_dir = Path(run_dir_str).resolve()
    run_label = f"{run_dir.parent.name}/{run_dir.name}"
    best_ckpt, best_val_loss = resolve_best_checkpoint(run_dir)

    if verify_only:
        rep = verify_run_outputs(run_dir, splits=splits, best_val_loss=best_val_loss)
        rep["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        rep["action"] = "verified_only"
        return rep

    need_val = "val" in splits and (
        overwrite_predictions
        or overwrite_results
        or not (run_dir / "val" / "predictions" / "val_frame_outputs.npz").is_file()
        or not (run_dir / "val" / "results" / "val_metrics_summary.csv").is_file()
        or not (run_dir / "val" / "results" / "val_confusion_matrix.npy").is_file()
    )
    need_test = "test" in splits and (
        overwrite_predictions
        or overwrite_results
        or not (run_dir / "test" / "predictions" / "test_frame_outputs.npz").is_file()
        or not (run_dir / "test" / "results" / "test_confusion_matrix.npy").is_file()
    )

    if not need_val and not need_test:
        log.info(f"[{run_label}] All requested artifacts already exist; verifying...")
        rep = verify_run_outputs(run_dir, splits=splits, best_val_loss=best_val_loss)
        rep["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        rep["action"] = "already_present_verified"
        return rep

    cfg_path = run_dir / "logging" / ".hydra" / "config.yaml"
    cfg = cast(DictConfig, OmegaConf.load(cfg_path))
    OmegaConf.set_struct(cfg, False)
    cfg.paths.root_dir = str(PROJECT_ROOT)
    cfg.paths.data_dir = str(PROJECT_ROOT / "data")
    cfg.model.compute_complexity_metrics = False
    cfg.model.check_causality = False
    cfg.dataset.num_workers = int(num_workers)

    torch.set_float32_matmul_precision(str(cfg.get("matmul_precision", "highest")))
    eff_bs = _choose_effective_batch_size(cfg, batch_size)
    log.info(
        f"[{run_label}] Backfilling splits (val={need_val}, test={need_test}) "
        f"from {best_ckpt.name} (best_val_loss={best_val_loss}, max_batch_size={eff_bs}, "
        f"cpu_threads={cpu_threads}, num_workers={num_workers})..."
    )

    datamodule = cast(LightningDataModule, hydra.utils.instantiate(cfg.dataset))
    model = cast(LightningModule, hydra.utils.instantiate(cfg.model))
    setattr(
        model,
        "val_dataset_name",
        str(cfg.dataset.get("id", getattr(datamodule, "id", "val"))),
    )
    _attach_archived_system_profile(run_dir, model)

    model_is_single_ch = (
        bool(cast(Any, model).is_single_channel_system)
        if hasattr(model, "is_single_channel_system")
        else None
    )
    if model_is_single_ch is not None and hasattr(
        datamodule, "set_single_channel_expansion"
    ):
        cast(Any, datamodule).set_single_channel_expansion(model_is_single_ch)
    if hasattr(datamodule, "set_include_sad_tensors"):
        cast(Any, datamodule).set_include_sad_tensors(False)

    use_cuda = device_spec != "cpu" and torch.cuda.is_available()
    # When launched via isolated subprocess with CUDA_VISIBLE_DEVICES=<id>, visible GPU index is 0.
    visible_count = torch.cuda.device_count() if use_cuda else 0
    if use_cuda and visible_count == 1:
        trainer_devices: list[int] | int = [0]
    elif use_cuda:
        trainer_devices = [int(device_spec)]
    else:
        trainer_devices = 1
    precision = str(cfg.trainer.get("precision", "bf16-mixed")) if use_cuda else "32-true"

    save_cb = SaveTestResultsCallback(
        run_dir=str(run_dir),
        save_val_results=True,
        save_val_predictions=True,
        save_test_predictions=True,
        predictions_dtype=predictions_dtype,
        compress_predictions=True,
        overwrite_existing_results=overwrite_results,
        overwrite_existing_predictions=overwrite_predictions,
    )
    trainer = Trainer(
        default_root_dir=str(run_dir),
        accelerator="gpu" if use_cuda else "cpu",
        devices=trainer_devices,
        precision=cast(Any, precision),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=bool(show_progress_bar),
        enable_model_summary=False,
        callbacks=[save_cb],
    )

    # Record byte content of existing test_metrics_summary.csv to assert immutability
    archived_test_csv = run_dir / "test" / "results" / "test_metrics_summary.csv"
    orig_test_csv_bytes = (
        archived_test_csv.read_bytes()
        if archived_test_csv.is_file() and not overwrite_results
        else None
    )

    if need_val:
        datamodule.setup("validate")
        val_ds = getattr(datamodule, "val_ds")
        val_dl = DataLoader(
            val_ds,
            batch_sampler=RecordingBoundaryBatchSampler(val_ds, max_batch_size=eff_bs),
            num_workers=int(num_workers),
            collate_fn=raw_audio_collate_fn,
            pin_memory=False,
        )
        _ = trainer.validate(model, dataloaders=val_dl, ckpt_path=str(best_ckpt))

    if need_test:
        test_entries = resolve_test_datamodules(
            cfg,
            primary_datamodule=datamodule,
            single_channel_expansion=model_is_single_ch,
        )
        test_names: list[str] = []
        test_max_sources: list[int | None] = []
        test_dls: list[DataLoader[Any]] = []
        for ds_name, test_dm, ds_ms in test_entries:
            if hasattr(test_dm, "set_include_sad_tensors"):
                cast(Any, test_dm).set_include_sad_tensors(False)
            if getattr(test_dm, "test_ds", None) is None:
                test_dm.setup("test")
            test_ds = getattr(test_dm, "test_ds")
            test_names.append(ds_name)
            test_max_sources.append(ds_ms)
            test_dls.append(
                DataLoader(
                    test_ds,
                    batch_sampler=RecordingBoundaryBatchSampler(
                        test_ds, max_batch_size=eff_bs
                    ),
                    num_workers=int(num_workers),
                    collate_fn=raw_audio_collate_fn,
                    pin_memory=False,
                )
            )
        if hasattr(model, "configure_test_datasets"):
            cast(Any, model).configure_test_datasets(
                dataset_names=test_names,
                dataset_max_sources=test_max_sources,
            )
        _ = trainer.test(model, dataloaders=test_dls, ckpt_path=str(best_ckpt))

    if orig_test_csv_bytes is not None:
        if archived_test_csv.read_bytes() != orig_test_csv_bytes:
            raise AssertionError(
                f"IMMUTABILITY VIOLATION: {archived_test_csv} was modified!"
            )

    peak_vram_gb: float | None = None
    if use_cuda:
        dev_idx = trainer_devices[0] if isinstance(trainer_devices, list) else 0
        peak_vram_gb = round(
            torch.cuda.max_memory_allocated(dev_idx) / (1024.0**3), 2
        )

    del trainer, model, datamodule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rep = verify_run_outputs(run_dir, splits=splits, best_val_loss=best_val_loss)
    rep["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    if peak_vram_gb is not None:
        rep["peak_vram_gb"] = peak_vram_gb
    rep["action"] = f"extracted(val={need_val},test={need_test})"
    log.info(f"[{run_label}] Done & verified in {rep['elapsed_s']:.1f}s -> {rep}")
    return rep


def print_runs_status_table(run_dirs: list[Path]) -> None:
    """Prints a quick read-only status table of extracted artifacts for each run."""
    print("\n" + "=" * 116)
    print(f"{'Run Directory':<74} | {'val.npz':<9} | {'val.csv':<7} | {'test.npz':<9} | {'test_cm':<7}")
    print("-" * 116)
    for rdir in run_dirs:
        label = f"{rdir.parent.name}/{rdir.name}"
        val_npz = rdir / "val" / "predictions" / "val_frame_outputs.npz"
        val_csv = rdir / "val" / "results" / "val_metrics_summary.csv"
        test_npz = rdir / "test" / "predictions" / "test_frame_outputs.npz"
        test_cm = rdir / "test" / "results" / "test_confusion_matrix.npy"
        v_npz_s = f"{val_npz.stat().st_size / (1024**2):.1f}M" if val_npz.is_file() else "MISSING"
        v_csv_s = "OK" if val_csv.is_file() else "MISSING"
        t_npz_s = f"{test_npz.stat().st_size / (1024**2):.1f}M" if test_npz.is_file() else "MISSING"
        t_cm_s = "OK" if test_cm.is_file() else "MISSING"
        print(f"{label:<74} | {v_npz_s:<9} | {v_csv_s:<7} | {t_npz_s:<9} | {t_cm_s:<7}")
    print("=" * 116)


def _compute_dir_delay_std_scalars(rel_df: pd.DataFrame) -> dict[str, float]:
    """Computes direction-matched ``delay_abs_std_*`` scalars from an events DataFrame.

    Args:
        rel_df (pd.DataFrame): Direction-matched events log DataFrame.

    Returns:
        dict[str, float]: Dictionary with ``delay_abs_std_act``,
            ``delay_abs_std_deact``, and ``delay_abs_std_overall``.
    """
    if rel_df.empty:
        return {
            "delay_abs_std_act": 0.0,
            "delay_abs_std_deact": 0.0,
            "delay_abs_std_overall": 0.0,
        }
    tp_rows = rel_df[rel_df["status"] == "TP"]
    act_d = (
        tp_rows.loc[tp_rows["event_type"] == "act", "delay_s"]
        .dropna()
        .astype(float)
        .tolist()
    )
    deact_d = (
        tp_rows.loc[tp_rows["event_type"] == "deact", "delay_s"]
        .dropna()
        .astype(float)
        .tolist()
    )
    return {
        "delay_abs_std_act": float(_summarize_abs_delay_std(act_d).item()),
        "delay_abs_std_deact": float(_summarize_abs_delay_std(deact_d).item()),
        "delay_abs_std_overall": float(
            _summarize_abs_delay_std(act_d + deact_d).item()
        ),
    }


def _reorder_event_metric_columns(cols: list[str]) -> list[str]:
    """Places new ``delay_abs_std_*`` and ``*_exact_*`` columns in ``SaveTestResultsCallback`` order.

    Args:
        cols (list[str]): Candidate DataFrame column names.

    Returns:
        list[str]: Reordered column names matching new-run CSV exports.
    """
    ordered_event_cols = [
        "precision_act",
        "recall_act",
        "F1score_act",
        "precision_deact",
        "recall_deact",
        "F1score_deact",
        "precision_overall",
        "recall_overall",
        "F1score_overall",
        "delay_mean_act",
        "delay_median_act",
        "delay_iqr_act",
        "delay_abs_mean_act",
        "delay_abs_std_act",
        "delay_mean_deact",
        "delay_median_deact",
        "delay_iqr_deact",
        "delay_abs_mean_deact",
        "delay_abs_std_deact",
        "delay_mean_overall",
        "delay_median_overall",
        "delay_iqr_overall",
        "delay_abs_mean_overall",
        "delay_abs_std_overall",
        "precision_exact_act",
        "recall_exact_act",
        "F1score_exact_act",
        "precision_exact_deact",
        "recall_exact_deact",
        "F1score_exact_deact",
        "precision_exact_overall",
        "recall_exact_overall",
        "F1score_exact_overall",
        "delay_mean_exact_act",
        "delay_median_exact_act",
        "delay_iqr_exact_act",
        "delay_abs_mean_exact_act",
        "delay_abs_std_exact_act",
        "delay_mean_exact_deact",
        "delay_median_exact_deact",
        "delay_iqr_exact_deact",
        "delay_abs_mean_exact_deact",
        "delay_abs_std_exact_deact",
        "delay_mean_exact_overall",
        "delay_median_exact_overall",
        "delay_iqr_exact_overall",
        "delay_abs_mean_exact_overall",
        "delay_abs_std_exact_overall",
    ]
    col_set = set(cols)
    event_set = set(ordered_event_cols)
    trailing_cols = [
        c for c in ("MAE", "MSE", "Accuracy", "loss") if c in col_set
    ]
    leading_cols = [
        c for c in cols if c not in event_set and c not in set(trailing_cols)
    ]
    present_event_cols = [c for c in ordered_event_cols if c in col_set]
    return leading_cols + present_event_cols + trailing_cols


def _merge_columns_into_csv(
    csv_path: Path,
    row_updates: list[dict[str, float]],
    overwrite_existing_cols: bool = False,
) -> bool:
    """Adds missing event/std metric columns into an existing summary CSV in place.

    Args:
        csv_path (Path): Target summary CSV path.
        row_updates (list[dict[str, float]]): Per-row mapping of new scalar metrics
            aligned cleanly by row index.
        overwrite_existing_cols (bool, optional): Overwrite values if columns already
            exist. Defaults to ``False``.

    Returns:
        bool: ``True`` if the CSV file was modified on disk.
    """
    df = pd.read_csv(csv_path)
    if len(df) != len(row_updates):
        raise ValueError(
            f"Row count mismatch updating {csv_path}: {len(df)} != {len(row_updates)}"
        )

    changed = False
    all_new_keys: list[str] = []
    for upd in row_updates:
        for k in upd:
            if k not in all_new_keys:
                all_new_keys.append(k)

    for key in all_new_keys:
        vals = [upd.get(key, float("nan")) for upd in row_updates]
        if key not in df.columns:
            df[key] = vals
            changed = True
        elif overwrite_existing_cols:
            df[key] = vals
            changed = True

    reordered = _reorder_event_metric_columns(list(df.columns))
    if reordered != list(df.columns):
        df = df[reordered]
        changed = True

    if changed:
        df.to_csv(csv_path, index=False)
    return changed


def backfill_exact_events_for_run(
    run_dir: Path,
    splits: list[str],
    overwrite_results: bool = False,
) -> dict[str, Any]:
    """Backfills exact-step events and summary/num_mics CSV columns purely on CPU.

    Generates missing ``<split>_events_exact.csv`` (and per-dataset variants when
    multiple datasets exist) from existing ``<split>_events.csv`` files, and adds the
    new ``delay_abs_std_*`` and ``*_exact_*`` columns to ``<split>_metrics_summary.csv``
    and ``<split>_metrics_by_num_mics.csv`` so completed runs match new runs identically
    without modifying any existing archived metric values or ``.npz`` predictions.

    Args:
        run_dir (Path): Timestamped run directory.
        splits (list[str]): Splits to process (subset of ``["val", "test"]``).
        overwrite_results (bool, optional): Recompute and overwrite exact CSVs and exact
            columns even if already present. Defaults to ``False``.

    Returns:
        dict[str, Any]: Per-split summary report.
    """
    cfg_path = run_dir / "logging" / ".hydra" / "config.yaml"
    cfg = cast(DictConfig, OmegaConf.load(cfg_path))
    est_cfg = cfg.model.get("source_count_estimator", {})
    is_causal = bool(est_cfg.get("causal", False))
    tf_cfg = cfg.get("transform", {})
    frame_shift_s = float(tf_cfg.get("frame_shift", 0.01))

    metrics_cfg = cfg.model.get("metrics_test", {}) or {}
    tef_cfg = metrics_cfg.get("TolerantEventF1", {}) or {}
    tol_s = float(tef_cfg.get("future_tolerance_time", None) or tef_cfg.get("tolerance_time", 1.0))
    past_tol_s = float(tef_cfg.get("past_tolerance_time", 0.0)) if is_causal else tol_s

    future_frames = int(round(tol_s / frame_shift_s))
    past_frames = int(round(past_tol_s / frame_shift_s))

    rep: dict[str, Any] = {"run": f"{run_dir.parent.name}/{run_dir.name}"}
    for split in splits:
        res_dir = run_dir / split / "results"
        rel_csv = res_dir / f"{split}_events.csv"
        exact_csv = res_dir / f"{split}_events_exact.csv"
        sum_csv = res_dir / f"{split}_metrics_summary.csv"
        nm_csv = res_dir / f"{split}_metrics_by_num_mics.csv"
        if not rel_csv.is_file():
            rep[split] = "missing_rel_events_csv"
            continue

        rel_df = pd.read_csv(rel_csv, low_memory=False)
        ex_summary, ex_df = recompute_exact_events_from_relative_df(
            rel_df,
            past_tolerance_frames=past_frames,
            future_tolerance_frames=future_frames,
            frame_shift_s=frame_shift_s,
        )
        wrote_exact_csv = False
        if overwrite_results or not exact_csv.is_file():
            ex_df.to_csv(exact_csv, index=False)
            wrote_exact_csv = True

        # Per-dataset exact event CSVs and summaries if multiple datasets exist
        has_ds_col = "dataset" in rel_df.columns
        ds_names = (
            [str(x) for x in rel_df["dataset"].dropna().unique()]
            if has_ds_col
            else []
        )
        per_ds_updates: dict[str, dict[str, float]] = {}
        if len(ds_names) > 1:
            for ds_name in ds_names:
                sub_rel = rel_df[rel_df["dataset"].astype(str) == ds_name]
                ds_ex_sum, ds_ex_df = recompute_exact_events_from_relative_df(
                    sub_rel,
                    past_tolerance_frames=past_frames,
                    future_tolerance_frames=future_frames,
                    frame_shift_s=frame_shift_s,
                )
                ds_ex_csv = res_dir / f"{split}_events_exact_{ds_name}.csv"
                if (overwrite_results or not ds_ex_csv.is_file()) and not ds_ex_df.empty:
                    ds_ex_df.to_csv(ds_ex_csv, index=False)
                    wrote_exact_csv = True
                per_ds_updates[ds_name] = {
                    **_compute_dir_delay_std_scalars(sub_rel),
                    **ds_ex_sum,
                }
        pooled_updates: dict[str, float] = {
            **_compute_dir_delay_std_scalars(rel_df),
            **ex_summary,
        }
        if len(ds_names) == 1:
            per_ds_updates[ds_names[0]] = pooled_updates

        updated_summary = False
        if sum_csv.is_file():
            sum_df = pd.read_csv(sum_csv)
            row_updates: list[dict[str, float]] = []
            for row_label in sum_df["dataset"].astype(str).tolist():
                if row_label in per_ds_updates:
                    row_updates.append(per_ds_updates[row_label])
                elif row_label == "overall_pooled":
                    row_updates.append(pooled_updates)
                elif row_label == "overall_macro" and per_ds_updates:
                    macro_upd = {
                        k: float(np.mean([u[k] for u in per_ds_updates.values()]))
                        for k in pooled_updates
                    }
                    row_updates.append(macro_upd)
                else:
                    row_updates.append(pooled_updates)
            updated_summary = _merge_columns_into_csv(
                sum_csv, row_updates, overwrite_existing_cols=overwrite_results
            )

        updated_nm = False
        if nm_csv.is_file():
            nm_df = pd.read_csv(nm_csv)
            nm_updates: list[dict[str, float]] = []
            has_nm_in_rel = "num_mics" in rel_df.columns
            for _, nm_row in nm_df.iterrows():
                sub = rel_df
                if has_ds_col and "dataset" in nm_row and pd.notna(nm_row["dataset"]):
                    sub = sub[sub["dataset"].astype(str) == str(nm_row["dataset"])]
                if has_nm_in_rel and "num_mics" in nm_row and pd.notna(nm_row["num_mics"]):
                    sub = sub[sub["num_mics"].dropna().astype(int).reindex(sub.index, fill_value=-1) == int(nm_row["num_mics"])]
                nm_ex_sum, _ = recompute_exact_events_from_relative_df(
                    sub,
                    past_tolerance_frames=past_frames,
                    future_tolerance_frames=future_frames,
                    frame_shift_s=frame_shift_s,
                )
                nm_updates.append({**_compute_dir_delay_std_scalars(sub), **nm_ex_sum})
            updated_nm = _merge_columns_into_csv(
                nm_csv, nm_updates, overwrite_existing_cols=overwrite_results
            )

        rep[split] = {
            "exact_rows": int(len(ex_df)),
            "exact_F1_pct": round(100.0 * ex_summary["F1score_exact_overall"], 2),
            "wrote_exact_csv": wrote_exact_csv,
            "updated_summary_csv": updated_summary,
            "updated_num_mics_csv": updated_nm,
        }
    return rep


def parse_args() -> argparse.Namespace:
    """Parses command-line options."""
    parser = argparse.ArgumentParser(
        description="Backfill and verify stitched val/test frame logits for completed runs."
    )
    parser.add_argument(
        "--outputs-root",
        type=str,
        default=str(PROJECT_ROOT / "outputs"),
        help="Root outputs directory (default: <repo>/outputs).",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="source_counting",
        help="Task subdirectory under outputs/ (default: source_counting).",
    )
    parser.add_argument(
        "--exp",
        type=str,
        default="J3_cornell_ami_baselines",
        help="Experiment directory name under outputs/<task>/.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        action="append",
        default=None,
        help="Explicit timestamped run directory (repeatable; overrides --exp).",
    )
    parser.add_argument(
        "--run-glob",
        type=str,
        default=None,
        help="Optional glob pattern filtering run names (e.g. '*noncausal*').",
    )
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        choices=["val", "test"],
        default=["val", "test"],
        help="Evaluation splits to extract/verify (default: val test).",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="0",
        help="GPU ID (e.g. '0') or comma-separated list (e.g. '0,1'), or 'cpu' (default: '0').",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Max recording-aligned inference batch size (default: 16).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes per GPU (default: 0 for direct mmap slicing).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="Max OpenMP/MKL/PyTorch CPU threads per process (default: 4, prevents CPU saturation).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for unnormalized logits (default: float16).",
    )
    parser.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable live tqdm progress bars (enabled by default for tmux/terminal monitoring).",
    )
    parser.add_argument(
        "--list-status",
        action="store_true",
        help="Print a read-only table of existing vs. missing artifacts and exit immediately.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract and overwrite existing *_frame_outputs*.npz files.",
    )
    parser.add_argument(
        "--overwrite-results",
        action="store_true",
        help="Allow overwriting existing CSV/JSON/NPY files in <split>/results/.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing .npz and CSV outputs without running inference.",
    )
    parser.add_argument(
        "--backfill-exact-events",
        action="store_true",
        help="CPU-only: generate <split>_events_exact.csv from existing <split>_events.csv without touching other files.",
    )
    parser.add_argument(
        "--_worker-report-json",
        type=str,
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def _resolve_device_list(gpus_arg: str, verify_only: bool) -> list[str]:
    """Resolves worker device specs from ``--gpus``."""
    if verify_only:
        return ["cpu"] * min(4, max(1, os.cpu_count() or 1))
    if gpus_arg.strip().lower() == "cpu":
        return ["cpu"]
    if gpus_arg.strip().lower() == "auto":
        if not torch.cuda.is_available():
            return ["cpu"]
        free_gpus: list[str] = []
        for idx in range(torch.cuda.device_count()):
            free_b, _ = torch.cuda.mem_get_info(idx)
            if free_b >= 6 * (1024**3):
                free_gpus.append(str(idx))
        return free_gpus if free_gpus else ["0"]
    return [tok.strip() for tok in gpus_arg.split(",") if tok.strip()]


def main() -> int:
    """Main CLI orchestration across discovered run directories."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s][%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    run_dirs = discover_completed_runs(
        outputs_root=Path(args.outputs_root),
        task=args.task,
        exp=args.exp,
        explicit_run_dirs=args.run_dir,
        run_glob=args.run_glob,
    )
    if not run_dirs:
        log.error("No completed run directories matched the given filters.")
        return 1

    if args.list_status:
        print_runs_status_table(run_dirs)
        return 0

    if args.backfill_exact_events:
        for rdir in run_dirs:
            rep = backfill_exact_events_for_run(
                rdir,
                splits=list(args.splits),
                overwrite_results=args.overwrite_results,
            )
            log.info(f"[ExactEvents] {rep}")
        return 0

    devices = _resolve_device_list(args.gpus, verify_only=args.verify_only)
    show_pbar = (not args.no_progress_bar) and (len(devices) == 1 or len(run_dirs) == 1)
    # Schedule single-channel LogMel runs first (largest chunk count due to 8x test mic expansion)
    ordered_runs = sorted(
        run_dirs,
        key=lambda p: (0 if "logmel_transformer" in p.parent.name else 1, str(p)),
    )

    log.info(
        f"Discovered {len(ordered_runs)} completed run(s) | splits={args.splits} | "
        f"workers={devices} | cpu_threads={args.cpu_threads} | verify_only={args.verify_only}"
    )

    t0 = time.perf_counter()
    reports: list[dict[str, Any]] = []
    errors: list[tuple[str, str]] = []

    if args._worker_report_json:
        assert len(ordered_runs) == 1
        rep = _process_single_run(
            run_dir_str=str(ordered_runs[0]),
            device_spec=devices[0],
            splits=list(args.splits),
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            cpu_threads=args.cpu_threads,
            predictions_dtype=args.dtype,
            overwrite_predictions=args.overwrite,
            overwrite_results=args.overwrite_results,
            show_progress_bar=not args.no_progress_bar,
            verify_only=args.verify_only,
        )
        Path(args._worker_report_json).write_text(
            json.dumps(rep), encoding="utf-8"
        )
        return 0

    if args.verify_only:
        for rdir in ordered_runs:
            try:
                reports.append(
                    _process_single_run(
                        run_dir_str=str(rdir),
                        device_spec="cpu",
                        splits=list(args.splits),
                        batch_size=args.batch_size,
                        num_workers=args.num_workers,
                        cpu_threads=args.cpu_threads,
                        predictions_dtype=args.dtype,
                        overwrite_predictions=args.overwrite,
                        overwrite_results=args.overwrite_results,
                        show_progress_bar=False,
                        verify_only=True,
                    )
                )
            except Exception as exc:
                errors.append((str(rdir), f"{type(exc).__name__}: {exc}"))
    elif len(devices) == 1 or len(ordered_runs) == 1:
        for rdir in ordered_runs:
            try:
                rep = _process_single_run(
                    run_dir_str=str(rdir),
                    device_spec=devices[0],
                    splits=list(args.splits),
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    cpu_threads=args.cpu_threads,
                    predictions_dtype=args.dtype,
                    overwrite_predictions=args.overwrite,
                    overwrite_results=args.overwrite_results,
                    show_progress_bar=show_pbar,
                    verify_only=False,
                )
                reports.append(rep)
            except Exception as exc:
                log.exception(f"Failed processing {rdir}")
                errors.append((str(rdir), f"{type(exc).__name__}: {exc}"))
    else:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="extract_eval_") as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            pending = list(ordered_runs)
            # active maps gpu_id -> (Popen, run_dir, report_json_path)
            active: dict[str, tuple[subprocess.Popen[str], Path, Path]] = {}
            job_counter = 0

            def _launch_next(gpu_id: str) -> None:
                nonlocal job_counter
                if not pending:
                    return
                rdir = pending.pop(0)
                job_counter += 1
                rep_json = tmp_dir / f"rep_{job_counter}.json"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--run-dir",
                    str(rdir),
                    "--gpus",
                    gpu_id,
                    "--batch-size",
                    str(args.batch_size),
                    "--num-workers",
                    str(args.num_workers),
                    "--cpu-threads",
                    str(args.cpu_threads),
                    "--dtype",
                    str(args.dtype),
                    "--no-progress-bar",
                    "--_worker-report-json",
                    str(rep_json),
                    "--splits",
                    *list(args.splits),
                ]
                if args.overwrite:
                    cmd.append("--overwrite")
                if args.overwrite_results:
                    cmd.append("--overwrite-results")
                env = dict(os.environ)
                for _k in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                ):
                    env[_k] = str(args.cpu_threads)
                if gpu_id != "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                log.info(
                    f"[Scheduler] Assigning {rdir.parent.name}/{rdir.name} -> GPU {gpu_id}"
                )
                proc = subprocess.Popen(cmd, env=env, text=True)
                active[gpu_id] = (proc, rdir, rep_json)

            for gpu_id in devices[: len(ordered_runs)]:
                _launch_next(gpu_id)

            while active:
                finished_gpus: list[str] = []
                for gpu_id, (proc, rdir, rep_json) in active.items():
                    ret = proc.poll()
                    if ret is not None:
                        finished_gpus.append(gpu_id)
                        if ret == 0 and rep_json.is_file():
                            reports.append(
                                json.loads(rep_json.read_text(encoding="utf-8"))
                            )
                        else:
                            errors.append(
                                (
                                    str(rdir),
                                    f"Subprocess on GPU {gpu_id} exited with code {ret}",
                                )
                            )
                for gpu_id in finished_gpus:
                    active.pop(gpu_id, None)
                    _launch_next(gpu_id)
                if active:
                    time.sleep(1.0)

    elapsed_total = time.perf_counter() - t0
    print("\n" + "=" * 108)
    print(
        f"Eval Frame-Output Summary ({len(reports)}/{len(ordered_runs)} succeeded in {elapsed_total:.1f}s)"
    )
    print("=" * 108)
    for rep in sorted(reports, key=lambda r: str(r.get("run", ""))):
        v_info = rep.get("val", {})
        t_info = rep.get("test", {})
        v_str = (
            f"val: {v_info['frames']:,}f ({v_info['size_mb']:.1f}MB, loss={v_info['loss']:.4f}, mAP={v_info['mAP']*100:.2f}%)"
            if v_info
            else "val: -"
        )
        t_str = (
            f"test: {t_info['frames']:,}f ({t_info['size_mb']:.1f}MB, mAP={t_info['mAP']*100:.2f}%, max_csv_diff={t_info['max_diff_vs_archived_csv']:.1e})"
            if t_info
            else "test: -"
        )
        print(f"  {rep['run']:<72} | {v_str} | {t_str}")
    print("=" * 108)

    if errors:
        log.error(f"{len(errors)} run(s) failed verification/extraction:")
        for rdir_str, err_msg in errors:
            log.error(f"  - {rdir_str}: {err_msg.splitlines()[0]}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
