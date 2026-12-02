"""Shared context-resolution and logger-summary utilities for profiling callbacks."""

import logging
import math
from typing import Any

import torch
from lightning.pytorch import LightningModule, Trainer

log = logging.getLogger(__name__)


def build_default_mic_pos(
    num_channels: int,
    batch_size: int = 1,
    radius: float = 0.10,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Builds canonical 3D circular microphone coordinates for synthetic profiling batches.

    Args:
        num_channels (int): Number of microphone channels ``M``.
        batch_size (int, optional): Batch size ``B``. Defaults to ``1``.
        radius (float, optional): Circular array radius in meters. Defaults to ``0.10``.
        device (torch.device | str, optional): Target torch device. Defaults to ``"cpu"``.

    Returns:
        torch.Tensor: Coordinate tensor of shape ``(batch_size, num_channels, 3)``
            with ``dtype=torch.float32``.
    """
    m = max(1, int(num_channels))
    angles = torch.linspace(
        0.0, 2.0 * math.pi * (m - 1) / m, steps=m, device=device, dtype=torch.float32
    )
    coords = torch.zeros((m, 3), device=device, dtype=torch.float32)
    coords[:, 0] = float(radius) * torch.cos(angles)
    coords[:, 1] = float(radius) * torch.sin(angles)
    return coords.unsqueeze(0).expand(int(batch_size), m, 3).contiguous()


def is_callback_enabled(
    pl_module: LightningModule, attr_name: str, default: bool = True
) -> bool:
    """Checks whether a model-level callback toggle is enabled.

    Args:
        pl_module (LightningModule): Active PyTorch Lightning module.
        attr_name (str): Attribute/hyperparameter name (e.g., ``"check_causality"``).
        default (bool, optional): Fallback value if not configured on the module.
            Defaults to ``True``.

    Returns:
        bool: ``True`` if enabled, ``False`` otherwise.
    """
    flag = getattr(pl_module, attr_name, None)
    if flag is None and hasattr(pl_module, "hparams"):
        flag = pl_module.hparams.get(attr_name, default)
    if flag is None:
        return bool(default)
    return bool(flag)


def resolve_profile_context(
    trainer: Trainer | None,
    pl_module: LightningModule,
    eval_window_s: float | None = None,
    default_num_channels: int = 8,
) -> dict[str, Any]:
    """Resolves channel count, STFT geometry, and evaluation window settings.

    Ensures ``CausalityCheckCallback`` and ``ComplexityProfilerCallback`` measure
    against identical input dimensions, sampling rates, and sliding-window hops.

    Args:
        trainer (Trainer | None): Active PyTorch Lightning trainer, if attached.
        pl_module (LightningModule): Active PyTorch Lightning module.
        eval_window_s (float | None, optional): Explicit evaluation window duration
            in seconds overriding the attached DataModule. Defaults to ``None``.
        default_num_channels (int, optional): Fallback microphone count when neither
            the model nor DataModule exposes channel count. Defaults to ``8``.

    Returns:
        dict[str, Any]: Resolved context dictionary with ``num_channels``, ``fs``,
            ``hop_length``, ``nfft``, ``frame_length_s``, ``frame_shift_s``,
            ``eval_window_s``, ``eval_hop_s``, and ``num_samples``.
    """
    dm = getattr(trainer, "datamodule", None) if trainer is not None else None

    # 1. Resolve effective channel count M
    if bool(getattr(pl_module, "is_single_channel_system", False)):
        num_channels = 1
    elif getattr(pl_module, "num_mics", None) is not None and int(
        getattr(pl_module, "num_mics")
    ) >= 1:
        num_channels = int(getattr(pl_module, "num_mics"))
    else:
        num_channels = int(getattr(pl_module, "num_channels", 0) or 0)
        if num_channels < 1 and dm is not None:
            for ds_attr in ("val_ds", "test_ds", "train_ds"):
                ds = getattr(dm, ds_attr, None)
                rec_mics = getattr(ds, "recording_num_mics", None)
                if isinstance(rec_mics, dict) and rec_mics:
                    first_m = int(next(iter(rec_mics.values())))
                    if first_m >= 1:
                        num_channels = first_m
                        break
        if num_channels < 1:
            num_channels = max(1, int(default_num_channels))

    # 2. Resolve STFT framing parameters
    tf = getattr(pl_module, "transform", None)
    if tf is not None:
        fs = int(tf.sampling_frequency)
        hop_length = max(1, int(tf.hop_length))
        nfft = max(1, int(tf.nfft))
        frame_length_s = float(tf.frame_length)
        frame_shift_s = float(tf.frame_shift)
    else:
        fs = int(getattr(pl_module, "fs", 16000))
        hop_length = 1
        nfft = 1
        frame_length_s = 1.0 / float(fs)
        frame_shift_s = 1.0 / float(fs)

    # 3. Resolve evaluation window duration and hop
    dm_eval_win = getattr(dm, "eval_chunk_length_s", None) if dm is not None else None
    dm_train_win = getattr(dm, "chunk_length_s", None) if dm is not None else None
    if eval_window_s is not None:
        resolved_win_s = float(eval_window_s)
    elif dm_eval_win is not None:
        resolved_win_s = float(dm_eval_win)
    elif dm_train_win is not None:
        resolved_win_s = float(dm_train_win)
    else:
        resolved_win_s = 3.0

    if dm is not None and dm_eval_win is not None:
        dm_ctx = getattr(dm, "eval_min_context_s", None)
    elif dm is not None:
        dm_ctx = getattr(dm, "min_context_s", None)
    else:
        dm_ctx = None

    resolved_ctx_s = float(dm_ctx) if dm_ctx is not None else 0.5 * resolved_win_s
    eval_hop_s = max(frame_shift_s, resolved_win_s - resolved_ctx_s)
    num_samples = max(hop_length, int(round(resolved_win_s * fs)))

    return {
        "num_channels": num_channels,
        "fs": fs,
        "hop_length": hop_length,
        "nfft": nfft,
        "frame_length_s": frame_length_s,
        "frame_shift_s": frame_shift_s,
        "eval_window_s": resolved_win_s,
        "eval_hop_s": eval_hop_s,
        "num_samples": num_samples,
    }


def log_summary_dict(
    trainer: Trainer | None, prefix: str, payload: dict[str, Any]
) -> None:
    """Safely writes scalar profiling metrics to the attached experiment logger summary.

    Supports online and offline ``WandbLogger`` instances via ``trainer.logger``
    without touching global ``wandb.run`` when no WandB logger is configured.

    Args:
        trainer (Trainer | None): Active PyTorch Lightning trainer.
        prefix (str): Summary key prefix (e.g., ``"complexity"`` or ``"causality"``).
        payload (dict[str, Any]): Flat metric dictionary to log.
    """
    if trainer is None:
        return
    logger = getattr(trainer, "logger", None)
    if logger is None:
        return
    exp = getattr(logger, "experiment", None)
    summary = getattr(exp, "summary", None) if exp is not None else None
    if summary is None:
        return

    for key, val in payload.items():
        if isinstance(val, (bool, int, float, str)):
            summary[f"{prefix}/{key}"] = val


def sync_combined_end_to_end_latency(pl_module: LightningModule) -> None:
    """Updates combined streaming end-to-end latency on ``pl_module.complexity_metrics``.

    Combines ``streaming_sample_to_label_latency_ms`` from ``causality_metrics``
    with wall-clock single-window inference times from ``complexity_metrics`` once
    both dictionaries are available on ``pl_module``.

    Args:
        pl_module (LightningModule): Active PyTorch Lightning module.
    """
    comp = getattr(pl_module, "complexity_metrics", None)
    caus = getattr(pl_module, "causality_metrics", None)
    if not isinstance(comp, dict) or not isinstance(caus, dict):
        return

    alg_ms = caus.get("streaming_sample_to_label_latency_ms")
    if not isinstance(alg_ms, (int, float)):
        return

    cpu_ms = comp.get("cpu_1t_time_ms_mean")
    if isinstance(cpu_ms, (int, float)):
        comp["end_to_end_latency_cpu_1t_ms"] = float(alg_ms) + float(cpu_ms)

    gpu_ms = comp.get("gpu_time_ms_mean")
    if isinstance(gpu_ms, (int, float)):
        comp["end_to_end_latency_gpu_ms"] = float(alg_ms) + float(gpu_ms)
