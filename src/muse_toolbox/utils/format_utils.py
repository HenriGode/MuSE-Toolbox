"""Formatting and Hydra run-naming utilities for MuSE-Toolbox."""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from omegaconf import OmegaConf

log = logging.getLogger(__name__)


def target_to_name(target_str: str | None) -> str:
    """Extracts a clean lowercase identifier from a Hydra ``_target_`` string.

    Avoids relying on ``hydra:runtime.choices`` (which can break on HPC/Submitit
    worker nodes) by deriving the name directly from the resolved class path.

    Args:
        target_str (str | None): Fully qualified Python import path from Hydra's
            ``_target_`` field.

    Returns:
        str: Normalized lowercase component name (e.g., ``"logmel"``, ``"csipd"``,
            ``"transformer"``).
    """
    if not target_str:
        return "unknown"
    name = str(target_str).split(".")[-1].lower()
    for suffix in (
        "_feature_extractor",
        "featureextractor",
        "_feature_encoder",
        "featureencoder",
        "channelcombinator",
        "_estimator",
        "estimator",
    ):
        name = name.replace(suffix, "")
    name = name.strip("_")
    if name.startswith("selfattention"):
        return "self_attention"
    return name or "unknown"


def _format_feature_extractor_name(fe_cfg: Mapping[str, Any] | None) -> str | None:
    """Formats a feature extractor config node into a concise run-name token.

    Args:
        fe_cfg (Mapping[str, Any] | None): Feature extractor config mapping.

    Returns:
        str | None: Short feature tag (e.g., ``"logmel"``, ``"csipd"``,
            ``"logmel_all"``), or ``None`` if absent.
    """
    if not fe_cfg or not isinstance(fe_cfg, Mapping):
        return None
    target = fe_cfg.get("_target_")
    if not target:
        return None
    base = target_to_name(str(target))
    if base == "stacked":
        sub_fes = fe_cfg.get("feature_extractors")
        if sub_fes:
            sub_names = [
                n
                for sub in sub_fes
                if (n := _format_feature_extractor_name(sub)) is not None
            ]
            if sub_names:
                return "+".join(sub_names)
    mode = fe_cfg.get("mode")
    mode_str = str(mode).strip().lower() if isinstance(mode, str) else ""
    if base in {"logmel", "purestft"} and mode_str == "all":
        return f"{base}_all"
    if base in {"ipd", "csipd", "psc"}:
        if mode_str == "furthest":
            num_pairs = int(fe_cfg.get("num_pairs", 4) or 4)
            return f"{base}_fur{num_pairs}"
        if mode_str == "ref":
            return f"{base}_ref"
    return base


def build_run_name(
    dataset_cfg: Mapping[str, Any] | None,
    model_cfg: Mapping[str, Any] | None,
) -> str:
    """Constructs a unique, filesystem-safe run name from dataset and model configs.

    Automatically encodes dataset ID, AMI 8-channel filtering (``only_8ch_circular``),
    primary and conditioning feature extractors, estimator type, fusion mode
    (``early`` / ``film``), causality (``causal`` / ``noncausal``), and optional
    channel-permutation augmentation (``perm``). Also supports RTF estimation
    configs cleanly.

    Args:
        dataset_cfg (Mapping[str, Any] | None): Resolved ``dataset`` config subtree.
        model_cfg (Mapping[str, Any] | None): Resolved ``model`` config subtree.

    Returns:
        str: Descriptive run name suitable for WandB and Hydra output directories.
    """
    parts: list[str] = []

    # 1. Dataset identifier (+ AMI 8-ch circular filter & single pinned sub-array tag)
    if isinstance(dataset_cfg, Mapping):
        ds_id = str(dataset_cfg.get("id", "unknown")).strip()
        if ds_id:
            parts.append(ds_id)
        if bool(dataset_cfg.get("only_8ch_circular", False)):
            parts.append("8ch")
        named_arrs = dataset_cfg.get("named_mic_arrays")
        if (
            isinstance(named_arrs, Sequence)
            and not isinstance(named_arrs, (str, bytes))
            and len(named_arrs) == 1
        ):
            pinned = str(named_arrs[0]).strip()
            if pinned and pinned not in ds_id:
                parts.append(pinned)

    if not isinstance(model_cfg, Mapping):
        return "_".join(parts) if parts else "run"

    # 2. Source counting models (feature_extractor + source_count_estimator)
    fe_cfg = model_cfg.get("feature_extractor")
    if isinstance(fe_cfg, Mapping) and fe_cfg.get("_target_"):
        fe_name = _format_feature_extractor_name(fe_cfg) or "unknown"
        cond_cfg = model_cfg.get("cond_feature_extractor")
        cond_name = _format_feature_extractor_name(cond_cfg)
        parts.append(f"{fe_name}+{cond_name}" if cond_name else fe_name)

        est_cfg = model_cfg.get("source_count_estimator")
        if isinstance(est_cfg, Mapping) and est_cfg.get("_target_"):
            est_name = target_to_name(str(est_cfg.get("_target_")))
            fusion_mode = est_cfg.get("fusion_mode")
            if fusion_mode is not None and str(fusion_mode).strip():
                fm = str(fusion_mode).strip().lower()
                if est_name == "fusiontransformer":
                    parts.append(f"transformer_{fm}")
                else:
                    parts.append(f"{est_name}_{fm}")
            else:
                parts.append(est_name)

            causal_flag = est_cfg.get("causal")
            if causal_flag is not None:
                parts.append("causal" if bool(causal_flag) else "noncausal")

            has_ctx_cfg = any(
                k in est_cfg
                for k in ("past_context_frames", "future_context_frames", "chunk_size")
            )
            if has_ctx_cfg and (
                est_cfg.get("past_context_frames") is not None
                or est_cfg.get("chunk_size") is not None
                or est_cfg.get("future_context_frames") is not None
            ):
                is_c = bool(causal_flag) if causal_flag is not None else False
                raw_past = (
                    est_cfg.get("past_context_frames")
                    if est_cfg.get("past_context_frames") is not None
                    else est_cfg.get("chunk_size")
                )
                past = 7 if raw_past is None else int(raw_past)
                raw_fut = est_cfg.get("future_context_frames")
                fut = (0 if is_c else past) if raw_fut is None else int(raw_fut)
                n_ctx = past + 1 + fut
                if is_c and n_ctx != 8:
                    parts.append(f"ctx{n_ctx}")
                elif not is_c:
                    if past != fut:
                        parts.append(f"ctx{past}p{fut}f")
                    elif n_ctx != 15:
                        parts.append(f"ctx{n_ctx}")

            subsample_val = est_cfg.get("subsample")
            if subsample_val is not None and int(subsample_val) != 1:
                parts.append(f"sub{int(subsample_val)}")

        if bool(model_cfg.get("permute_channels", False)):
            parts.append("perm")

        return "_".join(parts)

    # 3. RTF estimation models fallback
    rtf_est_cfg = model_cfg.get("rtf_estimator")
    if isinstance(rtf_est_cfg, Mapping) and rtf_est_cfg.get("_target_"):
        parts.append(target_to_name(str(rtf_est_cfg.get("_target_"))))
        bf_type = model_cfg.get("bf_type")
        if bf_type:
            parts.append(str(bf_type).strip().lower())
        return "_".join(parts)

    # 4. Generic fallback
    if model_cfg.get("_target_"):
        parts.append(target_to_name(str(model_cfg.get("_target_"))))
    return "_".join(parts) if parts else "run"


def register_hydra_resolvers() -> None:
    """Registers custom OmegaConf resolvers (``tname`` and ``run_name``) for Hydra."""
    OmegaConf.register_new_resolver("tname", target_to_name, replace=True)
    OmegaConf.register_new_resolver("run_name", build_run_name, replace=True)


def format_memory(memory_bytes: int) -> str:
    """Formats a memory size in bytes into a human-readable string.

    Args:
        memory_bytes (int): The memory size in bytes.

    Returns:
        str: Formatted string (e.g., '1.50 MB').
    """
    if memory_bytes < 2**10:
        return f"{memory_bytes} B"
    elif memory_bytes < 2**20:
        return f"{memory_bytes / 2**10:.2f} KB"
    elif memory_bytes < 2**30:
        return f"{memory_bytes / 2**20:.2f} MB"
    else:
        return f"{memory_bytes / 2**30:.2f} GB"


def format_flops(flops: float) -> str:
    """Formats a FLOPS count into a human-readable string.

    Args:
        flops (float): The number of floating point operations.

    Returns:
        str: Formatted string (e.g., '2.50 MFLOPS').
    """
    if flops < 1e3:
        return f"{flops:.2f} FLOPS"
    if flops < 1e6:
        return f"{flops / 1e3:.2f} KFLOPS"
    elif flops < 1e9:
        return f"{flops / 1e6:.2f} MFLOPS"
    else:
        return f"{flops / 1e9:.2f} GFLOPS"


def format_parameters(params: int | float) -> str:
    """Formats a parameter count into a human-readable string.

    Args:
        params (int | float): The number of parameters.

    Returns:
        str: Formatted string (e.g., '10.50 M').
    """
    if params < 1e3:
        return f"{params:.2f}"
    if params < 1e6:
        return f"{params / 1e3:.2f} K"
    elif params < 1e9:
        return f"{params / 1e6:.2f} M"
    else:
        return f"{params / 1e9:.2f} B"


def format_time(seconds: float, detailed: bool = False, levels: int = 3) -> str:
    """Formats a time duration into a human-readable string (ns to weeks).

    Args:
        seconds (float): Time duration in seconds.
        detailed (bool): If True, formats using up to `levels` tiers of units for times >= 1s (e.g. '3 weeks 2 days').
        levels (int): Maximum number of unit levels to show (1 to 6). e.g. levels=3 shows (week, day, hour).

    Returns:
        str: Formatted string (e.g., '2.50 ms', '1.50 h', '3 weeks 2 days').
    """
    if seconds < 1e-6:
        return f"{seconds * 1e9:.2f} ns"
    if seconds < 1e-3:
        return f"{seconds * 1e6:.2f} \u03bcs"  # microseconds (μs)
    if seconds < 1.0:
        return f"{seconds * 1e3:.2f} ms"
        
    if not detailed:
        if seconds < 60.0:
            return f"{seconds:.2f} s"
        if seconds < 3600.0:
            return f"{seconds / 60.0:.2f} min"
        if seconds < 86400.0:
            return f"{seconds / 3600.0:.2f} h"
        if seconds < 604800.0:
            return f"{seconds / 86400.0:.2f} days"
        return f"{seconds / 604800.0:.2f} weeks"

    units = [
        ("week", 604800.0),
        ("day", 86400.0),
        ("hour", 3600.0),
        ("min", 60.0),
        ("s", 1.0)
    ]
    
    parts = []
    rem_seconds = seconds
    first_idx = -1
    
    for i, (name, factor) in enumerate(units):
        if first_idx == -1:
            if rem_seconds >= factor or (name == "s" and rem_seconds > 0):
                first_idx = i
            else:
                continue
                
        # Stop if we've consumed the allowed number of levels
        if i >= first_idx + levels:
            break
            
        if name == "s":
            # The 6th level effectively means "allow decimals on seconds"
            # If our permitted levels extend beyond index 4 (s), we can show decimals.
            allow_decimals = (first_idx + levels > 5)
            val = rem_seconds
            if not allow_decimals:
                val = int(val)
            if val > 0:
                parts.append((val, name))
        else:
            val = int(rem_seconds // factor)
            if val > 0:
                parts.append((val, name))
            rem_seconds -= val * factor

    formatted_parts = []
    for val, name in parts:
        if name == "s" and isinstance(val, float):
            val_str = f"{val:.3f}".rstrip('0').rstrip('.') if '.' in f"{val:.3f}" else f"{val}"
            name_str = "s"
        else:
            val_str = str(val)
            name_str = name if val == 1 or name == "s" else name + "s"
        formatted_parts.append(f"{val_str} {name_str}")
        
    return " ".join(formatted_parts) if formatted_parts else "0 s"
