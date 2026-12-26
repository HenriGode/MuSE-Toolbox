#!/usr/bin/env python3
"""Resource-bounded CLI for preset evaluation and val-tuned temporal post-processing.

Evaluates causal, bounded-lag, and non-causal temporal post-processors (plus
multi-stage cascades) directly over stitched ``val_frame_outputs.npz`` and
``test_frame_outputs*.npz`` logits without touching raw results or checkpoints.

Key performance features:
  - Numba-compiled sequence kernels + cached ground-truth transitions.
  - Skips ``AveragePrecision`` and DataFrame materialization during inner ``val``
    hyperparameter grid sweeps, computing full ``AP`` + event logs once for the
    winning configuration on ``val`` and ``test``.
  - Bounded multi-process validation grid search (``--workers`` x ``--cpu-threads``).
  - Optional GPU-accelerated ``AveragePrecision`` sorting (``--ap-device auto``).
  - Live nested ``tqdm`` progress bars with running best scores and ETA for ``tmux``.

Usage examples:
    # Read-only status table of existing runs and postprocessed outputs
    /home/henrig/.conda/envs/j3/bin/python scripts/run_postprocessing.py \\
        --exp J3_cornell_ami_baselines --list-status

    # Tune all applicable post-processor families on val and evaluate winners on test
    /home/henrig/.conda/envs/j3/bin/python scripts/run_postprocessing.py \\
        --exp J3_cornell_ami_baselines --tune-on-val \\
        --workers 6 --cpu-threads 2 --ap-device auto

    # Evaluate fixed preset post-processors across all runs
    /home/henrig/.conda/envs/j3/bin/python scripts/run_postprocessing.py \\
        --exp J3_cornell_ami_baselines --presets all_applicable \\
        --cpu-threads 4 --ap-device auto
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fnmatch
import itertools
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import sys
from typing import Any
import warnings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("PROJECT_ROOT", str(PROJECT_ROOT))
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning:pydantic._internal._generate_schema")
warnings.filterwarnings("ignore", module=r"pydantic\._internal\._generate_schema")


def _extract_early_cpu_threads(argv: list[str], default: int = 2) -> int:
    """Parses ``--cpu-threads`` before NumPy/PyTorch import to cap BLAS/OMP pools."""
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


_EARLY_CPU_THREADS = _extract_early_cpu_threads(sys.argv[1:], default=2)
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

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch
from tqdm import tqdm

from muse_toolbox.metrics.source_counting.confusionMatrix import (
    compute_classification_metrics_from_cm,
)
from muse_toolbox.models.source_counting.postprocessors import (
    BasePostProcessor,
    CascadePostProcessor,
    CausalHysteresisPostProcessor,
    MarkovPostProcessor,
    TemporalSmoothingPostProcessor,
    resolve_postprocessor,
)
from muse_toolbox.models.source_counting.postprocessors.runner import (
    PreparedTuningSplit,
    evaluate_postprocessor_on_dataset_streams,
    prepare_tuning_split,
    resolve_run_eval_metadata,
    save_postprocessed_split_outputs,
    score_postprocessor_on_prepared_split,
)
from muse_toolbox.utils.frame_outputs import iter_recording_frame_outputs

log = logging.getLogger("run_postprocessing")

CAUSAL_PRESET_NAMES: tuple[str, ...] = (
    "causal_hmm_0995",
    "causal_ema_150",
    "causal_rect_300",
    "cascade_ema150_hmm0995",
    "causal_hysteresis_100",
)

NONCAUSAL_PRESET_NAMES: tuple[str, ...] = (
    "boxcar_w310",
    "boxcar_w510",
    "sticky_viterbi_6",
    "cascade_boxcar510_viterbi6",
    "fixed_lag_viterbi_200",
)

CAUSAL_TUNE_FAMILIES: tuple[str, ...] = (
    "causal_hmm",
    "causal_ema",
    "causal_rect",
    "cascade_ema_hmm",
    "causal_hysteresis",
)

NONCAUSAL_TUNE_FAMILIES: tuple[str, ...] = (
    "boxcar_centered",
    "sticky_viterbi",
    "cascade_boxcar_viterbi",
    "fixed_lag_viterbi",
)

ALL_TUNE_FAMILIES: tuple[str, ...] = CAUSAL_TUNE_FAMILIES + NONCAUSAL_TUNE_FAMILIES

# Per-worker LRU-1 validation cache to avoid reloading val_frame_outputs.npz per candidate
_WORKER_CACHE: dict[str, Any] = {
    "key": None,
    "prepared": None,
    "pooled_recs": None,
}


class _TqdmLoggingHandler(logging.Handler):
    """Routes standard logging lines through ``tqdm.write`` so progress bars stay intact."""

    def emit(self, record: logging.LogRecord) -> None:
        """Formats and emits a log record above active tqdm bars."""
        try:
            msg = self.format(record)
            tqdm.write(msg, file=sys.stderr)
        except Exception:  # pragma: no cover
            self.handleError(record)


def warmup_numba_kernels() -> None:
    """Pre-compiles and caches all Numba sequence kernels before spawning workers."""
    dummy = torch.zeros((8, 5), dtype=torch.float32)
    dummy[:, 1] = 1.5
    for pp in (
        MarkovPostProcessor(decoding_mode="forward_filter", stay_prob=0.99),
        MarkovPostProcessor(decoding_mode="viterbi", transition_mode="step_penalized"),
        MarkovPostProcessor(
            decoding_mode="fixed_lag_viterbi",
            transition_mode="step_penalized",
            lookahead_frames=2,
        ),
        TemporalSmoothingPostProcessor(mode="ema", causal=True, tau_ms=100.0),
        TemporalSmoothingPostProcessor(mode="ema", causal=False, tau_ms=100.0),
        CausalHysteresisPostProcessor(min_dwell_frames=2, min_prob_margin=0.05),
    ):
        _ = pp.process_recording(dummy)


def resolve_ap_device(
    requested: str = "auto",
    min_free_gib: float = 4.0,
) -> torch.device:
    """Resolves the device used for corpus-level ``AveragePrecision`` PR-curve sorting.

    Args:
        requested (str, optional): ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"cuda:<id>"``.
            Defaults to ``"auto"``.
        min_free_gib (float, optional): Minimum free VRAM in GiB required when
            ``requested="auto"`` selects an idle GPU. Defaults to ``4.0``.

    Returns:
        torch.device: Resolved PyTorch device.
    """
    req = requested.strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        return torch.device("cpu")

    if req == "auto":
        best_idx: int | None = None
        best_free = 0
        min_bytes = int(min_free_gib * (1024**3))
        for idx in range(torch.cuda.device_count()):
            try:
                free_b, _ = torch.cuda.mem_get_info(idx)
                if free_b >= min_bytes and free_b > best_free:
                    best_free = free_b
                    best_idx = idx
            except Exception:
                continue
        if best_idx is not None:
            return torch.device(f"cuda:{best_idx}")
        return torch.device("cpu")

    return torch.device(req)


def _init_tuning_worker(cpu_threads: int) -> None:
    """Initializes thread caps inside each spawned validation grid worker process."""
    t_cap = str(max(1, int(cpu_threads)))
    for env_k in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_k] = t_cap
    torch.set_num_threads(max(1, int(cpu_threads)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def _eval_candidate_worker_task(
    run_dir_str: str,
    family: str,
    cand_idx: int,
    frame_shift_s: float,
    event_eval_causal_mode: str,
) -> tuple[int, dict[str, Any]]:
    """Worker entrypoint scoring one validation candidate with LRU-1 cached targets."""
    global _WORKER_CACHE
    cache_key = (run_dir_str, event_eval_causal_mode)
    if _WORKER_CACHE.get("key") != cache_key:
        rdir = Path(run_dir_str)
        meta = resolve_run_eval_metadata(rdir)
        val_streams, val_ds_ms = load_split_npz_streams(
            rdir, "val", meta["dataset_name"]
        )
        prepared = prepare_tuning_split(
            dataset_streams=val_streams,
            transform=meta["transform"],
            dataset_max_sources=val_ds_ms,
            model_is_causal=meta["model_is_causal"],
            event_f1_kwargs=meta["event_f1_kwargs"],
            event_eval_causal_mode=event_eval_causal_mode,
        )
        pooled_recs = [r for recs in val_streams.values() for r in recs]
        _WORKER_CACHE = {
            "key": cache_key,
            "prepared": prepared,
            "pooled_recs": pooled_recs,
        }

    prepared_val: PreparedTuningSplit = _WORKER_CACHE["prepared"]
    pooled_val_recs: list[dict[str, Any]] = _WORKER_CACHE["pooled_recs"]
    candidates = _build_tuning_candidates(family=family, frame_shift_s=frame_shift_s)
    _, pp = candidates[cand_idx]
    if pp.needs_val_fit:
        pp.fit_from_validation(pooled_val_recs)
    scalars = score_postprocessor_on_prepared_split(prepared_val, pp)
    return cand_idx, scalars


def discover_runs(
    outputs_root: Path,
    task: str,
    exp: str | None,
    explicit_run_dirs: list[str] | None,
    run_glob: str | None,
) -> list[Path]:
    """Discovers completed timestamped run directories matching filter criteria."""
    if explicit_run_dirs:
        resolved = [Path(p).resolve() for p in explicit_run_dirs]
        for rdir in resolved:
            if not rdir.is_dir():
                raise FileNotFoundError(f"Run directory not found: {rdir}")
        return sorted(resolved)

    task_dir = outputs_root / task
    if not task_dir.is_dir():
        raise FileNotFoundError(f"Task directory not found: {task_dir}")

    exp_dirs = (
        [task_dir / exp]
        if exp
        else sorted(p for p in task_dir.iterdir() if p.is_dir())
    )
    found: list[Path] = []
    for exp_dir in exp_dirs:
        if not exp_dir.is_dir():
            raise FileNotFoundError(f"Experiment directory not found: {exp_dir}")
        for run_name_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
            if run_glob and not fnmatch.fnmatch(run_name_dir.name, run_glob):
                continue
            for ts_dir in sorted(p for p in run_name_dir.iterdir() if p.is_dir()):
                if (ts_dir / "logging" / ".hydra" / "config.yaml").is_file():
                    found.append(ts_dir.resolve())
    return found


def build_preset_postprocessor(
    name: str, frame_shift_s: float = 0.01
) -> BasePostProcessor:
    """Instantiates one named preset post-processor."""
    key = name.strip().lower()
    if key == "causal_hmm_0995":
        return MarkovPostProcessor(
            decoding_mode="forward_filter",
            transition_mode="sticky",
            stay_prob=0.995,
            frame_shift_s=frame_shift_s,
        )
    if key == "causal_ema_150":
        return TemporalSmoothingPostProcessor(
            mode="ema",
            causal=True,
            domain="probs",
            tau_ms=150.0,
            frame_shift_s=frame_shift_s,
        )
    if key in {"causal_rect_300", "boxcar_causal_300"}:
        return TemporalSmoothingPostProcessor(
            mode="boxcar",
            causal=True,
            domain="probs",
            window_ms=300.0,
            frame_shift_s=frame_shift_s,
        )
    if key == "cascade_ema150_hmm0995":
        return CascadePostProcessor(
            steps=[
                TemporalSmoothingPostProcessor(
                    mode="ema",
                    causal=True,
                    domain="probs",
                    tau_ms=150.0,
                    frame_shift_s=frame_shift_s,
                ),
                MarkovPostProcessor(
                    decoding_mode="forward_filter",
                    transition_mode="sticky",
                    stay_prob=0.995,
                    frame_shift_s=frame_shift_s,
                ),
            ],
            frame_shift_s=frame_shift_s,
        )
    if key == "causal_hysteresis_100":
        return CausalHysteresisPostProcessor(
            min_dwell_ms=100.0,
            min_prob_margin=0.0,
            frame_shift_s=frame_shift_s,
        )
    if key == "boxcar_w310":
        return TemporalSmoothingPostProcessor(
            mode="boxcar",
            causal=False,
            domain="probs",
            window_ms=310.0,
            frame_shift_s=frame_shift_s,
        )
    if key == "boxcar_w510":
        return TemporalSmoothingPostProcessor(
            mode="boxcar",
            causal=False,
            domain="probs",
            window_ms=510.0,
            frame_shift_s=frame_shift_s,
        )
    if key == "sticky_viterbi_6":
        return MarkovPostProcessor(
            decoding_mode="viterbi",
            transition_mode="step_penalized",
            transition_penalty=6.0,
            frame_shift_s=frame_shift_s,
        )
    if key == "cascade_boxcar510_viterbi6":
        return CascadePostProcessor(
            steps=[
                TemporalSmoothingPostProcessor(
                    mode="boxcar",
                    causal=False,
                    domain="probs",
                    window_ms=510.0,
                    frame_shift_s=frame_shift_s,
                ),
                MarkovPostProcessor(
                    decoding_mode="viterbi",
                    transition_mode="step_penalized",
                    transition_penalty=6.0,
                    frame_shift_s=frame_shift_s,
                ),
            ],
            frame_shift_s=frame_shift_s,
        )
    if key == "fixed_lag_viterbi_200":
        return MarkovPostProcessor(
            decoding_mode="fixed_lag_viterbi",
            transition_mode="step_penalized",
            transition_penalty=6.0,
            lookahead_ms=200.0,
            frame_shift_s=frame_shift_s,
        )
    raise ValueError(
        f"Unknown preset '{name}'. Available: "
        f"{list(CAUSAL_PRESET_NAMES + NONCAUSAL_PRESET_NAMES)}."
    )


def build_postprocessor_from_config_file(
    config_name: str,
    overrides: list[str] | None,
    frame_shift_s: float = 0.01,
) -> BasePostProcessor:
    """Loads a Hydra YAML from ``configs/model/post_processor/`` and applies overrides."""
    cand = Path(config_name)
    if not cand.is_file():
        cfg_name_clean = (
            config_name if config_name.endswith(".yaml") else f"{config_name}.yaml"
        )
        cand = PROJECT_ROOT / "configs" / "model" / "post_processor" / cfg_name_clean
    if not cand.is_file():
        raise FileNotFoundError(f"Post-processor config file not found: {cand}")

    cfg = OmegaConf.load(cand)
    OmegaConf.resolve(cfg)
    text = OmegaConf.to_yaml(cfg).replace(
        "${transform.frame_shift}", str(frame_shift_s)
    )
    cfg = OmegaConf.create(text)
    if overrides:
        dot_cfg = OmegaConf.from_dotlist(list(overrides))
        cfg = OmegaConf.merge(cfg, dot_cfg)
    return resolve_postprocessor(cfg, frame_shift_s=frame_shift_s)


def _expand_preset_tokens(
    tokens: list[str],
    model_is_causal: bool,
    allow_noncausal_on_causal: bool,
    frame_shift_s: float,
) -> list[BasePostProcessor]:
    """Expands preset group aliases and filters by model causality constraints."""
    expanded_names: list[str] = []
    for tok in tokens:
        t = tok.strip().lower()
        if t == "causal_default":
            expanded_names.extend(CAUSAL_PRESET_NAMES)
        elif t == "noncausal_default":
            expanded_names.extend(NONCAUSAL_PRESET_NAMES)
        elif t == "all_applicable":
            expanded_names.extend(CAUSAL_PRESET_NAMES)
            if not model_is_causal or allow_noncausal_on_causal:
                expanded_names.extend(NONCAUSAL_PRESET_NAMES)
        else:
            expanded_names.append(t)

    seen: set[str] = set()
    instances: list[BasePostProcessor] = []
    for name in expanded_names:
        if name in seen:
            continue
        seen.add(name)
        pp = build_preset_postprocessor(name, frame_shift_s=frame_shift_s)
        if model_is_causal and not pp.is_causal and not allow_noncausal_on_causal:
            log.info(
                f"Skipping non-causal preset '{name}' on causal run "
                "(pass --allow-noncausal-on-causal to include)."
            )
            continue
        instances.append(pp)
    return instances


def load_split_npz_streams(
    run_dir: Path,
    split: str,
    default_dataset_name: str,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Loads stitched ``<split>_frame_outputs*.npz`` recordings once into memory."""
    pred_dir = run_dir / split / "predictions"
    if not pred_dir.is_dir():
        return {}, {}

    single_npz = pred_dir / f"{split}_frame_outputs.npz"
    if single_npz.is_file():
        npz_files = [single_npz]
    else:
        npz_files = sorted(pred_dir.glob(f"{split}_frame_outputs_*.npz"))

    if not npz_files:
        return {}, {}

    streams: dict[str, list[dict[str, Any]]] = {}
    max_sources_map: dict[str, int] = {}
    for npz_path in npz_files:
        recs = list(iter_recording_frame_outputs(npz_path, as_probs=False))
        if not recs:
            continue
        ds_name = default_dataset_name
        with np.load(npz_path, allow_pickle=False) as arch:
            if "dataset" in arch and str(arch["dataset"].item()):
                ds_name = str(arch["dataset"].item())
        if len(npz_files) > 1 and npz_path.stem.startswith(f"{split}_frame_outputs_"):
            ds_name = npz_path.stem.replace(f"{split}_frame_outputs_", "", 1)
        c_dim = int(recs[0]["logits"].shape[1]) if recs[0]["logits"].ndim == 2 else 5
        streams[ds_name] = recs
        max_sources_map[ds_name] = max(1, c_dim - 1)

    return streams, max_sources_map


def _build_tuning_candidates(
    family: str,
    frame_shift_s: float,
) -> list[tuple[dict[str, Any], BasePostProcessor]]:
    """Builds validation search grid for one post-processor family."""
    fam = family.strip().lower()
    candidates: list[tuple[dict[str, Any], BasePostProcessor]] = []
    out_tag = f"tuned_{fam}"

    if fam == "causal_hmm":
        for stay, temp, pri in itertools.product(
            (0.98, 0.99, 0.995, 0.998), (0.8, 1.0, 1.3), (0.0, 0.25)
        ):
            pp = MarkovPostProcessor(
                decoding_mode="forward_filter",
                transition_mode="sticky",
                stay_prob=stay,
                temperature=temp,
                prior_exponent=pri,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(
                ({"stay_prob": stay, "temperature": temp, "prior_exponent": pri}, pp)
            )
    elif fam == "causal_ema":
        for tau_ms, dom in itertools.product(
            (50.0, 100.0, 150.0, 250.0, 400.0), ("probs", "logits")
        ):
            pp = TemporalSmoothingPostProcessor(
                mode="ema",
                causal=True,
                domain=dom,
                tau_ms=tau_ms,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"tau_ms": tau_ms, "domain": dom}, pp))
    elif fam in {"causal_rect", "boxcar_causal"}:
        for win_ms, dom in itertools.product(
            (100.0, 200.0, 300.0, 400.0, 500.0), ("probs", "logits")
        ):
            pp = TemporalSmoothingPostProcessor(
                mode="boxcar",
                causal=True,
                domain=dom,
                window_ms=win_ms,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"window_ms": win_ms, "domain": dom}, pp))
    elif fam == "cascade_ema_hmm":
        for tau_ms, stay in itertools.product(
            (50.0, 100.0, 150.0, 250.0), (0.985, 0.992, 0.995, 0.998)
        ):
            pp = CascadePostProcessor(
                steps=[
                    TemporalSmoothingPostProcessor(
                        mode="ema",
                        causal=True,
                        domain="probs",
                        tau_ms=tau_ms,
                        frame_shift_s=frame_shift_s,
                    ),
                    MarkovPostProcessor(
                        decoding_mode="forward_filter",
                        transition_mode="sticky",
                        stay_prob=stay,
                        frame_shift_s=frame_shift_s,
                    ),
                ],
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"tau_ms": tau_ms, "stay_prob": stay}, pp))
    elif fam == "causal_hysteresis":
        for dwell_ms, margin in itertools.product(
            (50.0, 100.0, 150.0, 200.0), (0.0, 0.1)
        ):
            pp = CausalHysteresisPostProcessor(
                min_dwell_ms=dwell_ms,
                min_prob_margin=margin,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(
                ({"min_dwell_ms": dwell_ms, "min_prob_margin": margin}, pp)
            )
    elif fam == "boxcar_centered":
        for win_ms, dom in itertools.product(
            (110.0, 210.0, 310.0, 510.0, 710.0), ("probs", "logits")
        ):
            pp = TemporalSmoothingPostProcessor(
                mode="boxcar",
                causal=False,
                domain=dom,
                window_ms=win_ms,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"window_ms": win_ms, "domain": dom}, pp))
    elif fam == "sticky_viterbi":
        for pen, prop in itertools.product(
            (3.0, 5.0, 6.0, 8.0, 10.0, 12.0), (False, True)
        ):
            pp = MarkovPostProcessor(
                decoding_mode="viterbi",
                transition_mode="step_penalized",
                transition_penalty=pen,
                proportional_step_cost=prop,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(
                ({"transition_penalty": pen, "proportional_step_cost": prop}, pp)
            )
    elif fam == "cascade_boxcar_viterbi":
        for win_ms, pen in itertools.product(
            (210.0, 310.0, 510.0), (4.0, 6.0, 8.0, 10.0)
        ):
            pp = CascadePostProcessor(
                steps=[
                    TemporalSmoothingPostProcessor(
                        mode="boxcar",
                        causal=False,
                        domain="probs",
                        window_ms=win_ms,
                        frame_shift_s=frame_shift_s,
                    ),
                    MarkovPostProcessor(
                        decoding_mode="viterbi",
                        transition_mode="step_penalized",
                        transition_penalty=pen,
                        frame_shift_s=frame_shift_s,
                    ),
                ],
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"window_ms": win_ms, "transition_penalty": pen}, pp))
    elif fam == "fixed_lag_viterbi":
        for lag_ms, pen in itertools.product((100.0, 200.0, 300.0), (4.0, 6.0, 8.0)):
            pp = MarkovPostProcessor(
                decoding_mode="fixed_lag_viterbi",
                transition_mode="step_penalized",
                transition_penalty=pen,
                lookahead_ms=lag_ms,
                frame_shift_s=frame_shift_s,
                tag=out_tag,
            )
            candidates.append(({"lookahead_ms": lag_ms, "transition_penalty": pen}, pp))
    else:
        raise ValueError(
            f"Unknown tuning family '{family}'. Available: {list(ALL_TUNE_FAMILIES)}."
        )
    return candidates


def _score_candidate(scalars: dict[str, Any], objective: str) -> float:
    """Computes scalar optimization objective value (higher is always better)."""
    obj = objective.strip()
    if obj == "neg_MAE":
        return -float(scalars.get("MAE", float("inf")))
    return float(scalars.get(obj, float("-inf")))


def _is_causal_tune_family(family: str) -> bool:
    """Returns True if tuning family preserves zero look-ahead."""
    return family.strip().lower() in set(CAUSAL_TUNE_FAMILIES)


def _split_outputs_already_exist(run_dir: Path, split: str, tag: str) -> bool:
    """Checks whether ``<run_dir>/<split>/postprocessed/<tag>`` is already complete."""
    tdir = run_dir / split / "postprocessed" / tag
    return (tdir / "postprocessor_summary.json").is_file() and (
        tdir / "results" / f"{split}_metrics_summary.csv"
    ).is_file()


def evaluate_preset_for_run(
    run_dir: Path,
    postprocessor: BasePostProcessor,
    splits: list[str],
    event_eval_causal_mode: str = "auto",
    overwrite: bool = False,
    ap_device: str | torch.device = "cpu",
    cached_split_streams: dict[
        str, tuple[dict[str, list[dict[str, Any]]], dict[str, int]]
    ]
    | None = None,
    show_progress: bool = False,
    progress_position: int = 2,
) -> dict[str, Any]:
    """Runs one post-processor preset across requested splits of one run directory."""
    meta = resolve_run_eval_metadata(run_dir)
    tag = postprocessor.resolved_tag

    if not overwrite and all(
        _split_outputs_already_exist(run_dir, sp, tag) for sp in splits
    ):
        log.info(
            f"[{run_dir.parent.name}] Preset '{tag}' already exists for {splits}; skipping."
        )
        return {
            "run": f"{run_dir.parent.name}/{run_dir.name}",
            "tag": tag,
            **{sp: str(run_dir / sp / "postprocessed" / tag) for sp in splits},
        }

    def _get_split(
        sp_name: str,
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
        if cached_split_streams is not None:
            if sp_name not in cached_split_streams:
                cached_split_streams[sp_name] = load_split_npz_streams(
                    run_dir, sp_name, meta["dataset_name"]
                )
            return cached_split_streams[sp_name]
        return load_split_npz_streams(run_dir, sp_name, meta["dataset_name"])

    if postprocessor.needs_val_fit:
        val_st, _ = _get_split("val")
        if not val_st:
            raise FileNotFoundError(
                f"{run_dir}: val_frame_outputs.npz required to fit empirical/prior stats."
            )
        pooled_recs = [r for recs in val_st.values() for r in recs]
        postprocessor.fit_from_validation(pooled_recs)

    rep: dict[str, Any] = {
        "run": f"{run_dir.parent.name}/{run_dir.name}",
        "tag": tag,
    }
    split_bar = (
        tqdm(
            splits,
            desc=f"  {tag}",
            unit="split",
            dynamic_ncols=True,
            position=progress_position,
            leave=False,
        )
        if show_progress
        else None
    )
    try:
        for split in splits:
            if split_bar is not None:
                split_bar.set_postfix_str(f"split={split}")
            streams, ds_ms = _get_split(split)
            if not streams:
                rep[split] = "missing_npz"
                if split_bar is not None:
                    split_bar.update(1)
                continue

            bundle = evaluate_postprocessor_on_dataset_streams(
                dataset_streams=streams,
                postprocessor=postprocessor,
                transform=meta["transform"],
                dataset_max_sources=ds_ms,
                model_is_causal=meta["model_is_causal"],
                event_f1_kwargs=meta["event_f1_kwargs"],
                event_eval_causal_mode=event_eval_causal_mode,
                compute_ap=True,
                ap_device=ap_device,
            )
            res_dir = run_dir / split / "results"
            out_path = save_postprocessed_split_outputs(
                eval_bundle=bundle,
                postprocessor=postprocessor,
                postprocessed_root=run_dir / split / "postprocessed",
                split=split,
                model_is_causal=meta["model_is_causal"],
                model_lookahead_s=meta["model_lookahead_s"],
                model_end_to_end_latency_s=meta["model_end_to_end_latency_s"],
                raw_summary_csv=res_dir / f"{split}_metrics_summary.csv",
                raw_cm_npy=res_dir / f"{split}_confusion_matrix.npy",
                overwrite=overwrite,
            )
            rep[split] = str(out_path)
            if split_bar is not None:
                split_bar.update(1)
    finally:
        if split_bar is not None:
            split_bar.close()
    return rep


def tune_family_on_val_for_run(
    run_dir: Path,
    family: str,
    objective: str = "F1score_exact_overall",
    max_fp_gt: float | None = None,
    max_exact_fp_gt: float | None = None,
    event_eval_causal_mode: str = "auto",
    splits: list[str] | None = None,
    overwrite: bool = False,
    ap_device: str | torch.device = "cpu",
    executor: ProcessPoolExecutor | None = None,
    cached_split_streams: dict[
        str, tuple[dict[str, list[dict[str, Any]]], dict[str, int]]
    ]
    | None = None,
    prepared_val_cache: PreparedTuningSplit | None = None,
    show_progress: bool = False,
    progress_position: int = 2,
) -> dict[str, Any]:
    """Sweeps grid candidates strictly on ``val``, freezes winner, and evaluates ``test``.

    Skips ``AveragePrecision`` and DataFrame materialization during the inner validation
    candidate scan, then runs full ``AveragePrecision`` + event logging once on the
    selected winning candidate across ``splits``.
    """
    meta = resolve_run_eval_metadata(run_dir)
    frame_shift_s = float(meta["transform"].frame_shift)
    active_splits = splits if splits is not None else ["val", "test"]
    out_tag = f"tuned_{family.strip().lower()}"

    if not overwrite and all(
        _split_outputs_already_exist(run_dir, sp, out_tag) for sp in active_splits
    ):
        log.info(
            f"[{run_dir.parent.name}] Tuned family '{out_tag}' already exists for {active_splits}; skipping."
        )
        return {
            "run": f"{run_dir.parent.name}/{run_dir.name}",
            "family": family,
            "tag": out_tag,
            "skipped_existing": True,
            **{sp: str(run_dir / sp / "postprocessed" / out_tag) for sp in active_splits},
        }

    def _get_split(
        sp_name: str,
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
        if cached_split_streams is not None:
            if sp_name not in cached_split_streams:
                cached_split_streams[sp_name] = load_split_npz_streams(
                    run_dir, sp_name, meta["dataset_name"]
                )
            return cached_split_streams[sp_name]
        return load_split_npz_streams(run_dir, sp_name, meta["dataset_name"])

    val_streams, val_ds_ms = _get_split("val")
    if not val_streams:
        raise FileNotFoundError(
            f"{run_dir}: val_frame_outputs.npz is required for --tune-on-val."
        )

    candidates = _build_tuning_candidates(family=family, frame_shift_s=frame_shift_s)
    pooled_val_recs = [r for recs in val_streams.values() for r in recs]

    total_steps = len(candidates) + len(active_splits)
    step_bar = (
        tqdm(
            total=total_steps,
            desc=f"  {family} [val grid]",
            unit="step",
            dynamic_ncols=True,
            position=progress_position,
            leave=False,
        )
        if show_progress
        else None
    )

    scalars_by_idx: dict[int, dict[str, Any]] = {}
    running_best = float("-inf")

    try:
        if executor is not None and len(candidates) > 1:
            futures = {
                executor.submit(
                    _eval_candidate_worker_task,
                    str(run_dir),
                    family,
                    c_idx,
                    frame_shift_s,
                    event_eval_causal_mode,
                ): c_idx
                for c_idx in range(len(candidates))
            }
            for fut in as_completed(futures):
                c_idx, sc = fut.result()
                scalars_by_idx[c_idx] = sc
                cand_score = _score_candidate(sc, objective)
                if cand_score > running_best:
                    running_best = cand_score
                if step_bar is not None:
                    step_bar.update(1)
                    step_bar.set_postfix_str(f"best={running_best:.4f}")
        else:
            prepared_val = (
                prepared_val_cache
                if prepared_val_cache is not None
                else prepare_tuning_split(
                    dataset_streams=val_streams,
                    transform=meta["transform"],
                    dataset_max_sources=val_ds_ms,
                    model_is_causal=meta["model_is_causal"],
                    event_f1_kwargs=meta["event_f1_kwargs"],
                    event_eval_causal_mode=event_eval_causal_mode,
                )
            )
            for c_idx, (_, pp) in enumerate(candidates):
                if pp.needs_val_fit:
                    pp.fit_from_validation(pooled_val_recs)
                sc = score_postprocessor_on_prepared_split(prepared_val, pp)
                scalars_by_idx[c_idx] = sc
                cand_score = _score_candidate(sc, objective)
                if cand_score > running_best:
                    running_best = cand_score
                if step_bar is not None:
                    step_bar.update(1)
                    step_bar.set_postfix_str(f"best={running_best:.4f}")

        grid_rows: list[dict[str, Any]] = []
        scored_candidates: list[
            tuple[tuple[float, float, float], dict[str, Any], BasePostProcessor]
        ] = []
        for cand_idx, (params, pp) in enumerate(candidates):
            sc = scalars_by_idx[cand_idx]
            fp_gt = sc.get("fp_to_gt_ratio")
            ex_fp_gt = sc.get("exact_fp_to_gt_ratio")
            feasible = True
            if max_fp_gt is not None and fp_gt is not None and float(fp_gt) > max_fp_gt:
                feasible = False
            if (
                max_exact_fp_gt is not None
                and ex_fp_gt is not None
                and float(ex_fp_gt) > max_exact_fp_gt
            ):
                feasible = False

            primary = _score_candidate(sc, objective)
            tie1 = float(sc.get("F1score_exact_overall", 0.0))
            tie2 = -float(sc.get("MAE", 0.0))
            rank_tuple = (primary, tie1, tie2)
            grid_rows.append(
                {
                    "candidate_idx": cand_idx,
                    **params,
                    "feasible": feasible,
                    "objective": objective,
                    "objective_score": primary,
                    "Accuracy": sc.get("Accuracy"),
                    "Balanced_Accuracy": sc.get("Balanced_Accuracy"),
                    "Macro_Precision": sc.get("Macro_Precision"),
                    "Macro_Recall": sc.get("Macro_Recall"),
                    "Macro_F1": sc.get("Macro_F1"),
                    "Micro_Precision": sc.get("Micro_Precision"),
                    "Micro_Recall": sc.get("Micro_Recall"),
                    "Micro_F1": sc.get("Micro_F1"),
                    "Weighted_Precision": sc.get("Weighted_Precision"),
                    "Weighted_Recall": sc.get("Weighted_Recall"),
                    "Weighted_F1": sc.get("Weighted_F1"),
                    "MAE": sc.get("MAE"),
                    "F1score_overall": sc.get("F1score_overall"),
                    "F1score_exact_overall": sc.get("F1score_exact_overall"),
                    "delay_abs_mean_overall": sc.get("delay_abs_mean_overall"),
                    "delay_abs_mean_exact_overall": sc.get(
                        "delay_abs_mean_exact_overall"
                    ),
                    "fp_to_gt_ratio": fp_gt,
                    "exact_fp_to_gt_ratio": ex_fp_gt,
                }
            )
            scored_candidates.append((rank_tuple, {**params, "feasible": feasible}, pp))

        grid_df = pd.DataFrame(grid_rows)
        feasible_cands = [item for item in scored_candidates if item[1]["feasible"]]
        pool = feasible_cands if feasible_cands else scored_candidates
        if not feasible_cands and (max_fp_gt is not None or max_exact_fp_gt is not None):
            log.warning(
                f"[{run_dir.parent.name}] No '{family}' candidate met FP/GT constraints on val; "
                "selecting unconstrained best."
            )
        best_idx = max(
            (idx for idx, item in enumerate(scored_candidates) if item in pool),
            key=lambda idx: scored_candidates[idx][0],
        )
        best_rank, best_params, best_pp = scored_candidates[best_idx]
        if best_pp.needs_val_fit:
            best_pp.fit_from_validation(pooled_val_recs)
        grid_df["selected"] = [
            (r_params["candidate_idx"] == best_idx) for r_params in grid_rows
        ]

        clean_best_params = {k: v for k, v in best_params.items() if k != "feasible"}
        log.info(
            f"[{run_dir.parent.name}] Tuned '{family}' on val -> params={clean_best_params}, "
            f"{objective}={best_rank[0]:.4f}"
        )

        out_rep: dict[str, Any] = {
            "run": f"{run_dir.parent.name}/{run_dir.name}",
            "family": family,
            "tag": best_pp.resolved_tag,
            "best_params": clean_best_params,
        }
        for sp in active_splits:
            if step_bar is not None:
                step_bar.set_description(f"  {family} [eval {sp}+AP]")
            streams, ds_ms = _get_split(sp)
            if not streams:
                out_rep[sp] = "missing_npz"
                if step_bar is not None:
                    step_bar.update(1)
                continue
            bundle = evaluate_postprocessor_on_dataset_streams(
                dataset_streams=streams,
                postprocessor=best_pp,
                transform=meta["transform"],
                dataset_max_sources=ds_ms,
                model_is_causal=meta["model_is_causal"],
                event_f1_kwargs=meta["event_f1_kwargs"],
                event_eval_causal_mode=event_eval_causal_mode,
                compute_ap=True,
                ap_device=ap_device,
            )
            res_dir = run_dir / sp / "results"
            saved_dir = save_postprocessed_split_outputs(
                eval_bundle=bundle,
                postprocessor=best_pp,
                postprocessed_root=run_dir / sp / "postprocessed",
                split=sp,
                model_is_causal=meta["model_is_causal"],
                model_lookahead_s=meta["model_lookahead_s"],
                model_end_to_end_latency_s=meta["model_end_to_end_latency_s"],
                raw_summary_csv=res_dir / f"{sp}_metrics_summary.csv",
                raw_cm_npy=res_dir / f"{sp}_confusion_matrix.npy",
                tuning_grid_df=grid_df if sp == "val" else None,
                overwrite=overwrite,
            )
            out_rep[sp] = str(saved_dir)
            if step_bar is not None:
                step_bar.update(1)
        return out_rep
    finally:
        if step_bar is not None:
            step_bar.close()


def export_cross_run_summary(
    run_dirs: list[Path],
    summary_dir: Path,
    exp_label: str,
    split: str = "test",
) -> tuple[Path, Path] | None:
    """Builds a cross-run comparison CSV & Markdown table of raw vs. post-processed runs."""
    rows: list[dict[str, Any]] = []
    for rdir in run_dirs:
        run_name = f"{rdir.parent.name}/{rdir.name}"
        raw_sum = rdir / split / "results" / f"{split}_metrics_summary.csv"
        raw_cm = rdir / split / "results" / f"{split}_confusion_matrix.npy"
        raw_ev = rdir / split / "results" / f"{split}_events.csv"
        raw_ex_ev = rdir / split / "results" / f"{split}_events_exact.csv"

        is_causal_model = False
        cfg_path = rdir / "logging" / ".hydra" / "config.yaml"
        if cfg_path.is_file():
            cfg = OmegaConf.load(cfg_path)
            is_causal_model = bool(
                (cfg.model.get("source_count_estimator", {}) or {}).get("causal", False)
            )

        if raw_sum.is_file():
            rdf = pd.read_csv(raw_sum)
            pooled = (
                rdf[rdf["dataset"] == "overall_pooled"]
                if "dataset" in rdf.columns
                else rdf
            )
            rr = (pooled if not pooled.empty else rdf).iloc[0].to_dict()
            raw_cls: dict[str, float] = {}
            if raw_cm.is_file():
                cm = np.load(raw_cm).astype(np.float64)
                raw_cls = compute_classification_metrics_from_cm(cm)
            bacc = raw_cls.get("Balanced_Accuracy")
            rows.append(
                {
                    "run": run_name,
                    "model_causal": is_causal_model,
                    "method": "raw",
                    "combined_causal": is_causal_model,
                    "pp_lookahead_ms": 0.0 if is_causal_model else None,
                    "mAP_pct": 100.0 * float(rr.get("mAP", float("nan"))),
                    "AP_OSD_pct": 100.0 * float(rr.get("AP_OSD", float("nan"))),
                    "Acc_pct": 100.0 * float(rr.get("Accuracy", float("nan"))),
                    "Bal_Acc_pct": 100.0 * bacc if bacc is not None else float("nan"),
                    "Macro_P_pct": (
                        100.0 * float(raw_cls["Macro_Precision"])
                        if "Macro_Precision" in raw_cls
                        else float("nan")
                    ),
                    "Macro_R_pct": (
                        100.0 * float(raw_cls["Macro_Recall"])
                        if "Macro_Recall" in raw_cls
                        else float("nan")
                    ),
                    "Macro_F1_pct": (
                        100.0 * float(raw_cls["Macro_F1"])
                        if "Macro_F1" in raw_cls
                        else float("nan")
                    ),
                    "Micro_F1_pct": (
                        100.0 * float(raw_cls["Micro_F1"])
                        if "Micro_F1" in raw_cls
                        else float("nan")
                    ),
                    "Weighted_F1_pct": (
                        100.0 * float(raw_cls["Weighted_F1"])
                        if "Weighted_F1" in raw_cls
                        else float("nan")
                    ),
                    "MAE": float(rr.get("MAE", float("nan"))),
                    "Dir_F1_pct": 100.0 * float(rr.get("F1score_overall", float("nan"))),
                    "Dir_Delay_ms": 1000.0
                    * float(rr.get("delay_abs_mean_overall", float("nan"))),
                    "Ex_P_pct": 100.0
                    * float(rr.get("precision_exact_overall", float("nan"))),
                    "Ex_R_pct": 100.0
                    * float(rr.get("recall_exact_overall", float("nan"))),
                    "Ex_F1_pct": 100.0
                    * float(rr.get("F1score_exact_overall", float("nan"))),
                    "Ex_Delay_ms": 1000.0
                    * float(rr.get("delay_abs_mean_exact_overall", float("nan"))),
                    "Ex_Delay_std_ms": 1000.0
                    * float(rr.get("delay_abs_std_exact_overall", float("nan"))),
                    "Dir_FP_GT": _read_fp_gt(raw_ev),
                    "Ex_FP_GT": _read_fp_gt(raw_ex_ev),
                }
            )

        pp_root = rdir / split / "postprocessed"
        if pp_root.is_dir():
            for pp_dir in sorted(p for p in pp_root.iterdir() if p.is_dir()):
                sum_json = pp_dir / "postprocessor_summary.json"
                if not sum_json.is_file():
                    continue
                payload = json.loads(sum_json.read_text(encoding="utf-8"))
                m = payload.get("metrics_overall_pooled", {})
                c = payload.get("causality", {})
                pp_la_s = c.get("postprocessor_lookahead_s")
                pp_cm_path = pp_dir / "results" / f"{split}_confusion_matrix.npy"
                pp_cls = (
                    compute_classification_metrics_from_cm(
                        np.load(pp_cm_path).astype(np.float64)
                    )
                    if pp_cm_path.is_file()
                    else {}
                )

                def _pp_pct(key: str) -> float:
                    val = m.get(key)
                    if val is None:
                        val = pp_cls.get(key)
                    return 100.0 * float(val) if val is not None else float("nan")

                rows.append(
                    {
                        "run": run_name,
                        "model_causal": is_causal_model,
                        "method": pp_dir.name,
                        "combined_causal": c.get("combined_is_causal"),
                        "pp_lookahead_ms": (
                            float(pp_la_s) * 1000.0 if pp_la_s is not None else None
                        ),
                        "mAP_pct": 100.0 * float(m.get("mAP", float("nan"))),
                        "AP_OSD_pct": 100.0 * float(m.get("AP_OSD", float("nan"))),
                        "Acc_pct": 100.0 * float(m.get("Accuracy", float("nan"))),
                        "Bal_Acc_pct": _pp_pct("Balanced_Accuracy"),
                        "Macro_P_pct": _pp_pct("Macro_Precision"),
                        "Macro_R_pct": _pp_pct("Macro_Recall"),
                        "Macro_F1_pct": _pp_pct("Macro_F1"),
                        "Micro_F1_pct": _pp_pct("Micro_F1"),
                        "Weighted_F1_pct": _pp_pct("Weighted_F1"),
                        "MAE": float(m.get("MAE", float("nan"))),
                        "Dir_F1_pct": 100.0
                        * float(m.get("F1score_overall", float("nan"))),
                        "Dir_Delay_ms": 1000.0
                        * float(m.get("delay_abs_mean_overall", float("nan"))),
                        "Ex_P_pct": 100.0
                        * float(m.get("precision_exact_overall", float("nan"))),
                        "Ex_R_pct": 100.0
                        * float(m.get("recall_exact_overall", float("nan"))),
                        "Ex_F1_pct": 100.0
                        * float(m.get("F1score_exact_overall", float("nan"))),
                        "Ex_Delay_ms": 1000.0
                        * float(m.get("delay_abs_mean_exact_overall", float("nan"))),
                        "Ex_Delay_std_ms": 1000.0
                        * float(m.get("delay_abs_std_exact_overall", float("nan"))),
                        "Dir_FP_GT": m.get("fp_to_gt_ratio"),
                        "Ex_FP_GT": m.get("exact_fp_to_gt_ratio"),
                    }
                )

    if not rows:
        return None
    summary_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    csv_path = summary_dir / f"{exp_label}_{split}_comparison.csv"
    md_path = summary_dir / f"{exp_label}_{split}_comparison.md"
    df.to_csv(csv_path, index=False)
    md_path.write_text(
        df.to_markdown(index=False, floatfmt=".2f") + "\n", encoding="utf-8"
    )
    return csv_path, md_path


def _read_fp_gt(events_csv: Path) -> float | None:
    """Computes FP/GT ratio quickly from an archived events CSV if present."""
    if not events_csv.is_file():
        return None
    df = pd.read_csv(events_csv, usecols=["status"])
    tp = int((df["status"] == "TP").sum())
    fp = int((df["status"] == "FP").sum())
    fn = int((df["status"] == "FN").sum())
    return float(fp / (tp + fn)) if (tp + fn) > 0 else None


def print_status_table(run_dirs: list[Path]) -> None:
    """Prints a compact read-only table of runs, causality, .npz files, and postprocessed tags."""
    print("\n" + "=" * 124)
    print(
        f"{'Run Directory':<68} | {'Causal':<6} | {'val.npz':<7} | {'test.npz':<8} | {'Postprocessed (test)'}"
    )
    print("-" * 124)
    for rdir in run_dirs:
        label = f"{rdir.parent.name}/{rdir.name}"
        cfg = OmegaConf.load(rdir / "logging" / ".hydra" / "config.yaml")
        is_c = bool(
            (cfg.model.get("source_count_estimator", {}) or {}).get("causal", False)
        )
        v_ok = (
            "OK"
            if (rdir / "val" / "predictions" / "val_frame_outputs.npz").is_file()
            else "MISSING"
        )
        t_pred = rdir / "test" / "predictions"
        t_ok = (
            "OK"
            if (
                (t_pred / "test_frame_outputs.npz").is_file()
                or any(t_pred.glob("test_frame_outputs_*.npz"))
            )
            else "MISSING"
        )
        pp_dir = rdir / "test" / "postprocessed"
        tags = (
            sorted(p.name for p in pp_dir.iterdir() if p.is_dir())
            if pp_dir.is_dir()
            else []
        )
        tags_str = ", ".join(tags) if tags else "--"
        print(f"{label:<68} | {str(is_c):<6} | {v_ok:<7} | {t_ok:<8} | {tags_str}")
    print("=" * 124)


def parse_args() -> argparse.Namespace:
    """Parses CLI options."""
    parser = argparse.ArgumentParser(
        description="Evaluate or val-tune causal and non-causal temporal post-processors."
    )
    parser.add_argument(
        "--outputs-root", type=str, default=str(PROJECT_ROOT / "outputs")
    )
    parser.add_argument("--task", type=str, default="source_counting")
    parser.add_argument("--exp", type=str, default="J3_cornell_ami_baselines")
    parser.add_argument("--run-dir", type=str, action="append", default=None)
    parser.add_argument("--run-glob", type=str, default=None)
    parser.add_argument(
        "--splits",
        type=str,
        nargs="+",
        choices=["val", "test"],
        default=["val", "test"],
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel worker processes for validation grid sweeps (default: 6; 1 disables multiprocessing).",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=2,
        help="Intra-process BLAS/PyTorch CPU threads per worker (default: 2).",
    )
    parser.add_argument(
        "--ap-device",
        type=str,
        default="auto",
        help="Device for final AveragePrecision sorting: 'auto' (idle GPU if >=4 GiB free, else CPU), 'cpu', or 'cuda:<id>'.",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable live tqdm progress bars.")
    parser.add_argument("--list-status", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-noncausal-on-causal", action="store_true")
    parser.add_argument(
        "--event-causal-mode",
        type=str,
        choices=["auto", "model", "causal", "non_causal"],
        default="auto",
    )
    parser.add_argument(
        "--presets",
        type=str,
        nargs="+",
        default=None,
        help="Preset names or aliases ('all_applicable', 'causal_default', 'noncausal_default').",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default=None,
        help="Hydra config name under configs/model/post_processor/ (or path to YAML).",
    )
    parser.add_argument(
        "--overrides",
        type=str,
        nargs="*",
        default=None,
        help="Dotlist overrides applied when loading --config-name.",
    )
    parser.add_argument("--tune-on-val", action="store_true")
    parser.add_argument(
        "--tune-families",
        type=str,
        nargs="+",
        choices=list(ALL_TUNE_FAMILIES),
        default=None,
    )
    parser.add_argument(
        "--tune-objective",
        type=str,
        choices=[
            "F1score_exact_overall",
            "F1score_overall",
            "Macro_F1",
            "Micro_F1",
            "Weighted_F1",
            "Accuracy",
            "Balanced_Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "neg_MAE",
        ],
        default="F1score_exact_overall",
    )
    parser.add_argument("--max-fp-gt", type=float, default=None)
    parser.add_argument("--max-exact-fp-gt", type=float, default=None)
    parser.add_argument(
        "--summary-dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "analysis" / "postprocessing"),
    )
    parser.add_argument("--no-summary", action="store_true")
    return parser.parse_args()


def _configure_cli_logging(show_progress: bool) -> None:
    """Configures root logger to play cleanly with live nested tqdm bars."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    handler: logging.Handler = (
        _TqdmLoggingHandler() if show_progress else logging.StreamHandler(sys.stderr)
    )
    handler.setFormatter(
        logging.Formatter(
            fmt="[%(asctime)s][%(levelname)s] %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root.addHandler(handler)


def main() -> int:
    """CLI entrypoint."""
    args = parse_args()
    show_progress = not bool(args.no_progress) and not bool(args.list_status)
    _configure_cli_logging(show_progress=show_progress)

    cpu_threads = max(1, int(args.cpu_threads))
    workers = max(1, int(args.workers))
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(min(2, cpu_threads))
    except RuntimeError:
        pass

    run_dirs = discover_runs(
        outputs_root=Path(args.outputs_root),
        task=args.task,
        exp=args.exp,
        explicit_run_dirs=args.run_dir,
        run_glob=args.run_glob,
    )
    if not run_dirs:
        log.error("No matching run directories found.")
        return 1

    if args.list_status:
        print_status_table(run_dirs)
        return 0

    if not args.presets and not args.config_name and not args.tune_on_val:
        log.error(
            "Specify at least one of --list-status, --presets, --config-name, or --tune-on-val."
        )
        return 1

    log.info(
        f"Warming up Numba JIT kernels (runs={len(run_dirs)}, workers={workers}, "
        f"cpu_threads={cpu_threads})..."
    )
    warmup_numba_kernels()
    ap_dev = resolve_ap_device(args.ap_device)
    log.info(f"Resolved AveragePrecision compute device: {ap_dev}")

    executor: ProcessPoolExecutor | None = None
    if args.tune_on_val and workers > 1:
        executor = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_tuning_worker,
            initargs=(cpu_threads,),
        )

    try:
        run_iter = (
            tqdm(
                run_dirs,
                desc="Runs",
                unit="run",
                dynamic_ncols=True,
                position=0,
                leave=True,
            )
            if show_progress
            else run_dirs
        )
        for rdir in run_iter:
            short_run = rdir.parent.name
            if show_progress and isinstance(run_iter, tqdm):
                run_iter.set_postfix_str(short_run)

            meta = resolve_run_eval_metadata(rdir)
            model_is_causal = bool(meta["model_is_causal"])
            frame_shift_s = float(meta["transform"].frame_shift)

            # Reuse decompressed split streams across all presets/families of this run
            cached_splits: dict[
                str, tuple[dict[str, list[dict[str, Any]]], dict[str, int]]
            ] = {}
            prepared_val_local: PreparedTuningSplit | None = None

            # Assemble per-run work items for clean middle progress bar
            run_tasks: list[tuple[str, Any]] = []
            if args.config_name:
                pp_cfg = build_postprocessor_from_config_file(
                    args.config_name,
                    overrides=args.overrides,
                    frame_shift_s=frame_shift_s,
                )
                if (
                    model_is_causal
                    and not pp_cfg.is_causal
                    and not args.allow_noncausal_on_causal
                ):
                    log.warning(
                        f"[{short_run}] Skipping non-causal '{pp_cfg.resolved_tag}' on causal model "
                        "(pass --allow-noncausal-on-causal to force)."
                    )
                elif pp_cfg.is_enabled:
                    run_tasks.append(("preset", pp_cfg))

            if args.presets:
                pp_list = _expand_preset_tokens(
                    list(args.presets),
                    model_is_causal=model_is_causal,
                    allow_noncausal_on_causal=args.allow_noncausal_on_causal,
                    frame_shift_s=frame_shift_s,
                )
                for pp_item in pp_list:
                    run_tasks.append(("preset", pp_item))

            if args.tune_on_val:
                req_fams = (
                    list(args.tune_families)
                    if args.tune_families
                    else list(
                        CAUSAL_TUNE_FAMILIES
                        if (model_is_causal and not args.allow_noncausal_on_causal)
                        else ALL_TUNE_FAMILIES
                    )
                )
                for fam in req_fams:
                    if (
                        model_is_causal
                        and not _is_causal_tune_family(fam)
                        and not args.allow_noncausal_on_causal
                    ):
                        log.info(
                            f"[{short_run}] Skipping non-causal tuning family '{fam}' on causal run."
                        )
                        continue
                    run_tasks.append(("tune", fam))

            fam_bar = (
                tqdm(
                    run_tasks,
                    desc=f"[{short_run}]",
                    unit="job",
                    dynamic_ncols=True,
                    position=1,
                    leave=False,
                )
                if show_progress
                else None
            )
            try:
                for kind, payload in run_tasks:
                    label = (
                        payload.resolved_tag
                        if kind == "preset"
                        else f"tune:{payload}"
                    )
                    if fam_bar is not None:
                        fam_bar.set_postfix_str(label)

                    if kind == "preset":
                        rep = evaluate_preset_for_run(
                            rdir,
                            payload,
                            splits=list(args.splits),
                            event_eval_causal_mode=args.event_causal_mode,
                            overwrite=args.overwrite,
                            ap_device=ap_dev,
                            cached_split_streams=cached_splits,
                            show_progress=show_progress,
                            progress_position=2,
                        )
                        log.info(f"[Preset] {rep}")
                    else:
                        if executor is None and prepared_val_local is None:
                            if "val" not in cached_splits:
                                cached_splits["val"] = load_split_npz_streams(
                                    rdir, "val", meta["dataset_name"]
                                )
                            v_st, v_ms = cached_splits["val"]
                            if v_st:
                                prepared_val_local = prepare_tuning_split(
                                    dataset_streams=v_st,
                                    transform=meta["transform"],
                                    dataset_max_sources=v_ms,
                                    model_is_causal=model_is_causal,
                                    event_f1_kwargs=meta["event_f1_kwargs"],
                                    event_eval_causal_mode=args.event_causal_mode,
                                )
                        rep = tune_family_on_val_for_run(
                            run_dir=rdir,
                            family=payload,
                            objective=args.tune_objective,
                            max_fp_gt=args.max_fp_gt,
                            max_exact_fp_gt=args.max_exact_fp_gt,
                            event_eval_causal_mode=args.event_causal_mode,
                            splits=list(args.splits),
                            overwrite=args.overwrite,
                            ap_device=ap_dev,
                            executor=executor,
                            cached_split_streams=cached_splits,
                            prepared_val_cache=prepared_val_local,
                            show_progress=show_progress,
                            progress_position=2,
                        )
                        log.info(f"[ValTuned] {rep}")

                    if fam_bar is not None:
                        fam_bar.update(1)
            finally:
                if fam_bar is not None:
                    fam_bar.close()
                cached_splits.clear()
                prepared_val_local = None
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    if not args.no_summary:
        exp_label = args.exp or "custom_runs"
        for sp in args.splits:
            res = export_cross_run_summary(
                run_dirs=run_dirs,
                summary_dir=Path(args.summary_dir),
                exp_label=exp_label,
                split=sp,
            )
            if res is not None:
                log.info(
                    f"Exported cross-run '{sp}' comparison to {res[0]} and {res[1]}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
