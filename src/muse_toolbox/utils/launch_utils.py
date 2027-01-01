"""Config composition and VRAM-aware GPU assignment helpers for launchers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import math
import os
from pathlib import Path
import re
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

from muse_toolbox.utils.format_utils import register_hydra_resolvers

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunSpec:
    """Resolved specification for a single machine-independent experiment YAML.

    Attributes:
        yaml_rel_path: Experiment YAML path relative to ``PROJECT_ROOT``.
        stem: Experiment YAML stem name without extension.
        run_name: Resolved ``logger.name`` for directory/run identification.
        experiment_name: Resolved ``experiment_name`` / WandB project group.
        dataset_dir_name: Precomputed disk directory name under ``data/datasets/``.
        min_vram_gb: Minimum required GPU VRAM in GiB.
        min_ram_gb: Minimum recommended host RAM in GiB.
        slurm_time: Optional Slurm wall-time hint (e.g., ``"48:00:00"``).
        hydra_args: CLI override arguments passed to ``scripts/main.py``.
    """

    yaml_rel_path: str
    stem: str
    run_name: str
    experiment_name: str
    dataset_dir_name: str
    min_vram_gb: float
    min_ram_gb: float
    slurm_time: str | None
    hydra_args: list[str] = field(default_factory=list)
    resume_run_dir: str | None = None
    resume_ckpt_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializes the run specification into a JSON-compatible dictionary.

        Returns:
            dict[str, Any]: Dictionary representation of all fields.
        """
        return asdict(self)


@dataclass
class GpuInfo:
    """Live telemetry snapshot for a single CUDA GPU queried via ``nvidia-smi``.

    Attributes:
        index: Physical PCI-ordered GPU index (under ``CUDA_DEVICE_ORDER=PCI_BUS_ID``).
        uuid: NVIDIA GPU UUID string.
        name: Human-readable GPU product name.
        memory_total_mib: Total GPU VRAM in MiB.
        memory_used_mib: Currently allocated VRAM in MiB.
        memory_free_mib: Currently free VRAM in MiB.
        utilization_pct: Reported GPU compute utilization percentage.
        compute_cap: CUDA compute capability version (e.g., ``8.6``, ``7.5``, ``6.1``).
        active_pids: Active compute process IDs attached to this GPU.
    """

    index: int
    uuid: str
    name: str
    memory_total_mib: int
    memory_used_mib: int
    memory_free_mib: int
    utilization_pct: int
    compute_cap: float
    active_pids: list[int] = field(default_factory=list)

    def is_compatible_arch(self, min_compute_cap: float = 7.0) -> bool:
        """Checks whether this GPU's CUDA architecture meets the PyTorch minimum.

        Args:
            min_compute_cap: Minimum required compute capability (default ``7.0``).

        Returns:
            bool: ``True`` if ``compute_cap >= min_compute_cap``.
        """
        return self.compute_cap >= min_compute_cap

    def is_idle(self, max_idle_used_mib: int = 500) -> bool:
        """Checks whether this GPU has no active compute processes and low VRAM use.

        Args:
            max_idle_used_mib: Maximum MiB allowed on an idle GPU (e.g., display/ECC).

        Returns:
            bool: ``True`` if no compute PIDs are active and VRAM used is below limit.
        """
        return len(self.active_pids) == 0 and self.memory_used_mib < max_idle_used_mib


def _resolve_input_path(raw_input: str | Path, project_root: Path) -> Path:
    """Resolves a CLI file or directory input against CWD or ``project_root``."""
    candidate = Path(raw_input)
    if candidate.is_absolute():
        return candidate.resolve()
    cwd_path = Path.cwd() / candidate
    if cwd_path.exists():
        return cwd_path.resolve()
    return (project_root / candidate).resolve()


def collect_run_yaml_paths(
    inputs: list[str | Path],
    project_root: Path,
) -> list[Path]:
    """Expands experiment YAML files and directories into validated run config paths.

    Files whose basename starts with ``_`` (such as shared ``_base.yaml`` templates)
    are automatically skipped so users can pass directory paths or globs directly.

    Args:
        inputs: List of experiment ``.yaml``/``.yml`` file paths or directories.
        project_root: Repository root directory containing ``experiments/``.

    Returns:
        list[Path]: Deduplicated, ordered list of runnable experiment YAML paths.

    Raises:
        FileNotFoundError: If an input path does not exist.
        ValueError: If an input lies outside ``experiments/``, is not a YAML file,
            or yields zero runnable configs.
    """
    root_resolved = project_root.resolve()
    experiments_dir = (root_resolved / "experiments").resolve()
    collected: list[Path] = []
    seen: set[Path] = set()

    for raw in inputs:
        resolved = _resolve_input_path(raw, root_resolved)
        if not resolved.exists():
            raise FileNotFoundError(f"Experiment config path not found: {raw}")

        if resolved.is_dir():
            candidates = sorted(
                [
                    p
                    for p in resolved.iterdir()
                    if p.is_file() and p.suffix in {".yaml", ".yml"}
                ],
                key=lambda p: p.name,
            )
        else:
            if resolved.suffix not in {".yaml", ".yml"}:
                raise ValueError(
                    f"Expected a .yaml/.yml file or directory, got: {resolved}"
                )
            candidates = [resolved]

        for path in candidates:
            if path.name.startswith("_"):
                log.info("Skipping helper template YAML: %s", path.name)
                continue
            try:
                path.resolve().relative_to(experiments_dir)
            except ValueError as exc:
                raise ValueError(
                    f"Experiment YAML must live inside '{experiments_dir}', got '{path}'."
                ) from exc
            resolved_yaml = path.resolve()
            if resolved_yaml not in seen:
                seen.add(resolved_yaml)
                collected.append(resolved_yaml)

    if not collected:
        raise ValueError(
            "No runnable experiment YAML files found in the provided inputs."
        )
    return collected


def yaml_path_to_hydra_override(yaml_path: Path, project_root: Path) -> str:
    """Converts an experiment YAML path into a Hydra config-group override string.

    Args:
        yaml_path: Absolute or relative path to the experiment YAML under ``experiments/``.
        project_root: Repository root directory.

    Returns:
        str: Hydra override string of the form ``"+experiments/...=<stem>"``.

    Raises:
        ValueError: If ``yaml_path`` is not inside ``<project_root>/experiments``.
    """
    root_resolved = project_root.resolve()
    experiments_dir = (root_resolved / "experiments").resolve()
    resolved_yaml = yaml_path.resolve()
    resolved_yaml.relative_to(experiments_dir)
    rel_parent = resolved_yaml.relative_to(root_resolved).parent.as_posix()
    return f"+{rel_parent}={resolved_yaml.stem}"


def _extract_optional_str(val: Any) -> str | None:
    """Converts a nullable Hydra value into ``str | None``."""
    if val is None:
        return None
    text = str(val).strip()
    return None if not text or text.lower() == "none" or text.lower() == "null" else text


def resolve_run_specs(
    yaml_paths: list[Path],
    project_root: Path,
    extra_overrides: list[str] | None = None,
    smoke: bool = False,
    smoke_exp_name: str = "J3_smoke_test",
) -> list[RunSpec]:
    """Composes each experiment YAML via Hydra and extracts resource/dataset metadata.

    Args:
        yaml_paths: Ordered list of experiment YAML file paths.
        project_root: Repository root containing ``configs/`` and ``experiments/``.
        extra_overrides: Additional Hydra overrides appended to every run.
        smoke: If ``True``, appends 2-epoch / small-batch smoke-test overrides.
        smoke_exp_name: Experiment/WandB project name applied when ``smoke=True``.

    Returns:
        list[RunSpec]: Resolved specifications matching ``yaml_paths``.
    """
    root_resolved = project_root.resolve()
    config_dir = root_resolved / "configs"
    prev_project_root = os.environ.get("PROJECT_ROOT")
    os.environ["PROJECT_ROOT"] = str(root_resolved)
    register_hydra_resolvers()

    smoke_args: list[str] = []
    if smoke:
        smoke_args = [
            f"experiment_name={smoke_exp_name}",
            f"logger.project={smoke_exp_name}",
            "++trainer.max_epochs=2",
            "++trainer.limit_train_batches=8",
            "++trainer.limit_val_batches=4",
            "++trainer.limit_test_batches=32",
        ]

    resolved_specs: list[RunSpec] = []
    try:
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            for yaml_path in yaml_paths:
                hydra_group_override = yaml_path_to_hydra_override(
                    yaml_path, root_resolved
                )
                run_args = [
                    hydra_group_override,
                    *(extra_overrides or []),
                    *smoke_args,
                ]
                cfg: DictConfig = compose(config_name="default", overrides=run_args)

                logger_cfg = cfg.get("logger")
                run_name = (
                    str(logger_cfg.get("name", yaml_path.stem))
                    if logger_cfg is not None
                    else yaml_path.stem
                )
                dataset_cfg = cfg.get("dataset")
                dataset_dir_name = (
                    str(
                        dataset_cfg.get("precomputed_id")
                        or dataset_cfg.get("id")
                        or "unknown"
                    )
                    if dataset_cfg is not None
                    else "unknown"
                )
                resources_cfg = cfg.get("resources")
                min_vram_gb = (
                    float(resources_cfg.get("min_vram_gb", 8.0))
                    if resources_cfg is not None
                    else 8.0
                )
                min_ram_gb = (
                    float(resources_cfg.get("min_ram_gb", 32.0))
                    if resources_cfg is not None
                    else 32.0
                )
                slurm_time = (
                    _extract_optional_str(resources_cfg.get("slurm_time"))
                    if resources_cfg is not None
                    else None
                )

                rel_yaml = yaml_path.resolve().relative_to(root_resolved).as_posix()
                resolved_specs.append(
                    RunSpec(
                        yaml_rel_path=rel_yaml,
                        stem=yaml_path.stem,
                        run_name=run_name,
                        experiment_name=str(cfg.get("experiment_name", "default_exp")),
                        dataset_dir_name=dataset_dir_name,
                        min_vram_gb=min_vram_gb,
                        min_ram_gb=min_ram_gb,
                        slurm_time=slurm_time,
                        hydra_args=run_args,
                    )
                )
    finally:
        GlobalHydra.instance().clear()
        if prev_project_root is None:
            os.environ.pop("PROJECT_ROOT", None)
        else:
            os.environ["PROJECT_ROOT"] = prev_project_root

    return resolved_specs


_RESUME_MANAGED_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "dataset.num_workers",
        "trainer.devices",
        "hydra.run.dir",
        "resume_ckpt",
        "ckpt_path",
        "train",
        "logger.id",
        "logger.resume",
    }
)
_WANDB_RUN_DIR_RE = re.compile(r"^run-\d{8}_\d{6}-([A-Za-z0-9]+)$")
_SUB_SUFFIX_RE = re.compile(r"_sub(\d+)$")


def _extract_override_key(override: str) -> str:
    """Extracts the normalized dotted key from a Hydra override string."""
    lhs = override.split("=", 1)[0].strip()
    return lhs.lstrip("+~")


def _find_latest_valid_run_subdir(
    model_dir: Path, ckpt_name: str
) -> Path | None:
    """Returns the latest timestamp run subdirectory containing a usable checkpoint."""
    subdirs = sorted(
        [p for p in model_dir.iterdir() if p.is_dir()],
        key=lambda p: p.name,
    )
    candidates: list[Path] = []
    for sub in subdirs:
        ckpt_dir = sub / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        if (ckpt_dir / ckpt_name).is_file():
            candidates.append(sub)
        elif ckpt_name != "last.ckpt" and any(ckpt_dir.glob("*.ckpt")):
            candidates.append(sub)
    return candidates[-1] if candidates else None


def collect_resume_run_dirs(
    inputs: list[str | Path],
    project_root: Path,
    ckpt_name: str = "last.ckpt",
) -> list[tuple[Path, Path | None]]:
    """Resolves CLI resume targets into canonical ``(run_dir, explicit_ckpt)`` pairs.

    Supports three input forms:
    1. Direct ``.ckpt`` file path.
    2. Concrete timestamped run directory (contains ``checkpoints/`` or ``logging/.hydra/``).
    3. Model parent directory containing timestamped run subdirectories (picks the
       latest subdirectory containing a valid checkpoint, skipping empty crash dirs).

    Paths are canonicalized via ``Path.resolve()`` so symlinks such as
    ``/dss/work -> /fs/dss/work`` match Lightning's saved ``ModelCheckpoint.dirpath``.

    Args:
        inputs: List of checkpoint files, run directories, or model parent directories.
        project_root: Repository root directory for resolving relative paths.
        ckpt_name: Expected checkpoint filename inside ``checkpoints/``.

    Returns:
        list[tuple[Path, Path | None]]: Deduplicated ``(run_dir, explicit_ckpt)`` pairs.

    Raises:
        FileNotFoundError: If an input path does not exist or contains no valid checkpoint.
        ValueError: If an input file is not a ``.ckpt`` file or no targets resolve.
    """
    root_resolved = project_root.resolve()
    collected: list[tuple[Path, Path | None]] = []
    seen_dirs: set[Path] = set()

    for raw in inputs:
        resolved = _resolve_input_path(raw, root_resolved)
        if not resolved.exists():
            raise FileNotFoundError(f"Resume target not found: {raw}")

        explicit_ckpt: Path | None = None
        if resolved.is_file():
            if resolved.suffix != ".ckpt":
                raise ValueError(
                    f"Expected a .ckpt file or run/model directory, got: {resolved}"
                )
            explicit_ckpt = resolved
            run_dir = (
                resolved.parent.parent
                if resolved.parent.name == "checkpoints"
                else resolved.parent
            )
        elif (resolved / "checkpoints").is_dir() or (
            resolved / "logging" / ".hydra"
        ).is_dir():
            run_dir = resolved
        else:
            latest = _find_latest_valid_run_subdir(resolved, ckpt_name=ckpt_name)
            if latest is None:
                raise FileNotFoundError(
                    f"No valid run subdirectory with checkpoints/{ckpt_name} found in: {resolved}"
                )
            run_dir = latest.resolve()

        if run_dir in seen_dirs:
            log.warning("Skipping duplicate resume target for run dir: %s", run_dir)
            continue
        seen_dirs.add(run_dir)
        collected.append((run_dir, explicit_ckpt))

    if not collected:
        raise ValueError("No valid resume targets found in the provided inputs.")
    return collected


def _detect_wandb_run_id(run_dir: Path) -> str | None:
    """Detects the existing W&B run ID stored inside ``<run_dir>/logging/wandb``."""
    wandb_dir = run_dir / "logging" / "wandb"
    if not wandb_dir.is_dir():
        return None

    latest_link = wandb_dir / "latest-run"
    if latest_link.exists():
        match = _WANDB_RUN_DIR_RE.match(latest_link.resolve().name)
        if match:
            return match.group(1)

    matched_ids: list[tuple[str, str]] = []
    for entry in sorted(wandb_dir.glob("run-*-*"), key=lambda p: p.name):
        match = _WANDB_RUN_DIR_RE.match(entry.name)
        if match:
            matched_ids.append((entry.name, match.group(1)))
    return matched_ids[-1][1] if matched_ids else None


def _remap_renamed_experiment_override(
    override: str, project_root: Path
) -> str:
    """Handles experiment YAMLs renamed by trailing ``_subN`` suffix."""
    if not override.startswith("+experiments/") or "=" not in override:
        return override
    lhs, rhs = override.split("=", 1)
    group_rel = lhs[1:].strip()
    stem = rhs.strip().strip('"').strip("'")
    orig_yaml = project_root / group_rel / f"{stem}.yaml"
    if orig_yaml.is_file():
        return override

    parent_match = _SUB_SUFFIX_RE.search(Path(group_rel).name)
    stem_match = _SUB_SUFFIX_RE.search(stem)
    if parent_match and stem_match and parent_match.group(1) != stem_match.group(1):
        new_stem = _SUB_SUFFIX_RE.sub(f"_sub{parent_match.group(1)}", stem)
        remapped_yaml = project_root / group_rel / f"{new_stem}.yaml"
        if remapped_yaml.is_file():
            remapped = f"{lhs}={new_stem}"
            log.warning(
                "Experiment YAML '%s' was not found; remapped to '%s'.",
                override,
                remapped,
            )
            return remapped
    return override


def _load_clean_saved_overrides(run_dir: Path, project_root: Path) -> list[str]:
    """Loads saved Hydra overrides for ``run_dir`` and strips resume-managed keys."""
    hydra_dir = run_dir / "logging" / ".hydra"
    initial_path = hydra_dir / "overrides_initial.yaml"
    default_path = hydra_dir / "overrides.yaml"
    overrides_path = initial_path if initial_path.is_file() else default_path
    if not overrides_path.is_file():
        raise FileNotFoundError(
            f"Saved Hydra overrides not found in {hydra_dir} (expected overrides.yaml)."
        )

    raw_overrides = OmegaConf.load(overrides_path)
    if raw_overrides is None:
        return []

    cleaned: list[str] = []
    for item in list(raw_overrides):
        ov_str = str(item).strip()
        if not ov_str:
            continue
        key = _extract_override_key(ov_str)
        if key in _RESUME_MANAGED_OVERRIDE_KEYS:
            continue
        cleaned.append(_remap_renamed_experiment_override(ov_str, project_root))
    return cleaned


def _resolve_best_or_selected_ckpt(
    run_dir: Path,
    explicit_ckpt: Path | None,
    ckpt_name: str,
    eval_only: bool,
) -> Path:
    """Resolves the exact checkpoint file to use for training resume or eval-only mode."""
    if explicit_ckpt is not None:
        resolved = explicit_ckpt.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Explicit checkpoint not found: {resolved}")
        return resolved

    ckpt_dir = run_dir / "checkpoints"
    target = (ckpt_dir / ckpt_name).resolve()
    if not eval_only:
        if not target.is_file():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {target}"
            )
        return target

    if ckpt_name != "last.ckpt" and target.is_file():
        return target

    last_ckpt = ckpt_dir / "last.ckpt"
    if last_ckpt.is_file():
        import torch

        ckpt_meta = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        callbacks_state = ckpt_meta.get("callbacks", {})
        if isinstance(callbacks_state, dict):
            for cb_key, cb_state in callbacks_state.items():
                if "ModelCheckpoint" in str(cb_key) and isinstance(cb_state, dict):
                    best_raw = cb_state.get("best_model_path")
                    if isinstance(best_raw, str) and best_raw.strip():
                        best_cand = Path(best_raw)
                        if best_cand.is_file():
                            return best_cand.resolve()
                        local_cand = ckpt_dir / best_cand.name
                        if local_cand.is_file():
                            return local_cand.resolve()

    epoch_ckpts = sorted(ckpt_dir.glob("epoch=*.ckpt")) if ckpt_dir.is_dir() else []
    if epoch_ckpts:
        return epoch_ckpts[-1].resolve()
    if not target.is_file():
        raise FileNotFoundError(
            f"No usable checkpoint found for eval-only mode in: {ckpt_dir}"
        )
    return target


def resolve_resume_specs(
    inputs: list[str | Path],
    project_root: Path,
    ckpt_name: str = "last.ckpt",
    eval_only: bool = False,
    force: bool = False,
    skip_completed: bool = False,
    extra_overrides: list[str] | None = None,
) -> list[RunSpec]:
    """Resolves existing interrupted run directories into resumable ``RunSpec`` entries.

    Reloads saved Hydra overrides from ``logging/.hydra/``, pins ``hydra.run.dir`` to the
    canonical resolved run directory (preserving exact ``ModelCheckpoint.dirpath`` match
    across symlinks), attaches ``resume_ckpt`` (or ``train=False`` + ``ckpt_path`` for
    ``eval_only``), and resumes the existing W&B run ID when available.

    Args:
        inputs: Checkpoint paths, timestamped run dirs, or model parent dirs.
        project_root: Repository root containing ``configs/`` and ``experiments/``.
        ckpt_name: Checkpoint filename to resume from (default ``"last.ckpt"``).
        eval_only: If ``True``, skips training and runs best-checkpoint validation/testing.
        force: If ``True``, allows resuming/re-evaluating runs with existing test metrics.
        skip_completed: If ``True``, skips runs with existing test metrics instead of raising.
        extra_overrides: Additional Hydra overrides appended to every resumed run.

    Returns:
        list[RunSpec]: Resolved specifications ready for Slurm or GPU-queue dispatch.

    Raises:
        ValueError: If a target is already completed (without ``force``/``skip_completed``)
            or if zero unfinished run directories remain.
    """
    root_resolved = project_root.resolve()
    config_dir = root_resolved / "configs"
    targets = collect_resume_run_dirs(inputs, root_resolved, ckpt_name=ckpt_name)

    prev_project_root = os.environ.get("PROJECT_ROOT")
    os.environ["PROJECT_ROOT"] = str(root_resolved)
    register_hydra_resolvers()

    extra_list = list(extra_overrides or [])
    user_sets_logger_id = any(
        _extract_override_key(ov) == "logger.id" for ov in extra_list
    )

    resolved_specs: list[RunSpec] = []
    try:
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
            for run_dir, explicit_ckpt in targets:
                metrics_csv = run_dir / "test" / "results" / "test_metrics_summary.csv"
                if metrics_csv.is_file():
                    if skip_completed:
                        log.info(
                            "Skipping completed run (found %s): %s",
                            metrics_csv.name,
                            run_dir,
                        )
                        continue
                    if not force:
                        raise ValueError(
                            f"Run already appears completed ({metrics_csv} exists). "
                            "Pass --force to re-run or --skip-completed to skip it."
                        )

                ckpt_path = _resolve_best_or_selected_ckpt(
                    run_dir=run_dir,
                    explicit_ckpt=explicit_ckpt,
                    ckpt_name=ckpt_name,
                    eval_only=eval_only,
                )
                base_overrides = _load_clean_saved_overrides(run_dir, root_resolved)
                compose_args = [*base_overrides, *extra_list]
                cfg: DictConfig = compose(config_name="default", overrides=compose_args)

                logger_cfg = cfg.get("logger")
                run_name = (
                    str(logger_cfg.get("name", run_dir.parent.name))
                    if logger_cfg is not None
                    else run_dir.parent.name
                )
                dataset_cfg = cfg.get("dataset")
                dataset_dir_name = (
                    str(
                        dataset_cfg.get("precomputed_id")
                        or dataset_cfg.get("id")
                        or "unknown"
                    )
                    if dataset_cfg is not None
                    else "unknown"
                )
                resources_cfg = cfg.get("resources")
                min_vram_gb = (
                    float(resources_cfg.get("min_vram_gb", 8.0))
                    if resources_cfg is not None
                    else 8.0
                )
                min_ram_gb = (
                    float(resources_cfg.get("min_ram_gb", 32.0))
                    if resources_cfg is not None
                    else 32.0
                )
                slurm_time = (
                    _extract_optional_str(resources_cfg.get("slurm_time"))
                    if resources_cfg is not None
                    else None
                )

                run_args = [
                    *base_overrides,
                    *extra_list,
                    f'hydra.run.dir="{run_dir.as_posix()}"',
                ]
                if eval_only:
                    run_args.extend(
                        ["train=False", f'ckpt_path="{ckpt_path.as_posix()}"']
                    )
                else:
                    run_args.extend(
                        ["train=True", f'resume_ckpt="{ckpt_path.as_posix()}"']
                    )

                if not user_sets_logger_id:
                    wandb_id = _detect_wandb_run_id(run_dir)
                    if wandb_id is not None:
                        run_args.extend(
                            [f'++logger.id="{wandb_id}"', '++logger.resume="allow"']
                        )

                try:
                    display_path = run_dir.relative_to(root_resolved).as_posix()
                except ValueError:
                    display_path = run_dir.as_posix()

                resolved_specs.append(
                    RunSpec(
                        yaml_rel_path=display_path,
                        stem=f"{run_name}_{run_dir.name}",
                        run_name=run_name,
                        experiment_name=str(cfg.get("experiment_name", "default_exp")),
                        dataset_dir_name=dataset_dir_name,
                        min_vram_gb=min_vram_gb,
                        min_ram_gb=min_ram_gb,
                        slurm_time=slurm_time,
                        hydra_args=run_args,
                        resume_run_dir=run_dir.as_posix(),
                        resume_ckpt_path=ckpt_path.as_posix(),
                    )
                )
    finally:
        GlobalHydra.instance().clear()
        if prev_project_root is None:
            os.environ.pop("PROJECT_ROOT", None)
        else:
            os.environ["PROJECT_ROOT"] = prev_project_root

    if not resolved_specs:
        raise ValueError("No unfinished run directories left to resume.")
    return resolved_specs


def _safe_int(val: str, default: int = 0) -> int:
    """Parses an integer string from ``nvidia-smi`` CSV, handling ``[N/A]`` safely."""
    cleaned = val.strip()
    if not cleaned or cleaned.startswith("["):
        return default
    return int(float(cleaned))


def parse_nvidia_smi_output(gpu_csv: str, apps_csv: str = "") -> list[GpuInfo]:
    """Parses ``nvidia-smi`` CSV outputs into structured ``GpuInfo`` entries.

    Expected queries:
        - ``gpu_csv``: ``nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap --format=csv,noheader,nounits``
        - ``apps_csv``: ``nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits``

    Args:
        gpu_csv: Raw CSV text from ``--query-gpu``.
        apps_csv: Raw CSV text from ``--query-compute-apps``.

    Returns:
        list[GpuInfo]: Parsed GPUs ordered by ``index``.

    Raises:
        ValueError: If a non-empty GPU CSV row has fewer than 8 fields.
    """
    pids_by_uuid: dict[str, list[int]] = {}
    for line in apps_csv.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("["):
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 2:
            continue
        gpu_uuid = parts[0]
        pid = _safe_int(parts[1], default=-1)
        if pid >= 0:
            pids_by_uuid.setdefault(gpu_uuid, []).append(pid)

    gpus: list[GpuInfo] = []
    for line in gpu_csv.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) < 8:
            raise ValueError(
                f"Expected 8 CSV columns from nvidia-smi --query-gpu, got {len(parts)}: {stripped!r}"
            )
        uuid = parts[1]
        gpus.append(
            GpuInfo(
                index=_safe_int(parts[0]),
                uuid=uuid,
                name=parts[2],
                memory_total_mib=_safe_int(parts[3]),
                memory_used_mib=_safe_int(parts[4]),
                memory_free_mib=_safe_int(parts[5]),
                utilization_pct=_safe_int(parts[6]),
                compute_cap=float(parts[7]) if not parts[7].startswith("[") else 0.0,
                active_pids=pids_by_uuid.get(uuid, []),
            )
        )

    gpus.sort(key=lambda g: g.index)
    return gpus


def format_gpu_table(
    gpus: list[GpuInfo],
    min_compute_cap: float = 7.0,
    max_idle_used_mib: int = 500,
) -> str:
    """Formats a readable GPU availability table for terminal status displays.

    Args:
        gpus: Parsed ``GpuInfo`` list.
        min_compute_cap: Minimum supported CUDA compute capability.
        max_idle_used_mib: Idle VRAM usage threshold in MiB.

    Returns:
        str: Multi-line formatted table string.
    """
    if not gpus:
        return "  (no GPUs reported)"

    lines = [
        f"  {'ID':>2}  {'GPU Name':<28}  {'Used / Total (MiB)':>19}  {'Free (MiB)':>10}  {'Util':>4}  {'Arch':>5}  {'Status'}"
    ]
    for g in gpus:
        if not g.is_compatible_arch(min_compute_cap):
            status = f"UNSUPPORTED (sm_{int(round(g.compute_cap * 10))})"
        elif not g.is_idle(max_idle_used_mib):
            pid_note = f"pids={','.join(map(str, g.active_pids))}" if g.active_pids else "vram_used"
            status = f"BUSY ({pid_note})"
        elif g.compute_cap < 8.0:
            status = "FREE (no native bf16)"
        else:
            status = "FREE"
        mem_col = f"{g.memory_used_mib} / {g.memory_total_mib}"
        lines.append(
            f"  {g.index:>2}  {g.name[:28]:<28}  {mem_col:>19}  {g.memory_free_mib:>10}  {g.utilization_pct:>3}%  {g.compute_cap:>5.1f}  {status}"
        )
    return "\n".join(lines)


def _format_no_gpu_error(
    run: RunSpec,
    req_mib: int,
    gpus: list[GpuInfo],
    min_compute_cap: float,
    max_idle_used_mib: int,
    reason_prefix: str,
) -> RuntimeError:
    """Builds a diagnostic error message when no GPU can accommodate ``run``."""
    table = format_gpu_table(
        gpus, min_compute_cap=min_compute_cap, max_idle_used_mib=max_idle_used_mib
    )
    return RuntimeError(
        f"{reason_prefix} for '{run.stem}' (requires >= {run.min_vram_gb:g} GiB / {req_mib} MiB VRAM, "
        f"compute_cap >= {min_compute_cap:.1f}).\n{table}"
    )


def assign_runs_to_gpus(
    runs: list[RunSpec],
    gpus: list[GpuInfo],
    manual_gpu_ids: list[int] | None = None,
    prefer_fastest: bool = False,
    allow_queue: bool = True,
    ignore_vram: bool = False,
    min_compute_cap: float = 7.0,
    max_idle_used_mib: int = 500,
) -> dict[int, list[RunSpec]]:
    """Assigns experiment runs onto GPUs using descending-VRAM best-fit packing.

    Runs are scheduled hardest-first (descending ``min_vram_gb``) so large models
    claim high-VRAM GPUs before smaller models occupy them. When more runs are
    requested than eligible free GPUs and ``allow_queue=True``, overflow runs queue
    sequentially only onto GPUs that satisfy each run's VRAM requirement.

    Args:
        runs: Ordered list of resolved experiment specifications.
        gpus: Live host GPU snapshots.
        manual_gpu_ids: Optional explicit GPU indices overriding auto-detection.
        prefer_fastest: If ``True``, prefers largest-VRAM GPUs instead of best-fit.
        allow_queue: If ``True``, queues overflow runs onto compatible GPUs.
        ignore_vram: If ``True``, bypasses VRAM checks (still checks CUDA arch).
        min_compute_cap: Minimum required CUDA compute capability.
        max_idle_used_mib: Maximum MiB allocated to still treat a GPU as idle.

    Returns:
        dict[int, list[RunSpec]]: Mapping ``gpu_index -> [RunSpec, ...]`` sorted by
            ``gpu_index`` (only non-empty queues included).

    Raises:
        ValueError: If ``manual_gpu_ids`` references unknown or unsupported GPUs, or
            if ``runs`` is empty.
        RuntimeError: If no GPU meets architecture/VRAM/idle constraints (or if
            ``allow_queue=False`` and runs outnumber free compatible GPUs).
    """
    if not runs:
        raise ValueError("Cannot assign an empty run list to GPUs.")

    gpu_by_idx: dict[int, GpuInfo] = {g.index: g for g in gpus}

    if manual_gpu_ids is not None:
        if not manual_gpu_ids:
            raise ValueError("manual_gpu_ids cannot be empty when specified.")
        candidate_gpus: list[GpuInfo] = []
        for gid in dict.fromkeys(manual_gpu_ids):
            if gid not in gpu_by_idx:
                raise ValueError(
                    f"Requested GPU {gid} not found on host (available: {sorted(gpu_by_idx)})."
                )
            gpu = gpu_by_idx[gid]
            if not gpu.is_compatible_arch(min_compute_cap):
                raise ValueError(
                    f"Requested GPU {gid} ({gpu.name}, sm_{int(round(gpu.compute_cap * 10))}) "
                    f"is below minimum compute capability {min_compute_cap:.1f}."
                )
            if not gpu.is_idle(max_idle_used_mib):
                log.warning(
                    "Manually selected GPU %d (%s) appears busy (%d/%d MiB used, pids=%s).",
                    gpu.index,
                    gpu.name,
                    gpu.memory_used_mib,
                    gpu.memory_total_mib,
                    gpu.active_pids,
                )
            candidate_gpus.append(gpu)
    else:
        candidate_gpus = [
            g
            for g in gpus
            if g.is_compatible_arch(min_compute_cap) and g.is_idle(max_idle_used_mib)
        ]

    queues: dict[int, list[RunSpec]] = {g.index: [] for g in candidate_gpus}
    indexed_runs = sorted(
        enumerate(runs),
        key=lambda pair: (-pair[1].min_vram_gb, pair[0]),
    )

    for _, run in indexed_runs:
        req_mib = int(math.ceil(run.min_vram_gb * 1024))
        if manual_gpu_ids is not None:
            compatible = [
                g
                for g in candidate_gpus
                if ignore_vram or g.memory_total_mib >= req_mib
            ]
        else:
            compatible = [
                g
                for g in candidate_gpus
                if ignore_vram or g.memory_free_mib >= req_mib
            ]

        if not allow_queue:
            compatible = [g for g in compatible if len(queues[g.index]) == 0]

        if not compatible:
            scope_gpus = (
                candidate_gpus
                if manual_gpu_ids is not None
                else [g for g in gpus if g.is_compatible_arch(min_compute_cap)]
            )
            has_physically_large_gpu = any(
                g.memory_total_mib >= req_mib for g in scope_gpus
            )
            if not has_physically_large_gpu:
                reason = (
                    f"None of the selected GPU(s) {manual_gpu_ids} have enough total VRAM"
                    if manual_gpu_ids is not None
                    else "No compatible GPU on this machine has enough total VRAM"
                )
            elif not allow_queue and candidate_gpus:
                reason = "Not enough idle compatible GPUs without queuing (--no-queue active)"
            else:
                reason = "No idle compatible GPU is currently free with enough VRAM"
            raise _format_no_gpu_error(
                run=run,
                req_mib=req_mib,
                gpus=gpus,
                min_compute_cap=min_compute_cap,
                max_idle_used_mib=max_idle_used_mib,
                reason_prefix=reason,
            )

        best_gpu = min(
            compatible,
            key=lambda g: (
                len(queues[g.index]),
                -g.memory_total_mib if prefer_fastest else g.memory_total_mib,
                g.index,
            ),
        )
        queues[best_gpu.index].append(run)

    return {gid: q for gid, q in sorted(queues.items()) if q}


_SLURM_UNAVAILABLE_STATE_PREFIXES: tuple[str, ...] = (
    "down",
    "drain",
    "drng",
    "maint",
    "fail",
    "unk",
    "reboot",
    "power_down",
    "future",
    "reserved",
)

_SLURM_SELF_BLOCKED_REASON_PREFIXES: tuple[str, ...] = (
    "Dependency",
    "JobArrayTaskLimit",
    "JobHeld",
    "BeginTime",
    "AssocMaxJobs",
    "QOSMaxJobsPerUser",
)

_SLURM_GRES_GPU_RE = re.compile(r"(?:^|,)gpu:(?:([^:,()]+):)?(\d+)")
_SLURM_TRES_GPU_RE = re.compile(r"(?:^|,)(?:gres[:/])?gpu(?::[^:,=]+)?[:=](\d+)", re.IGNORECASE)
_SLURM_ARRAY_RANGE_RE = re.compile(r"_\[([^\]]+)\]$")


@dataclass
class SlurmNodeGpuInfo:
    """Live Slurm telemetry snapshot for a single GPU compute node.

    Attributes:
        node: Slurm node hostname (e.g., ``"hfag001"``).
        partitions: Ordered list of ``(partition_name, compact_timelimit)`` pairs.
        state: Normalized lowercase Slurm node state (e.g., ``"idle"``, ``"mixed"``).
        gpu_model: GPU model string(s), joined with ``"+"`` if heterogeneous.
        gpus_total: Total GPUs configured on the node.
        gpus_used: Currently allocated GPUs on the node.
        cpus_used: Allocated CPU cores on the node.
        cpus_total: Total CPU cores on the node.
        mem_alloc_mib: Allocated host memory in MiB.
        mem_total_mib: Total host memory in MiB.
    """

    node: str
    partitions: list[tuple[str, str]]
    state: str
    gpu_model: str
    gpus_total: int
    gpus_used: int
    cpus_used: int
    cpus_total: int
    mem_alloc_mib: int
    mem_total_mib: int

    def is_available(self) -> bool:
        """Checks whether this node is eligible to schedule new jobs.

        Returns:
            bool: ``False`` when the node state indicates down, drain, maintenance,
                failure, or otherwise unavailable status.
        """
        base_state = self.state.rstrip("*~#$!@%+^").lower()
        return not any(
            base_state.startswith(prefix) for prefix in _SLURM_UNAVAILABLE_STATE_PREFIXES
        )

    def gpus_free(self) -> int:
        """Returns the number of schedulable free GPUs on this node.

        Returns:
            int: ``0`` if the node is unavailable, otherwise ``max(0, total - used)``.
        """
        if not self.is_available():
            return 0
        return max(0, self.gpus_total - self.gpus_used)


@dataclass
class SlurmQueueJob:
    """Parsed Slurm queue entry representing a single job or unexpanded job array.

    Attributes:
        job_id: Slurm job ID string (may include array range suffix).
        partition: Target partition name(s).
        user: Submitting username.
        name: Job name.
        state: Compact Slurm state code (e.g., ``"R"``, ``"PD"``, ``"CG"``).
        elapsed: Elapsed wall-clock time string.
        time_limit: Requested wall-clock time limit string.
        nodes: Requested node count.
        cpus: Requested CPU count.
        gpus_per_task: GPUs requested per job/array task (across ``nodes``).
        array_tasks: Number of tasks represented by this row (``1`` if non-array).
        total_gpus: Total GPUs represented (``gpus_per_task * array_tasks``).
        nodelist_or_reason: Running node list or pending reason string.
    """

    job_id: str
    partition: str
    user: str
    name: str
    state: str
    elapsed: str
    time_limit: str
    nodes: int
    cpus: int
    gpus_per_task: int
    array_tasks: int
    total_gpus: int
    nodelist_or_reason: str

    def is_waiting_for_resources(self) -> bool:
        """Checks whether a pending job is actively waiting on cluster capacity.

        Returns:
            bool: ``True`` if ``state == "PD"`` and the pending reason is not a
                self-blocked/held condition such as ``Dependency`` or ``JobArrayTaskLimit``.
        """
        if self.state != "PD":
            return False
        reason = self.nodelist_or_reason.strip().strip("()")
        if not reason:
            return True
        return not any(
            reason.startswith(prefix) for prefix in _SLURM_SELF_BLOCKED_REASON_PREFIXES
        )


def _format_slurm_timelimit(raw: str) -> str:
    """Formats a Slurm time limit string compactly (e.g., ``21-00:00:00`` -> ``21d``)."""
    text = raw.strip()
    if text.lower() == "infinite":
        return "inf"
    if "-" in text:
        day_part, time_part = text.split("-", 1)
        hms = time_part.split(":")
        if day_part.isdigit() and len(hms) == 3 and all(p.isdigit() for p in hms):
            days, hours, mins, secs = int(day_part), int(hms[0]), int(hms[1]), int(hms[2])
            if mins == 0 and secs == 0:
                return f"{days}d" if hours == 0 else f"{days}d{hours}h"
        return text
    hms = text.split(":")
    if len(hms) == 3 and all(p.isdigit() for p in hms):
        hours, mins, secs = int(hms[0]), int(hms[1]), int(hms[2])
        if mins == 0 and secs == 0:
            return f"{hours}h"
    return text


def _parse_slurm_gres_gpus(gres_field: str) -> tuple[str, int]:
    """Extracts GPU model name(s) and total GPU count from a Slurm GRES field."""
    models: list[str] = []
    total = 0
    for match in _SLURM_GRES_GPU_RE.finditer(gres_field):
        model = match.group(1) or "GPU"
        count = int(match.group(2))
        if model not in models:
            models.append(model)
        total += count
    return ("+".join(models) if models else "GPU", total)


def _count_slurm_array_tasks(job_id: str) -> int:
    """Counts pending/active array tasks represented by a Slurm job ID string."""
    match = _SLURM_ARRAY_RANGE_RE.search(job_id.strip())
    if not match:
        return 1
    spec = match.group(1).split("%", 1)[0].strip()
    if not spec:
        return 1
    total = 0
    for token in spec.split(","):
        item = token.strip()
        if not item:
            continue
        if "-" in item:
            bounds_and_step = item.split(":", 1)
            step = int(bounds_and_step[1]) if len(bounds_and_step) == 2 else 1
            start_str, end_str = bounds_and_step[0].split("-", 1)
            if start_str.isdigit() and end_str.isdigit() and step > 0:
                start, end = int(start_str), int(end_str)
                if end >= start:
                    total += (end - start) // step + 1
                    continue
        elif item.isdigit():
            total += 1
            continue
        log.debug("Could not parse Slurm array range token %r in job ID %r", item, job_id)
        return 1
    return max(1, total)


def _parse_slurm_tres_gpus(tres_field: str, nodes: int) -> int:
    """Extracts GPUs per job/task from Slurm ``%b`` (``TRES_PER_NODE``) field."""
    cleaned = tres_field.strip()
    if not cleaned or cleaned.upper() in {"N/A", "(NULL)"}:
        return 0
    gpus_per_node = 0
    for match in _SLURM_TRES_GPU_RE.finditer(cleaned):
        gpus_per_node += int(match.group(1))
    if gpus_per_node == 0 and "gpu" in cleaned.lower():
        gpus_per_node = 1
    return gpus_per_node * max(1, nodes)


def parse_slurm_sinfo_output(sinfo_text: str) -> list[SlurmNodeGpuInfo]:
    """Parses Slurm ``sinfo -h -N`` output into deduplicated ``SlurmNodeGpuInfo`` entries.

    Expected command format:
        ``sinfo -h -N -p "<partitions>" -O "NodeList:24,Partition:24,StateLong:20,Time:16,Gres:64,GresUsed:80,CPUsState:28,Memory:16,AllocMem:16"``

    Nodes appearing in multiple partitions (e.g., ``mpcg001`` in both ``mpcg.p`` and
    ``all_gpu.p``) are deduplicated while retaining all ``(partition, timelimit)`` pairs.

    Args:
        sinfo_text: Raw stdout text from ``sinfo``.

    Returns:
        list[SlurmNodeGpuInfo]: Deduplicated GPU nodes sorted by node name.
    """
    nodes_by_name: dict[str, SlurmNodeGpuInfo] = {}
    for line in sinfo_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 9:
            log.warning("Skipping unexpected sinfo line (%d fields): %r", len(parts), stripped)
            continue

        node_name = parts[0]
        part_name = parts[1].rstrip("*")
        raw_state = parts[2].lower()
        time_limit = _format_slurm_timelimit(parts[3])
        gres_field = parts[4]
        gres_used_field = parts[5]
        cpus_field = parts[6]
        mem_total_mib = _safe_int(parts[7])
        mem_alloc_mib = _safe_int(parts[8])

        gpu_model, gpus_total = _parse_slurm_gres_gpus(gres_field)
        if gpus_total <= 0:
            continue
        _, gpus_used = _parse_slurm_gres_gpus(gres_used_field)

        cpu_parts = cpus_field.split("/")
        cpus_used = _safe_int(cpu_parts[0]) if len(cpu_parts) >= 4 else 0
        cpus_total = _safe_int(cpu_parts[3]) if len(cpu_parts) >= 4 else 0

        part_entry = (part_name, time_limit)
        existing = nodes_by_name.get(node_name)
        if existing is None:
            nodes_by_name[node_name] = SlurmNodeGpuInfo(
                node=node_name,
                partitions=[part_entry],
                state=raw_state,
                gpu_model=gpu_model,
                gpus_total=gpus_total,
                gpus_used=gpus_used,
                cpus_used=cpus_used,
                cpus_total=cpus_total,
                mem_alloc_mib=mem_alloc_mib,
                mem_total_mib=mem_total_mib,
            )
        else:
            if part_entry not in existing.partitions:
                existing.partitions.append(part_entry)
            existing.gpus_total = max(existing.gpus_total, gpus_total)
            existing.gpus_used = max(existing.gpus_used, gpus_used)
            existing.cpus_used = max(existing.cpus_used, cpus_used)
            existing.cpus_total = max(existing.cpus_total, cpus_total)
            existing.mem_alloc_mib = max(existing.mem_alloc_mib, mem_alloc_mib)
            existing.mem_total_mib = max(existing.mem_total_mib, mem_total_mib)
            # Keep the more restrictive state if partitions disagree.
            cand = SlurmNodeGpuInfo(
                node=node_name,
                partitions=[],
                state=raw_state,
                gpu_model=gpu_model,
                gpus_total=gpus_total,
                gpus_used=gpus_used,
                cpus_used=cpus_used,
                cpus_total=cpus_total,
                mem_alloc_mib=mem_alloc_mib,
                mem_total_mib=mem_total_mib,
            )
            if existing.is_available() and not cand.is_available():
                existing.state = raw_state

    return [nodes_by_name[k] for k in sorted(nodes_by_name)]


def parse_slurm_squeue_output(squeue_text: str) -> list[SlurmQueueJob]:
    """Parses pipe-delimited Slurm ``squeue -h`` output into ``SlurmQueueJob`` entries.

    Expected command format:
        ``squeue -h -p "<partitions>" -o "%i|%P|%u|%j|%t|%M|%l|%D|%C|%b|%R"``

    Args:
        squeue_text: Raw stdout text from ``squeue``.

    Returns:
        list[SlurmQueueJob]: Parsed queue entries in reported order.
    """
    jobs: list[SlurmQueueJob] = []
    for line in squeue_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split("|", 10)
        if len(parts) < 11:
            log.warning("Skipping unexpected squeue line (%d fields): %r", len(parts), stripped)
            continue

        job_id = parts[0].strip()
        nodes = max(1, _safe_int(parts[7], default=1))
        cpus = _safe_int(parts[8], default=0)
        gpus_per_task = _parse_slurm_tres_gpus(parts[9], nodes=nodes)
        array_tasks = _count_slurm_array_tasks(job_id)

        jobs.append(
            SlurmQueueJob(
                job_id=job_id,
                partition=parts[1].strip(),
                user=parts[2].strip(),
                name=parts[3].strip(),
                state=parts[4].strip(),
                elapsed=parts[5].strip(),
                time_limit=parts[6].strip(),
                nodes=nodes,
                cpus=cpus,
                gpus_per_task=gpus_per_task,
                array_tasks=array_tasks,
                total_gpus=gpus_per_task * array_tasks,
                nodelist_or_reason=parts[10].strip(),
            )
        )
    return jobs


def format_slurm_status(
    nodes: list[SlurmNodeGpuInfo],
    jobs: list[SlurmQueueJob],
    target_user: str = "",
) -> str:
    """Formats a readable Slurm GPU occupancy, partition, queue, and user-job summary.

    Args:
        nodes: Deduplicated GPU node snapshots from ``parse_slurm_sinfo_output``.
        jobs: Cluster-wide queue entries from ``parse_slurm_squeue_output``.
        target_user: Optional username whose jobs are shown in the final table.

    Returns:
        str: Multi-line formatted status report.
    """
    lines: list[str] = []

    if not nodes:
        lines.append("  (no Slurm GPU nodes reported)")
    else:
        part_strs = {
            n.node: ", ".join(f"{p}({tl})" for p, tl in n.partitions) for n in nodes
        }
        part_col_w = max(10, max(len(s) for s in part_strs.values()))
        lines.append(
            f"  {'Node':<10}  {'Partitions':<{part_col_w}}  {'GPU':<7}  "
            f"{'Used / Total':>12}  {'Free':>4}  {'CPUs (U/T)':>10}  {'RAM (GiB)':>11}  {'Status'}"
        )
        for n in nodes:
            if not n.is_available():
                status = f"UNAVAILABLE ({n.state})"
            elif n.gpus_used == 0:
                status = "FREE"
            elif n.gpus_used < n.gpus_total:
                status = "PARTIAL"
            else:
                status = "FULL"
            used_tot = f"{n.gpus_used} / {n.gpus_total}"
            cpus_col = f"{n.cpus_used}/{n.cpus_total}"
            ram_col = f"{round(n.mem_alloc_mib / 1024)}/{round(n.mem_total_mib / 1024)}"
            lines.append(
                f"  {n.node:<10}  {part_strs[n.node]:<{part_col_w}}  {n.gpu_model:<7}  "
                f"{used_tot:>12}  {n.gpus_free():>4}  {cpus_col:>10}  {ram_col:>11}  {status}"
            )

        # Partition summary (with dynamic overlap note for shared nodes).
        part_order: list[str] = []
        part_time: dict[str, str] = {}
        part_nodes: dict[str, list[SlurmNodeGpuInfo]] = {}
        node_part_sets: dict[str, set[str]] = {}
        for n in nodes:
            node_part_sets[n.node] = {p for p, _ in n.partitions}
            for p, tl in n.partitions:
                if p not in part_nodes:
                    part_order.append(p)
                    part_time[p] = tl
                    part_nodes[p] = []
                part_nodes[p].append(n)

        lines.append("")
        lines.append("Partition summary:")
        label_strs = {p: f"{p} ({part_time[p]})" for p in part_order}
        label_w = max(len(v) for v in label_strs.values())
        for p in part_order:
            p_nodes = part_nodes[p]
            p_free = sum(n.gpus_free() for n in p_nodes)
            p_total = sum(n.gpus_total for n in p_nodes)
            p_used = sum(n.gpus_used for n in p_nodes)
            models: list[str] = []
            shared_with: set[str] = set()
            for n in p_nodes:
                if n.gpu_model not in models:
                    models.append(n.gpu_model)
                for other_p in node_part_sets[n.node]:
                    if other_p != p:
                        shared_with.add(other_p)
            note = f"{', '.join(models)}"
            if shared_with:
                note += f"; shares nodes w/ {', '.join(sorted(shared_with))}"
            lines.append(
                f"  {label_strs[p]:<{label_w}} : {p_free:>2} / {p_total:>2} free  "
                f"({p_used:>2} used | {note})"
            )

        uniq_free = sum(n.gpus_free() for n in nodes)
        uniq_total = sum(n.gpus_total for n in nodes)
        uniq_used = sum(n.gpus_used for n in nodes)
        lines.append(
            f"  {'Cluster total (unique nodes)':<{label_w}} : {uniq_free:>2} / {uniq_total:>2} free  ({uniq_used:>2} used)"
        )

    # Cluster-wide queue summary (all users).
    running_jobs = [j for j in jobs if j.state in {"R", "CG"}]
    waiting_jobs = [j for j in jobs if j.is_waiting_for_resources()]
    blocked_jobs = [
        j for j in jobs if j.state == "PD" and not j.is_waiting_for_resources()
    ]

    run_tasks = sum(j.array_tasks for j in running_jobs)
    run_gpus = sum(j.total_gpus for j in running_jobs)
    run_users = len({j.user for j in running_jobs})

    lines.append("")
    lines.append("Cluster GPU queue (all users):")
    lines.append(
        f"  Running: {run_tasks} job(s)/task(s), {run_gpus} GPU(s) ({run_users} user(s))"
    )

    if not waiting_jobs:
        lines.append(
            "  Waiting list (Resources/Priority): NONE (0 jobs / 0 GPUs queued ahead)"
        )
    else:
        wait_tasks = sum(j.array_tasks for j in waiting_jobs)
        wait_gpus = sum(j.total_gpus for j in waiting_jobs)
        lines.append(
            f"  Waiting list (Resources/Priority): {wait_tasks} task(s), {wait_gpus} GPU(s) queued"
        )
        grouped_wait: dict[tuple[str, str, str], list[int]] = {}
        for j in waiting_jobs:
            reason = j.nodelist_or_reason.strip().strip("()") or "Pending"
            key = (j.partition, j.user, reason)
            acc = grouped_wait.setdefault(key, [0, 0])
            acc[0] += j.array_tasks
            acc[1] += j.total_gpus
        for (part, user, reason), (cnt, gpus) in sorted(
            grouped_wait.items(), key=lambda kv: (-kv[1][1], -kv[1][0], kv[0])
        )[:8]:
            lines.append(
                f"    - {part:<14} {user:<10} {gpus:>3} GPU(s) ({cnt} task(s)) [{reason}]"
            )

    if blocked_jobs:
        blk_entries = len(blocked_jobs)
        blk_tasks = sum(j.array_tasks for j in blocked_jobs)
        blk_gpus = sum(j.total_gpus for j in blocked_jobs)
        reasons = sorted(
            {
                j.nodelist_or_reason.strip().strip("()") or "Unknown"
                for j in blocked_jobs
            }
        )
        lines.append(
            f"  Self-blocked/held (not competing): {blk_entries} entry(ies) / "
            f"{blk_tasks} task(s) / {blk_gpus} task-GPU(s) [{', '.join(reasons)}]"
        )

    # Personal job table.
    lines.append("")
    user_label = target_user or "all"
    user_jobs = [j for j in jobs if not target_user or j.user == target_user]
    if not user_jobs:
        lines.append(f"Your jobs ({user_label}): (no active or queued jobs)")
    else:
        lines.append(f"Your jobs ({user_label}):")
        lines.append(
            f"  {'JOBID':<14}  {'PARTITION':<12}  {'NAME':<24}  {'ST':<3}  "
            f"{'GPUS':>4}  {'TIME':>10}  {'TIME_LIMIT':>10}  {'NODELIST(REASON)'}"
        )
        for j in user_jobs:
            lines.append(
                f"  {j.job_id:<14}  {j.partition[:12]:<12}  {j.name[:24]:<24}  {j.state:<3}  "
                f"{j.total_gpus:>4}  {j.elapsed:>10}  {j.time_limit:>10}  {j.nodelist_or_reason}"
            )

    return "\n".join(lines)
