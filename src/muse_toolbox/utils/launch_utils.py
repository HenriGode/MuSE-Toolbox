"""Config composition and VRAM-aware GPU assignment helpers for launchers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
import math
import os
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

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
