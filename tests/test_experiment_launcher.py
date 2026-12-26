"""Tests for machine-independent experiment YAMLs and VRAM-aware GPU scheduling."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import re

from muse_toolbox.utils.launch_utils import (
    GpuInfo,
    RunSpec,
    assign_runs_to_gpus,
    collect_run_yaml_paths,
    parse_nvidia_smi_output,
    resolve_run_specs,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _assert_raises(
    exc_type: type[BaseException], match: str, fn: Callable[[], object]
) -> None:
    """Asserts ``fn()`` raises ``exc_type`` with message matching ``match``."""
    try:
        fn()
    except exc_type as exc:
        if not re.search(match, str(exc)):
            raise AssertionError(
                f"Expected pattern {match!r} in {exc!r}"
            ) from exc
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")
BASELINES_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "source_counting"
    / "journal3_transformer"
    / "cornells_baselines"
)


def test_cornells_baselines_yaml_composition() -> None:
    """All 5 baseline YAMLs resolve exact logger names, overrides, and VRAM hints."""
    yaml_paths = collect_run_yaml_paths([BASELINES_DIR], PROJECT_ROOT)
    stems = [p.stem for p in yaml_paths]
    assert stems == [
        "01_ami_8ch_logmel_noncausal",
        "02_ami_8ch_logmel_csipd_all28_early_noncausal",
        "03_ami_8ch_logmel_csipd_all28_film_noncausal",
        "04_ami_8ch_logmel_csipd_fur4_early_noncausal",
        "05_ami_8ch_logmel_csipd_fur4_film_noncausal",
    ]

    specs = resolve_run_specs(yaml_paths, PROJECT_ROOT)
    expected = [
        ("ami_8ch_logmel_transformer_noncausal_sub10", 4.0),
        ("ami_8ch_logmel+csipd_transformer_early_noncausal_sub10", 12.0),
        ("ami_8ch_logmel+csipd_transformer_film_noncausal_sub10", 22.0),
        ("ami_8ch_logmel+csipd_fur4_transformer_early_noncausal_sub10", 5.0),
        ("ami_8ch_logmel+csipd_fur4_transformer_film_noncausal_sub10", 8.0),
    ]
    for spec, (exp_name, exp_vram) in zip(specs, expected):
        assert spec.run_name == exp_name
        assert spec.experiment_name == "J3_cornell_ami_baselines"
        assert spec.dataset_dir_name == "ami"
        assert spec.min_vram_gb == exp_vram


def test_cornells_baselines_causalized_yaml_composition() -> None:
    """All 5 causalized baseline YAMLs resolve exact causal names, 7s/2s windowing, and VRAM hints."""
    causal_dir = (
        PROJECT_ROOT
        / "experiments"
        / "source_counting"
        / "journal3_transformer"
        / "cornells_baselines_causalized"
    )
    yaml_paths = collect_run_yaml_paths([causal_dir], PROJECT_ROOT)
    stems = [p.stem for p in yaml_paths]
    assert stems == [
        "01_ami_8ch_logmel_causal",
        "02_ami_8ch_logmel_csipd_all28_early_causal",
        "03_ami_8ch_logmel_csipd_all28_film_causal",
        "04_ami_8ch_logmel_csipd_fur4_early_causal",
        "05_ami_8ch_logmel_csipd_fur4_film_causal",
    ]

    specs = resolve_run_specs(yaml_paths, PROJECT_ROOT)
    expected = [
        ("ami_8ch_logmel_transformer_causal", 4.0),
        ("ami_8ch_logmel+csipd_transformer_early_causal", 20.0),
        ("ami_8ch_logmel+csipd_transformer_film_causal", 42.0),
        ("ami_8ch_logmel+csipd_fur4_transformer_early_causal", 6.0),
        ("ami_8ch_logmel+csipd_fur4_transformer_film_causal", 8.0),
    ]
    for spec, (exp_name, exp_vram) in zip(specs, expected):
        assert spec.run_name == exp_name
        assert spec.experiment_name == "J3_cornell_ami_baselines"
        assert spec.dataset_dir_name == "ami"
        assert spec.min_vram_gb == exp_vram


def test_cornells_baselines_causalized_ctx15_sub5_and_sub10_yaml_composition() -> None:
    """All 10 ctx15 causal YAMLs (sub5 & sub10) resolve exact names and VRAM hints."""
    j3_dir = PROJECT_ROOT / "experiments" / "source_counting" / "journal3_transformer"
    suites = [
        (
            j3_dir / "cornells_baselines_causalized_ctx15_sub5",
            [
                ("01_ami_8ch_logmel_causal_ctx15_sub5", "ami_8ch_logmel_transformer_causal_ctx15_sub5", 4.0),
                ("02_ami_8ch_logmel_csipd_all28_early_causal_ctx15_sub5", "ami_8ch_logmel+csipd_transformer_early_causal_ctx15_sub5", 12.0),
                ("03_ami_8ch_logmel_csipd_all28_film_causal_ctx15_sub5", "ami_8ch_logmel+csipd_transformer_film_causal_ctx15_sub5", 22.0),
                ("04_ami_8ch_logmel_csipd_fur4_early_causal_ctx15_sub5", "ami_8ch_logmel+csipd_fur4_transformer_early_causal_ctx15_sub5", 8.0),
                ("05_ami_8ch_logmel_csipd_fur4_film_causal_ctx15_sub5", "ami_8ch_logmel+csipd_fur4_transformer_film_causal_ctx15_sub5", 8.0),
            ],
        ),
        (
            j3_dir / "cornells_baselines_causalized_ctx15_sub10",
            [
                ("01_ami_8ch_logmel_causal_ctx15_sub10", "ami_8ch_logmel_transformer_causal_ctx15_sub10", 4.0),
                ("02_ami_8ch_logmel_csipd_all28_early_causal_ctx15_sub10", "ami_8ch_logmel+csipd_transformer_early_causal_ctx15_sub10", 10.0),
                ("03_ami_8ch_logmel_csipd_all28_film_causal_ctx15_sub10", "ami_8ch_logmel+csipd_transformer_film_causal_ctx15_sub10", 20.0),
                ("04_ami_8ch_logmel_csipd_fur4_early_causal_ctx15_sub10", "ami_8ch_logmel+csipd_fur4_transformer_early_causal_ctx15_sub10", 8.0),
                ("05_ami_8ch_logmel_csipd_fur4_film_causal_ctx15_sub10", "ami_8ch_logmel+csipd_fur4_transformer_film_causal_ctx15_sub10", 6.0),
            ],
        ),
    ]
    for suite_dir, expected_items in suites:
        yaml_paths = collect_run_yaml_paths([suite_dir], PROJECT_ROOT)
        assert [p.stem for p in yaml_paths] == [e[0] for e in expected_items]
        specs = resolve_run_specs(yaml_paths, PROJECT_ROOT)
        for spec, (_, exp_name, exp_vram) in zip(specs, expected_items):
            assert spec.run_name == exp_name
            assert spec.experiment_name == "J3_cornell_ami_baselines"
            assert spec.dataset_dir_name == "ami"
            assert spec.min_vram_gb == exp_vram


def test_onyxia_filters_sm61_and_detects_free_2080ti() -> None:
    """Incompatible sm_61 GTX 1080 Ti GPUs are skipped cleanly in favor of RTX 2080 Ti."""
    gpu_csv = "\n".join(
        [
            "0, GPU-1080-0, NVIDIA GeForce GTX 1080 Ti, 11264, 27, 11237, 0, 6.1",
            "1, GPU-1080-1, NVIDIA GeForce GTX 1080 Ti, 11264, 5, 11259, 0, 6.1",
            "2, GPU-2080-2, NVIDIA GeForce RTX 2080 Ti, 11264, 5, 11259, 0, 7.5",
            "3, GPU-2080-3, NVIDIA GeForce RTX 2080 Ti, 11264, 8000, 3264, 95, 7.5",
        ]
    )
    apps_csv = "GPU-2080-3, 12345, 7950"
    gpus = parse_nvidia_smi_output(gpu_csv, apps_csv)

    run = RunSpec(
        yaml_rel_path="experiments/x/04.yaml",
        stem="04",
        run_name="r04",
        experiment_name="exp",
        dataset_dir_name="ami",
        min_vram_gb=5.0,
        min_ram_gb=48.0,
        slurm_time=None,
        hydra_args=[],
    )
    assigned = assign_runs_to_gpus([run], gpus)
    assert list(assigned.keys()) == [2]


def test_nefarian_descending_best_fit_and_compatible_queuing() -> None:
    """Descending-VRAM best-fit saves 24G GPUs for heavy models and queues cleanly."""
    gpus = [
        GpuInfo(0, "u0", "NVIDIA GeForce RTX 2080 Ti", 11264, 5, 11259, 0, 7.5, []),
        GpuInfo(1, "u1", "NVIDIA GeForce RTX 3090", 24576, 15, 24561, 0, 8.6, []),
        GpuInfo(2, "u2", "NVIDIA GeForce RTX 3090", 24576, 15, 24561, 0, 8.6, []),
        GpuInfo(3, "u3", "NVIDIA RTX A6000", 49140, 2155, 46985, 12, 8.6, [57346]),
    ]

    def _mk(stem: str, vram: float) -> RunSpec:
        return RunSpec(
            yaml_rel_path=f"experiments/x/{stem}.yaml",
            stem=stem,
            run_name=stem,
            experiment_name="exp",
            dataset_dir_name="ami",
            min_vram_gb=vram,
            min_ram_gb=48.0,
            slurm_time=None,
            hydra_args=[],
        )

    runs = [
        _mk("fur4_film", 8.0),
        _mk("all28_film", 22.0),
        _mk("all28_early", 12.0),
        _mk("fur4_early", 5.0),
    ]
    assigned = assign_runs_to_gpus(runs, gpus, allow_queue=True)
    # 22G all28_film -> GPU 1; 12G all28_early -> GPU 2; 8G fur4_film -> GPU 0;
    # 5G fur4_early overflows to least-loaded GPU -> GPU 0 (slot 1), NEVER touching busy GPU 3.
    assert [r.stem for r in assigned[1]] == ["all28_film"]
    assert [r.stem for r in assigned[2]] == ["all28_early"]
    assert [r.stem for r in assigned[0]] == ["fur4_film", "fur4_early"]
    assert 3 not in assigned

    # --no-queue rejects the 4th run when only 3 GPUs are free
    _assert_raises(
        RuntimeError,
        "--no-queue",
        lambda: assign_runs_to_gpus(runs, gpus, allow_queue=False),
    )

    # Insufficient total VRAM raises descriptive error even with queue enabled
    _assert_raises(
        RuntimeError,
        "22 GiB",
        lambda: assign_runs_to_gpus([_mk("all28_film", 22.0)], [gpus[0]]),
    )


def test_prefer_fastest_and_manual_gpu_override() -> None:
    """Verify --prefer-fastest picks largest free GPU and manual --gpus validates arch/VRAM."""
    gpus = [
        GpuInfo(0, "u0", "RTX 2080 Ti", 11264, 5, 11259, 0, 7.5, []),
        GpuInfo(1, "u1", "RTX A6000", 49140, 5, 49135, 0, 8.6, []),
        GpuInfo(2, "u2", "GTX 1080 Ti", 11264, 5, 11259, 0, 6.1, []),
    ]
    small = RunSpec("experiments/x/s.yaml", "s", "s", "exp", "ami", 4.0, 32.0, None, [])
    big = RunSpec("experiments/x/b.yaml", "b", "b", "exp", "ami", 22.0, 32.0, None, [])

    fast = assign_runs_to_gpus([small], gpus, prefer_fastest=True)
    assert list(fast.keys()) == [1]

    # Manual selection rejects sm_61
    _assert_raises(
        ValueError,
        "compute capability",
        lambda: assign_runs_to_gpus([small], gpus, manual_gpu_ids=[2]),
    )

    # Manual selection of 11 GB GPU rejects 22 GB run unless ignore_vram=True
    _assert_raises(
        RuntimeError,
        "enough total VRAM",
        lambda: assign_runs_to_gpus([big], gpus, manual_gpu_ids=[0]),
    )
    forced = assign_runs_to_gpus([big], gpus, manual_gpu_ids=[0], ignore_vram=True)
    assert list(forced.keys()) == [0]
