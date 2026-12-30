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
    format_gpu_table,
    format_slurm_status,
    parse_nvidia_smi_output,
    parse_slurm_sinfo_output,
    parse_slurm_squeue_output,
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


def test_cornells_baselines_causalized_ctx15_sub1_yaml_composition() -> None:
    """All 5 ctx15 sub1 YAMLs have _sub1 stems, ctx15 run names, and T_sub=1 VRAM hints."""
    suite_dir = (
        PROJECT_ROOT
        / "experiments"
        / "source_counting"
        / "journal3_transformer"
        / "cornells_baselines_causalized_ctx15_sub1"
    )
    expected_items = [
        ("01_ami_8ch_logmel_causal_ctx15_sub1", "ami_8ch_logmel_transformer_causal_ctx15", 6.0),
        ("02_ami_8ch_logmel_csipd_all28_early_causal_ctx15_sub1", "ami_8ch_logmel+csipd_transformer_early_causal_ctx15", 36.0),
        ("03_ami_8ch_logmel_csipd_all28_film_causal_ctx15_sub1", "ami_8ch_logmel+csipd_transformer_film_causal_ctx15", 72.0),
        ("04_ami_8ch_logmel_csipd_fur4_early_causal_ctx15_sub1", "ami_8ch_logmel+csipd_fur4_transformer_early_causal_ctx15", 10.0),
        ("05_ami_8ch_logmel_csipd_fur4_film_causal_ctx15_sub1", "ami_8ch_logmel+csipd_fur4_transformer_film_causal_ctx15", 14.0),
    ]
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


def test_format_gpu_table_flags_sm61_and_non_native_bf16() -> None:
    """Verify table labels sm_61 unsupported, sm_75 no native bf16, sm_86 free, and busy."""
    gpus = [
        GpuInfo(0, "u0", "NVIDIA GeForce GTX 1080 Ti", 11264, 5, 11259, 0, 6.1, []),
        GpuInfo(1, "u1", "NVIDIA GeForce RTX 2080 Ti", 11264, 5, 11259, 0, 7.5, []),
        GpuInfo(2, "u2", "NVIDIA RTX A5000", 24564, 14, 24100, 0, 8.6, []),
        GpuInfo(3, "u3", "NVIDIA RTX A6000", 49140, 8200, 40940, 85, 8.6, [4242]),
    ]
    table = format_gpu_table(gpus, min_compute_cap=7.0)
    lines = table.splitlines()
    assert "UNSUPPORTED (sm_61)" in lines[1]
    assert "FREE (no native bf16)" in lines[2]
    assert lines[3].rstrip().endswith("  FREE")
    assert "BUSY (pids=4242)" in lines[4]


def test_slurm_status_parsing_deduplication_and_queue_classification() -> None:
    """Verify Slurm node deduplication, drained GPU counting, and waiter vs. held classification."""
    sinfo_text = "\n".join(
        [
            "cfdg001  all_gpu.p*  mixed    1-00:00:00  gpu:A100:8(S:0-1),tmpdir:880G  gpu:A100:6(IDX:0-3,6-7),tmpdir:0  32/96/0/128  1000000  262144",
            "hfag001  hfag.p      idle     21-00:00:00 gpu:L40S:4,tmpdir:830G         gpu:L40S:0(IDX:N/A),tmpdir:0      0/48/0/48    770000   0",
            "mpcg001  mpcg.p      mixed    7-00:00:00  gpu:H100:4(S:0-1)              gpu:H100:4(IDX:0-3),tmpdir:0      32/96/0/128  1500000  262144",
            "mpcg001  all_gpu.p   mixed    1-00:00:00  gpu:H100:4(S:0-1)              gpu:H100:4(IDX:0-3),tmpdir:0      32/96/0/128  1500000  262144",
            "mpcg002  mpcg.p      idle     7-00:00:00  gpu:H100:4                     gpu:H100:0(IDX:N/A),tmpdir:0      0/128/0/128  1500000  0",
            "mpcg002  all_gpu.p   idle     1-00:00:00  gpu:H100:4                     gpu:H100:0(IDX:N/A),tmpdir:0      0/128/0/128  1500000  0",
            "mpcg003  mpcg.p      drained  7-00:00:00  gpu:H100:4                     gpu:H100:0(IDX:N/A),tmpdir:0      0/128/0/128  1500000  0",
        ]
    )
    nodes = parse_slurm_sinfo_output(sinfo_text)
    assert [n.node for n in nodes] == ["cfdg001", "hfag001", "mpcg001", "mpcg002", "mpcg003"]
    by_name = {n.node: n for n in nodes}
    assert by_name["mpcg001"].partitions == [("mpcg.p", "7d"), ("all_gpu.p", "1d")]
    assert by_name["mpcg002"].gpus_free() == 4
    assert by_name["mpcg003"].is_available() is False
    assert by_name["mpcg003"].gpus_free() == 0
    # Unique totals: 8 + 4 + 4 + 4 + 4 = 24 total, 6 + 0 + 4 + 0 + 0 = 10 used,
    # 2 + 4 + 0 + 4 + 0 (drained!) = 10 free.
    assert sum(n.gpus_total for n in nodes) == 24
    assert sum(n.gpus_used for n in nodes) == 10
    assert sum(n.gpus_free() for n in nodes) == 10

    squeue_text = "\n".join(
        [
            "100|all_gpu.p|alice|train_a|R|02:00:00|1-00:00:00|1|8|gres:gpu:2|cfdg001",
            "101|hfag.p|rofo6708|j3_ctx15|R|00:15:00|72:00:00|1|12|gres:gpu:1|hfag001",
            "102_[0-3]|all_gpu.p|bob|sweep|PD|0:00|1-00:00:00|1|8|gres:gpu:1|(Resources)",
            "103|mpcg.p|carol|bigjob|PD|0:00|2-00:00:00|1|16|gres:gpu:2|(Priority)",
            "104|all_gpu.p,mpcg.p|dave|chain|PD|0:00|1-00:00:00|1|8|gres:gpu:1|(Dependency)",
            "105_[12-41%8]|mpcg.p|erin|arr|PD|0:00|16:00:00|1|8|gres:gpu:1|(JobArrayTaskLimit)",
        ]
    )
    jobs = parse_slurm_squeue_output(squeue_text)
    waiting = [j for j in jobs if j.is_waiting_for_resources()]
    assert [j.job_id for j in waiting] == ["102_[0-3]", "103"]
    assert sum(j.array_tasks for j in waiting) == 5
    assert sum(j.total_gpus for j in waiting) == 6
    blocked = [j for j in jobs if j.state == "PD" and not j.is_waiting_for_resources()]
    assert [j.job_id for j in blocked] == ["104", "105_[12-41%8]"]
    assert sum(j.array_tasks for j in blocked) == 31
    assert sum(j.total_gpus for j in blocked) == 31

    report = format_slurm_status(nodes, jobs, target_user="rofo6708")
    assert "UNAVAILABLE (drained)" in report
    assert "Cluster total (unique nodes)" in report
    assert "10 / 24 free" in report
    assert "shares nodes w/" in report
    assert "Waiting list (Resources/Priority): 5 task(s), 6 GPU(s) queued" in report
    assert "Self-blocked/held (not competing): 2 entry(ies) / 31 task(s) / 31 task-GPU(s)" in report
    assert "Your jobs (rofo6708):" in report
    assert "j3_ctx15" in report
