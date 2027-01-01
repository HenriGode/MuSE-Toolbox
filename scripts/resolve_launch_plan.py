"""CLI bridge used by ``scripts/launch.sh`` to validate YAML configs and assign GPUs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import shlex
import sys
from typing import Any

from muse_toolbox.utils.launch_utils import (
    RunSpec,
    assign_runs_to_gpus,
    collect_run_yaml_paths,
    format_gpu_table,
    format_slurm_status,
    parse_nvidia_smi_output,
    parse_slurm_sinfo_output,
    parse_slurm_squeue_output,
    resolve_resume_specs,
    resolve_run_specs,
)

log = logging.getLogger(__name__)


def _read_text_arg(value: str | None) -> str:
    """Reads text directly from a file path if it exists, otherwise returns string."""
    if not value:
        return ""
    p = Path(value)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return value


def _build_parser() -> argparse.ArgumentParser:
    """Constructs the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Validate MuSE-Toolbox run YAMLs and compute VRAM-aware GPU plans."
    )
    parser.add_argument(
        "--mode",
        choices=[
            "validate",
            "plan-gpus",
            "print-gpus",
            "print-slurm",
            "validate-resume",
            "plan-gpus-resume",
        ],
        required=True,
        help="Execution mode.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to MuSE-Toolbox repository root.",
    )
    parser.add_argument(
        "--inputs",
        nargs="*",
        default=[],
        help="Experiment YAML files or directories.",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Extra Hydra CLI override (repeatable).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Append 2-epoch smoke-test overrides.",
    )
    parser.add_argument(
        "--smoke-exp",
        default="J3_smoke_test",
        help="Experiment/WandB project name used with --smoke.",
    )
    parser.add_argument(
        "--ckpt-name",
        default="last.ckpt",
        help="Checkpoint filename to load in resume modes (default: last.ckpt).",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run best-checkpoint validation/testing in resume modes.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow resuming/re-evaluating runs that already have test_metrics_summary.csv.",
    )
    parser.add_argument(
        "--skip-completed",
        action="store_true",
        help="Skip runs that already have test_metrics_summary.csv in resume modes.",
    )
    parser.add_argument(
        "--gpu-csv",
        default=None,
        help="File path (or inline text) containing nvidia-smi --query-gpu CSV.",
    )
    parser.add_argument(
        "--apps-csv",
        default=None,
        help="File path (or inline text) containing nvidia-smi --query-compute-apps CSV.",
    )
    parser.add_argument(
        "--sinfo-file",
        default=None,
        help="File path (or inline text) containing Slurm sinfo output.",
    )
    parser.add_argument(
        "--squeue-file",
        default=None,
        help="File path (or inline text) containing Slurm squeue output.",
    )
    parser.add_argument(
        "--slurm-user",
        default="",
        help="Username to filter in the personal Slurm jobs section.",
    )
    parser.add_argument(
        "--gpus",
        default=None,
        help="Optional comma-separated manual GPU indices.",
    )
    parser.add_argument(
        "--prefer-fastest",
        action="store_true",
        help="Prefer highest-VRAM compatible GPUs instead of best-fit.",
    )
    parser.add_argument(
        "--no-queue",
        action="store_true",
        help="Fail instead of queuing overflow runs onto compatible GPUs.",
    )
    parser.add_argument(
        "--ignore-vram",
        action="store_true",
        help="Bypass min_vram_gb checks (architecture checks remain active).",
    )
    parser.add_argument(
        "--min-compute-cap",
        type=float,
        default=7.0,
        help="Minimum CUDA compute capability (default: 7.0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional output path to write JSON payload.",
    )
    return parser


def _specs_from_inputs(args: argparse.Namespace) -> list[RunSpec]:
    """Collects and resolves RunSpec objects from CLI arguments."""
    yaml_paths = collect_run_yaml_paths(args.inputs, args.project_root)
    return resolve_run_specs(
        yaml_paths=yaml_paths,
        project_root=args.project_root,
        extra_overrides=args.override,
        smoke=bool(args.smoke),
        smoke_exp_name=str(args.smoke_exp),
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for CLI plan resolution."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
        stream=sys.stderr,
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.mode == "print-gpus":
            gpus = parse_nvidia_smi_output(
                _read_text_arg(args.gpu_csv), _read_text_arg(args.apps_csv)
            )
            print(format_gpu_table(gpus, min_compute_cap=args.min_compute_cap))
            return 0

        if args.mode == "print-slurm":
            nodes = parse_slurm_sinfo_output(_read_text_arg(args.sinfo_file))
            jobs = parse_slurm_squeue_output(_read_text_arg(args.squeue_file))
            print(
                format_slurm_status(
                    nodes=nodes, jobs=jobs, target_user=str(args.slurm_user)
                )
            )
            return 0

        if not args.inputs:
            parser.error("--inputs is required for validate and plan-gpus modes.")

        is_resume = args.mode in {"validate-resume", "plan-gpus-resume"}
        if is_resume:
            runs = resolve_resume_specs(
                inputs=args.inputs,
                project_root=args.project_root,
                ckpt_name=str(args.ckpt_name),
                eval_only=bool(args.eval_only),
                force=bool(args.force),
                skip_completed=bool(args.skip_completed),
                extra_overrides=args.override,
            )
        else:
            runs = _specs_from_inputs(args)
        payload: dict[str, Any] = {
            "runs": [
                {
                    **r.to_dict(),
                    "hydra_cmd_str": " ".join(shlex.quote(x) for x in r.hydra_args),
                }
                for r in runs
            ]
        }

        if args.mode in {"plan-gpus", "plan-gpus-resume"}:
            gpus = parse_nvidia_smi_output(
                _read_text_arg(args.gpu_csv), _read_text_arg(args.apps_csv)
            )
            manual_ids: list[int] | None = None
            if args.gpus:
                manual_ids = [int(tok.strip()) for tok in args.gpus.split(",") if tok.strip()]

            assigned = assign_runs_to_gpus(
                runs=runs,
                gpus=gpus,
                manual_gpu_ids=manual_ids,
                prefer_fastest=bool(args.prefer_fastest),
                allow_queue=not bool(args.no_queue),
                ignore_vram=bool(args.ignore_vram),
                min_compute_cap=float(args.min_compute_cap),
            )
            payload["gpu_table"] = format_gpu_table(
                gpus, min_compute_cap=args.min_compute_cap
            )
            payload["assignments"] = {
                str(gid): [
                    {
                        **r.to_dict(),
                        "hydra_cmd_str": " ".join(shlex.quote(x) for x in r.hydra_args),
                    }
                    for r in q
                ]
                for gid, q in assigned.items()
            }

        json_text = json.dumps(payload, indent=2)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json_text, encoding="utf-8")
        else:
            print(json_text)
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
