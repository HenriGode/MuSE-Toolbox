# Experiments

**Machine-Independent Run Configs + Unified Multi-Machine Launcher**

## Directory Convention

Each experiment campaign owns a folder inside `experiments/<task>/<campaign>/<group>/` containing:
- `_base.yaml`: Shared `# @package _global_` campaign defaults (dataset, windowing, trainer, WandB project). Files starting with `_` are automatically skipped when passing globs or directories to the launcher.
- `<run_id>.yaml`: Minimal Hydra `# @package _global_` config defining **only** what characterizes that specific run (`defaults: [_base, ...]`, model overrides, and `resources.min_vram_gb` / `min_ram_gb`).

Do **not** hardcode machine-specific fields (`trainer.devices`, `dataset.num_workers`, paths, `WANDB_MODE`) inside experiment YAMLs.

Example campaign:
- [`experiments/source_counting/journal3_transformer/cornells_baselines/`](source_counting/journal3_transformer/cornells_baselines/)

---

## Fleet GPU Status & Launching Runs

Check free VRAM, compute capability compatibility (`>= 7.0`), active processes, and ROSA queues across all 4 machines:
```bash
bash scripts/gpu_status.sh
```

Launch one or more experiment YAMLs on any machine (`ysera`, `nefarian`, `onyxia`, `rosa`) with automatic VRAM-aware GPU placement and overflow queuing:
```bash
# Single run on ysera (auto-selects a free GPU meeting min_vram_gb)
bash scripts/launch.sh ysera \
  experiments/source_counting/journal3_transformer/cornells_baselines/05_ami_8ch_logmel_csipd_fur4_film_noncausal.yaml

# Multiple runs on nefarian (auto Git sync check + pull, best-fit VRAM placement, detached tmux)
bash scripts/launch.sh nefarian \
  experiments/source_counting/journal3_transformer/cornells_baselines/04_*.yaml \
  experiments/source_counting/journal3_transformer/cornells_baselines/05_*.yaml

# Full campaign sweep on ROSA via native Slurm job array
bash scripts/launch.sh rosa \
  experiments/source_counting/journal3_transformer/cornells_baselines/*.yaml \
  --partition hfag.p

# Preview live remote GPU selection / Slurm plan without submitting
bash scripts/launch.sh onyxia \
  experiments/source_counting/journal3_transformer/cornells_baselines/01_*.yaml --dry-run
```

Direct standalone Hydra invocation without the launcher also works identically:
```bash
python scripts/main.py +experiments/source_counting/journal3_transformer/cornells_baselines=05_ami_8ch_logmel_csipd_fur4_film_noncausal
```
