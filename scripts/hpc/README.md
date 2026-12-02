# ROSA HPC Workflow (`ysera` <-> `rosa`)

Scripts connecting `ysera` (code, datasets, aggregation) with UOL's **ROSA** cluster (`ssh rosa` -> `rofo6708@rosa.hpc.uni-oldenburg.de`, `$WORK = /dss/work/rofo6708`, account `agsigproc`).

## Files
- [`rosa_config.env`](rosa_config.env): Central cluster paths (`ROSA_WORK_DIR`, `ROSA_REPO_DIR`, `ROSA_CONDA_ENV_PREFIX`, `ROSA_ACCOUNT`).
- [`setup_rosa_env.sh`](setup_rosa_env.sh): One-time/idempotent ROSA bootstrap on `$WORK` (clones repo, creates Conda `j3` env, installs [`requirements_hpc.txt`](../../requirements_hpc.txt) + editable `muse_toolbox`).
- [`push_data_to_rosa.sh`](push_data_to_rosa.sh): Resumable `rsync` of precomputed datasets from `ysera` to ROSA (defaults to the full `data/datasets/ami/` corpus).
- [`rosa_job_array.sbatch`](rosa_job_array.sbatch): Generic native Slurm array worker reading Hydra overrides from a manifest file, handling `$WORK` caches and `auto`/`online`/`offline` WandB mode.
- [`../../experiments/source_counting/journal3_transformer/run_rosa_slurm.sh`](../../experiments/source_counting/journal3_transformer/run_rosa_slurm.sh): Native `sbatch` launcher (defaults to `--preset furthest4`: Cornell `early` + `film` non-causal baselines with `mode=furthest`, `num_pairs=4`).
- [`pull_outputs_from_rosa.sh`](pull_outputs_from_rosa.sh): Pulls outputs (including `checkpoints/*.ckpt`, logs, CSVs, and WandB runs by default) back to `ysera`.
- [`rosa_status.sh`](rosa_status.sh): Checks ROSA queue, recent job accounting, GPU availability, and Slurm logs from `ysera`.

## Quick Workflow

1. **On `ysera`:** Push latest commits (`git push`), then bootstrap ROSA once:
   ```bash
   ssh rosa 'bash -s' < scripts/hpc/setup_rosa_env.sh
   ```
   *(Optionally run `ssh rosa "/dss/work/rofo6708/conda_envs/j3/bin/wandb login"` if you want online WandB logging when compute nodes allow internet access; otherwise jobs automatically fall back to `WANDB_MODE=offline`.)*
2. **On `ysera`:** Transfer full precomputed AMI corpus (`train`/`val`/`test` + indices, ~367 GiB, resumable):
   ```bash
   bash scripts/hpc/push_data_to_rosa.sh --dry-run
   bash scripts/hpc/push_data_to_rosa.sh
   ```
3. **Launch experiments** (on ROSA via `git pull && bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh`, or in one step from `ysera` with `--remote`):
   ```bash
   # Optional 2-epoch / 8-batch cluster smoke test first (~5 min):
   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --remote --smoke

   # Full non-causal Cornell furthest-4 Early + Late FiLM runs (2 Slurm tasks on all_gpu.p):
   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --remote

   # Or target hfag.p (4x L40S, 21-day limit) / either partition:
   bash experiments/source_counting/journal3_transformer/run_rosa_slurm.sh --remote --partition hfag.p
   ```
4. **Monitor from `ysera`:**
   ```bash
   bash scripts/hpc/rosa_status.sh --logs
   ```
5. **Pull full outputs + checkpoints back to `ysera`:**
   ```bash
   bash scripts/hpc/pull_outputs_from_rosa.sh --exp J3_cornell_ami_baselines --sync-wandb
   ```
