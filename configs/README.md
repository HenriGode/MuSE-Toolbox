# Configurations (`configs/`)

Modular [Hydra](https://hydra.cc/) YAML configurations controlling datasets, transforms, models, training, callbacks, and logging.

## Directory Structure

- **`default.yaml`**: Root configuration composing defaults and defining output paths (`outputs/${task}/${experiment_name}/...`).
- **`task/`**: Top-level task presets (`source_counting.yaml`, `rtf_estimation.yaml`).
- **`transform/`**: Global causal STFT parameters (`default.yaml`: 16 kHz, 25 ms Hann window, 10 ms shift).
- **`dataset/`**: Shared defaults (`base_dataset.yaml`, `base_simulated_dataset.yaml`, `base_pra_anf.yaml`) and concrete corpora (`ami.yaml`, `ami_8ch.yaml`, `brudex.yaml`, `brudex_sub_arrays.yaml`, `brudex_rand_2-6ch.yaml`, `pra_anf_circ_8ch.yaml`, `pra_anf_rand_10ch.yaml`, `pra_anf_rand_2-10ch.yaml`).
- **`model/`**:
  - `osc.yaml` / `osc_fusion.yaml`: Online Source Counting (`OSCmodule`) single-stream and dual-stream spectral+spatial fusion configs.
  - `rtf.yaml`: RTF estimation (`RTFmodule`) config.
  - `feature_extractor/`: Modular feature extractor configs (see `model/feature_extractor/README.md`).
  - `source_count_estimator/`: Estimator backbones (`transformer.yaml`, `transformer_fusion.yaml`, `gru.yaml`).
- **`trainer/`**, **`callbacks/`**, **`logger/`**: PyTorch Lightning `Trainer`, checkpoint/early-stopping/profiling callbacks, and `WandbLogger` (whose `name` auto-resolves via `${run_name:${dataset},${model}}`).
- **`experiment/`**: Reusable experiment override presets (`J3_pra_anf.yaml`, `J3_brudex.yaml`).

## Usage

Pass overrides to `scripts/main.py`:
```bash
python scripts/main.py dataset=ami dataset.only_8ch_circular=true model=osc
python scripts/main.py dataset=ami dataset.only_8ch_circular=true model=osc_fusion model.source_count_estimator.fusion_mode=film
```
