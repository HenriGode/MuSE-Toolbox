# Source Code (`src/`)

Contains the installable `muse_toolbox` Python package (`pip install -e .`). All experiments are launched via `scripts/main.py` rather than running modules inside `src/` directly.

## Package Layout (`src/muse_toolbox/`)

- **`callbacks/`**: PyTorch Lightning callbacks (`CausalityCheckCallback`, `ComplexityProfilerCallback`, `NaNGradientCallback`, `SaveTestResultsCallback`).
- **`data/`**:
  - `databases/`: Raw corpus managers and XML/label parsers (`ami`, `brudex_dbs`, `demand`, `librispeech`, `local_noise`, `timit`, `vctk`).
  - `simulation/`: Synthetic room/array acoustic scenario generation (`microphone_array`, `scenario_generation`).
  - `components/`: On-the-fly chunking (`DynamicChunkDataset`) and variable-channel padding (`raw_audio_collate_fn`).
  - `datamodules/`: PyTorch Lightning DataModules (`AMIDataModule`, `BrudexDataModule`, `PraAnfDataModule`).
- **`losses/`**: Task loss functions (e.g., `losses/source_counting/cross_entropy.py`).
- **`metrics/`**: Evaluation metrics for `source_counting/` (`AveragePrecision`, `TolerantEventF1`, `Accuracy`, `MAE`, `MSE`, `ConfusionMatrix`), `rtf_estimation/` (`HermitianAngle`, `SINR`, `SDR`, `SISDR`, `PESQ`, `STOI`), and per-item metadata export (`META2DF`).
- **`models/`**:
  - `base_model.py`: Shared `BaseLitModel` Lightning base class (optimizer setup, stitched eval loss, metric logging).
  - `components/`: Reusable `feature_extractors/` (`LogMel`, `PureSTFT`, `IPD`/`CSIPD`, `PSC`, `GMSC`, `wGMSC`) and `nn_blocks/` (`causal_conv1d`, `tac_block`, etc.).
  - `source_counting/`: `OSCmodule` (`osc.py`), `PrecomputedSAD`, and `estimators/` (`TransformerEstimator`, `FusionTransformerEstimator`, etc.).
  - `rtf_estimation/`: `RTFmodule` (`rtf_module.py`), `gss.py`, and covariance/blocking RTF `estimators/`.
- **`pipelines/`**: Top-level training, stitched evaluation, and prediction runners (`source_counting_pipeline.py`, `rtf_estimation_pipeline.py`).
- **`utils/`**: Shared `dsp/` (causal `STFTtransform`, beamforming, coherence/whitening, VAD) and `math/` utilities, plus Hydra run-name resolvers (`format_utils.py`).
