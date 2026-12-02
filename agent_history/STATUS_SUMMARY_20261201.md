# Status Summary & Handover (`07344a2` → `f535b8c`)

**Date:** 2026-12-01  
**Branch / HEAD:** `main` @ `f535b8c` (*2026-11-26*)  
**Previous Commit:** `07344a2` (*2026-11-24*)  
**Working Tree Status:** Clean (zero uncommitted changes prior to this summary)  
**Primary Tracking References:** [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md), [`BASELINE_AUDIT_REFACTORING_PLAN.md`](BASELINE_AUDIT_REFACTORING_PLAN.md)

---

## 1. Summary of Work Done in the Last Workday (`07344a2` → `f535b8c`)

All phases (`Phase 1–6`) and Round 2 items (`#1–#18`) from [`BASELINE_AUDIT_REFACTORING_PLAN.md`](BASELINE_AUDIT_REFACTORING_PLAN.md) were completed and committed in `f535b8c`:

### A. Datasets, AMI Protocol & Dynamic `Rand3-8`
- **AMI Loader & Filtering:** Fixed `AMIDatabase.get_meeting` ([`ami.py`](../src/muse_toolbox/data/databases/ami.py)) to load all 10 TNO `Array2` channels (`01..10`) and added `only_8ch_circular` filtering plus `label_parser_config`-aware selective SAD cache invalidation in [`AMIDataModule`](../src/muse_toolbox/data/datamodules/ami.py).
- **AMI Annotation Parity (`D21`):** Switched default AMI labels to `AMISegmentsXMLParser` (closely matching Cornell et al. Table 1), extended `AMIWordsXMLParser` (`include_vocalsounds`, `bridge_gaps_s`), and added [`scripts/check_ami_annotations.py`](../scripts/check_ami_annotations.py).
- **Simulated Splits & Dynamic `Rand3-8`:** Aligned simulated dataset durations to `[2400, 300, 300]` (`80 h / 10 h / 10 h`), configured [`brudex.yaml`](../configs/dataset/brudex.yaml) with 8 shared train/val DOAs and 4 disjoint test DOAs (`[0, 30, -60, 120]`), removed `Circ3-8`, and replaced `pra_anf_rand_2-8ch.yaml` with zero-storage [`pra_anf_rand_3-8ch.yaml`](../configs/dataset/pra_anf_rand_3-8ch.yaml) (`precomputed_id` + validated `mic_count_probs` dynamically subsampling `audio` and slicing `mic_pos`).
- **Epoch Sampling, Augmentation & Single-Channel Expansion:** Implemented auto 100% unique corpus epochs (`train_items_per_epoch: null`), additive `+70%` augmentation scaling (`augmentation_factor: 0.70`, `prob_augmentation: 0.412`), length-weighted unaugmented recording sampling, trailing evaluation chunk retention (`>= hop_length`), and single-channel stream expansion (random mic in train, deterministic 1 mic per recording in val, exhaustive all-mics in test).

### B. Features, Transformer Baselines & Optimization Alignment
- **GMSC Fixes & Stream Metadata:** Fixed `gmsc()` ([`signal_stats.py`](../src/muse_toolbox/utils/dsp/signal_stats.py)) to the unsquared normalized principal eigenvalue $\in [0, 1]$, added the missing `coherenceMatrix(Ry)` call in [`gmsc.py`](../src/muse_toolbox/models/components/feature_extractors/gmsc.py), and added `is_single_channel_input` / `is_single_channel_system`.
- **Transformer & FiLM Refinements:** Added final Pre-LN `self.out_norm` prior to `self.output`, switched `FiLMLayer` to zero-bias identity initialization (`0.0` bias + small Gaussian weights), and threaded `valid_frames` for `MHALayer` `key_padding_mask` and boundary-safe linear upsampling in [`transformer_estimator.py`](../src/muse_toolbox/models/source_counting/estimators/transformer_estimator.py).
- **Optimizer & Training Hyperparameters:** Configured decoupled `RAdam` (`lr=1e-4`, `weight_decay=1e-4` on 2D+ weights vs. `0.0` on biases/1D norms), `ReduceLROnPlateau(patience=5)`, `EarlyStopping(patience=15)`, `gradient_clip_val=5.0`, `batch_size=16`, and `permute_channels=False` for fixed-order baselines.

### C. Stitched Inference, Checkpointing & Evaluation Metrics
- **Best Checkpoint Testing & Stitched Evaluation:** Fixed `trainer.test(ckpt_path="best")` after training, generalized `overlap_avg` and `causal_burnin` stitching for shorter trailing chunks, added stitched `val/loss` and `test/loss` computation, and unified `OSCmodule.predict_step()` and `PrecomputedSAD` on stitched `{recording_id}.pt` predictions.
- **Cornell Metrics & Event Tracking:** Implemented corpus-pooled [`AveragePrecision`](../src/muse_toolbox/metrics/source_counting/average_precision.py) (`AP_0spk..AP_Kspk`, `mAP`, `AP_VAD`, `AP_OSD`) and refactored [`TolerantEventF1`](../src/muse_toolbox/metrics/source_counting/eventF1.py) onto full stitched recordings with multiplicity-aware unit transitions, optimal matching, `causal_mode="auto"` (`[-1, +1] s` vs. causal `[0, +1] s` tolerance), detection delay stats, `test_events.csv`, and `test_metrics_by_num_mics.csv` export in [`save_results.py`](../src/muse_toolbox/callbacks/save_results.py).

### D. Paper Draft & Test Verification
- Synchronized [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) and [`J3bib.bib`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/J3bib.bib) (`mcauliffe2017montreal`, `park2019specaugment`, `liu2020radam`) and compiled cleanly (`15 pages, 0 errors`).
- Verified `26/26` unit tests (`test_audit_refactorings.py`, `test_cornell_baselines.py`, `test_feature_extractors.py`, `test_multi_dataset_eval.py`) plus [`tests/test_model_pipeline.py`](../tests/test_model_pipeline.py) across `brudex`, `pra_anf_circ_8ch`, and `ami`.

### E. Follow-Up Operational & AMI Edge-Case Refinements (Post-`f535b8c`)
- **Automated Hydra Run & Sweep Naming:** Added `build_run_name` / `register_hydra_resolvers()` ([`format_utils.py`](../src/muse_toolbox/utils/format_utils.py), [`main.py`](../scripts/main.py), [`wandb.yaml`](../configs/logger/wandb.yaml), [`default.yaml`](../configs/default.yaml)) and clean launch scripts (`run_ysera_tmux.sh`, `run_rosa_slurm.sh`, `scripts/prepare_ami.sh`).
- **Chunk-Safe AMI Augmentation Index:** Tagged `single_speaker_index_<fs>Hz_chunk<N>_hop<H>.npy` with chunk/hop lengths and added on-demand `*_sad.npy` scanning fallback in [`dynamic_chunk_dataset.py`](../src/muse_toolbox/data/components/dynamic_chunk_dataset.py).
- **AMI Corpus Edge Cases (`IS1003b`/`IS1007d` & `TS3009d_Array2`):** Omitted `IS1003b` and `IS1007d` from `train_meetings` in [`ami.yaml`](../configs/dataset/ami.yaml) (`134` usable train meetings, `79.65 h`), updated [`AMIDatabase.get_meeting`](../src/muse_toolbox/data/databases/ami.py) to skip empty/unreadable channel WAVs (recovering `TS3009d_Array2` as 9 channels, $M \in \{4, 8, 9, 10\}$), stored `num_mics`/`channel_indices` in `*_meta.pt`, and synchronized `journal3.tex` + `PROJECT_OVERVIEW.md`.

---

## 2. Current State & Open / Deferred Items

All items in [`BASELINE_AUDIT_REFACTORING_PLAN.md`](BASELINE_AUDIT_REFACTORING_PLAN.md) are **completed and closed**. The following items in [`PROJECT_OVERVIEW.md`](PROJECT_OVERVIEW.md) remain **intentionally open / deferred**:

1. **Full-Scale Cornell Baseline Reproduction Runs (Step 5 Validation):**
   - Unit and sanity pipeline checks pass, but full `AMI` training/evaluation runs for the 3 Cornell baselines (`LogMel`, `LogMel+CSIPD` Early Fusion, `LogMel+CSIPD` Late FiLM — both `causal=False` and `causal=True`) still need to be executed to verify reproduced benchmark scores.
2. **`wGMSC` Lookback Index & Stabilization Alignment (`A7` — Deferred Fix in [`wgmsc.py`](../src/muse_toolbox/models/components/feature_extractors/wgmsc.py)):**
   - Double-subtracted reverse lookback (`whiteidx_rev` shifts by $2T_v$ instead of $T_v$),
   - Asymmetric startup zero-padding (`start_rev = 2*(M-1)` vs. `start = 0`),
   - Aligning `regularize(..., reg_factor=1e-6)` and `noise_whitening_robust` (eigendecomposition vs. Cholesky) with Section III-B2 of `journal3.tex`.
3. **Proposed Multi-Channel Architecture, Variable-$M$ Fusion & Geometry Conditioning (Deferred Until After Baselines):**
   - `MultiChannelTransformerEstimator` operating directly on unflattened `(B, C, F, T)` ($C \in \{M, P\}$) streams with interleaved cross-channel `TAC` / self-attention and masked pooling.
   - General variable-$M$ multi-feature fusion bridging mismatched channel cardinalities ($C=1$, $C=M$, $C=P$).
   - Synchronized channel permutation augmentation (`x` + `mic_pos`) and explicit 2D/3D array geometry conditioning (early concat vs. late FiLM / TAC PE).
4. **Optional `eval_array_fusion` Toggle (`E29` — Deferred):**
   - Independent per-array scoring is active; optional room-level posterior averaging across simultaneous AMI arrays (cf. Cornell Table 12 / `journal3.tex` Sec. VII-C) is deferred.
5. **Remaining Draft Sections in `journal3.tex`:**
   - Complete Section IV subsections on Geometry-Agnostic Attention-Pooling, Geometry Conditioning, and Loss Functions (outline stubs around lines 985–1018), plus Sections I, VII, and VIII.

---

## 3. Recommended Next Steps

1. **Run & Verify the 3 Cornell Baselines on Full `AMI`** (`LogMel` single-channel, `Early Fusion`, `Late FiLM` in both non-causal and causal modes) to confirm reference numbers (and determine whether `eval_array_fusion` is needed for Cornell table parity).
2. **Resolve the Deferred `wGMSC` Lookback / Stabilization Discrepancies (`A7`)** before running cross-feature ablation experiments (`LogMel` vs. `PureSTFT` vs. `CSIPD` vs. `PSC` vs. `GMSC` vs. `wGMSC`).
3. **Design & Implement the Proposed Multi-Channel + Geometry Architecture:** Build `MultiChannelTransformerEstimator`, general variable-$M$ fusion ($M$ vs. $P$ vs. $1$), synchronized `mic_pos` permutation, and geometry conditioning in lockstep with Section IV of `journal3.tex`.
