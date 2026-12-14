# MuSE-Toolbox – Journal 3 Project Overview, Status & Execution Plan

**Project Title:** *Geometry-Agnostic and Geometry-Informed Online Sound Source Counting*  
**Authors:** Henri Gode and Simon Doclo (University of Oldenburg)  
**Primary Specification & Draft Notes:** [`documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex)  
**Writing Style Guidelines:** [`documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/scientific_writing_instructions.txt`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/scientific_writing_instructions.txt)  
**Last Updated:** 2026-12-14  

---

## 1. Scientific Objective & Core Research Scope

This project investigates **strictly STFT-frame causal, online DNN-based acoustic sound source counting** ($\widehat{K}_t \in \{0, 1, \dots, K_{\max}\}$ with $K_{\max}=4$) and its **generalization across unseen microphone array geometries and variable numbers of microphones ($M$)**.

Generalization to arbitrary arrays is investigated along three complementary axes:
1. **Feature-Inherent Generalization:** Exploiting multi-channel spatial coherence features that inherently condense $M$ channels into a single representation ($\mathbf{Z}_{\mathrm{GMSC}}$, bidirectional $\mathbf{Z}_{\mathrm{wGMSC}}$), compared against pairwise spatial features ($\mathbf{Z}_{\mathrm{CSIPD}}$, Polar $\mathbf{Z}_{\mathrm{PSC}}$) and per-channel spectral features ($\mathbf{Z}_{\mathrm{STFT}}$, $\mathbf{Z}_{\mathrm{mel}}$).
2. **Architecture-Inherent Generalization:** Adapting the Cornell et al. (2022) Transformer baseline into a strictly causal multi-channel architecture that processes arbitrary channel counts $C$ via parallel per-channel Transformer streams interleaved with permutation-invariant cross-channel sharing layers (e.g., Transform-Average-Concatenate / TAC or self-attention) and masked channel pooling.
3. **Explicit Geometry Conditioning (Geometry-Informed):** Providing the network with relative 3D physical microphone coordinates ($\mathbf{G} \in \mathbb{R}^{M \times 3}$, or pairwise baseline vectors $\mathbf{v}_{ij} = \mathbf{p}_j - \mathbf{p}_i \in \mathbb{R}^3$) via early input concatenation or late conditioning (e.g., Feature-wise Linear Modulation / FiLM or layer-wise spatial positional encodings inside interleaved TAC layers).

---

## 2. Macro-Level Project Lifecycle & Workflow

| Step | Phase Description | Status | Notes |
| :--- | :--- | :---: | :--- |
| **Step 1** | **Discuss Project Idea** (with supervisor) | ✅ **Done** | Core scope and scientific questions established. |
| **Step 2** | **Literature Review & Research Gap** (with supervisor) | ✅ **Done** | Completed; occasionally revisited for specific baseline mechanics (e.g., Cornell et al., TAC, FiLM). |
| **Step 3** | **Detailed Execution Plan & Specification** (`journal3.tex`) | 🔄 **In Progress** | Finished for Cornell baselines (Sections 2, 3, 5 complete); still open for proposed multi-channel/geometry architectures (Sections 4 & 6). |
| **Step 4** | **Codebase Implementation & Validation** (`MuSE-Toolbox`) | 🔄 **In Progress** | Finished for Cornell 3-way baselines, AMI data pipeline, and profiling/causality diagnostics; still open for proposed multi-channel/geometry architectures. |
| **Step 5** | **Running Experiments** (Training & Evaluation Matrix) | 🔄 **In Progress** | Completed all 10 Cornell baseline runs on 8-ch circular AMI (5 non-causal `subsample=10` + 5 strictly causal `subsample=1`), synced across all 4 machines via `scripts/sync_outputs.sh`. Proposed multi-channel/geometry experiments next. |
| **Step 6** | **Evaluating Results & Research Story** (with supervisor) | 🔄 **In Progress** | Completed Sections 7.A (5 non-causal Cornell baselines via `analyze_cornell_noncausal.py`), 7.B (5 strictly causal raw baselines & causalization comparison via `analyze_cornell_causal.py`), and 7.C (literature-grounded temporal post-processing formulation cited in `J3bib.bib`, validation hyperparameter tuning & optima, held-out test comparison, and capstone `2x2x2` 8-system factorial synthesis selecting `Early P=4` + `Causal HMM` via `analyze_postprocessing.py`) in `journal3.tex`. |
| **Step 7** | **Writing Final Paper Draft & Supervisor Feedback** | ⏳ **Not Started** | Distill `journal3.tex` notes and experimental findings into final IEEE manuscript. |

### Coupled Iterative Methodology (Steps 3 & 4)
We intentionally execute **Step 3 (`journal3.tex` notes)** and **Step 4 (Code Implementation)** in lockstep:
1. **Plan & Formulate:** Design a module/method and write its exact mathematical and algorithmic description into [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) (including implementation details that may later be condensed for the final paper).
2. **Implement & Test:** Implement the corresponding code in `src/muse_toolbox/` and `configs/`, then run verification scripts.
3. **Synchronize:** Refine [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) if practical implementation or testing reveals necessary adjustments, ensuring the specification document always mirrors the actual codebase 1:1.

---

## 3. Where We Come From (Completed Milestones)

### 3.1 Modular Software Architecture (`MuSE-Toolbox`)
* **Package Refactoring (5-Point SOP):** Migrated legacy code from `framewiseSpeakerCounting` into `src/muse_toolbox/` enforcing: (1) absolute imports (`from muse_toolbox...`), (2) Python `logging`, (3) strict Python 3.10+ type hints, (4) Google-style docstrings, and (5) standardized base interfaces (`BaseFeatureExtractor`, `BaseChannelCombinator`, `BaseSourceCountEstimator`, `BaseRTFestimator`).
* **Decoupled Utilities & Callbacks:** Modularized `utils/math/` and `utils/dsp/`; isolated PyTorch Lightning diagnostics into callbacks (`nan_guard`, `complexity_profiler`, `save_results`, `causality_check`).
* **Hydra Configuration & Output Hierarchy:** All datasets, models, trainers, and sweeps instantiate dynamically via Hydra (`configs/`). Experiment outputs route into a split-first hierarchy: `outputs/<task>/<experiment>/<timestamp>/{logging,checkpoints,train,val,test}/`.

### 3.2 Unified Data Pipeline & Datasets (Section 5 of `journal3.tex`)
* **Six Datasets Communicated in Paper (`f_s = 16\text{ kHz}`, $25\text{ ms}$ Hann window, $10\text{ ms}$ shift, $K_{\max} = 4$):**
  1. **`Circ8` (Synthetic PRA-ANF):** Hybrid 3rd-order image source method + diffuse ray tracing (`pyroomacoustics`, rooms $[4,8]\times[4,8]\times[2.5,4]\text{ m}$, $RT_{60} \in [0.2, 0.8]\text{ s}$, exact Sabine absorption safely clamped at $0.98$) + diffuse DEMAND noise (`ANF-Generator` driven by STFT-envelope-modulated uncorrelated white noise realizations, $\text{SNR} \in [5, 20]\text{ dB}$) + continuous per-speaker LibriSpeech streams across all $921 / 40 / 40$ speakers (`train-clean-360` / `dev-clean` / `test-clean`, uniform random start offset, `10 ms` wrap crossfade, relative power $[-5, 5]\text{ dB}$, $120\text{ s}$ scenarios, random speaker transitions every $[1, 10]\text{ s}$, full reverb tails with direct-path-shifted clean $-30\text{ dB}$ oracle VAD). Fixed 8-ch uniform circular array ($r = 10\text{ cm}$, $20\text{ cm}$ diameter).
  2. **`Rand8` (Synthetic PRA-ANF):** Fixed 8-ch randomized planar array uniformly distributed within a $20\text{ cm} \times 20\text{ cm}$ square area ($2\text{ cm}$ minimum inter-microphone spacing).
  3. **`Rand3-8` (Synthetic PRA-ANF, Dynamic Subset of `Rand8`):** Shares precomputed `Rand8` scenarios (`precomputed_id`) and dynamically subsamples $M \in \{3, \dots, 8\}$ microphones with uniform probability $1/6$ (`mic_count_probs`, sampled per training chunk and deterministically once per recording in `val`/`test`, preserving ascending microphone index order and recording $M$ / `mic_indices` in evaluation metadata).
  4. **`BRUDEX6` (Measured RIRs & Noise, 6-Ch Dummy Head):** Uses all $6$ KEMAR dummy-head channels (`BTE_IE = [0..5]`, preserving true physical head-shadow ILDs and ear-canal gains), rendered across *low*, *medium*, and *high* reverberation conditions ($RT_{60} \approx 310, 510, 1300\text{ ms}$, with `0.50 s` equal-power crossfade looping after `100 ms` ramp trim and automatic per-reverb stratification when $> 1$ conditions are evaluated plus split-level reverb filtering), shared 8 train/val DOAs (`[-150, -120, -90, -30, 60, 90, 150, 180]`), 4 completely disjoint test DOAs (`[0, 30, -60, 120]`), and disjoint noise splits (train: babble/white; val: babble; test: cafeteria). Direct-path-shifted anechoic clean-speech acoustic power ground truth ($-30\text{ dB}$ threshold, ignoring silences $< 1.0\text{ s}$).
  5. **`BRUDEX2-6` (Measured RIRs & Noise, Dynamic Subset of `BRUDEX6`):** Implemented via `configs/dataset/brudex_rand_2-6ch.yaml`, sharing `J3_BRUDEX_6ch` (`precomputed_id`) and dynamically subsampling $M \in \{2, \dots, 6\}$ microphones with uniform probability $1/5$ per count (`mic_count_probs`, sampled per training chunk and deterministically once per recording in `val`/`test`, persisting `mic_indices` and `microphone_array` in CSVs and `*_frame_outputs*.npz`). Note: `configs/dataset/brudex_sub_arrays.yaml` (`named_mic_arrays` over the 9 physical hearing-aid subsets including `"IE"`, plus single-array CLI pinning) also remains available in code for optional named sub-array experiments.
  6. **`AMI` (Real-World Meetings):** ~100 hours across Edinburgh, Idiap, and TNO rooms ($M \in \{4, 8, 9, 10\}$ circular and linear arrays), official Full-corpus-ASR split excluding `IS1003b` and `IS1007d` (missing distant-array audio in the official AMI release, leaving `134 / 18 / 16` meetings = `79.65 h / 9.67 h / 9.06 h`) and retaining `TS3009d_Array2` as 9 channels (empty 44-byte channel `09` skipped), segment-level manual headset annotations (`segments.xml` in `ami_public_manual_1.6.2`). Uses Cornell's dynamic training augmentation: `100%` unique session duration in unaltered chunks ($5.0\text{ s}$ baseline; $7.0\text{ s}$ causal) plus `+70%` (`170%` total epoch duration) dynamic mixtures of $2\text{--}4$ length-weighted single-speaker chunks ($\ge 50\%$ solo speech) from the same meeting and array with relative Gaussian SIR shifts $\mathcal{N}(0, 4^2)\text{ dB} \in [-10, 10]\text{ dB}$ and peak scaling to $[0.5, 0.99]$ when peak $> 0.99$.
* **Single-Channel & Multi-Channel Channel-Handling Protocol:**
  * *Single-channel models:* Train on all available microphones by randomly sampling 1 channel per training chunk over the `100%` (or `170%`) session-duration epoch, validate on 1 deterministic-random microphone per recording, and test exhaustively across every individual microphone channel (`{key}_ch0 .. {key}_ch{M-1}`).
  * *Multi-channel baselines:* Keep fixed ascending channel ordering matching training and testing (`permute_channels: false`). Random channel-order permutation (with synchronized `mic_pos` permutation) and sub-array training for general geometry-agnostic/informed models are deferred until after baseline reproduction.
* **Removal of `HeterogeneousBatch` & Offline Precomputation:**
  * Deleted `HeterogeneousBatch` and `PrecomputedDataset`.
  * Standardized disk storage to `/data4/Henri/MuSE-Toolbox/data/datasets/<id>/` containing memory-mapped `*_audio.npy`, `*_sad.npy` (sample-level ground truth), and `*_meta.pt` files.
  * Implemented [`DynamicChunkDataset`](../src/muse_toolbox/data/components/dynamic_chunk_dataset.py): supports distinct training (`chunk_length_s`, `min_context_s`) and evaluation (`eval_chunk_length_s`, `eval_min_context_s`) sliding-window configurations on sample-level memory-mapped recordings, defaulting to Cornell's $5.0\text{ s}$ training chunks and $3.0\text{ s}$ ($50\%$ / $1.5\text{ s}$ overlap) evaluation sliding windows (with inline configuration for $7.0\text{ s}$ / $2.0\text{ s}$ causal burn-in chunking).
  * Implemented unified evaluation stitching (`eval_stitch_mode: "auto" | "overlap_avg" | "causal_burnin" | "none"`) in [`OSCmodule`](../src/muse_toolbox/models/source_counting/osc.py): automatically selects Cornell's overlapping sliding-window logit averaging (`"overlap_avg"`) when `causal=False` and causal warmup burn-in trimming (`"causal_burnin"`) when `causal=True`.
  * Implemented [`raw_audio_collate_fn`](../src/muse_toolbox/data/components/collate.py): zero-pads variable-channel audio into a standard dictionary (`input`: `[B, M_max, T]`, `mic_lengths`: `[B]`, `time_lengths`: `[B]`, `meta`: dict).
* **Sanity Datasets & Pipeline Verification:**
  * Created [`scripts/prepare_sanity_datasets.py`](../scripts/prepare_sanity_datasets.py) (`sanity_brudex`, `sanity_pra_anf`, `sanity_ami`) and [`tests/test_model_pipeline.py`](../tests/test_model_pipeline.py).
  * Verified end-to-end forward pass, loss calculation, backpropagation gradients, validation metrics, and heterogeneous microphone count batches (e.g., 3 mics + 8 mics in one batch).

### 3.3 Signal Model & Feature Extraction (Sections 2 & 3 of `journal3.tex`)
* **Section 2 (Signal Model & Problem Formulation):** Completed in [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex). Formulates the time and strictly causal left-padded STFT signal model (`center=False` with $L_{\mathrm{win}} - L_{\mathrm{hop}}$ left zero-padding, yielding $T = \lfloor L / L_{\mathrm{hop}} \rfloor$ frames where frame $t$ spans up to sample $t L_{\mathrm{hop}}$ and frame-level ground-truth $K_t$ is evaluated at the causal right-edge sample $t L_{\mathrm{hop}}$, and $F = L_{\mathrm{win}}/2 - 1$ discarding DC and Nyquist), MTF/ATF mixture model, second-order spatial covariance rank relation ($\mathrm{rank}\{\mathbf{R}_{x,t}\} = \min(M, K_t)$), strict STFT frame-level causality ($\tau \le t$), and acoustic power presence vs. linguistic alignment.
* **Section 3 (Feature Extraction):** Completed in [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) under the unified tensor convention $C \times D \times T$:
  * **Spectral Features:**
    * $\mathbf{Z}_{\mathrm{STFT}} \in \mathbb{R}^{M \times 2F \times T}$: Concatenated real and imaginary STFT coefficients (Cartesian form).
    * $\mathbf{Z}_{\mathrm{mel}} \in \mathbb{R}^{M \times D_{\mathrm{mel}} \times T}$ (and single-channel baseline $\mathbf{Z}_{\mathrm{mel}}^{(\mathrm{ref})} \in \mathbb{R}^{1 \times D_{\mathrm{mel}} \times T}$): Log-Mel filterbank energies.
  * **Spatial Features:**
    * $\mathbf{Z}_{\mathrm{CSIPD}} \in \mathbb{R}^{P \times 2F \times T}$: Cosine and sine of pairwise inter-channel phase differences, supporting `mode="all"` ($P = M(M-1)/2$), `mode="ref"` ($P = M - 1$), or `mode="furthest"` with tunable `num_pairs` ($K_{\mathrm{p}} = 4$ recovers the 4 opposing diameter pairs on 8-ch circular arrays and top-$K_{\mathrm{p}}$ descending-distance pairs with canonical `(i, j)` tie-breaking across circular, linear, and arbitrary 3D arrays).
    * $\mathbf{Z}_{\mathrm{PSC}} \in \mathbb{R}^{P \times 3F \times T}$: Pairwise spatial coherence in polar form ($[|\bm{\gamma}_{p,t}|^{\mathrm{T}}, \cos(\bm{\psi}_{p,t})^{\mathrm{T}}, \sin(\bm{\psi}_{p,t})^{\mathrm{T}}]^{\mathrm{T}})$ derived from recursively smoothed spatial covariance $\widehat{\mathbf{R}}_{y,t,f}$, supporting identical `mode="all" | "ref" | "furthest"` (`num_pairs`) selection.
    * $\mathbf{Z}_{\mathrm{GMSC}} \in \mathbb{R}^{1 \times F \times T}$: Principal eigenvalue coherence metric $(\lambda_{\max}\{\bm{\Gamma}\{\widehat{\mathbf{R}}_{y,t,f}\}\} - 1)/(M - 1)$.
    * $\mathbf{Z}_{\mathrm{wGMSC}} \in \mathbb{R}^{1 \times 2F \times T}$: Bidirectional whitened GMSC stacking causal activation coherence (whitened with $\widehat{\mathbf{R}}_{y,t-t_v,f}$) and causal time-reversed deactivation coherence (moving-average covariance $\widehat{\mathbf{R}}_{y,t-t_v,f}^{(\mathrm{ma})}$ whitened with $\widehat{\mathbf{R}}_{y,t,f}^{(\mathrm{ma})}$).

---

## 4. Where We Are Right Now (Current State & Open Implementation Gaps)

We have started **Step 5 (Running Experiments)** and **Step 6 (Evaluating Results & Research Story)** by completing and syncing all 10 Cornell baseline runs on 8-ch circular AMI (`J3_cornell_ami_baselines`: 5 non-causal `subsample=10` runs + 5 strictly causal `subsample=1` runs via `scripts/sync_outputs.sh`), and documenting the 5 non-causal baselines (Section 7.A, reproducible via [`analyze_cornell_noncausal.py`](../notebooks/results_visualizations/analyze_cornell_noncausal.py)), the 5 strictly causal raw baselines alongside direct causalization comparisons (Section 7.B, reproducible via [`analyze_cornell_causal.py`](../notebooks/results_visualizations/analyze_cornell_causal.py)), and the validation-tuned temporal post-processing formulation, hyperparameter sensitivity/optima analysis, held-out strategy comparison, and capstone `2x2x2` factorial synthesis across `Causality × Spatial Features (LogMel vs. Early P=4) × Post-Processing (Raw vs. Causal HMM)` (Section 7.C, reproducible via [`analyze_postprocessing.py`](../notebooks/results_visualizations/analyze_postprocessing.py)) in [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex), while **coupled Steps 3 & 4** remain open for our proposed multi-channel/geometry architectures.

### Current Gaps Between Planned Design and Codebase

1. **Estimator Architecture (Cornell Baselines Implemented; Multi-Channel Interleaved Next):**
   * *Current Code:* [`TransformerEstimator`](../src/muse_toolbox/models/source_counting/estimators/transformer_estimator.py) and [`FusionTransformerEstimator`](../src/muse_toolbox/models/source_counting/estimators/transformer_estimator.py) implement all three Cornell et al. (2022) baselines (single-channel spectral `LogMel`, Early Fusion via separate `CatPoolNorm` + concatenation, and Late Fusion via per-layer `FiLMLayer` modulation) in both `causal=False` and strictly `causal=True` modes, sharing `CatPoolNorm`, `MHALayer`, `FF`, `FiLMLayer`, and `upsample_logits`. Legacy `channel_combinator` modules have been removed; feature extractors remain strictly `(B, C, F, T)` while fixed-array baseline estimators flatten `(B, C, F, T) -> (B, C * F, T)` in their input pre-stage.
   * *Needed:* After verifying/reproducing Cornell's 3 baselines, extend the architecture with a dedicated `MultiChannelTransformerEstimator` supporting unflattened streams `[B, C, E, T']` ($C \in \{M, P\}$) interleaved with masked cross-channel TAC / Self-Attention layers and final masked channel pooling.
2. **General Variable-$M$ Multi-Channel Feature Combination ($M$ vs. $P$ Streams):**
   * *Current Code:* [`OSCmodule`](../src/muse_toolbox/models/source_counting/osc.py) supports dual-stream `feature_extractor` + `cond_feature_extractor` (sharing one STFT pass) for Cornell's fixed-array Early & Late FiLM baselines (`C_spec=1`, `C_spat=P` flattened in the estimator stem). Legacy `StackedFeatureExtractor` still fails on mismatched channel dimensions ($M$ vs. $P$ vs. $1$).
   * *Todo (Deferred for Later):* Design a general, clean multi-feature combination interface capable of combining arbitrary unflattened feature streams with differing channel cardinalities ($C = 1$, $C = M$, $C = P = M(M-1)/2$) across variable-$M$ arrays (including cardinality bridges $P \to M$, $M \to P$, $P \to 1$) once the Cornell baseline numbers are reproduced.
3. **Array Geometry Conditioning & Synchronized Channel-Permutation Augmentation:**
   * *Current Code:* 3D microphone coordinates (`mic_pos`) are now exposed across `PRA_ANF` (`Circ8`, `Rand8`, `Rand3-8`), `AMI` (lazy coordinate backfill for cached `_meta.pt` + metadata save in `prepare_data()`, including 8-ch circular, 4-ch circular, and 10-/9-ch TNO linear), and `BRUDEX` (`BTE`/`IE`/grid coordinates), sliced cleanly by `DynamicChunkDataset` and padded to `(B, max_M, 3)` in `raw_audio_collate_fn`. [`OSCmodule`](../src/muse_toolbox/models/source_counting/osc.py) keeps fixed channel ordering (`permute_channels: false`) for baseline reproduction and permutes `mic_pos` identically alongside audio `x` whenever `permute_channels: true` during training.
   * *Todo (Deferred Until After Baseline Reproduction):* Enable random channel-order permutation (`permute_channels: true`) and sub-array training for general geometry-agnostic/informed models, and implement the geometry conditioning mechanism inside `MultiChannelTransformerEstimator` (relative 3D coordinates $\tilde{\mathbf{p}}_m \in \mathbb{R}^3$ / pairwise baseline vectors $\mathbf{v}_{ij} \in \mathbb{R}^3$ injected via early fusion or late FiLM / TAC positional encoding).
4. **wGMSC Lookback Index & Stabilization (`whiteidx`, `whiteidx_rev`, `start_rev`) [`A7` — Deferred Fix]:**
   * *Current Code:* [`wgmsc.py`](../src/muse_toolbox/models/components/feature_extractors/wgmsc.py) computes lookback indices `whiteidx` and `whiteidx_rev` with clamping and startup padding rules. Specifically, three concrete discrepancies exist relative to Section 3 of `journal3.tex`:
     1. **Double-subtracted reverse lookback (`whiteidx_rev`):** Line 218 overwrites `whiteidx` in-place (`whiteidx = whiteidx - torch.min(whiteidx // 2, lookback_frames)`), and line 277 subtracts `lookback_frames_rev` *again* from that already-shifted `whiteidx`, shifting the deactivation reference covariance to $t - (T_v + T_{v,\mathrm{rev}}) = t - 2T_v$ instead of $t - T_v$ (Eq. 30 of `journal3.tex`).
     2. **Asymmetric startup zero-padding (`start_rev = 2 * (M - 1)` vs. `start = 0`):** The deactivation branch skips and zero-pads the first $2(M-1)$ frames, which is not yet mirrored or documented in `journal3.tex`.
     3. **Diagonal loading & eigendecomposition whitening:** `gmsc.py` and `wgmsc.py` apply `regularize(..., reg_factor=1e-6)` and `noise_whitening_robust` (eigendecomposition with floor clamping rather than Cholesky factorization), which should be aligned explicitly with Section III-B2 of `journal3.tex`.
   * *Todo (Deferred for Later):* Revisit and resolve the `whiteidx_rev` double-subtraction, startup padding (`start_rev`), and regularization/whitening specification in `wgmsc.py` and `journal3.tex`. (Note: Polar `PureSTFTFeatureExtractor` and `PSC_Feature_Extractor` with unified block-concatenated layout are now implemented.)
5. **Evaluation, Multi-Array Handling & Causality Details:**
   * *Sequential Chunk Burn-In & Stitched Evaluation:* Discard the warmup overlap (`burnin_frames = max(0, emitted_end_frame - start_frame)`) in causal mode (`causal_burnin`) or average overlapping logits (`overlap_avg`) in non-causal mode, retain trailing valid STFT frames, persist stitched best-checkpoint `val`/`test` unnormalized `float16` frame logits + aligned targets (`val/predictions/val_frame_outputs.npz`, `test/predictions/test_frame_outputs.npz`), and compute `val/loss`, `test/loss`, `AveragePrecision`, `ConfusionMatrix`, and dual-mode full-recording `TolerantEventF1` (both direction-matched `act`/`deact` pools and strict exact-step `a->b == a->b` matching, always interpreting Detection Delay jointly with event precision and `FP/GT` chattering ratio).
   * *AMI Independent Per-Array Evaluation vs. Multi-Array Fusion [`E29` — Deferred Toggle]:* By design, **independent per-array evaluation** (scoring each physical array recording as an individual single-array trial) is the default operational mode, isolating single-array performance. Optional multi-array probability-level averaging across simultaneous arrays in the same AMI room (`eval_array_fusion: bool = False`, cf. Cornell et al. 2022 Table 12) is deferred as a future evaluation toggle if needed for exact multi-array baseline reproduction.
   * *Strict Causality Verification:* Ensure STFT framing, causal past-context frame concatenation (`chunk_size`), causal temporal subsampling/zero-order-hold upsampling (`subsample > 1`), and causal self-attention masking strictly prevent future look-ahead across the entire pipeline.
   * *Temporal Post-Processing Suite (Causal, Non-Causal & Cascaded):* Implemented under [`src/muse_toolbox/models/source_counting/postprocessors/`](../src/muse_toolbox/models/source_counting/postprocessors/__init__.py) (`IdentityPostProcessor`, `TemporalSmoothingPostProcessor`, `MarkovPostProcessor`, `CausalHysteresisPostProcessor`, `CascadePostProcessor`) with Numba-compiled (`@njit(cache=True)`) inner sequence kernels and exposed via Hydra (`configs/model/post_processor/`, defaulting to `none` in [`configs/model/osc.yaml`](../configs/model/osc.yaml)) with a strict causality guard (`strict_postprocessor_causality=true`) on causal estimators. Shared evaluation & persistence ([`runner.py`](../src/muse_toolbox/models/source_counting/postprocessors/runner.py), invoked identically by `SaveTestResultsCallback` and [`scripts/run_postprocessing.py`](../scripts/run_postprocessing.py)) writes non-destructively to `<run_dir>/<split>/postprocessed/<tag>/` (preserving raw `<split>/results/*` and `*.npz`), preserving continuous `soft_logits` for `AveragePrecision` (with optional GPU PR-curve sorting via `--ap-device auto`), recording combined look-ahead latency, and supporting bounded multi-worker `--presets` and `--tune-on-val` sweeps (`PreparedTuningSplit` skipping `AP`/DataFrames during inner `val` grid search) with live nested `tqdm` progress bars.

---

## 5. Next Steps & Roadmap (Where We Are Going)

### Phase A: Finalize Architecture Design & Specification (Step 3 + Step 4)
1. **Align on Architecture & Feature/Geometry Fusion Mechanics:**
   * Decide the exact mathematical formulation for:
     * **(a) Interleaved Multi-Channel Transformer:** Per-channel causal Transformer blocks + interleaved cross-channel sharing (TAC / Self-Attention) + final channel pooling.
     * **(b) Spectral & Spatial Feature Combination:** Early concatenation vs. FiLM conditioning, and how $M$-channel, $P$-pair, and $1$-channel features interact.
     * **(c) Geometry Conditioning:** Early vs. Late (FiLM / TAC) injection of relative 3D coordinates.
2. **Write Section 4 (Proposed Architecture / Method) in [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex):**
   * Document the complete architecture, feature fusion, geometry conditioning, and loss functions in `journal3.tex` following [`scientific_writing_instructions.txt`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/scientific_writing_instructions.txt).
3. **Implement & Refactor Model Components in `MuSE-Toolbox`:**
   * Implement the `PSC` feature extractor and verify `F = L_win/2 - 1` consistency.
   * Refactor `TransformerEstimator`, cross-channel combinators/TAC blocks, multi-feature fusion/conditioning modules, and `OSCmodule` (including synchronized coordinate permutation).
   * Add corresponding Hydra configuration files in `configs/model/`.

### Phase B: Pipeline Completion & End-to-End Verification (Step 4 + Step 3)
4. **Complete Evaluation Pipeline Details:**
   * Implement/verify the $2.0\text{ s}$ overlap burn-in discard for sequential validation/test chunks and multi-array posterior probability averaging for AMI.
   * Verify strict frame-level causality across all model configurations.
5. **Run Comprehensive Sanity Tests:**
   * Extend and run [`tests/test_model_pipeline.py`](../tests/test_model_pipeline.py) across `sanity_brudex`, `sanity_pra_anf`, and `sanity_ami` covering single-feature, multi-feature, geometry-agnostic, and geometry-conditioned configurations.
6. **Complete Section 6 (Experimental Setup) in [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) & Review with Supervisor:**
   * Finalize all experimental setup details, metrics, and training hyperparameters in `journal3.tex`, then discuss the complete plan with Simon Doclo.

### Phase C: Experiment Execution, Analysis & Paper Writing (Steps 5, 6 & 7)
7. **Generate Production Datasets & Execute Experiment Matrix (Step 5):**
   * Precompute full-scale datasets (`Circ8`, `Rand8` [dynamically serving `Rand3-8`], `BRUDEX`, `AMI`).
   * Run the systematic experimental campaigns:
     * *Part 0:* Feature ablation (Spectral vs. Spatial vs. Combined;Early vs. Late/FiLM fusion).
     * *Part 1:* Generalization across matched vs. unmatched array geometries (`Circ` vs. `Rand`) and fixed vs. variable microphone counts ($8$ vs. $3\text{--}8$).
     * *Part 2:* Impact of explicit 3D geometry conditioning on unseen arrays.
     * *Part 3:* Zero-shot and matched evaluation on `BRUDEX` and `AMI`, plus causality/latency analysis.
8. **Evaluate Results & Write Final Manuscript (Steps 6 & 7):**
   * Generate publication figures/tables, discuss the experimental findings and research story with supervisor, and write Section 1 (Introduction), Section 7 (Results & Discussion), and Section 8 (Conclusion) of [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex).

