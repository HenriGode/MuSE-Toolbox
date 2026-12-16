# Phase 2 Dataset Audit & Implementation Roadmap (`PRA-ANF` & `BRUDEX` Generalization to `AMI`)

**Project:** `MuSE-Toolbox` (Journal 3: *Geometry-Agnostic and Geometry-Informed Online Sound Source Counting*)  
**Date:** 2026-12-16  
**Status:** **Phase 2 In Progress — `P2-1` (+ `P2-8`) Implemented & Verified; Next Up: `P2-2` (3-Component Composite Noise)**  
**Reference Documents:**
- [PROJECT_OVERVIEW.md](file:///data4/Henri/MuSE-Toolbox/agent_history/PROJECT_OVERVIEW.md) *(Rule 1 Master Context — always read alongside this file)*
- [DATASET_AUDIT_AND_GENERALIZATION_REPORT.md](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/DATASET_AUDIT_AND_GENERALIZATION_REPORT.md)
- [DATASET_CONFIG_COMPARISON_AND_PHASE1_RECOMMENDATIONS.md](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/DATASET_CONFIG_COMPARISON_AND_PHASE1_RECOMMENDATIONS.md)
- [journal3.tex (Section V: Datasets)](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex#L1030-L1168)

---

## 0. Baseline & Completed Work Already Verified (`P1` + `P2-1` Completed)

Before continuing with the remaining Phase 2 items (`P2-2` onward), **all** of the following are already implemented, verified (including `12/12` suites in `tests/test_dataset_bugfixes_b1_b6.py`, `18/18` functions in `tests/test_audit_refactorings.py`, `3/3` datasets in `tests/test_model_pipeline.py`, and live `120.0 s` Hydra generation for `Circ8` & `BRUDEX`), and synchronized in `journal3.tex` and `PROJECT_OVERVIEW.md` — **do NOT re-implement or revert them**:

1. **All Critical Simulation Bug Fixes (`B1`–`B6` + 7 Post-Audit Edge-Case Fixes):**
   - `AnfNoiseDB` STFT-modulated `DEMAND` envelope $\times$ mutually independent white noise (`PRA_ANF.py`), equal-power periodic ring noise looping (`loop_noise_equal_power`), full RIR tail preservation + direct-path-shifted clean `-30 dB` oracle VAD, cumulative-sample `LibriSpeech` speaker index (`921 / 40 / 40`), hybrid `max_order = 3` ISM + ray tracing with safe Sabine clamp, `normalize_components(..., target_rms=1e-2)`, non-mutated config dicts, per-mic `sources_min_distance`, and `single_channel_expansion` sub-array awareness.
2. **Phase 1 Hydra Configuration Freeze (`configs/dataset/*.yaml`):**
   - Strictly causal chunking defaults (`7.0 / 2.0 / 7.0 / 2.0 s` in [base_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_dataset.yaml); legacy Cornell non-causal baselines keep explicit `5.0 / 2.5 / 3.0 / 1.5 s` overrides).
   - `140 / 10 / 10 h` parity updated for `120.0 s` episodes (`num_scenarios: [4200, 300, 300]`, `signal_lengths: 120.0`, `initial_noise_only_duration: [0.5, 3.0]`, `snrs: [5.0, 25.0]`, `neglect_silence4oracle_sa: 0.25`) in [base_simulated_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_simulated_dataset.yaml).
   - 3D placement in `PRA-ANF` (`room_dims: [4..10, 4..10, 2.5..4.0] m`, `rt60s: [0.2, 0.9] s`, `mic_array_min_distance: 0.5 m`, `min_doa_between_sources: 15.0°`, `fix_source_heights: [1.10, 1.80] m`, `fix_height: [0.70, 2.20] m`).
   - Concrete 7 dataset family: `Circ8` (`J3_PRAANF_circ_8ch`), `Rand10` (`J3_PRAANF_rand_10ch`), `Rand2-10` (`J3_PRAANF_rand_2-10ch`), `BRUDEX6` (`J3_BRUDEX_6ch`), `BRUDEX2-6` (`J3_BRUDEX_rand_2-6ch`), `AMI8` (`ami_8ch.yaml`), and `AMI` (`ami.yaml`).
3. **Cornell-Style Clamped Gaussian SIR (`sir_std: 4.0`, `source_power_range: 20.0`, `sir_zero_mean: True`):** Implemented in `BaseScenarioGenerator._sample_source_sirs()` ([base_scenario_generator.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/simulation/base_scenario_generator.py#L195-L246)) and enabled across `PRA-ANF` and `BRUDEX`.
4. **Exact 3D `BRUDEX` KEMAR Coordinates:** Verified from BRUDEX `README.txt`, Kayser et al. (2009), and 48 kHz `0°/180°` direct-path TOAs in [brudex_dbs.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/databases/brudex_dbs.py#L53-L96): `IE` `[±71.5, 0, 0] mm`, `BTE_front` `[±80.0, 0, +25.0] mm`, `BTE_rear` `[±80.0, -15.2, +20.3] mm`.
5. **Deterministic Stratified $\pm 1$ Quotas:** Equal ($\pm 1$) `reverb_conditions` + `(microphone_array, noise_type)` scheduling in `BrudexScenarioGeneratorDataset` and joint `(reverb_condition, M)` / `(reverb_condition, sub_array)` Hamilton quota allocation in `DynamicChunkDataset` for `val`/`test`.
6. **Phase 2 `P2-1` (+ Bundled `P2-8`) — Collar-Protected Clean Silence Compression & Simplified Coupled-Floor Conversational Turns:**
   - Added $O(N)$ edge-safe `close_short_gaps_1d`, `_append_1d_with_crossfade`, and `compress_clean_silences` (`-30 dB` after `80 Hz` highpass, `50 ms` protective collar, `10 ms` half-Hann crossfade) and updated `vad_opt_fast_gen` in [vad_spp.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/utils/dsp/vad_spp.py#L14-L303).
   - Integrated `compress_clean_silences` into `LibrispeechDatabase.load_speaker_stream_slice` ([librispeech.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/databases/librispeech.py#L312-L465)) with a full-utterance `ref_peak` guard for trailing room-tone `intra_offset` slices and inter-utterance Hann crossfading.
   - Implemented the simplified round-number coupled-floor conversational turn generator (`activity_mode: "conversational"`, `[15, 30] s` episodes, `0.5` stay/`±1` floor drift without truncating ongoing turns, `[2.5, 15.0] s` log-uniform median turn duration at $\sigma_{\ln}=1.0$, `0.5` overlap/gap handoffs at `0.5/1.5 s` medians, `0.5` backchannel prob at `0.5 s` median, `0.25/0.35 s` guards) in [base_scenario_generator.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/simulation/base_scenario_generator.py#L343-L619) and [base_simulated_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_simulated_dataset.yaml).
   - Verified quantitatively in [investigate_p2_1_turn_dynamics_and_silence.py](file:///data4/Henri/MuSE-Toolbox/notebooks/data_statistics/investigate_p2_1_turn_dynamics_and_silence.py), `test_p2_1a_*` / `test_p2_1b_*` in [test_dataset_bugfixes_b1_b6.py](file:///data4/Henri/MuSE-Toolbox/tests/test_dataset_bugfixes_b1_b6.py), `pdflatex` on [journal3.tex](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex#L1060-L1113), and [PROJECT_OVERVIEW.md](file:///data4/Henri/MuSE-Toolbox/agent_history/PROJECT_OVERVIEW.md#L51-L55).

---

## 1. Executive Summary Matrix of Phase 2 Findings (`P2-1` – `P2-10` + `BUG-GMSC`)

| ID | Status | Issue / Domain Gap (`PRA-ANF` & `BRUDEX` vs. `AMI`) | Cruciality | Most Affected Systems | Stage | Impl. Complexity |
| :---: | :---: | :--- | :---: | :--- | :---: | :---: |
| **`P2-1`** | **✅ Done** | **Un-trimmed `LibriSpeech` pauses + flat random walk collapse $K=4$ (`8.2% -> 1.6%`), double event flicker (`60/min` vs. `30/min`), and miss backchannel/floor-holder structure** | **CRITICAL** | **All models** (class priors, $\mathrm{AP}_3/\mathrm{AP}_4$, $\mathrm{Bal.\,Acc}$, `Event F1`, `C-HMM`) | Offline Gen | **Done** (`vad_spp.py`, `librispeech.py`, `base_scenario_generator.py`) |
| **`P2-2`** | **⏳ Next** | **Pure `ANF` diffuse noise misses BOTH directional non-speech point distractors (`3–4×` higher HF coherence in `AMI` $K=0$!) AND uncorrelated sensor self-noise** | **CRITICAL** | **`GMSC`, `wGMSC`, `PSC`, `CSIPD`** (rank-1 false alarms on fans/knocks; coherence floor shift) | Offline Gen (+ optional on-the-fly self-noise) | **Low–Med** (~100 LOC) |
| **`P2-3`** | **⏳ Pending** | **Fixed `-40 dBFS` RMS vs. `AMI`'s `~20–22 dB` recording level spread & `2.2–6.2 dB` intra-array mic gain mismatch** | **CRITICAL** (Spectral/Fusion) / **HIGH** (All) | **`PureSTFT`, `LogMel`, `Early`/`FiLM` fusion**, multi-ch spectral | On-the-Fly Train Aug | **Very Low** (~30 LOC) |
| **`P2-4`** | **⏳ Pending** | **100% static RIRs over `120 s` vs. head turns, leaning & whiteboard walking in `AMI`** | **HIGH** | **`wGMSC`, `PSC`** (moving 1-speaker RTF drift mimics $K: 1 \to 2$ onset!) | Offline Gen (`PRA-ANF`) | **Medium** (~90 LOC) |
| **`P2-5`** | **⏳ Pending** | **Uniform scalar wall absorption & omnidirectional sources in `simRIR_shoebox_PRA` (no HF reverb roll-off or table/ceiling asymmetry)** | **MEDIUM–HIGH** | **`CSIPD`, `PSC`, `wGMSC`, `PureSTFT`** (DRR & HF/LF decay balance) | Offline Gen (`PRA-ANF`) | **Low** (~40 LOC) |
| **`P2-6`** | **⏳ Pending** | **Aperture & spacing gaps: `2.0 cm` min spacing vs. `BRUDEX` `1.59 cm`, and `20×20 cm` planar square vs. `AMI` TNO `90 cm` linear array** | **HIGH** (for full `AMI` TNO `Array2`) | **Geometry-conditioned (`FiLM`/`TAC`), `CSIPD`, `PSC`** | YAML (`1.5 cm`) / Optional Gen | **Trivial** (`1.5 cm`) / **Low** (Linear/Wide) |
| **`P2-7`** | **⏳ Pending** | **Coordinate frame mismatch (`PRA-ANF` global `[0..10] m` vs. `AMI`/`BRUDEX` centered `(0,0,0)`) & untrained `z`-axis weight ($\tilde{z}=0$ in `PRA`/`AMI` vs. $\tilde{z}\neq 0$ in `BRUDEX`)** | **HIGH** (Geometry-Informed) | **All geometry-conditioned models** ($\tilde{\mathbf{p}}_m$, $\mathbf{v}_{ij}$) | Model/Batch Hook (`osc.py`) | **Very Low** (~20 LOC) |
| **`P2-8`** | **✅ Done** | **Clean studio prose (`LibriSpeech`) vs. spontaneous meeting speech, fillers, laughter & non-verbal vocalizations (`AMI`)** | **MEDIUM** | **`LogMel`, `PureSTFT`** (spatial coherence is largely phoneme-agnostic) | Offline Gen (bundled w/ `P2-1`) | **Done** (`P2-1` slices) |
| **`P2-9`** | **⏳ Pending** | **`BRUDEX` structural scarcity (`36` RIRs & `9` twenty-second noise files total across `140 h` $\implies$ memorization risk when training on `BRUDEX`)** | **MEDIUM** | Models **trained** on `BRUDEX6`/`BRUDEX2-6` | On-the-Fly Train Aug | **Very Low** (reuses `P2-2`/`P2-3`) |
| **`P2-10`** | **⏳ Pending** | **`~1.0 TB` `float32` precomputed disk & 4-machine `rsync` footprint (`Circ8` + `Rand10` + `BRUDEX6` at `160 h` each)** | **MEDIUM–HIGH** (Infra/Speed) | Disk capacity, OS page-cache hit rate, multi-node sync | Offline Precompute + Loader | **Very Low** (~15 LOC) |
| **`BUG-GMSC`** | **⏳ Pending** | **`GMSC` / `wGMSC` `valid_mics` ignored in heterogeneous variable-$M$ batches: divides $(\lambda_{\max}-1)$ by `(M_max - 1)` instead of `(valid_mics[b] - 1)` (`9×` scale error at $M=2$ in $M_{\max}=10$ batch!) + `A7` `whiteidx_rev`** | **CRITICAL** (Variable-$M$) | **`GMSC_Feature_Extractor`**, **`wGMSC_Feature_Extractor`** | Feature Extractor (`gmsc.py`, `wgmsc.py`, `signal_stats.py`) | **Low** (~35 LOC) |

---

## 2. Empirical Diagnostics Backing Phase 2

*(Measured directly from on-disk `/data4/Henri/MuSE-Toolbox/data/datasets/ami/train` recordings and a real `LibriSpeech` `dev-clean` simulation under our updated Phase 1 config on 2026-12-16.)*

### Table A: Measured Real `AMI` Noise Coherence, Levels & Calibration vs. `ANF` Spherical Theory

| Array / Room Group | Mean RMS (`dBFS`) | Intra-Array Mic RMS Spread (Mean / Max) | Sub-80 Hz Power ($K=0$) | Contiguous $K=0$ $|\Gamma_{01}|$ Low (`120–400 Hz`) | Contiguous $K=0$ $|\Gamma_{01}|$ Mid (`0.6–2 kHz`) | Contiguous $K=0$ $|\Gamma_{01}|$ High (`3–7 kHz`) | Peak Contiguous $K=0$ $|\Gamma_{01}|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Edin_8ch`** (`r=10 cm` circ) | `0.0055` (`-45.2 dBFS`) | `2.82 dB` / `6.20 dB` | `25.3%` | `0.95` | **`0.69`** | **`0.43`** | `0.99 @ 120 Hz` |
| **`Idiap_A1_8ch`** (`r=10 cm` circ) | `0.0181` (`-34.8 dBFS`) | `3.25 dB` / `3.37 dB` | `20.0%` | `0.95` | **`0.65`** | **`0.31`** | `0.99 @ 200 Hz` |
| **`Idiap_A2_4ch_ceil`** (`r=10 cm`) | `0.0298` (`-30.5 dBFS`) | `3.65 dB` / `3.97 dB` | `43.0%` | `0.84` | `0.37` | **`0.26`** | `0.96 @ 160 Hz` |
| **`TNO_A1_8ch`** (`r=10 cm` circ) | `0.0034` (`-49.2 dBFS`) | `2.18 dB` / `2.22 dB` | `26.3%` | `0.96` | `0.46` | **`0.29`** | `0.98 @ 320 Hz` |
| **`TNO_A2_10ch_lin`** (`10 cm` step) | `0.0033` (`-49.6 dBFS`) | `7.40 dB` / `8.39 dB` | `18.0%` | **`0.61`** | `0.22` | `0.17` | `0.77 @ 120 Hz` |
| **`ANF_theory (d=7.65 cm)`** | `~0.010` (`-40 dBFS`) | `0.00 dB` | — | `0.98` | `0.52` | **`0.10`** | — |
| **`ANF_theory (d=10.0 cm)`** | `~0.010` (`-40 dBFS`) | `0.00 dB` | — | `0.96` | `0.34` | **`0.07`** | — |
| **`ANF_theory (d=14.1 cm)`** | `~0.010` (`-40 dBFS`) | `0.00 dB` | — | `0.92` | `0.23` | **`0.05`** | — |

### Table B: Post-Phase-1 Real-`LibriSpeech` Simulation vs. `AMI` Turn & Overlap Statistics

| Regime | Class Share $K=0 / 1 / 2 / 3 / 4$ [%] | $K \ge 2$ Total [%] | Events / min | All-State Segment Med (`< 0.5 s` / `< 1.0 s`) | Overlap ($K \ge 2$) Med (`< 0.5 s` / `< 1.0 s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Post-Phase-1 `BaseScenarioGenerator` (`60 s`, `tbe=[0.05,10]`, `min_on=0.25`, `remove_silence=False`)** | `28.7 / 40.0 / 21.6 / 8.2 / 1.6` | `31.4%` | **`60.0 / min`** | `0.54 s` (`46.1% / 73.4%`) | `0.93 s` (`26.9% / 53.3%`) |
| **`✅ Implemented P2-1` (`120 s`, Simplified Coupled-Floor + `50 ms` Collar Trim)** | **`6.8 / 32.6 / 31.7 / 20.8 / 8.1`** | **`60.6%`** | **`28.0 med` (`29.6% < 20/min`)** | **`0.88 s`** | **`0.80 s` (`34.3% / 56.7%`)** |
| **`AMI` Natural (`168` unique meetings)** | `15.5 / 68.1 / 13.4 / 2.6 / 0.4` | `16.4%` | `30.0 med` (`26.0% < 20/min`) | `0.86 s` (`31.3% / 55.0%`) | `0.57 s` (`43.2% / 75.2%`) |
| **`AMI` Effective `170%` Augmented Train** | **`9.0 / 42.4 / 23.3 / 15.4 / 10.0`** | **`48.6%`** | `23.6 med` (`30.8% < 20/min`) | `1.03 s` | `0.90 s` (`31.0% / 53.3%`) |

---

## 3. Detailed Technical Audit & Implementation Blueprints (`P2-1` – `P2-10`)

### `P2-1` (`CRITICAL`) — **✅ COMPLETED (2026-12-16)**: Turn-Taking Dynamics & Un-Trimmed `LibriSpeech` Pause Interaction
* **Root Cause:** With `remove_silence: False`, continuous `LibriSpeech` chapters contain `~25–27%` internal inter-sentence silences (`0.3–2.5 s`), starving $K=4$ (`1.6%`) and causing `60.0 events/min` flicker without realistic floor structure.
* **Implemented Solution:**
  1. **Collar-Protected Silence Compression (`50 ms` collar, `10 ms` Hann crossfade):** Implemented `close_short_gaps_1d`, `_append_1d_with_crossfade`, and `compress_clean_silences` in [vad_spp.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/utils/dsp/vad_spp.py#L14-L207) (also fixing `vad_opt_fast_gen` boundary erosion), integrated into `LibrispeechDatabase.load_speaker_stream_slice` ([librispeech.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/databases/librispeech.py#L312-L465)) with a full-utterance `ref_peak` guard for trailing room-tone `intra_offset` slices.
  2. **Simplified Round-Number Coupled-Floor Conversational Scheduler (`activity_mode: "conversational"`):** Switched simulated datasets in [base_simulated_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_simulated_dataset.yaml) to `120.0 s` (`num_scenarios: [4200, 300, 300]`, keeping `140 / 10 / 10 h`), `[15.0, 30.0] s` episodes with uniform $F \in \{1..4\}$ initialization and `0.5` stay / `±1` floor drift (ongoing turns finish naturally without boundary chopping), log-uniform `[2.5, 15.0] s` scenario turn-duration median at $\sigma_{\ln}=1.0$, `0.5` overlap (`0.5 s` median, capped at `80%` turn span) / gap (`1.5 s` median) handoffs, and `0.5` backchannel prob (`0.5 s` median, $\sigma_{\ln}=0.5$), matching `AMI`'s `0–20 events/min` left tail (`29.6%` vs. `AMI Natural` `26.0%` and `AMI 170% Aug` `30.8%`).
  3. **Synchronized Manuscript Notes:** Updated Section V of [journal3.tex](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex#L1060-L1113) and [PROJECT_OVERVIEW.md](file:///data4/Henri/MuSE-Toolbox/agent_history/PROJECT_OVERVIEW.md#L51-L55).

### `P2-2` (`CRITICAL`): 3-Component Composite Noise (Diffuse + Self-Noise + Directional Non-Speech Distractors)
* **Root Cause:** As shown in **Table A**, real `AMI` $K=0$ periods exhibit **both** strong localized non-speech coherence (`0.31–0.43` at `3–7 kHz`, `0.98–0.99 @ 120–320 Hz` projector/HVAC fans) AND uncorrelated preamp/capsule self-noise (`TNO_A2` dropping low-freq coherence from `0.96` to `0.61`). Note that `/data4/Henri/MuSE-Toolbox/data/databases/mynoiseDB/` has **empty** `train/val/test` directories on disk and cannot be relied on.
* **Impact:** Without directional non-speech distractors and sensor self-noise, spatial rank/coherence extractors (`GMSC`, `wGMSC`, `PSC`, `CSIPD`) learn that *any* spatial coherence spike (`rank > 0`) means an active speaker, triggering false alarms on HVAC fans, table knocks, and paper rustles during zero-shot `AMI` evaluation.
* **Recommendation & Implementation (~100 LOC in [PRA_ANF.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/datamodules/PRA_ANF.py)):**
  Build a 3-part noise mixture before applying scenario `SNR`:
  1. **Diffuse background (`ANF`):** Existing STFT-modulated `DEMAND` + `simDiffuseNoiseANF`.
  2. **Uncorrelated microphone self-noise (always active):** Independent per-channel white + $1/f$ pink floor sampled at $\mathrm{SNR}_{\mathrm{self}} \sim \mathcal{U}(12, 35)\,\mathrm{dB}$ relative to diffuse noise power.
  3. **1–2 Localized Directional Non-Speech Point Distractors (`~65%` of `PRA-ANF` scenarios, target $K_t = 0$):** Sample 1–2 room positions alongside speakers inside the **same single batched `PraRIRsDB.get_scenario_rirs()` call**, convolve strictly speech-free noise sources, and add into the noise bus:
     - *Continuous/fan distractors:* Strictly speech-free `DEMAND` subset (`DKITCHEN`, `DWASHING`, `NFIELD`, `NRIVER`, `OOFFICE` [train]; `TCAR` [val]; `STRAFFIC` [test] — **strictly excluding** babble-bearing `OMEETING`, `PCAFETER`, `PRESTO`, `PSTATION`, `TBUS`, `TMETRO`, `SCAFE`, `SPSQUARE` so human voices never contaminate $K_t = 0$!), plus optional parametric shaped pink/tonal fan noise (`100–400 Hz`).
     - *Transient distractors:* Random intermittent `0.05–0.80 s` filtered noise/click bursts so models learn joint spectral+spatial rejection of table impacts and paper clicks.

### `P2-3` (`CRITICAL` for Spectral/Fusion; `HIGH` Overall): Level Spread & Intra-Array Calibration Jitter
* **Root Cause:** `AMI` spans `-49.6 dBFS` (`TNO`) to `-30.5 dBFS` (`Idiap Array2`, **`~20–22 dB`** across sessions) AND `2.2–8.4 dB` per-channel RMS variation within single arrays, whereas `PRA-ANF` / `BRUDEX` normalize every scenario tightly near `-40 dBFS` with `0.00 dB` channel mismatch. In [pure_stft.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/components/feature_extractors/pure_stft.py#L156-L160), raw linear magnitude `|X|` is concatenated directly with `[-1, 1]` phase cosines/sines prior to a shared `LayerNorm`, making the magnitude-to-phase norm ratio shift by `10×` across `20 dB`; in [log_mel.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/components/feature_extractors/log_mel.py#L130), `-50 dBFS` `TNO` power hits `log_offset = 1e-6` nonlinearly. Even `wGMSC` whitening sees un-normalized channel gain differences before coherence normalization.
* **Recommendation & Implementation (~30 LOC in [dynamic_chunk_dataset.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/components/dynamic_chunk_dataset.py), On-the-Fly `train` Only):**
  Add configurable `waveform_augmentation` (enabled on `PRA-ANF` & `BRUDEX` during training only, disabled at `val`/`test`):
  * Random global chunk gain $g_{\mathrm{glob}} \sim \mathcal{U}(-12.0, +12.0)\,\mathrm{dB}$ (peak-protected $< 0.99$).
  * Independent per-microphone gain perturbation $g_m \sim \mathrm{clamp}(\mathcal{N}(0, 1.2^2), [-3.5, +3.5])\,\mathrm{dB}$.

### `P2-4` (`HIGH`): Piecewise-Static Crossfaded Speaker Movement (For `wGMSC` & `PSC`)
* **Root Cause:** `wGMSC` ([wgmsc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/components/feature_extractors/wgmsc.py#L226-L238)) whitens $\widehat{\mathbf{R}}_{y,t}$ with $\widehat{\mathbf{R}}_{y,t - t_v}$. A moving/rotating single speaker breaks stationarity ($\mathbf{a}_1(t) \not\parallel \mathbf{a}_1(t - t_v)$), producing an activation-like coherence spike. If training only shows 100% static `60 s` RIRs, `wGMSC`/`PSC` models cannot learn to fuse harmonic continuity + smooth ATF drift to avoid counting a moving talker twice.
* **Recommendation & Implementation (~90 LOC in [PRA_ANF.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/datamodules/PRA_ANF.py) & [base_scenario_generator.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/data/simulation/base_scenario_generator.py)):**
  In `~40%` of `PRA-ANF` scenarios, give 1–2 speakers `2–3` nearby 3D waypoints (`0.15–0.80 m` shift, still satisfying `sources_min_distance` and `min_doa_between_sources`), compute all RIRs in the single batched `ShoeBox` call, and crossfade (`0.4–0.8 s` equal-power $\cos/\sin$ ramp) between consecutive waypoint paths during speech activity.

### `P2-5` (`MEDIUM–HIGH`): Frequency-Dependent & Surface-Varied Room Absorption (`PRA-ANF`)
* **Root Cause:** [acoustic_simulation.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/utils/dsp/acoustic_simulation.py#L365-L372) assigns one uniform scalar `pra.Material(e_absorption)` across all 6 surfaces and all frequencies `40 Hz – 8 kHz`. Real meeting rooms exhibit strong HF absorption (`2–3×` faster $RT_{60}$ decay at `4 kHz` than `250 Hz`) and asymmetric floor/ceiling vs. wall materials.
* **Recommendation & Implementation (~40 LOC in [acoustic_simulation.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/utils/dsp/acoustic_simulation.py)):**
  Pass octave-band absorption profiles (`center_freqs=[125, 250, 500, 1000, 2000, 4000]`) with per-surface variation (`pra.make_materials(ceiling=..., floor=..., east=..., ...)`), normalized so the mid-band Sabine average matches target `rt60` (retaining `max_absorption = 0.98` clamping).

### `P2-6` (`HIGH` for Full `AMI` TNO `Array2`): Min Spacing (`1.5 cm`) & `90 cm` Linear Array Scope
* **Findings:**
  1. Lowering `min_distance: 0.02 -> 0.015` in [pra_anf_rand_10ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/pra_anf_rand_10ch.yaml) is a 1-line config change putting `BRUDEX`'s `1.59 cm` BTE spacing cleanly in-distribution.
  2. `AMI` TNO `Array2` is a `90.0 cm` 10-channel linear array (`3.2×` larger than `Rand10`'s `28.3 cm` diagonal).
* **Decision Required in Next Chat:** Keep `Rand10`/`Rand2-10` strictly anchored to `20 × 20 cm` (making `AMI` TNO `Array2` a clean unseen-aperture & unseen-linear-topology generalization probe), **or** additionally create an optional wider/mixed-topology dataset config (`pra_anf_rand_wide_2-10ch.yaml`, ~45 LOC in `MicrophoneArray`) for training.

### `P2-7` (`HIGH` for Geometry-Conditioned Models): Un-Centered Global `mic_pos` & Zero-Gradient `z` Axis
* **Code Finding in [osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py#L258-L315):**
  1. `PRA-ANF` stores global `[0..10] m` coordinates while `AMI` and `BRUDEX` store local `(0,0,0)`-centered coordinates, and `OSCmodule._resolve_batch_mic_pos` currently does **not** center `mic_pos` over `valid_mics`.
  2. After centroid subtraction, all `PRA-ANF` and `AMI` arrays have $\tilde{z}_m \equiv 0.0$, whereas 3D `BRUDEX` has $\tilde{z}_m \in [-15, +10]\,\mathrm{mm}$. A 3D `(x, y, z)` geometry encoder trained on `PRA-ANF` would have an **untrained `z` projection** that injects random noise on `BRUDEX` unless either restricted to 2D `(x, y)` (matching `journal3.tex` Sec. VI `Dim. 1`) or trained with slight `±3°` array tilt jitter.
* **Recommendation & Implementation (~20 LOC in [osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py)):**
  Mask-center `mic_pos` over `valid_mics` directly inside `_resolve_batch_mic_pos` (zeroing padded channels $m \ge M_i$), and explicitly choose 2D `xy` vs. tilt-augmented 3D geometry input in the next session.

### `P2-8` & `P2-9` (`MEDIUM`): Conversational Utterance Bursts & `BRUDEX` Training Regularization
* **`P2-8`:** Bundled into `P2-1` (short `0.20–0.80 s` trimmed `LibriSpeech` segments emulate rapid backchannel bursts cleanly; spatial features are predominantly lexical-agnostic).
* **`P2-9`:** If training directly on `BRUDEX6` / `BRUDEX2-6` (`24` train/val RIRs across 8 DOAs and `6` train noise files), enabling `waveform_augmentation` (`P2-3`) plus an optional light on-the-fly uncorrelated sensor noise term (`P2-2`) prevents memorizing fixed `20 s` noise loops and RIR templates.

### `P2-10` (`MEDIUM–HIGH` Infra): `float16` Precomputed Audio Cache (`~1.0 TB` $\to$ `~550 GB`)
* **Reasoning:** At `160 h` per base dataset (`8400 / 600 / 600 × 60 s`), `Circ8` (`332 GB`) + `Rand10` (`406 GB`) + `BRUDEX6` (`258 GB`) total **`~996 GB`** in `float32`. Storing `*_audio.npy` as **`float16`** preserves `~66 dB` SNR/mantissa precision across any dynamic range (`20–22 dB` `AMI` or `-40 dBFS` sim), slashes audio disk & 4-machine `rsync` transfer by `50%` (`~885 GB -> ~442 GB`, `~550 GB` total with `*_sad.npy`), and doubles OS page-cache capacity. `DynamicChunkDataset` casts each sliced chunk back to `float32` on `__getitem__`.
* **Implementation (~15 LOC):** Add `audio_storage_dtype: "float16"` to [base_simulated_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_simulated_dataset.yaml) + `ScenarioGenerationConfig` and cast in `BaseScenarioGenerator` save + `DynamicChunkDataset` load.

### `BUG-GMSC` (`CRITICAL` for Variable-$M$): Ignored `valid_mics` in `GMSC` / `wGMSC` (+ Deferred `A7` `whiteidx_rev`)
* **Root Cause:** Both `GMSC_Feature_Extractor.forward_stft` ([gmsc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/components/feature_extractors/gmsc.py)) and `wGMSC_Feature_Extractor.forward_stft` ([wgmsc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/components/feature_extractors/wgmsc.py)) accept `valid_mics` and ignore it: in heterogeneous variable-$M$ batches (`Rand2-10`, `BRUDEX2-6`, `AMI`), `signal_stats.py:gmsc()` divides $(\lambda_{\max} - 1)$ by `(M_max - 1)` instead of `(valid_mics[b] - 1)` (e.g., a **`9×` scale corruption** for $M=2$ inside an $M_{\max}=10$ batch vs. $B=1$ evaluation!).
* **Action (Before Variable-$M$ Feature Experiments):** Pass `valid_mics` through `gmsc` / `wgmsc` (masking padded eigenvalues and normalizing by `valid_mics[b] - 1`) alongside resolving deferred `A7` (`whiteidx_rev` double-subtraction in `wgmsc.py`).

---

## 4. Next Steps & Remaining Decisions for Next Session

* **`✅` Done Today (2026-12-16):** `P2-1` + `P2-8` (`120.0 s`, `[4200, 300, 300]`, collar silence compression, simplified coupled-floor conversational turns).
* **Group 1 Remaining (Before Generating Production `160 h` `PRA-ANF` & `BRUDEX` Datasets):** **`P2-2`** *(next up!)* + `P2-4` + `P2-5` + `P2-6` (`min_distance: 0.015`) + `P2-10` (`float16`).
* **Group 2 (Training & Geometry/Feature Pipeline, Zero Disk Cost):** `P2-3` (+ `P2-9`) + `P2-7` + `BUG-GMSC` (and `A7`).

**Confirmations When Starting Next Session (`P2-2` First):**
1. **`P2-2` (3-Component Composite Noise):** Inspect & calibrate diffuse `ANF` + uncorrelated preamp/self-noise + speech-free localized point distractors in `PRA-ANF` (`P2-2`).
2. **`P2-6` (`AMI` TNO `90 cm` linear):** Keep `Rand10`/`Rand2-10` strictly `20 × 20 cm` (testing `90 cm` linear strictly unseen) or also add an optional wide/mixed-topology dataset config later?
3. **`P2-7` (`mic_pos` dimensionality):** Use **2D centroid-centered $(\tilde{x}_m, \tilde{y}_m) \in \mathbb{R}^2$** (matching `journal3.tex` Sec. VI) or 3D $(\tilde{x}_m, \tilde{y}_m, \tilde{z}_m) \in \mathbb{R}^3$ (with `±3°` array tilt jitter in `PRA-ANF`)?
