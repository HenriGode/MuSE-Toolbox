# Dataset Configuration Comparison & Phase 1 Finalized State (`Circ8`, `Rand10`, `Rand2-10`, `BRUDEX6`, `BRUDEX2-6`, `AMI8`, and `AMI`)

**Project:** `MuSE-Toolbox` (Journal 3: *Geometry-Agnostic and Geometry-Informed Online Sound Source Counting*)  
**Date:** 2026-12-16  
**Status:** **✅ Phase 1 Configs + Phase 2 `P2-1` (`120.0 s`, `[4200, 300, 300]`, Collar Silence Compression, Coupled-Floor Conversational Turns) Implemented & Verified (`12/12` B1–B6/P2-1, `18/18` Audit, `3/3` Pipeline Tests Passing)**  
**Reference Documents:**
- [DATASET_AUDIT_AND_GENERALIZATION_REPORT.md](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/DATASET_AUDIT_AND_GENERALIZATION_REPORT.md)
- [journal3.tex (Section V: Datasets)](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex#L1030-L1168)
- Config files: [base_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_dataset.yaml), [base_simulated_dataset.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_simulated_dataset.yaml), [base_pra_anf.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/base_pra_anf.yaml), [pra_anf_circ_8ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/pra_anf_circ_8ch.yaml), [pra_anf_rand_10ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/pra_anf_rand_10ch.yaml), [pra_anf_rand_2-10ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/pra_anf_rand_2-10ch.yaml), [brudex.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/brudex.yaml), [brudex_rand_2-6ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/brudex_rand_2-6ch.yaml), [brudex_sub_arrays.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/brudex_sub_arrays.yaml), [ami_8ch.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/ami_8ch.yaml), [ami.yaml](file:///data4/Henri/MuSE-Toolbox/configs/dataset/ami.yaml), [transform/default.yaml](file:///data4/Henri/MuSE-Toolbox/configs/transform/default.yaml).

---

## 1. Seven Datasets & Design Invariants

All seven datasets in Journal 3 are now mapped 1-to-1 to concrete Hydra configs:

1. **`Circ8`** (`pra_anf_circ_8ch.yaml`) — Controlled synthetic baseline matching `AMI8` geometry ($M=8$ uniform circular array, $r = 10\,\mathrm{cm}$, $20\,\mathrm{cm}$ diameter) placed in 3D rooms ($z_{\mathrm{arr}} \in [0.70, 2.20]\,\mathrm{m}$).
2. **`Rand10`** (`pra_anf_rand_10ch.yaml`) — Controlled synthetic randomized 2D planar array ($M=10$ inside a $20 \times 20\,\mathrm{cm}$ square whose side length matches the `AMI8` diameter) placed in 3D rooms ($z_{\mathrm{arr}} \in [0.70, 2.20]\,\mathrm{m}$).
3. **`Rand2-10`** (`pra_anf_rand_2-10ch.yaml`) — Dynamic zero-storage subset of `Rand10` subsampling $M \in \{2,\dots,10\}$ uniformly ($1/9$ per count), covering every channel count present in both `BRUDEX` ($2..6$) and `AMI` ($4, 8, 9, 10$).
4. **`BRUDEX6`** (`brudex.yaml`) — Real measured G.R.A.S. KEMAR 45 BM dummy-head RIRs and recorded room noise across all $M=6$ `BTE_IE` channels with exact 3D coordinates (*note:* `brudex_sub_arrays.yaml` provides an additional named sub-array view over the same precomputed cache).
5. **`BRUDEX2-6`** (`brudex_rand_2-6ch.yaml`) — Dynamic zero-storage combinatorial subset of `BRUDEX6` ($M \in \{2,\dots,6\}$).
6. **`AMI8`** (`ami_8ch.yaml`, `only_8ch_circular: true`) — Homogeneous $8$-channel circular subset of real-world `AMI` meetings ($r = 10\,\mathrm{cm}$ tabletop arrays only: `198 / 22 / 24` array recordings across `134 / 18 / 16` meetings).
7. **`AMI`** (`ami.yaml`, `only_8ch_circular: false`) — Complete heterogeneous `AMI` corpus spanning $M \in \{4, 8, 9, 10\}$ circular and $90\,\mathrm{cm}$ linear arrays (`268 / 36 / 32` array recordings across the same `134 / 18 / 16` meetings).

---

## 2. Master Configuration Comparison Table (Implemented Phase 1 State)

### 2.1 Identity, Class Target & Precomputed Storage Sharing

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Config file** | `pra_anf_circ_8ch.yaml` | `pra_anf_rand_10ch.yaml` | `pra_anf_rand_2-10ch.yaml` | `brudex.yaml` *(+ `brudex_sub_arrays.yaml`)* | `brudex_rand_2-6ch.yaml` | `ami_8ch.yaml` | `ami.yaml` | 1-to-1 Hydra config per dataset row in `journal3.tex` Table 1. |
| **`_target_`** | `PraAnfDataModule` | `PraAnfDataModule` | `PraAnfDataModule` | `BrudexDataModule` | `BrudexDataModule` | `AMIDataModule` | `AMIDataModule` | Unified `DynamicChunkDataset` + `raw_audio_collate_fn`. |
| **`id`** | `"J3_PRAANF_circ_8ch"` | `"J3_PRAANF_rand_10ch"` | `"J3_PRAANF_rand_2-10ch"` | `"J3_BRUDEX_6ch"` | `"J3_BRUDEX_rand_2-6ch"` | `"ami"` *(run auto-adds `_8ch`)* | `"ami"` | Clean canonical IDs without stale hyperparameter suffixes. |
| **`precomputed_id`** | `null` | `null` | `"J3_PRAANF_rand_10ch"` | `null` | `"J3_BRUDEX_6ch"` | `null` *(shares `data/datasets/ami/`)* | `null` | Zero-disk sharing across subset views. |
| **`data_dir`** / **`raw_data_dir`** | `${paths.data_dir}` / N/A | `${paths.data_dir}` / N/A | `${paths.data_dir}` / N/A | `${paths.data_dir}` / N/A | `${paths.data_dir}` / N/A | `${paths.data_dir}` / `.../databases/ami` | `${paths.data_dir}` / `.../databases/ami` | Unified storage under `data/datasets/<id>/`. |
| **`seed`** / **`reset`** / **`acc_device`** | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | `777` / `False` / `"cpu"` | Pass `dataset.acc_device=cuda` via CLI during one-time `prepare_data()` if desired. |
| **`save_signal_components`** / **`compute_oracle_rtfs`** / **`save_rirs`** | `False` / `False` / `False` | `False` / `False` / `False` | Inherited (`False`) | `False` / `False` / `False` | Inherited (`False`) | N/A | N/A | Omits unused components/RIRs/RTFs while retaining `measured_rt60_s` and `mic_pos`. |

---

### 2.2 Audio Framing, Sliding-Window Chunking & DataLoader

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`sampling_frequency`** | `16000` Hz | `16000` Hz | `16000` Hz | `16000` Hz *(from `48 kHz`)* | `16000` Hz *(from `48 kHz`)* | `16000` Hz | `16000` Hz | Strictly uniform `16 kHz` across all 7 datasets. |
| **`transform.*`** | `STFTtransform`: `0.025` s (`400`), `0.010` s (`160`), `hann`, `center=False`, $F=199$ | Identical | Identical | Identical | Identical | Identical | Identical | Identical `10 ms` strictly causal STFT alignment. |
| **`chunk_length_s`** / **`min_context_s`** | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | Standardized strictly causal defaults in `base_dataset.yaml`; legacy non-causal baselines explicitly pin `5.0 / 2.5 s`. |
| **`eval_chunk_length_s`** / **`eval_min_context_s`** | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `7.0` / `2.0` s | `2.0 s` causal burn-in discard (`5.0 s` step); legacy non-causal baselines explicitly pin `3.0 / 1.5 s`. |
| **`train_items_per_epoch`** | `null` (`140 h` = `72k` chunks) | `null` (`140 h`) | `null` (`140 h`) | `null` (`140 h`) | `null` (`140 h`) | `null` (`79.65 + 55.76 = 135.41 h`) | `null` (`135.41 h`) | Near-identical gradient steps per epoch across all 7 corpora. |
| **`batch_size`** / **`num_workers`** / **`single_channel_expansion`** | `16` / `0` / `null` | `16` / `0` / `null` | `16` / `0` / `null` | `16` / `0` / `null` | `16` / `0` / `null` | `16` / `0` / `null` | `16` / `0` / `null` | Auto-expands 1-ch models; mmap slicing avoids worker RAM bloat. |

---

### 2.3 Corpus Scale, Splits & Recording Duration

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`num_scenarios`** vs. **`*_meetings`** | `[4200, 300, 300]` | `[4200, 300, 300]` | `[4200, 300, 300]` | `[4200, 300, 300]` | `[4200, 300, 300]` | `134 / 18 / 16` meetings (`198 / 22 / 24` array recs) | `134 / 18 / 16` meetings (`268 / 36 / 32` array recs) | `4,200` independent train rooms/geometries; `33–34` test rooms per $M$ on `Rand2-10`; `20` test rooms per `(reverb, M)` cell on `BRUDEX2-6`. |
| **`signal_lengths`** vs. meeting length | `120.0` s | `120.0` s | `120.0` s | `120.0` s | `120.0` s | `~15–55 min` (mean `~35 min`) | `~15–55 min` (mean `~35 min`) | `23` causal stitched windows per sim recording (~`5–6` `[15,30] s` episodes); `6.0×` crossfaded `BRUDEX` `20 s` noise loop; full random offsets into `300 s` `DEMAND`. |
| **Total Unique Audio Duration** | `140 / 10 / 10 h` | `140 / 10 / 10 h` | `140 / 10 / 10 h` *(shared)* | `140 / 10 / 10 h` | `140 / 10 / 10 h` *(shared)* | `79.65 / 9.67 / 9.06 h` (`135.41 h` aug train) | `79.65 / 9.67 / 9.06 h` (`135.41 h` aug train) | Matches AMI's effective augmented training epoch (`135.4 h`) and val/test durations (`~9.5 h`). |

---

### 2.4 Microphone Array Geometry, Channel Count $M$ & Subsampling

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Array Topology** | `circle`, `regular` | `square_area`, `random` | Subset of `Rand10` | `BTE_IE` (KEMAR 45 BM head) | Subset of `BRUDEX6` | `Array1` (all) + Edinburgh `Array2` | All `Array1` & `Array2` | `Circ8` matches `AMI8`; `Rand10`/`Rand2-10` span all $M \in \{2..10\}$ in `20×20 cm`. |
| **3D Aperture & Inter-Mic Spacing** | `r = 10 cm` (`20 cm` dia.; `7.65–20.0 cm`) | `20×20 cm` (`max_distance: 0.20`, `min_distance: 0.02`, diag `28.3 cm`) | Subsets of `Rand10` | Exact 3D KEMAR: `IE` `[±71.5, 0, 0]`, `BTE_front` `[±80, 0, +25.0]`, `BTE_rear` `[±80, -15.2, +20.3] mm` (`15.9 mm` 3D BTE, `26.4–26.7 mm` BTE–IE, `143–160 mm` inter-aural) | Variable subsets of 3D KEMAR | `r = 10 cm` (`20 cm` dia.) | `8-ch circ` (`20 cm`) + `Idiap 4-ch ceiling` (`20 cm`) + `TNO linear` (`90 cm`, `10 cm` step) | Corrected `BRUDEX` 3D coordinates verified from `README.txt`, Kayser et al. (2009), and 48 kHz BRUDEX `0°/180°` direct-path TOAs. |
| **Channel Count $M$ & `mic_count_probs`** | Fixed `8` (`null`) | Fixed `10` (`null`) | `{2..10: 1/9}` | Fixed `6` (`null`) | `{2..6: 0.2}` | Fixed `8` (`null`) | `4, 8, 9, 10` (Train `198×8, 38×4, 31×10, 1×9`; Val `22×8, 10×4, 4×10`; Test `24×8, 4×4, 4×10`) | Every channel count in `BRUDEX` and `AMI` is now covered in-distribution by `Rand2-10`. |
| **Eval Stratification (`_eval_mic_assignments` & `reverb_conditions`)** | Fixed (`8`) | Fixed (`10`) | Stratified `33–34` per $M \in \{2..10\}$ in `val`/`test` | Stratified `1400` / `100` / `100` per reverb (`±1`) | Jointly stratified `20` per `(reverb, M)` cell (`60` per $M$) | Fixed (`8`) | Fixed (`4/8/9/10`) | Zero-variance deterministic `val`/`test` evaluation across both reverberation conditions and microphone counts (`±1`). *(Same for `brudex_sub_arrays`: `11–12` per cell, `33–34` per array.)* |
| **`named_mic_arrays`** / **Orientation** | `null` / `random` XY yaw (`restrict_rot_2_xy_plane: True`) | `null` / `random` XY yaw (`True`) | Inherited | `null` *(9 subsets in `brudex_sub_arrays.yaml`)* / Fixed KEMAR (`+y`) | `null` / Fixed | `null` / Fixed per room | `null` / Fixed per room | Horizontal planar arrays in 3D rooms match `AMI`. |

---

### 2.5 3D Room Acoustics, Elevation & Spatial Placement

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`room_dims`** | `[4..10, 4..10, 2.5..4.0] m` | Same | Same | 1 measured lab (`6 × 7 m`) | Same | 3 real meeting rooms | Same 3 rooms | Covers compact Idiap rooms up to large Edinburgh/TNO conference rooms. |
| **Reverberation** (`rt60s` / `reverb_conditions`) | `rt60s: [0.2, 0.9] s` | Same | Same | `["low", "medium", "high"]` ($\approx 0.31, 0.51, 1.30\text{ s}$) + runtime split filters | Same | Real $RT_{60} \approx 0.3\text{--}0.5\text{ s}$ | Same | Brackets `AMI` cleanly and overlaps well toward `BRUDEX` medium/high. |
| **`mic_array_position`** / **`mic_array_min_distance`** | `null` / `0.5 m` from walls | Same | Same | Fixed lab center `(2.90, 3.50) m` | Same | Tabletop arrays | Tabletop + Idiap ceiling | `0.5 m` wall clearance enables realistic off-center table positions. |
| **Array Height (`fix_height`) & Speaker Height (`fix_source_heights`)** | `[0.70, 2.20] m` / `[1.10, 1.80] m` | Same | Same | Ears & speakers at `~1.50 m` (`z = 0` relative; BTE `+20.3..+25.0 mm`) | Same | Tabletop `~0.75 m` vs. seated/standing `1.1–1.8 m` | Tabletop `~0.75 m` & Ceiling `~2.2–2.5 m` vs. `1.1–1.8 m` | True 3D elevation foreshortening ($\cos\theta_{\mathrm{elev}}$) unlocked in `PRA-ANF` while keeping arrays horizontal planar. |
| **`sources_min_distance`** / **`min_doa_between_sources`** / **`doas`** | `0.5 m` (from walls, speakers & every mic) / `15.0°` | Same | Same | Train/Val: 8 DOAs; Test: 4 unseen `[0, 30, -60, 120]°` | Same | Unconstrained seating & whiteboard (`~15°–180°`) | Same | `15.0°` min azimuth separation matches closely-seated meeting participants. |

---

### 2.6 Clean Speech, Noise Field & SNR / SIR Calibration

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`clean_speech_databases`** | `LibrispeechDatabase` (`921 / 40 / 40` spk) | Same | Same | `LibrispeechDatabase` (`921 / 40 / 40` spk) | Same | Spontaneous English meetings (`134 / 18 / 16`) | Same | Full speaker retention via cyclic cumulative index. |
| **`noise_databases` / `noise_types`** | `DemandDatabase` (`12 / 3 / 3` envs) + STFT-modulated `ANF` | Same | Same | `["babble","white"]` / `["babble"]` / `["cafeteria"]` | Same | Real HVAC, projectors, rustling | Same | Strictly disjoint noise splits. |
| **`generation_config.snrs`** | `[5.0, 25.0] dB` | Same | Same | `[5.0, 25.0] dB` | Same | Natural `~5–28 dB` | Natural `~2–28 dB` | Covers clean `20–25 dB` AMI tabletop rooms and noisy conditions. |
| **`source_power_range`** / **`sir_std`** / **`sir_zero_mean`** | `20.0 dB` / `4.0 dB` / `True` ($\mathcal{N}(0, 4^2)$ zero-centered, clamped `[-10, 10] dB`) | Same | Same | Same | Same | Natural SIR + Aug $\mathcal{N}(0, 4^2) \in [-10, 10]\,\mathrm{dB}$ | Same | Directly aligned to Cornell et al. (2022) & `ami.yaml`; zero-centering keeps scenario nominal SNR unbiased. |

---

### 2.7 Turn Dynamics, Ground-Truth VAD & Augmentation

| Parameter / Axis (`YAML Key`) | `Circ8` | `Rand10` | `Rand2-10` | `BRUDEX6` | `BRUDEX2-6` | `AMI8` | `AMI` | Cross-Dataset Alignment Note |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`max_sources`** | `4` | `4` | `4` | `4` | `4` | `4` *(rare 5 clamped)* | `4` | Identical $K_{\max} = 4$ (5 classes). |
| **`initial_noise_only_duration`** | `[0.5, 3.0] s` | Same | Same | Same | Same | Natural start | Natural start | Proportionate to `120.0 s` scenarios (`~1.5%` average). |
| **`activity_mode` & Clean Trim** | `"conversational"`, `remove_silence: True` (`50 ms / 10 ms`) | Same | Same | Same | Same | Real turns (`~30 ev/min`, `75.2%` overlaps `< 1.0 s`) | Same | **Implemented `P2-1`:** `[15, 30] s` episodes (`0.5` `±1` floor drift), `[2.5, 15.0] s` turn median ($\sigma_{\ln}=1.0$), `0.5` overlap/gap (`0.5/1.5 s`), `0.5` backchannel (`0.5 s`); `28.0 ev/min` (`29.6% < 20/min`). Legacy `random_walk` (`time_between_events: [0.05, 10.0] s`) retained as toggle. |
| **Oracle Label Rule** (`vad_threshold2define_oracle` + `neglect_silence4oracle_sa` vs. `label_parser`) | `-30 dB` + `0.25 s` closing (direct-path shifted dry clean) | Same | Same | Same | Same | `AMISegmentsXMLParser` (`segments.xml`) | `AMISegmentsXMLParser` | `0.25 s` bridges waveform zero-crossings & stop consonants without falsely labeling `0.3–1.0 s` pauses as active; `AMIWordsXMLParser` remains available via CLI as an optional diagnostic. |
| **`augmentation.*`** | `enabled: false` | `false` | `false` | `false` | `false` | `enabled: true` (`+70%`, `2/3/4` spk, `SIR ~ N(0, 4^2) ∈ [-10, 10]`) | Identical | Both sim (`~50%`) and augmented AMI (`48.3%`) train at matching overlap density. |

---

## 3. Phase 2 Backlog (Progress & Remaining Upgrades — See [Phase 2 Roadmap](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/DATASET_PHASE2_AUDIT_AND_IMPLEMENTATION_ROADMAP.md))

With Phase 1 and **Phase 2 `P2-1`** completed and verified, the status of the remaining Phase 2 items is tracked in detail in [DATASET_PHASE2_AUDIT_AND_IMPLEMENTATION_ROADMAP.md](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/DATASET_PHASE2_AUDIT_AND_IMPLEMENTATION_ROADMAP.md):

| Phase 2 Item | Status / Note | High-Level Scope |
| :--- | :--- | :--- |
| **P2-1: Coupled-Floor Turn Dynamics & Collar Clean Silence Compression** | **✅ Done (2026-12-16)** | `remove_silence: True` (`50 ms` collar, `10 ms` Hann crossfade), `activity_mode: "conversational"`, `120.0 s` / `[4200, 300, 300]`. |
| **P2-2: Spatially Uncorrelated Sensor Noise + Directional Non-Speech Distractors** | `PraAnfScenarioGeneratorDataset` currently renders only isotropic diffuse ANF noise. | Add configurable white/pink microphone self-noise floor (`SNR_self ~ 25–45 dB`) plus occasional PRA-convolved directional non-speech point distractors (labeled $K_t = 0$). |
| **P2-3: On-the-Fly Gain & Mic-Calibration Augmentation** | `DynamicChunkDataset` slices static `RMS ~ 0.011–0.020` waveforms (`AMI` spans `~22 dB`, `0.003–0.040`). | Training-only random global chunk gain (`[-12, +6] dB`) + mild per-mic gain jitter (`±1.0–1.5 dB`). |
| **P2-4: Optional Wider-Aperture / Multi-Topology Generalization Set** | `Circ8` & `Rand10` stay anchored at `20 cm` (leaving `AMI` TNO `90 cm` linear as an unseen-aperture test). | Decide whether to keep `90 cm` strictly unseen or add an optional wider-aperture (`10–100 cm`, mixed linear/planar/circular) training variant. |
| **P2-5: Piecewise-Static Crossfaded Speaker Motion** | `_render_and_place_sources` uses one frozen RIR per speaker per scenario. | Optional 2–4 nearby waypoints crossfaded across turns so `wGMSC`/`PSC` learn moving speaker vs. new onset discrimination. |
| **P2-6: `float16` Audio Cache Storage** | Precomputed `*_audio.npy` defaults to `float32` (`~1.0 TB` across full `160 h` `Circ8`+`Rand10`+`BRUDEX6`). | Optional `storage_dtype: float16` in precomputation + `.astype(float32)` on chunk slice, halving disk & `rsync` footprint to `~550 GB`. |
