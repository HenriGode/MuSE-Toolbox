# Post-Processing Implementation Plan (Causal, Non-Causal & Cascaded Temporal Decoding)

**Created:** 2026-12-08  
**Status:** ✅ Completed & Verified (2026-12-09)  
**Target Package:** [`src/muse_toolbox/`](../src/muse_toolbox/), [`configs/`](../configs/), [`scripts/`](../scripts/), [`tests/`](../tests/)  
**Relevant Existing Infrastructure:**
- Persisted frame-logit archives & streaming loader: [`src/muse_toolbox/utils/frame_outputs.py`](../src/muse_toolbox/utils/frame_outputs.py) (`FrameOutputBuffer`, `iter_recording_frame_outputs`, `load_frame_outputs`)
- Evaluation metric & CSV persistence callback: [`src/muse_toolbox/callbacks/save_results.py`](../src/muse_toolbox/callbacks/save_results.py) (`SaveTestResultsCallback`)
- Dual-mode event matching metric: [`src/muse_toolbox/metrics/source_counting/eventF1.py`](../src/muse_toolbox/metrics/source_counting/eventF1.py) (`TolerantEventF1` with `compute_exact_step_metrics: true`)
- Benchmark probe motivating this plan: [`agent_history/table.md`](./table.md)

---

## 1. Objective, Empirical Motivation & Design Principles

Raw per-frame classification ($\widehat{K}_t = \argmax_k \widehat{p}_{k,t}$) on unsmoothed 10 ms logits induces rapid boundary flickering (`FP/GT` $= 0.93\times\text{–}1.69\times$ on spatial baselines), depressing exact-step Event F1 to `42.7%–53.7%` despite strong threshold-free `mAP` (`63.4%–68.7%`). Prior validation probes ([`agent_history/table.md`](./table.md)) show that temporal post-processing cuts `FP/GT` by $4\text{–}8\times$ and boosts Event F1 by $+14$ to $+20$ percentage points without retraining.

### Core Architectural Constraints (Must Hold Throughout Implementation)
1. **Strict Causality Bookkeeping:** Every post-processor must declare exact causality (`is_causal: bool`) and look-ahead budget (`lookahead_frames: int`, `lookahead_s`). Causal online models (`estimator.causal == True`) **must not** silently run non-causal post-processors in live Hydra runs unless explicitly overridden for diagnostic upper bounds.
2. **Default Behavior Unchanged (`none`):** Default Hydra config uses `post_processor: none` (`IdentityPostProcessor`, `is_enabled=False`), keeping existing training/evaluation pipelines, WandB keys, and `<split>/results/` 100% identical to prior runs.
3. **Never Mutate Raw Predictions or Training Loss:**
   - Raw neural logits (`<split>/predictions/*_frame_outputs*.npz`) and raw metrics (`<split>/results/*`) remain untouched and canonical.
   - Training epochs (`training_step`) and epoch-end `val/loss` for `ReduceLROnPlateau` / `EarlyStopping` / `ModelCheckpoint` always evaluate raw un-post-processed network logits so checkpoint selection is invariant to decoding hyperparameters.
4. **Canonical Soft vs. Hard Metric Consistency (`AveragePrecision` Safety):** [`AveragePrecision`](../src/muse_toolbox/metrics/source_counting/average_precision.py) applies `torch.softmax(p, dim=-1)` to incoming logits. Hard path decoders (`StickyViterbi`, `FixedLagViterbi`, `CausalHysteresis`) do **not** emit continuous posteriors; feeding crushed one-hot vectors into `AP` would destroy `mAP`/`AP_OSD`. Every post-processor therefore emits **both** `soft_logits` (for threshold-free `AveragePrecision`) and `decision_logits` / `counts` (for `Accuracy`, `MAE`, `MSE`, `ConfusionMatrix`, `TolerantEventF1`), preserving the last continuous soft stage when followed by a discrete path decoder (exactly matching [`agent_history/table.md`](./table.md)).
5. **Single Evaluation & Persistence Engine:** Both **live Hydra runs** (during standalone post-fit `validate`/`test`) and **offline scripts** across the 10 already completed runs in `outputs/source_counting/J3_cornell_ami_baselines/` must invoke the exact same `evaluate_and_save_postprocessor(...)` routine and write identical directory trees and CSV schemas.
6. **5-Point SOP Compliance (`AGENTS.md`):** Absolute `from muse_toolbox...` imports, Python `logging`, complete Python 3.10+ type hints, Google-style docstrings, and `get_config()` on every configurable class. Never hardcode hyperparameters in Python; mirror them in `configs/model/post_processor/`.

---

## 2. Planned Repository File Map

```text
src/muse_toolbox/
├── models/source_counting/
│   ├── osc.py                                      # [Edit] Accept optional Hydra `post_processor` + enforce causality guard
│   └── postprocessors/                             # [New package]
│       ├── __init__.py                             # [New] Exports BasePostProcessor, concrete classes, cascade
│       ├── base_postprocessor.py                   # [New] PostProcessOutput, BasePostProcessor ABC, IdentityPostProcessor
│       ├── smoothing.py                            # [New] TemporalSmoothingPostProcessor (Causal/Centered EMA & Boxcar)
│       ├── markov.py                               # [New] MarkovPostProcessor (Causal HMM filter, Viterbi, Fixed-Lag Viterbi)
│       ├── hysteresis.py                           # [New] CausalHysteresisPostProcessor (min-dwell confirmation filter)
│       ├── cascade.py                              # [New] CascadePostProcessor (composable pipeline + metadata aggregation)
│       └── runner.py                               # [New] Unified evaluation, val-tuning & canonical results serializer
├── callbacks/
│   └── save_results.py                             # [Edit] Invoke `runner.evaluate_and_save_postprocessor` after standalone val/test when enabled
└── utils/
    └── frame_outputs.py                            # [Edit] Expose `FrameOutputBuffer.iter_recordings()` for zero-disk live eval

configs/model/
├── osc.yaml                                        # [Edit] Add `defaults: - post_processor: none` & `strict_postprocessor_causality: true`
└── post_processor/                                 # [New Hydra config group]
    ├── README.md
    ├── none.yaml                                   # IdentityPostProcessor (default disabled pass-through)
    ├── causal_hmm.yaml                             # Strictly causal HMM Forward Filter (stay_prob=0.995)
    ├── causal_ema.yaml                             # Strictly causal trailing EMA smoothing
    ├── boxcar_centered.yaml                        # Non-causal centered Boxcar window (510 ms)
    ├── sticky_viterbi.yaml                         # Non-causal sticky Viterbi path decoder (pen=6.0)
    ├── fixed_lag_viterbi.yaml                      # Low-latency bounded look-ahead Viterbi (e.g., 200 ms)
    ├── causal_hysteresis.yaml                      # Strictly causal minimum-dwell state persistence filter
    ├── cascade_ema_hmm.yaml                        # Causal Cascade: Causal EMA -> Causal HMM Forward Filter
    └── cascade_boxcar_viterbi.yaml                 # Non-Causal Cascade: Centered Boxcar -> Sticky Viterbi

scripts/
└── run_postprocessing.py                           # [New] CPU-capped offline post-processor runner + val grid-tuner for completed runs

tests/
└── test_postprocessors.py                          # [New] Causality, streaming equivalence, AP-preservation, cascade & end-to-end tests
```

---

## 3. Detailed Step-by-Step Implementation Plan

### Phase 1: Core Post-Processor Package (`src/muse_toolbox/models/source_counting/postprocessors/`)

#### Step 1.1: `base_postprocessor.py` — Unified Data Contracts & Abstract Base Class
- Define `PostProcessOutput` dataclass:
  - `soft_logits: torch.Tensor` — float32 tensor `(T, C)` used for `AveragePrecision` (`softmax` produces valid probabilities). For probabilistic smoothers (`EMA`, `Boxcar`, `CausalHMM`), `soft_logits` equals normalized log-posteriors (`logsumexp`-normalized). For hard decoders (`Viterbi`, `Hysteresis`), `soft_logits` preserves the incoming continuous logits from the prior stage.
  - `decision_logits: torch.Tensor` — float32 tensor `(T, C)` whose `argmax(dim=-1)` equals `counts` identically. This allows all downstream `BaseMetric` classes (`Accuracy`, `MAE`, `MSE`, `ConfusionMatrix`, `TolerantEventF1`) to ingest a uniform `(T, C)` logit tensor without modifying any metric code.
  - `counts: torch.Tensor` — int64 tensor `(T,)` holding discrete predictions $\widehat{K}_t \in \{0, \dots, C-1\}$.
  - `metadata: dict[str, Any]` — diagnostic metadata (e.g., number of filtered/suppressed transitions, resolved parameters).
- Define `BasePostProcessor(ABC)`:
  - Constructor stores `frame_shift_s: float = 0.01`, `tag: str | None = None`, `strict_causality: bool = True`. (Note: allow `transform: STFTtransform | None = None` convenience kwarg matching `BaseSourceCountEstimator` / `BaseMetric` so `frame_shift_s` resolves automatically from `transform.frame_shift` in Hydra instantiation.)
  - Properties / methods every subclass implements:
    - `@property def is_enabled(self) -> bool`: returns `True` (`False` only in `IdentityPostProcessor`).
    - `@property @abstractmethod def is_causal(self) -> bool`: `True` iff future frames `tau > t` never influence time step `t` (`lookahead_frames == 0`).
    - `@property @abstractmethod def lookahead_frames(self) -> int`: integer frames $\ge 0$ (`0` if strictly causal; `-1` if requires unbounded full recording e.g. global Viterbi).
    - `@property def lookahead_s(self) -> float | None`: `None` if `lookahead_frames < 0` (full recording), else `lookahead_frames * frame_shift_s`.
    - `@property @abstractmethod def produces_soft_scores(self) -> bool`: `True` if output modifies continuous probabilities/logits meaningfully for `AveragePrecision`.
    - `@property @abstractmethod def requires_full_recording(self) -> bool`: `True` for centered/non-causal or Viterbi backtracking decoders; `False` for causal online filters.
    - `@property def resolved_tag(self) -> str`: returns `self.tag` if explicitly provided, else `_build_default_tag()`. Must be filesystem-safe (`a-z0-9_.-`, e.g. `causal_hmm_stay0p995`).
    - `@abstractmethod def get_config(self) -> dict[str, Any]`: returns full JSON/YAML-serializable hyperparameter dictionary including causality & tag fields.
    - `def fit_from_validation(self, recordings: list[dict[str, Any]]) -> dict[str, Any]`: optional no-op hook overridden by empirical Markov models to compute validation class priors $\pi_k$ or empirical transition matrix $A$ strictly on `val`.
    - `@abstractmethod def process_recording(self, logits: torch.Tensor, prev_soft_logits: torch.Tensor | None = None) -> PostProcessOutput`: runs cleanly on a single stitched recording tensor `(T, C)` in float32 CPU/GPU tensors.
    - Causal streaming API (`init_state(num_classes: int) -> Any`, `step(logits_chunk: torch.Tensor, state: Any, prev_soft_chunk: torch.Tensor | None = None) -> tuple[PostProcessOutput, Any]`): optional/implemented by all causal classes (`is_causal == True`), raising `RuntimeError` if called on non-causal/full-recording classes. Default `process_recording` on causal filters can call `init_state` + `step` directly so streaming and offline batch execution share **one** code path.
- Implement `IdentityPostProcessor(BasePostProcessor)`:
  - `is_enabled = False`, `is_causal = True`, `lookahead_frames = 0`, `produces_soft_scores = True`, `requires_full_recording = False`, `resolved_tag = "raw"`.

#### Step 1.2: `smoothing.py` — Unified `TemporalSmoothingPostProcessor` (EMA & Boxcar, Causal & Centered)
Implement one clean configurable class instead of 4 redundant classes:
- Parameters:
  - `mode: Literal["boxcar", "ema"] = "boxcar"`
  - `causal: bool = True`
  - `domain: Literal["logits", "probs"] = "probs"` (support both smoothing logits directly or softmax probabilities converted back via `log(clamp(p, 1e-8))` so `softmax` recovers `p` identically)
  - `window_frames: int | None = None` / `window_ms: float | None = None` (for `boxcar`; enforce odd length when `causal=False` or snap cleanly with explicit warning/rounding to integer frame count via `frame_shift_s`)
  - `tau_ms: float | None = None` / `alpha: float | None = None` (for `ema`; if `tau_ms` is given, $\alpha = 1 - \exp(-\tau_{\mathrm{fs}} / \tau_{\mathrm{ema}})$, else direct smoothing factor $\alpha \in (0, 1]$ on current observation: $s_t = (1 - \alpha) s_{t-1} + \alpha x_t$)
  - `temperature: float = 1.0` (applied before softmax if `domain="probs"`)
- Implementation specifics:
  - **`mode="boxcar"`, `causal=False`:** Exact symmetric centered moving average over `[max(0, t - r), ..., min(T - 1, t + r)]` normalized by actual valid window count at sequence boundaries (`r = (W - 1) // 2`). Computed cleanly via cumulative sums (`torch.cumsum`) in $\mathcal{O}(T \cdot C)$ time (no Python per-frame loops!). `is_causal = False`, `lookahead_frames = r`, `requires_full_recording = True`.
  - **`mode="boxcar"`, `causal=True`:** Exact trailing causal moving average over `[max(0, t - W + 1), ..., t]` normalized by valid window count (or carry ring-buffer state of size `W - 1` across chunks in `step()`!). `is_causal = True`, `lookahead_frames = 0`, `requires_full_recording = False`.
  - **`mode="ema"`, `causal=True`:** Exact recursive IIR filter (`s_0 = x_0`, `s_t = (1 - alpha) * s_{t-1} + alpha * x_t`) initialized at frame 0 (no zero-startup bias!). `init_state` / `step` carries `(last_s, initialized_flag)` seamlessly across chunks. `is_causal = True`, `lookahead_frames = 0`, `requires_full_recording = False`.
  - **`mode="ema"`, `causal=False` (optional zero-phase):** Forward pass + reverse pass averaged (or sequential forward-backward), `lookahead_frames = -1`, `requires_full_recording = True`.
  - When `domain="probs"`, convert smoothed normalized probs `p_smooth` back via `log_p = torch.log(p_smooth.clamp(min=1e-8))` and normalize via `log_softmax` so `torch.softmax(soft_logits, -1)` matches `p_smooth` to machine precision.
  - `produces_soft_scores = True`.

#### Step 1.3: `markov.py` — Unified `MarkovPostProcessor` (Causal HMM Forward Filter, Fixed-Lag Viterbi, Global Sticky Viterbi)
Implement one unified log-domain Markov sequence decoder with shared transition matrix builder and prior calibration:
- Parameters:
  - `decoding_mode: Literal["forward_filter", "viterbi", "fixed_lag_viterbi"] = "forward_filter"`
  - `transition_mode: Literal["sticky", "step_penalized", "single_step_sticky", "empirical"] = "sticky"`
  - `stay_prob: float = 0.995` (for `"sticky"` / `"single_step_sticky"`: $A_{k,k} = p_{\mathrm{stay}}$; for `"sticky"`, $A_{j,k} = \frac{1 - p_{\mathrm{stay}}}{C - 1}$ for $j \neq k$; for `"single_step_sticky"`, only $|j-k| \le 1$ jumps allowed directly or multi-step jumps weighted exponentially small)
  - `transition_penalty: float | None = None` (alternative direct log-odds penalty $\beta > 0$ for `"step_penalized"` matching `Viterbi Sticky (pen=6.0)` in [`agent_history/table.md`](./table.md): $\log A_{k,k} = 0$, $\log A_{j,k} = -\beta$ for $j \neq k$, optionally proportional `-beta * abs(j - k)` when `proportional_step_cost: bool = False`)
  - `lookahead_frames: int | None = None` / `lookahead_ms: float | None = None` (required when `decoding_mode == "fixed_lag_viterbi"`, e.g. `200 ms` -> `20` frames)
  - `temperature: float = 1.0` (scales input log-posteriors `(logits / temperature)` before softmax/log_softmax)
  - `prior_exponent: float = 0.0` (Bayes likelihood conversion: subtracts `prior_exponent * log(class_prior)` where `class_prior` is fitted on `val` or uniform if `0.0` — removes majority-class bias on imbalanced AMI without biasing `soft_logits` calibration if tuned carefully)
  - `empirical_smoothing_alpha: float = 1.0` & `empirical_stickiness_boost: float = 0.0` (for `transition_mode == "empirical"` fitted via `fit_from_validation` target transitions)
  - `preserve_soft_scores_for_ap: bool = True` (when decoding discrete Viterbi paths, keep `soft_logits = prev_soft_logits or raw_logits` so `AP` uses valid continuous probabilities rather than `{0, 1}` paths; for `forward_filter`, `produces_soft_scores = True` so `soft_logits` are the exact normalized log filtered posteriors $\log \alpha_t$!).
- Numerical Stability & Efficiency Requirements:
  - **All transitions and emissions live strictly in log-space (`float64` or `float32` accumulator)** — never multiply raw probabilities along 50,000+ AMI frames!
  - **`forward_filter` (`is_causal = True`, `lookahead_frames = 0`):**
    Initialize $\log \alpha_0 = \text{log\_normalize}(\log \pi_{\mathrm{init}} + \log e_0)$. At each step $t = 1, \dots, T-1$:
    $$\log \tilde{\alpha}_t(k) = \log e_t(k) + \mathrm{logsumexp}_j \big(\log \alpha_{t-1}(j) + \log A_{j,k}\big), \qquad \log \alpha_t = \log \tilde{\alpha}_t - \mathrm{logsumexp}(\log \tilde{\alpha}_t).$$
    Implement chunkable `init_state` / `step` storing only `(last_log_alpha)`!
  - **`viterbi` (`is_causal = False`, `lookahead_frames = -1`, `requires_full_recording = True`):**
    Standard exact Viterbi DP (`max` over `j` + backpointer array `(T, C)` in `int16`/`int32`) with tie-breaking, backtracking in reverse from $\argmax_k v_{T-1}(k)$. Note: use NumPy/Torch compiled tight loop over $t$ (on 50,000 frames $\times$ $C=5$, takes `< 15 ms` per recording in vectorized NumPy).
  - **`fixed_lag_viterbi` (`is_causal = (delta == 0)`, `lookahead_frames = delta`):**
    Maintains running DP scores $v_t \in \mathbb{R}^C$ and rolling backpointer ring buffer of depth $\Delta$. At step $t \ge \Delta$, traces $\Delta$ pointers back from $\argmax_k v_t(k)$ to emit $\hat{k}_{t-\Delta}$ cleanly; flushes remaining $\Delta$ tail frames via end-of-recording backtracking when `flush=True`. Test unit assertion must guarantee changing input frames at $> t + \Delta$ NEVER changes emitted $\hat{k}_t$!
  - Discrete `decision_logits` construction for Viterbi: encode $\hat{k}_t$ into large-margin float32 logits (`one_hot(counts, C) * 20.0`, scaled safely for float16/32 compatibility, ensuring `argmax(decision_logits, dim=-1) == counts`).

#### Step 1.4: `hysteresis.py` — `CausalHysteresisPostProcessor`
Implement a simple, interpretable zero-look-ahead state confirmation filter (`is_causal = True`, `lookahead_frames = 0`, `produces_soft_scores = False`):
- Parameters:
  - `min_dwell_frames: int | None = None` / `min_dwell_ms: float = 100.0` (candidate new class must win `argmax` consecutively for `min_dwell_frames` steps before committed state switches; resetting counter on any interruption).
  - `min_prob_margin: float = 0.0` (optional confidence margin `p(k_new) - p(k_curr) >= min_prob_margin` required to trigger transition).
  - `preserve_soft_scores_for_ap: bool = True`.
- Stateful `init_state` / `step` stores `(committed_state, candidate_state, streak_count)` cleanly.

#### Step 1.5: `cascade.py` — `CascadePostProcessor`
Compose arbitrary ordered sequences cleanly (e.g., `TemporalSmoothingPostProcessor` $\to$ `MarkovPostProcessor` or `CausalEMA` $\to$ `CausalHMM` $\to$ `CausalHysteresis`):
- Accepts `steps: list[BasePostProcessor | DictConfig]` (auto-instantiating Hydra `DictConfig` entries if needed).
- Rules for composition:
  - `is_enabled`: `any(step.is_enabled for step in steps)`.
  - `is_causal`: `all(step.is_causal for step in steps)`.
  - `lookahead_frames`: `-1` if any step has `lookahead_frames < 0`, else `sum(step.lookahead_frames for step in steps)`.
  - `requires_full_recording`: `any(step.requires_full_recording for step in steps)`.
  - `produces_soft_scores`: `any(step.produces_soft_scores for step in steps)`.
  - **Forward data flow through stage $m = 1 \dots M$:**
    Start with `curr_soft = raw_logits`, `curr_input = raw_logits`, `last_soft = raw_logits`.
    At each stage $s_m$:
    - Pass `out_m = s_m.process_recording(curr_input, prev_soft_logits=last_soft)`.
    - If `s_m.produces_soft_scores`: update `last_soft = out_m.soft_logits` and `curr_input = out_m.soft_logits` (so e.g. `CenteredBoxcar` smoothed probabilities feed directly into `StickyViterbi`!).
    - Else (discrete decoder mid-cascade): `curr_input = out_m.decision_logits` while `last_soft` keeps the best continuous logits (`AP` stays valid!).
    - Final `PostProcessOutput` uses `soft_logits = last_soft`, `decision_logits = final_out.decision_logits`, `counts = final_out.counts`.
  - Supports causal `init_state` / `step` cleanly if `is_causal == True`!
  - `resolved_tag`: `"__".join(step.resolved_tag for step in enabled_steps)`.

---

### Phase 2: Shared Evaluation & Unified Run Output Saving Logic (`runner.py` & `frame_outputs.py`)

#### Step 2.1: Add In-Memory Recording Iteration to `FrameOutputBuffer`
Edit [`src/muse_toolbox/utils/frame_outputs.py`](../src/muse_toolbox/utils/frame_outputs.py):
- Add `iter_recordings(self) -> Iterator[tuple[str, np.ndarray, np.ndarray | None, int | None]]`:
  Yields `(rec_id, logits_np, targets_np, num_mics)` cleanly from the live buffered `_rec_logits` / `_rec_targets` / `_rec_num_mics` lists in encounter order (`self._rec_order`), concatenating multi-chunk recordings without writing temporary `.npz` files to disk first!
- This matches the exact return signature of [`iter_recording_frame_outputs(npz_path)`](../src/muse_toolbox/utils/frame_outputs.py), so live runs and offline `.npz` runs iterate over identical recording tuples.

#### Step 2.2: Implement `src/muse_toolbox/models/source_counting/postprocessors/runner.py`
Implement the **single shared evaluation & saving pipeline** used by both `SaveTestResultsCallback` and `scripts/run_postprocessing.py`:
- **Helper `_resolve_run_eval_spec(run_dir: Path) -> dict[str, Any]`** (or accepts explicit config dict in live runs):
  Extracts `max_sources`, `frame_shift_s`, `is_causal_model`, `tolerance_time`, `past_tolerance_time`, `causal_mode`, `compute_exact_step_metrics` from Hydra config (or run's `logging/.hydra/config.yaml` + `train/results/system_profile.json` for `model_lookahead_s` and `model_end_to_end_latency_s`).
- **Core Function `evaluate_postprocessor_on_streams(...)`:**
  Given an iterable of dataset streams `(ds_name, max_sources_ds, recording_iterator)` and an instantiated `BasePostProcessor`:
  1. Instantiates fresh torchmetrics collections (`AveragePrecision`, `TolerantEventF1(..., compute_exact_step_metrics=True)`, `MAE`, `MSE`, `Accuracy`, `ConfusionMatrix`) mirroring `OSCmodule` exactly.
  2. For each dataset & recording `(rec_id, raw_logits_np, targets_np, num_mics)`:
     - Converts `raw_logits_np` to `torch.float32` tensor `(T, C)`, runs `out = postprocessor.process_recording(logits_t)`.
     - Feeds `out.soft_logits` into `AveragePrecision`, and feeds `out.decision_logits` into `MAE`, `MSE`, `Accuracy`, `ConfusionMatrix`, and `TolerantEventF1`.
     - Accumulates per-recording summary stats (`dataset`, `recording_id`, `num_mics`, `num_frames`, `Accuracy`, `MAE`, `MSE`, recording-level exact/dir Event P/R/F1 & delay).
  3. Computes dataset-level, `overall_pooled`, `overall_macro` (when `len(datasets) > 1`), stratified `by_num_mics`, full `events` + `events_exact`, and `confusion_matrix`.
- **Canonical Output Directory Serializer `save_postprocessed_results(...)`:**
  Writes strictly to `<run_dir>/<split>/postprocessed/<pp_tag>/`:
  ```text
  <run_dir>/<split>/postprocessed/<pp_tag>/
  ├── postprocessor_config.yaml      # Serialized `postprocessor.get_config()` + fit stats
  ├── postprocessor_summary.json     # Metrics + deltas vs. raw + causality & latency ledger
  ├── val_tuning_grid.csv            # (Optional, only present when tuned via `--tune-on-val`)
  └── results/                       # Mirrors <split>/results/ schema 1:1
      ├── <split>_metrics_summary.csv
      ├── <split>_metrics_by_num_mics.csv
      ├── <split>_metrics.csv
      ├── <split>_events.csv
      ├── <split>_events_exact.csv   # (plus per-dataset variants when multi-dataset)
      └── <split>_confusion_matrix.{npy,csv}
  ```
  - **Latency & Causality Accounting in `postprocessor_summary.json`:**
    ```json
    {
      "split": "test",
      "tag": "causal_hmm_stay0p995",
      "causality": {
        "model_is_causal": true,
        "postprocessor_is_causal": true,
        "combined_is_causal": true,
        "model_lookahead_s": 0.0,
        "postprocessor_lookahead_s": 0.0,
        "combined_lookahead_s": 0.0,
        "model_end_to_end_latency_s": 0.025,
        "combined_end_to_end_latency_s": 0.025
      },
      "raw_vs_postprocessed_delta": { ... }
    }
    ```
  - **Safety:** Check overwrite flag cleanly (`overwrite=False` skips cleanly if `postprocessor_summary.json` and `<split>_metrics_summary.csv` already exist, preventing accidental overwrites unless `--overwrite` is passed). Never touch `<split>/results/` or `<split>/predictions/*.npz`.

---

### Phase 3: Hydra Configuration & Live Training/Eval Integration

#### Step 3.1: Add `configs/model/post_processor/` Config Group
Create modular YAML configs under `configs/model/post_processor/` matching the repository's Hydra style:
- `none.yaml`: `_target_: muse_toolbox.models.source_counting.postprocessors.IdentityPostProcessor`
- `causal_hmm.yaml`: `_target_: muse_toolbox.models.source_counting.postprocessors.MarkovPostProcessor` (`decoding_mode: forward_filter`, `transition_mode: sticky`, `stay_prob: 0.995`, `temperature: 1.0`, `prior_exponent: 0.0`, `allow_val_fit: false`)
- `causal_ema.yaml`: `TemporalSmoothingPostProcessor` (`mode: ema`, `causal: true`, `domain: probs`, `tau_ms: 150.0`)
- `boxcar_centered.yaml`: `TemporalSmoothingPostProcessor` (`mode: boxcar`, `causal: false`, `domain: probs`, `window_ms: 510.0`)
- `sticky_viterbi.yaml`: `MarkovPostProcessor` (`decoding_mode: viterbi`, `transition_mode: step_penalized`, `transition_penalty: 6.0`, `preserve_soft_scores_for_ap: true`)
- `fixed_lag_viterbi.yaml`: `MarkovPostProcessor` (`decoding_mode: fixed_lag_viterbi`, `transition_mode: step_penalized`, `transition_penalty: 6.0`, `lookahead_ms: 200.0`, `preserve_soft_scores_for_ap: true`)
- `causal_hysteresis.yaml`: `CausalHysteresisPostProcessor` (`min_dwell_ms: 100.0`, `min_prob_margin: 0.0`)
- `cascade_ema_hmm.yaml`: `CascadePostProcessor` with explicit `_target_` `steps:` list `[causal_ema, causal_hmm]`
- `cascade_boxcar_viterbi.yaml`: `CascadePostProcessor` with explicit `_target_` `steps:` list `[boxcar_centered, sticky_viterbi]`
- `README.md`: document both single-stage (`python scripts/main.py model/post_processor=causal_hmm`) and inline YAML cascade override usage.

#### Step 3.2: Wire into `configs/model/osc.yaml` and `OSCmodule`
- Update [`configs/model/osc.yaml`](../configs/model/osc.yaml):
  - Add `- post_processor: none` under `defaults:`.
  - Add `strict_postprocessor_causality: true` (overridable flag).
  - Note: [`configs/model/osc_fusion.yaml`](../configs/model/osc_fusion.yaml) inherits from `osc`, so dual-stream models inherit `post_processor: none` automatically!
- Update [`src/muse_toolbox/models/source_counting/osc.py`](../src/muse_toolbox/models/source_counting/osc.py):
  - Add `post_processor: BasePostProcessor | list[BasePostProcessor] | Any | None = None` and `strict_postprocessor_causality: bool = True` to `OSCmodule.__init__`.
  - Support `functools.partial` instantiation passing `transform=transform` cleanly if `post_processor` uses `transform` / `frame_shift_s`.
  - If a `list` is passed cleanly in YAML/Python, wrap automatically in `CascadePostProcessor(steps=...)`.
  - Normalize `None` -> `IdentityPostProcessor()`.
  - **Causality Guard:** If `self.source_count_estimator.causal` is `True` and `strict_postprocessor_causality` is `True` and `self.post_processor.is_enabled` and `not self.post_processor.is_causal`: raise a clear `ValueError` at initialization time explaining the exact causality violation and how to use `causal_hmm` / `causal_ema` (or set `strict_postprocessor_causality: false` for diagnostic comparison).

#### Step 3.3: Integrate with `SaveTestResultsCallback` (`src/muse_toolbox/callbacks/save_results.py`)
Extend `SaveTestResultsCallback`:
- At the end of **standalone post-fit validation** (`on_validation_epoch_end`, BEFORE resetting `self._val_frame_buffer`) and **testing** (`on_test_epoch_end`, right after `_flush_test_frame_buffers` / before clearing buffers):
  - Check `pp = getattr(model, "post_processor", None)`.
  - If `pp is not None and getattr(pp, "is_enabled", False)`:
    1. If on `val` and `getattr(pp, "needs_val_fit", False)` (e.g., empirical transition/prior fit), fit on `self._val_frame_buffer.iter_recordings()`.
    2. Call `evaluate_and_save_postprocessor(...)` in-memory over `self._val_frame_buffer.iter_recordings()` (for `val`) or `{ds_name: buf.iter_recordings() for ds_name, buf in self._test_frame_buffers.items()}` (for `test`).
    3. Persist outputs to `<run_dir>/<split>/postprocessed/<pp.resolved_tag>/`.
    4. Optionally log compact summary scalars to active WandB / Lightning logger under `{split}_pp/{pp.resolved_tag}/...` (keeping raw `val/*` and `test/*` metrics untouched!).
  - Crucially: Do **not** run during normal epoch-by-epoch `fit()` validation (where `self._is_standalone_validation(trainer)` is `False` and `FrameOutputBuffer` is inactive).

---

### Phase 4: Offline Post-Processing & Validation-Tuning Script (`scripts/run_postprocessing.py`)

Build a standalone, CPU-bounded CLI tool matching the UX and safety design of [`scripts/extract_eval_outputs.py`](../scripts/extract_eval_outputs.py):

#### Step 4.1: CLI Flags & Resource Safety
- Early `--cpu-threads` parsing before NumPy/PyTorch import (default `4`), setting `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `torch.set_num_threads(cpu_threads)`.
- Run discovery reusing `discover_completed_runs` logic (`--outputs-root`, `--task`, `--exp J3_cornell_ami_baselines`, `--run-dir`, `--run-glob`).
- `--list-status`: Read-only status table listing each of the 10 runs, whether `val_frame_outputs.npz` & `test_frame_outputs.npz` exist, whether the run is causal/non-causal, and all existing `postprocessed/<pp_tag>` folders!
- `--causal-only`: Automatically skips non-causal presets on causal runs (or restricts preset list to causal decoders only) to prevent invalid causal comparisons.

#### Step 4.2: Two Execution Modes
1. **Preset / Direct Config Evaluation (`--presets ...` or `--config-name ...`):**
   - Built-in verified presets matching [`agent_history/table.md`](./table.md) & causal baselines:
     - `causal_hmm_0995` (`stay_prob=0.995`)
     - `causal_ema_150` (`tau_ms=150.0`)
     - `cascade_causal_ema_hmm` (`EMA 150ms -> CausalHMM stay=0.995`)
     - `causal_hysteresis_100` (`min_dwell_ms=100.0`)
     - `boxcar_w310` & `boxcar_w510` (centered Boxcar `310 ms`, `510 ms`)
     - `sticky_viterbi_6` (`pen=6.0`)
     - `cascade_boxcar510_viterbi6` (`Centered Boxcar 510ms -> Sticky Viterbi pen=6.0`)
     - `fixed_lag_viterbi_200` (`lookahead_ms=200.0`, `pen=6.0`)
   - Can also compose custom cascades via `--hydra-pp` or YAML path.
   - Evaluates on `val_frame_outputs.npz` and `test_frame_outputs.npz`, writing `<run_dir>/{val,test}/postprocessed/<pp_tag>/...`.

2. **Validation-Tuned Sweep Mode (`--tune-on-val`):**
   - For each requested post-processor family (e.g., `causal_hmm`, `causal_ema`, `cascade_ema_hmm`, `boxcar_centered`, `sticky_viterbi`, `cascade_boxcar_viterbi`, `fixed_lag_viterbi`):
     - Iterates cleanly over a configurable validation grid on **`val_frame_outputs.npz` ONLY** (never touching `test` during selection!).
       - Example Causal HMM grid: `stay_prob in [0.95, 0.98, 0.99, 0.995, 0.998]`, `temperature in [0.7, 1.0, 1.5]`, `prior_exponent in [0.0, 0.25, 0.5]`.
       - Example Causal EMA grid: `tau_ms in [50, 100, 150, 250, 400]`, `domain in ["probs", "logits"]`.
       - Example Centered Boxcar grid: `window_ms in [110, 210, 310, 510, 710]`.
       - Example Sticky Viterbi grid: `transition_penalty in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]`, `temperature in [1.0]`, optional `proportional_step_cost in [False, True]`.
     - Computes exact-step validation metrics for every candidate and saves `val_tuning_grid.csv`.
     - Selects optimal hyperparameter tuple maximizing `--tune-objective` (default: `F1score_exact_overall`, with optional constraint `--max-delay-ms` or `--max-fp-gt` and tie-breaker on `F1score_overall` then `-MAE`).
     - Freezes the `val`-selected best config, persists `<run_dir>/val/postprocessed/<tuned_tag>/` and runs **exactly one** frozen test evaluation writing `<run_dir>/test/postprocessed/<tuned_tag>/`.

3. **Aggregated Benchmark Table Generator (`--summary-out`):**
   - Aggregates raw vs. all saved `postprocessed/<tag>` metrics across the selected runs into `outputs/analysis/postprocessing/<exp>_comparison.csv` and `.md` (mirroring the columns of [`agent_history/table.md`](./table.md) PLUS both direction-matched AND exact-step Event P/R/F1, `FP/GT`, and `mean ± std` delays!).

---

### Phase 5: Verification, Tests & Documentation Sync

#### Step 5.1: Automated Test Suite (`tests/test_postprocessors.py`)
1. **Strict Causality Proof (Future-Perturbation Invariance):** For `TemporalSmoothingPostProcessor(causal=True)`, `MarkovPostProcessor(decoding_mode="forward_filter")`, `CausalHysteresisPostProcessor`, and `CascadePostProcessor` combining causal stages: perturb frames `[t0 + 1 :]` arbitrarily (`+/- 50.0`), assert `soft_logits[:t0 + 1]`, `decision_logits[:t0 + 1]`, and `counts[:t0 + 1]` match bit-for-bit (`max_abs_diff == 0.0`).
2. **Bounded Lookahead Proof (`FixedLagViterbi` & `CenteredBoxcar`):** Perturb frames `[t0 + lookahead_frames + 1 :]`, assert emitted outputs up to `t0` have `0.0` delta.
3. **Chunk-Streaming vs. Full-Recording Equivalence:** Split a synthetic recording into uneven chunks `(17, 53, 19, 101)` and run `step()` chunk-by-chunk on causal filters; assert exact equivalence (`< 1e-6`) with `process_recording()`.
4. **Long-Sequence Log-Space Numerical Stability:** Run `CausalHMMFilter` and `StickyViterbi` on `120,000` random frames (`20 min` at 100 Hz); assert finite outputs, `softmax` row sums $= 1.0 \pm 10^{-5}$, zero NaNs/Infs.
5. **Cascade & `AveragePrecision` Preservation:** Verify `Cascade([CenteredBoxcar, StickyViterbi])` keeps `soft_logits` equal to Boxcar's smoothed log-posteriors while `decision_logits` matches Viterbi's discrete path, and standalone `StickyViterbi` keeps `soft_logits == raw_logits`.
6. **End-to-End Parity (Live Hydra Run vs. Offline `run_postprocessing.py`):** Run a tiny synthetic `OSCmodule` + `Trainer.validate` + `Trainer.test` with Hydra `model/post_processor=causal_hmm` and with `none` + offline `scripts/run_postprocessing.py`; assert raw `<split>/results/` is untouched/identical and `<split>/postprocessed/<tag>/results/` matches `< 1e-6` across every CSV (`metrics_summary.csv`, `events.csv`, `events_exact.csv`, `confusion_matrix.npy`).
7. **Causality Guard Test:** Confirm `OSCmodule(..., estimator=causal_est, post_processor=boxcar_centered, strict_postprocessor_causality=True)` raises `ValueError`.

#### Step 5.2: Update Documentation
- Update [`agent_history/PROJECT_OVERVIEW.md`](./PROJECT_OVERVIEW.md) once implementation & tests pass.
- After running post-processing on the 10 completed runs (`noncausal` + `causal`), integrate results cleanly into [`journal3.tex`](../documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex) Section VI-D / Section VIII.

---

## 4. Suggested Execution Order for the Next Session
1. Implement **Phase 1** (`src/muse_toolbox/models/source_counting/postprocessors/{__init__,base_postprocessor,smoothing,markov,hysteresis,cascade}.py`).
2. Implement **Phase 2** (`FrameOutputBuffer.iter_recordings` + `postprocessors/runner.py`).
3. Implement **Phase 3** (`configs/model/post_processor/*.yaml`, `osc.yaml`, `osc.py`, `save_results.py`).
4. Implement **Phase 4** (`scripts/run_postprocessing.py`) and **Phase 5.1** (`tests/test_postprocessors.py`), run the full test suite + regression tests (`test_frame_outputs.py`, `test_audit_refactorings.py`).
5. Present the exact dry-run / `--list-status` check and ready-to-run commands for the 10 completed runs in `J3_cornell_ami_baselines` (keeping `--cpu-threads 4` limits and tmux monitoring).
