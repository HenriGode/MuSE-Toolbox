# Post-Processor Hydra Config Group

Temporal post-processors operate on stitched frame logits `(T, C)` during standalone
post-training `val`, `test`, and `predict` without altering training or `val/loss`
model selection.

## Available Presets

| Config | Causality | Look-Ahead | Soft `AP` Updated? | Description |
| :--- | :---: | :---: | :---: | :--- |
| `none` (default) | Causal | 0 ms | Yes (raw) | Disabled pass-through matching prior runs |
| `causal_hmm` | Causal | 0 ms | Yes | Strictly causal HMM Forward Filter (`stay_prob=0.995`) |
| `causal_ema` | Causal | 0 ms | Yes | Strictly causal trailing exponential window (`tau_ms=150`) |
| `causal_rect` | Causal | 0 ms | Yes | Strictly causal trailing rectangular moving average (`window_ms=300`) |
| `causal_hysteresis` | Causal | 0 ms | Preserved | Minimum-dwell online state confirmation (`100 ms`) |
| `cascade_ema_hmm` | Causal | 0 ms | Yes | Causal EMA (`150 ms`) -> Causal HMM Forward Filter |
| `fixed_lag_viterbi` | Bounded | 200 ms | Preserved | Fixed-lag Viterbi MAP decoding (`pen=6.0`) |
| `boxcar_centered` | Non-causal | 250 ms | Yes | Centered rectangular moving average (`window_ms=510`) |
| `sticky_viterbi` | Non-causal | Full rec. | Preserved | Global sticky Viterbi MAP decoding (`pen=6.0`) |
| `cascade_boxcar_viterbi` | Non-causal | Full rec. | Yes (stage 1) | Centered Boxcar (`510 ms`) -> Sticky Viterbi (`pen=6.0`) |

## Usage Examples

CLI override on any experiment:
```bash
python scripts/main.py model/post_processor=causal_hmm
python scripts/main.py model/post_processor=cascade_ema_hmm model.post_processor.steps.1.stay_prob=0.99
```

Experiment YAML override:
```yaml
defaults:
  - override /model/post_processor: causal_hmm

model:
  post_processor:
    stay_prob: 0.995
```
