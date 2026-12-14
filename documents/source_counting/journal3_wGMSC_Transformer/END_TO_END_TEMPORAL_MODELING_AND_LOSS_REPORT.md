# Strategic Analysis: End-to-End Differentiable HMM Heads, Event-Aware Losses, and Causal Recurrent Layers for Online Acoustic Source Counting

**Project:** `MuSE-Toolbox` (Journal 3: *Geometry-Agnostic and Geometry-Informed Online Sound Source Counting*)  
**Date:** 2026-12-11  
**Primary Codebase References:** [osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py), [base_model.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/base_model.py), [cross_entropy.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/losses/source_counting/cross_entropy.py), [transformer_estimator.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/estimators/transformer_estimator.py), [markov.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/postprocessors/markov.py), [journal3.tex](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex)

---

## 1. Executive Summary & Empirical Motivation

Our empirical evaluation of the ten Cornell et al. (2022) baseline configurations on $8$-channel circular AMI ($f_s = 16\,\mathrm{kHz}$, $25\,\mathrm{ms}$ Hann window, frame shift $\tau_{\mathrm{fs}} = 10\,\mathrm{ms}$, speaker count $K_t \in \{0, \dots, K_{\max}\}$ with $K_{\max} = 4$) revealed a sharp dichotomy between **frame-level acoustic discriminability** and **discrete event-tracking stability**:

1. Under strictly causal native-rate inference (`subsample=1`, total algorithmic framing latency $10.0\,\mathrm{ms}$), the $8$-channel `Early (P=4)` CSIPD + Log-Mel Transformer achieves strong threshold-free multi-speaker separability ($\mathrm{mAP} = 61.0\%$, $\mathrm{AP}_{\mathrm{OSD}} = 75.9\%$, frame accuracy $78.9\%$). Yet memoryless frame-wise decision making ($\widehat{K}_t = \operatorname{arg\,max}_k \widehat{p}_{k,t}$) produces catastrophic boundary chattering: an exact-step false-positive-to-ground-truth ratio of $\mathrm{FP}/\mathrm{GT} = 3.94\times$ ($2.82\times\text{--}9.59\times$ across all five strictly causal models) and an exact-step event $\mathrm{F1}$ of only $22.7\%$.
2. Applying post-hoc prior-adjusted strictly causal HMM forward filtering (`C-HMM`: $p_{\mathrm{stay}} = 0.998, T_{\mathrm{pp}} = 1.3, \gamma_{\pi} = 0.25$, $0\,\mathrm{ms}$ added look-ahead) collapses $\mathrm{FP}/\mathrm{GT}$ from $3.94\times$ down to $0.58\times$, more than doubles exact-step event $\mathrm{F1}$ ($22.7\% \to 51.0\%$, direction-matched $\mathrm{F1}$ $28.9\% \to 59.5\%$), and lifts balanced accuracy from $50.4\%$ to $54.4\%$. However, post-hoc stationary filtering introduces two structural compromises:
   - **Transition Inertia Delay:** Mean absolute exact-step detection delay rises by $+85\,\mathrm{ms}$ ($264\,\mathrm{ms} \to 349\,\mathrm{ms}$) because a time-invariant transition penalty applies the same resistance to switching even when acoustic onset/offset evidence is unambiguous.
   - **Soft-Score Lag:** Continuous filtered posteriors $\alpha_{k,t}$ slightly lag rapid acoustic transitions at intermediate frames, reducing threshold-free $\mathrm{mAP}$ by $-1.4\text{ pp}$ ($61.0\% \to 59.6\%$) unless raw logits $\boldsymbol{\ell}_t$ are preserved in a separate stream.

> [!IMPORTANT]
> **Core Strategic Thesis:** Boundary chattering arises from **two separable failures**: (a) **loss-level time-permutation invariance** in standard frame-wise Cross-Entropy, which makes a rapidly oscillating boundary incur virtually the same loss as a stable flat posterior, and (b) **architectural absence of an explicit state-persistence / switching cost** inside a causal self-attention Transformer operating without temporal recurrence or Markov inference. Fixing only one of the two leaves substantial headroom unrealized.

Evaluating the four proposed research directions—and introducing a unifying fifth synthesis—leads to four concrete verdicts:

- **Dimension 1 (Differentiable Causal HMM Head in Training):** Mathematically exact and fast via an $O(\log T)$ parallel associative log-matrix scan, **provided** it is paired with **Dual Supervision** ($\mathcal{L}_{\mathrm{raw}} + \mathcal{L}_{\alpha}$). Training *only* through filtered $\log \boldsymbol{\alpha}_t$ creates severe "lazy interior / hyper-spiky boundary" logits that destroy raw `mAP`.
- **Dimension 2 (Backprop-Learned $p_{\mathrm{stay}} / \mathbf{A}, T_{\mathrm{pp}}, \gamma_{\pi}$):** **Do not train $T_{\mathrm{pp}}$ or $\gamma_{\pi}$ inside `AdamW` alongside a linear head**—they are affine-non-identifiable with $(\mathbf{W}_{\mathrm{out}}, \mathbf{b}_{\mathrm{out}})$ and fight proper-scoring-rule pressure toward the $66.4\%$ majority class $K_t = 1$. Instead, move class rebalancing into a **Logit-Adjusted Training Loss** (`tau_pi > 0`), freeze $T_{\mathrm{pp}} = 1$, and either fix $p_{\mathrm{stay}}$ during training or learn a structured/gated transition head while retaining post-hoc `val_frame_outputs.npz` calibration for the non-differentiable `TolerantEventF1` metric.
- **Dimension 3 (Event-, Transition-, and Ordinal-Aware Loss Terms):** **Highest return on investment at zero inference/parameter/latency cost.** Replacing time-blind CE with Logit-Adjusted CE + Cumulative Ordinal BCE + One-Sided Causal-Collar Stay/Flux regularization directly penalizes boundary hovering without punishing genuine causal onset latency. Crucially, `BaseLitModel._flatten_and_mask` currently destroys chunk boundaries before calling `self.criterion.compute_loss`; temporal losses **must** accept unflattened `(B, T, C)` tensors with explicit `valid_frames` masking.
- **Dimension 4 (2–3 Unidirectional LSTM Layers at Output):** Stacking `2–3` bare LSTMs at native $10\,\mathrm{ms}$ rate ($T = 700$) incurs a large throughput/parameter penalty ($\sim +3.55\,\mathrm{M}$ parameters, $2100$ sequential steps) while *still* chattering under pure CE when $K=1$ vs. $K=2$ posteriors hover near $0.5$. If recurrence is evaluated, use **at most 1 Pre-LN Residual Causal GRU layer** after channel pooling, paired with temporal stay/smoothness supervision.
- **Dimension 5 (Unifying Proposal — Context-Gated Differentiable Neural HMM):** Predicting a lightweight causal transition reset gate $g_t \in (0, 1)$ from $(\mathbf{h}_t, \Delta\mathbf{h}_t, \Delta\boldsymbol{\ell}_t)$ modulates $p_{\mathrm{stay}, t}$ dynamically between $0.999$ (stationary speech) and $0.50$ (acoustic onset/offset). This combines the discrete switching physics of HMMs with the adaptive reset gating of LSTMs in $<1{,}000$ extra parameters and $O(\log T)$ GPU parallel depth.

---

## 2. Dimension 1: Integrating the Differentiable Causal HMM Forward Filter into DNN Training

### 2.1 Exact Log-Space Forward Recursion and Gradient Structure

Let $\boldsymbol{\ell}_t \in \mathbb{R}^{K_{\max}+1}$ denote the raw unnormalized logits emitted by the causal neural estimator at STFT time frame $t \in \{1, \dots, T\}$. Exactly mirroring our Numba implementation in [markov.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/postprocessors/markov.py), the HMM defines normalized log-emissions $\log e_{k,t}$ and strictly causal normalized forward log-beliefs $\log \alpha_{k,t} = \log p(K_t = k \mid \mathbf{y}_{1:t})$ via:

$$
\log e_{k,t} = \frac{\ell_{k,t}}{T_{\mathrm{pp}}} - \operatorname{LSE}_{j=0}^{K_{\max}}\!\left(\frac{\ell_{j,t}}{T_{\mathrm{pp}}}\right) - \gamma_{\pi}\log\hat{\pi}_k - Z_t, \qquad Z_t = \operatorname{LSE}_{i=0}^{K_{\max}}\!\left(\frac{\ell_{i,t}}{T_{\mathrm{pp}}} - \operatorname{LSE}_{j=0}^{K_{\max}}\!\left(\frac{\ell_{j,t}}{T_{\mathrm{pp}}}\right) - \gamma_{\pi}\log\hat{\pi}_i\right),
$$

$$
\log \alpha_{k,1} = \log e_{k,1}, \qquad \log \alpha_{k,t} = \log e_{k,t} + \operatorname{LSE}_{j=0}^{K_{\max}}\!\left(\log \alpha_{j,t-1} + \log A_{j,k}\right) - Z_{\alpha,t} \quad (t \ge 2),
$$

where $\operatorname{LSE}_{j}(\cdot) = \log \sum_j \exp(\cdot)$ is the log-sum-exp operator, $\mathbf{A} \in (0,1]^{(K_{\max}+1)\times(K_{\max}+1)}$ is the row-stochastic Markov transition matrix ($\sum_{k=0}^{K_{\max}} A_{j,k} = 1$), and $Z_{\alpha,t}$ ensures $\sum_{k=0}^{K_{\max}} \alpha_{k,t} = 1$. In our sticky baseline, $A_{j,j} = p_{\mathrm{stay}}$ and $A_{j,k} = (1 - p_{\mathrm{stay}}) / K_{\max}$ for $k \neq j$.

Because $\operatorname{LSE}$ is $C^\infty$-smooth with bounded Lipschitz gradient $1$, `nn.NLLLoss` can be applied directly to $\log \boldsymbol{\alpha}_t$:

$$
\mathcal{L}_{\mathrm{NLL}}^{(\alpha)} = -\frac{1}{T}\sum_{t=1}^{T} \log \alpha_{K_t, t}.
$$

Its exact backward Jacobian through the recursive prior prediction term $\psi_{k,t} = \operatorname{LSE}_j(\log \alpha_{j,t-1} + \log A_{j,k})$ is given by the backward transition responsibility matrix:

$$
\frac{\partial \psi_{k,t}}{\partial \log \alpha_{i,t-1}} = \frac{\alpha_{i,t-1} A_{i,k}}{\sum_{j=0}^{K_{\max}} \alpha_{j,t-1} A_{j,k}} = p(K_{t-1} = i \mid K_t = k, \mathbf{y}_{1:t-1}).
$$

Notice a crucial property: the gradient from future error signals at frames $\tau \ge t$ flows backward through time $\tau \to t$ **proportional to state compatibility** $\alpha_{i,t-1} A_{i,k}$, meaning PyTorch autograd through the log-space forward filter naturally executes a differentiable forward-backward credit assignment across time without ever touching discrete non-differentiable `argmax` or Viterbi backpointers.

### 2.2 Causal Marginal Filtering Loss vs. Linear-Chain Sequence CRF

A natural comparison is between **causal marginal filtering NLL** ($\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$) and a **global linear-chain CRF sequence loss**:

$$
\mathcal{L}_{\mathrm{CRF}} = -\frac{1}{T}\left[ \sum_{t=1}^{T}\ell_{K_t, t} + \sum_{t=2}^{T}\log A_{K_{t-1}, K_t} - \log Z(\boldsymbol{\ell}_{1:T}, \mathbf{A}) \right].
$$

For **strictly causal online inference**, $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ is theoretically better aligned than $\mathcal{L}_{\mathrm{CRF}}$:
- $\mathcal{L}_{\mathrm{CRF}}$ maximizes the joint path probability $p(K_{1:T} \mid \mathbf{y}_{1:T})$, whose optimal inference rule is **full-recording Viterbi** (requiring future observations $\mathbf{y}_{t+1:T}$). Its partition function gradient marginalizes over bidirectional future-dependent posteriors $p(K_t \mid \mathbf{y}_{1:T})$.
- $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ minimizes the expected KL divergence $\frac{1}{T}\sum_{t=1}^T \mathrm{KL}\big(p_{\mathrm{data}}(K_t \mid \mathbf{y}_{1:t}) \,\|\, \alpha_t\big)$, whose optimal Bayes decision under $0\text{--}1$ frame error is $\widetilde{K}_t = \operatorname{arg\,max}_k \log \alpha_{k,t}$ using **strictly causal evidence $\mathbf{y}_{1:t}$ only**.

### 2.3 Critical Pathology: "Lazy Interior / Hyper-Spiky Boundary" Compensation

> [!WARNING]
> **Do NOT train the DNN using $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ alone.** Passing gradients *exclusively* through a sticky forward filter induces degenerate emission calibration and harms threshold-free `mAP` and `AP_OSD`.

To see why, insert the empirical AMI optimum $p_{\mathrm{stay}} = 0.998$ ($K_{\max} = 4$) into $\log A_{j,k}$:
- Diagonal self-transition log-probability: $\log A_{j,j} = \log(0.998) \approx -0.0020\text{ nats}$.
- Off-diagonal transition log-probability: $\log A_{j,k\neq j} = \log(0.002 / 4) = \log(0.0005) \approx -7.6009\text{ nats}$.

This $7.60$-nat barrier produces two asymmetric pathologies on the raw emission head $\boldsymbol{\ell}_t$:

1. **Lazy Interior Vanishing Gradients:** Inside any steady conversational segment where $\alpha_{K_t, t-1} \approx 0.999$, even **completely uninformative flat emissions** ($\boldsymbol{\ell}_t = \mathbf{0} \implies e_{k,t} = 0.2$) satisfy $\alpha_{K_t, t} \approx \frac{0.2 \cdot 0.998}{0.2 \cdot 0.998 + 4 \cdot 0.2 \cdot 0.0005} = 0.9980$, so $-\log \alpha_{K_t, t} \approx 0.002$ and $\nabla_{\boldsymbol{\ell}_t} \mathcal{L}_{\mathrm{NLL}}^{(\alpha)} \approx \mathbf{0}$! The backbone learns to emit confident acoustic scores mainly around onset/offset frames and relaxes inside steady segments, degrading threshold-free ranking (`mAP`, `AP_OSD`, and raw `Accuracy`).
2. **Hyper-Spiky Transition Over-Confidence:** At an actual ground-truth speaker-count change $K_{t-1} \to K_t$ at frame $t_e$, the emission log-likelihood ratio $\log e_{K_t, t_e} - \log e_{K_{t-1}, t_e}$ must exceed $+7.60\text{ nats}$ to flip $\alpha_{t_e}$ in a single frame. Training solely against $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ therefore incentivizes raw logits with extreme magnitudes at uncertain acoustic frames, hurting raw calibration.

**Principled Solution — Dual Raw + Filtered Supervision:**

$$
\mathcal{L}_{\mathrm{dual}} = \lambda_{\mathrm{raw}}\,\mathcal{L}_{\mathrm{CE}}^{\mathrm{raw}}(\boldsymbol{\ell}_{1:T}, K_{1:T}) + \lambda_{\alpha}\,\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}(\log \boldsymbol{\alpha}_{1:T}, K_{1:T}), \qquad \lambda_{\mathrm{raw}}, \lambda_{\alpha} > 0 \;\; (\text{e.g., } 0.5, 0.5).
$$

Here $\mathcal{L}_{\mathrm{CE}}^{\mathrm{raw}}$ anchors well-calibrated frame-level acoustic posteriors $\widehat{\mathbf{p}}_t$ everywhere (`mAP`, `AP_OSD` preserved or improved), while $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ backpropagates **sequence-level filtering pressure**: isolated spurious acoustic spikes in steady regions are penalized because they pull $\log \boldsymbol{\alpha}_{t:t+\Delta}$ away from $K_t$ for multiple subsequent frames, and genuine multi-speaker onsets receive amplified gradient signal to overcome transition inertia cleanly.

### 2.4 Computational Efficiency: $O(\log T)$ Parallel Associative Scan in Log-Space

At native $10\,\mathrm{ms}$ resolution, a $7.0\,\mathrm{s}$ causal training chunk has $T = 700$ frames. A naive Python `for t in range(700):` forward filter inside the training loop creates $700$ sequential autograd graph nodes per batch, drastically slowing GPU throughput and inflating activation memory.

Notice, however, that the unnormalized causal forward update $\tilde{\boldsymbol{\alpha}}_t = \mathbf{e}_t \odot (\mathbf{A}^{\mathrm{T}} \tilde{\boldsymbol{\alpha}}_{t-1})$ is a **linear matrix-vector recursion** $\tilde{\boldsymbol{\alpha}}_t = \mathbf{M}_t \tilde{\boldsymbol{\alpha}}_{t-1}$ with time-varying $(K_{\max}+1) \times (K_{\max}+1)$ matrix $[\mathbf{M}_t]_{k,j} = e_{k,t} A_{j,k}$. Matrix multiplication is **associative**! Converting $\mathbf{M}_t$ into the log semiring $(\oplus = \operatorname{LSE}, \otimes = +)$ defines $5 \times 5$ log-transition blocks:

$$
L^{(t)}_{k,j} = \log e_{k,t} + \log A_{j,k} \in \mathbb{R}^{B \times T \times 5 \times 5},
\qquad
\big(\mathbf{L}^{(b)} \otimes \mathbf{L}^{(a)}\big)_{k,i} = \operatorname{LSE}_{j=0}^{K_{\max}}\!\big(L^{(b)}_{k,j} + L^{(a)}_{j,i}\big).
$$

Applying a Blelloch / Hillis-Steele parallel prefix scan over $t = 2, \dots, T$ computes all cumulative prefix log-matrices $\mathbf{L}^{(t:2)} = \mathbf{L}^{(t)} \otimes \cdots \otimes \mathbf{L}^{(2)}$ in only $\lceil \log_2 T \rceil = 10$ vectorized GPU kernel launches on tensors of shape $(B, T/2^d, 5, 5)$ (renormalizing $\mathbf{L}^{(b:a)}$ by subtracting $\max_{k,j} L^{(b:a)}_{k,j}$ at every scan level to guarantee numerical stability without altering posterior ratios).

> [!TIP]
> **Mixed-Precision Guard (`bf16-mixed`):** Always cast $\boldsymbol{\ell}_t$ and $\log \mathbf{A}$ to `torch.float32` inside `torch.amp.autocast("cuda", enabled=False)` before running the log-matrix prefix scan. Under `bfloat16` ($7$-bit mantissa), repeated $\operatorname{LSE}$ normalization across $T = 700$ frames accumulates $\sim 10^{-2}$ drift in log-beliefs, whereas `float32` maintains machine-level precision at negligible cost on $5 \times 5$ matrices.

### 2.5 Alignment with Random Training Chunks and `causal_burnin` Evaluation

As documented in [osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py), strictly causal baselines train on random $7.0\,\mathrm{s}$ chunks ($T = 700$) and evaluate via `causal_burnin` sliding windows ($7.0\,\mathrm{s}$ window, $2.0\,\mathrm{s}$ overlap discarded, so emitted frames always carry at least $2.0\,\mathrm{s} = 200$ frames of causal acoustic and filter warmup). During random chunk training, frame $t = 1$ starts mid-conversation without prior state $\boldsymbol{\alpha}_0$. Initializing $\log \boldsymbol{\alpha}_1 = \log \mathbf{e}_1$ (uniform prior, matching [markov.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/postprocessors/markov.py)) and computing $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ over $t > T_{\mathrm{burn}}$ (with $T_{\mathrm{burn}} \approx 50$ frames $= 0.5\,\mathrm{s}$, still backpropagating gradients from $t > T_{\mathrm{burn}}$ into the emissions $\mathbf{e}_{1:T_{\mathrm{burn}}}$!) ensures the loss mirrors the steady-state `causal_burnin` regime at test time.

---

## 3. Dimension 2: Should HMM Parameters ($p_{\mathrm{stay}} / \mathbf{A}$, $T_{\mathrm{pp}}$, $\gamma_{\pi}$) Be Learned via Backpropagation?

### 3.1 Differentiable Parameterizations

In principle, every hyperparameter of `MarkovPostProcessor` can be made differentiable:
- **Scalar Sticky Persistence:** $p_{\mathrm{stay}} = \sigma(\eta_{\mathrm{stay}})$ (with $\eta_{\mathrm{stay}}$ initialized at $\operatorname{logit}(0.995) \approx 5.293$) or an explicit floor $p_{\mathrm{stay}} = p_{\min} + (1 - p_{\min})\sigma(\eta_{\mathrm{stay}})$.
- **Full or Step-Structured $5 \times 5$ Transition Matrix:** $\log A_{j,k} = \operatorname{log\_softmax}_k(\mathbf{W}_A)_{j,k}$, or an interpretable structured parameterization:
  $$[\mathbf{W}_A]_{j,j} = \eta_j^{(\mathrm{stay})}, \qquad [\mathbf{W}_A]_{j,k\neq j} = -\lambda_{\mathrm{act/deact}}\,|k - j| - \beta_{\mathrm{multi}}\,\mathbb{I}[|k - j| \ge 2],$$
  which captures class-dependent turn dwell times (e.g., $K=1$ persists longer than $K=4$) and suppresses unphysical multi-speaker jumps ($|\Delta K| \ge 2$).
- **Temperature & Prior Exponent:** $T_{\mathrm{pp}} = \exp(\eta_T)$ and unconstrained scalar $\gamma_{\pi} \in \mathbb{R}$ with fixed validation empirical prior $\hat{\pi}_k$.

### 3.2 Three Fundamental Theoretical Pitfalls of Joint Gradient Optimization

Despite clean differentiability, naively jointly learning $(p_{\mathrm{stay}}, T_{\mathrm{pp}}, \gamma_{\pi})$ with the DNN parameters $\theta$ via `AdamW` on frame-wise NLL fails for three mathematically distinct reasons:

1. **Pitfall A — Exact Affine Non-Identifiability of $(T_{\mathrm{pp}}, \gamma_{\pi})$ with the Classifier Head:**
   In `TransformerEstimator` and `FusionTransformerEstimator` ([transformer_estimator.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/estimators/transformer_estimator.py#L471)), the final projection is linear: $\boldsymbol{\ell}_t = \mathbf{W}_{\mathrm{out}}\mathbf{h}_t + \mathbf{b}_{\mathrm{out}}$. Substituting into $\log e_{k,t}$:
   $$\frac{\boldsymbol{\ell}_t}{T_{\mathrm{pp}}} - \gamma_{\pi}\log\hat{\boldsymbol{\pi}} = \left(\frac{\mathbf{W}_{\mathrm{out}}}{T_{\mathrm{pp}}}\right)\mathbf{h}_t + \left(\frac{\mathbf{b}_{\mathrm{out}}}{T_{\mathrm{pp}}} - \gamma_{\pi}\log\hat{\boldsymbol{\pi}}\right).$$
   Every scalar change in $T_{\mathrm{pp}}$ can be undone by rescaling $\mathbf{W}_{\mathrm{out}}$, and every shift in $\gamma_{\pi}$ can be canceled or mimicked by shifting $\mathbf{b}_{\mathrm{out}}$. Because `BaseLitModel.configure_optimizers()` ([base_model.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/base_model.py#L259)) applies L2 `weight_decay` to 2D+ matrices ($\mathbf{W}_{\mathrm{out}}$) and zero weight decay to 1D biases/scalars ($\mathbf{b}_{\mathrm{out}}, \eta_T, \eta_{\pi}$), optimizing $T_{\mathrm{pp}}$ jointly creates a weight-decay arbitrage loop: `AdamW` shrinks $\|\mathbf{W}_{\mathrm{out}}\| \to 0$ to avoid L2 decay while pushing $T_{\mathrm{pp}} \to 0$ (which receives zero weight decay) to keep the effective scale $\mathbf{W}_{\mathrm{out}} / T_{\mathrm{pp}}$ constant!

2. **Pitfall B — Proper-Scoring-Rule Conflict Against Rare-Class Prior Adjustment ($\gamma_{\pi}$):**
   AMI test/val class priors are heavily skewed ($K=0: 15.2\%$, $K=1: 66.4\%$, $K=2: 14.0\%$, $K=3: 3.6\%$, $K=4: 0.9\%$). Standard unweighted $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ is a **strictly proper scoring rule** whose unique global minimum in probability space is the true imbalanced class posterior $p(K_t \mid \mathbf{y}_{1:t})$. Subtracting $-\gamma_{\pi}\log\hat{\pi}_k$ intentionally shifts inference *away* from the accuracy-optimal prior toward balanced multi-speaker recall: as demonstrated in our Section VII-C results, $\gamma_{\pi} = 0.25$ *decreases* unweighted frame accuracy by $-0.5$ to $-1.5\text{ pp}$ while boosting Balanced Accuracy by $+3.4$ to $+3.9\text{ pp}$ and Exact Event $\mathrm{F1}$ by $+0.8$ to $+2.0\text{ pp}$. Consequently, minimizing unweighted frame NLL with respect to $\gamma_{\pi}$ **actively drives $\gamma_{\pi}$ back toward $0$** (or worse, negative!).

3. **Pitfall C — Correlated-Frame Likelihood Tempering & Frame-NLL vs. Event-F1 Objective Mismatch on $p_{\mathrm{stay}}$:**
   Classical HMM filtering assumes conditionally independent frame emissions $p(\mathbf{y}_{1:T} \mid K_{1:T}) = \prod_{t=1}^T p(\mathbf{y}_t \mid K_t)$. At $\tau_{\mathrm{fs}} = 10\,\mathrm{ms}$ with $25\,\mathrm{ms}$ Hann windows, $7$-frame `CatPoolNorm` context, and $4$ Transformer self-attention layers, adjacent frame logits $\boldsymbol{\ell}_t, \boldsymbol{\ell}_{t-1}$ are strongly correlated. Multiplying $N$ correlated likelihood ratios over-counts acoustic evidence, which is precisely why our validation `TolerantEventF1` sweep consistently selected likelihood tempering $T_{\mathrm{pp}} = 1.3 > 1$ and extreme stickiness $p_{\mathrm{stay}} = 0.998$ ($5.0\,\mathrm{s}$ nominal dwell—longer than AMI's physical conversational turn duration!). Furthermore:
   - AMI's `170%` training augmentation synthesizes `7.0 s` dynamic overlaps (`+70%` chunks with $2\text{--}4$ active speakers) whose class priors and turn-duration transition rates differ significantly from natural `val`/`test` AMI meetings.
   - Under frame-wise NLL, any $150\,\mathrm{ms}$ ($15$-frame) causal confirmation lag after an onset incurs $15 \times (-\log 0.0005)$ NLL penalty, pushing gradient-optimized $p_{\mathrm{stay}}$ **downward** toward shorter dwell times that maximize frame accuracy rather than minimizing exact-step chattering ($\mathrm{FP}/\mathrm{GT}$).

### 3.3 Concrete Verdict on Trainable HMM Parameters

| Parameter | Train via Backprop? | Principled Design Choice |
| :--- | :---: | :--- |
| **$T_{\mathrm{pp}}$ (Emission Temperature)** | **No** (Fix $T_{\mathrm{pp}} = 1.0$) | Eliminates exact weight-decay arbitrage with $\mathbf{W}_{\mathrm{out}}$. If post-hoc tempering is needed for `TolerantEventF1`, tune $T_{\mathrm{pp}}$ strictly on `val_frame_outputs.npz`. |
| **$\gamma_{\pi}$ (Prior Exponent)** | **No** (Move into Loss) | Embed rare-class rebalancing natively via **Logit-Adjusted CE** ($\boldsymbol{\ell}_t + \tau_{\pi}\log\hat{\boldsymbol{\pi}}$ *during training only*; raw $\boldsymbol{\ell}_t$ at inference), aligning gradients with Balanced Accuracy! |
| **$p_{\mathrm{stay}} / \mathbf{A}$ (Static Transition)** | **Fix or Zero-Decay Low-LR** | Better kept fixed ($p_{\mathrm{stay}} \in [0.99, 0.995]$) during end-to-end training—or replaced by a **context-gated** $\mathbf{A}^{(t)}$ (Section 6)—then optionally fine-tuned post-hoc on `val` for exact Event-F1 alignment. |

---

## 4. Dimension 3: Event-, Transition-, and Ordinal-Aware Loss Functions

### 4.1 Why Cross-Entropy Is Blind to Temporal Chattering

Frame-wise Cross-Entropy $\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{1:T}, K_{1:T}) = \frac{1}{T}\sum_{t=1}^T \operatorname{CE}(\boldsymbol{\ell}_t, K_t)$ is **strictly invariant under any simultaneous temporal permutation $\pi$** of the predictions and targets:

$$
\mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{\pi(1:T)}, K_{\pi(1:T)}) = \mathcal{L}_{\mathrm{CE}}(\boldsymbol{\ell}_{1:T}, K_{1:T}).
$$

Consider a $1.0\,\mathrm{s}$ ($T = 100$ frames) stationary segment with $K_t = 1$:
- **Stable predictor:** $\widehat{p}_{1,t} = 0.52$ on every frame $\implies 0$ predicted transitions, $0$ false-positive events, $\mathcal{L}_{\mathrm{CE}} = -\log(0.52) = 0.6539$.
- **Chattering predictor:** $\widehat{p}_{1,t} = 0.56$ on even frames and $\widehat{p}_{1,t} = 0.48$ ($\widehat{p}_{2,t} = 0.52$) on odd frames $\implies$ **$99$ false-positive transition events per second** ($\mathrm{FP}/\mathrm{GT} \to \infty$), yet $\mathcal{L}_{\mathrm{CE}} = -\frac{1}{2}\big(\log(0.56) + \log(0.48)\big) = 0.6568$—a mere $+0.44\%$ loss difference!

Pure CE therefore leaves the Transformer with virtually zero gradient penalty against $100\,\mathrm{Hz}$ posterior oscillations near adjacent-class decision boundaries. Below are **four mathematically grounded, mutually complementary loss terms** designed specifically for online acoustic source counting.

### 4.2 Mathematical Formulation of Temporal, Event, and Ordinal Losses

#### (1) One-Sided Causal-Collar Truncated Log-Probability Smoothness ($\mathcal{L}_{\mathrm{smooth}}$)

To suppress high-frequency posterior ripple without blurring legitimate speaker onsets/offsets, define the **one-sided causal stationarity mask** with onset collar $\Delta_{\mathrm{on}} \in \mathbb{N}_0$ (e.g., $\Delta_{\mathrm{on}} = 20\text{--}25$ frames $= 200\text{--}250\,\mathrm{ms}$ for strictly causal systems; symmetric $[t - \Delta_c, t + \Delta_c]$ for non-causal systems):

$$
m_t^{\mathrm{causal}} = \mathbb{I}\!\left[\, K_\tau = K_t \quad \forall \tau \in \big\{\max(1, t - \Delta_{\mathrm{on}}),\, \dots,\, t\big\} \,\right] \cdot \mathbb{I}[t \ge 2].
$$

We then penalize frame-to-frame log-posterior variations strictly inside causal stationary plateaus ($m_t^{\mathrm{causal}} = 1$):

$$
\mathcal{L}_{\mathrm{smooth}} = \frac{1}{\sum_{t=2}^T m_t^{\mathrm{causal}} + \varepsilon} \sum_{t=2}^{T} m_t^{\mathrm{causal}} \cdot \frac{1}{K_{\max}+1}\sum_{k=0}^{K_{\max}} \min\!\Big(\big|\log\widehat{p}_{k,t} - \log\widehat{p}_{k,t-1}\big|,\, \tau_{\mathrm{trunc}}\Big)^2,
$$

where $\tau_{\mathrm{trunc}} \approx 1.0\text{--}2.0\text{ nats}$ prevents extreme outliers from dominating gradients.

> [!NOTE]
> **Why the One-Sided Causal Collar $m_t^{\mathrm{causal}}$ Is Essential:** In causal AMI speech mixtures, ground-truth labels switch at the first sample of an utterance, whereas recognizable acoustic energy (harmonic formants or spatial IPD coherence) often emerges $50\text{--}200\,\mathrm{ms}$ *after* $t_e$. A naive unmasked smoothness loss $\sum_t \|\log \widehat{\mathbf{p}}_t - \log \widehat{\mathbf{p}}_{t-1}\|_2^2$ penalizes rapid causal convergence at $t_e + 10$ just as harshly as boundary flickering, inflating detection delay! Exempting $[t_e, t_e + \Delta_{\mathrm{on}}]$ isolates chattering inside stationary segments while preserving fast causal onset tracking.

#### (2) Stationary Stay-Commitment & Tolerance-Windowed Count-Flux Losses ($\mathcal{L}_{\mathrm{stay}}, \mathcal{L}_{\mathrm{flux}}$)

Using frame posteriors $\widehat{p}_{k,t} = \operatorname{softmax}(\boldsymbol{\ell}_t)_k$, the exact **expected soft transition probability mass** between adjacent frames $t-1$ and $t$ under the marginal joint product decomposes cleanly into Stay, Activation, and Deactivation components:

$$
\widehat{q}_t^{\,\mathrm{stay}} = \sum_{k=0}^{K_{\max}} \widehat{p}_{k,t-1}\widehat{p}_{k,t}, \qquad
\widehat{q}_t^{\,\mathrm{act}} = \sum_{k=1}^{K_{\max}}\sum_{j=0}^{k-1} \widehat{p}_{j,t-1}\widehat{p}_{k,t}, \qquad
\widehat{q}_t^{\,\mathrm{deact}} = \sum_{k=0}^{K_{\max}-1}\sum_{j=k+1}^{K_{\max}} \widehat{p}_{j,t-1}\widehat{p}_{k,t}.
$$

Two targeted event-aware losses follow immediately from these quantities:

1. **Stationary Stay-Commitment Loss ($\mathcal{L}_{\mathrm{stay}}$):**
   $$\mathcal{L}_{\mathrm{stay}} = \frac{1}{\sum_{t=2}^T m_t^{\mathrm{causal}} + \varepsilon}\sum_{t=2}^{T} m_t^{\mathrm{causal}}\,\big(-\log(\widehat{q}_t^{\,\mathrm{stay}} + \varepsilon)\big).$$
   **Crucial Dual Mechanism:** Unlike L2 logit smoothing—which allows two consecutive frames to both hover uncertainly at $[0, 0.5, 0.5, 0, 0]$ with zero penalty ($\widehat{\mathbf{p}}_t = \widehat{\mathbf{p}}_{t-1}$)—on $[0, 0.5, 0.5, 0, 0]$ we have $\widehat{q}_t^{\,\mathrm{stay}} = 0.5^2 + 0.5^2 = 0.50 \implies -\log\widehat{q}_t^{\,\mathrm{stay}} = +0.693\text{ nats}$! Thus $\mathcal{L}_{\mathrm{stay}}$ **simultaneously forces temporal consistency AND repels posteriors from the ambiguous $50/50$ decision-boundary ridge** where chattering occurs.

2. **Tolerance-Windowed Signed Count-Flux Loss ($\mathcal{L}_{\mathrm{flux}}$):**
   Training frame-exact binary cross-entropy on the sparse transition impulse $\mathbb{I}[K_t \neq K_{t-1}]$ is brittle and counterproductive: positive impulses occupy $< 0.5\%$ of frames ($200:1$ imbalance), and a physically realistic causal onset detected $30\,\mathrm{ms}$ after $t_e$ incurs **double penalty** (a false negative at $t_e$ plus a false positive at $t_e+3$). Instead, let $\widehat{\mu}_t = \sum_{k=0}^{K_{\max}} k\,\widehat{p}_{k,t}$ be the soft expected speaker count, define the signed first differences $\Delta\widehat{\mu}_t = \widehat{\mu}_t - \widehat{\mu}_{t-1}$ and $\Delta K_t = K_t - K_{t-1}$, and convolve both with a causal/symmetric boxcar pooling kernel $h_W$ of width $W \in [15, 25]$ frames ($150\text{--}250\,\mathrm{ms}$, mirroring `TolerantEventF1` matching tolerance):
   $$\mathcal{L}_{\mathrm{flux}} = \frac{1}{T - 1}\sum_{t=2}^{T} \left|\, (h_W * \Delta\widehat{\mu})_t - (h_W * \Delta K)_t \,\right| + \lambda_{\mathrm{tv}}\,\max\!\left(0,\, \sum_{t=2}^T |\Delta\widehat{\mu}_t| - \sum_{t=2}^T |\Delta K_t|\right).$$
   The first term measures net signed step change inside a $W$-frame local tolerance window (equal to $\Delta K = \widehat{\mu}_{t} - \widehat{\mu}_{t-W}$ modulo boundary tapering), rewarding accurate step transitions anywhere within the tolerance window; the second hinge term directly penalizes excess total variation (flickering) beyond the true chunk transition count $\sum |\Delta K_t|$ without suppressing real transitions.

#### (3) Logit-Adjusted Cross-Entropy ($\mathcal{L}_{\mathrm{LA\text{-}CE}}$) for Native Multi-Speaker Balance

Inspired directly by our Section VII-C discovery that post-hoc prior exponent $\gamma_{\pi} = 0.25$ adds $+3.4\text{--}+3.9\text{ pp}$ Balanced Accuracy and $+0.8\text{--}+2.0\text{ pp}$ Exact Event $\mathrm{F1}$ (even on `val`), Menon et al.'s Bayes-optimal **Logit-Adjusted Cross-Entropy** embeds this rebalancing directly into representation learning:

$$
\mathcal{L}_{\mathrm{LA\text{-}CE}}(\boldsymbol{\ell}_t, K_t) = -\log\frac{\exp\!\big(\ell_{K_t, t} + \tau_{\pi}\log\hat{\pi}_{K_t}\big)}{\sum_{j=0}^{K_{\max}}\exp\!\big(\ell_{j,t} + \tau_{\pi}\log\hat{\pi}_j\big)}, \qquad \tau_{\pi} \in [0.20, 0.50],
$$

where $\hat{\pi}_k$ are the empirical training/validation class frequencies. Adding $+\tau_{\pi}\log\hat{\pi}_k$ during training forces the network logits $\boldsymbol{\ell}_t$ to approximate $\log p(K_t = k \mid \mathbf{y}_{1:t}) - \tau_{\pi}\log\hat{\pi}_k$ automatically—meaning raw $\boldsymbol{\ell}_t$ at inference time already carries the rare-class ($K \in \{2, 3, 4\}$) sensitivity benefit natively in its Transformer attention representations, rather than merely re-scaling the output layer post-hoc. Note that if $\mathcal{L}_{\mathrm{LA\text{-}CE}}$ is used during training, post-hoc $\gamma_{\pi}$ during validation HMM sweeps should include $\gamma_{\pi} = 0$ so the prior is not adjusted twice!

#### (4) Ordinal Cumulative Exceedance BCE ($\mathcal{L}_{\mathrm{ord}}$)

Because $K_t \in \{0, 1, 2, 3, 4\}$ is an ordered cardinality rather than an unordered category set, standard categorical CE treats predicting $\widehat{K}_t = 4$ when $K_t = 1$ identically to predicting $\widehat{K}_t = 2$. Forming the exact cumulative exceedance probabilities from $\widehat{\mathbf{p}}_t$:

$$
\widehat{P}_{k,t}^{\ge} = \sum_{j=k}^{K_{\max}} \widehat{p}_{j,t} \in (0, 1), \qquad \mathcal{L}_{\mathrm{ord}} = \frac{1}{K_{\max}}\sum_{k=1}^{K_{\max}} \operatorname{BCE}\!\big(\widehat{P}_{k,t}^{\ge},\; \mathbb{I}[K_t \ge k]\big)
$$

explicitly supervises **Voice Activity Detection** ($k = 1 \implies \mathrm{AP}_{\mathrm{VAD}}$), **Overlapped Speech Detection** ($k = 2 \implies \mathrm{AP}_{\mathrm{OSD}}$), and high-multiplicity $3+$ / $4$-speaker thresholds ($k = 3, 4$) simultaneously, naturally suppressing unphysical $|\Delta K| \ge 2$ threshold jumps.

### 4.3 Mandatory `MuSE-Toolbox` Codebase Bug Prevention (`_flatten_and_mask`)

> [!CAUTION]
> **Critical Implementation Trap in [base_model.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/base_model.py#L302-L358):** `BaseLitModel._flatten_and_mask()` applies `preds[mask]` to flatten valid frames across all batch items $b \in \{0, \dots, B-1\}$ into a single concatenated sequence of shape `(1, sum_b valid_frames[b], C)` *before* calling `self.criterion.compute_loss(valid_preds, loss_targets)`.  
> Any temporal loss ($\mathcal{L}_{\mathrm{smooth}}, \mathcal{L}_{\mathrm{stay}}, \mathcal{L}_{\mathrm{flux}}$) or differentiable HMM forward scan executed on `(1, sum_b T_b, C)` would **silently leak temporal state and finite differences across the discontinuity between batch item $b$ and batch item $b+1$**!  
> Therefore, `OSCmodule._common_step` / `BaseLitModel` must pass **unflattened `(B, T, C)` predictions, padded `(B, T)` targets, and `(B,)` `valid_frames` (or boolean mask `(B, T)`)** directly to sequence-aware criteria (`accepts_sequence_mask = True`), resetting any HMM state and masking `(t >= valid_frames[b]) | (t == 0)` independently per batch element.

---

## 5. Dimension 4: Adding 2–3 Causal Unidirectional LSTM Layers at the Estimator Output

### 5.1 Theoretical Strengths of Gated Recurrence Over Self-Attention Alone

In `TransformerEstimator` and `FusionTransformerEstimator`, causal self-attention computes each output via $\sum_{\tau \le t} \operatorname{attn}(\mathbf{q}_t, \mathbf{k}_\tau)\mathbf{v}_\tau$. Because self-attention contains no explicit multiplicative persistence link from $\mathbf{h}_{t-1}$ to $\mathbf{h}_t$, two adjacent queries $\mathbf{q}_{t-1}, \mathbf{q}_t$ can attend to slightly different sets of past frames and flip output preferences back and forth at $100\,\mathrm{Hz}$.

By contrast, a causal gated recurrent cell maintains an explicit Markovian state memory:

$$
\text{GRU:}\quad \mathbf{h}_t = (\mathbf{1} - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t,
\qquad
\text{LSTM:}\quad \mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t, \quad \mathbf{h}_t = \mathbf{o}_t \odot \tanh(\mathbf{c}_t).
$$

Comparing the GRU update directly against **Equation (3) in [journal3.tex](file:///data4/Henri/MuSE-Toolbox/documents/source_counting/journal3_wGMSC_Transformer/paper_draft_notes/journal3.tex)** reveals a deep theoretical connection: **a causal GRU is mathematically a non-linear, vector-valued, context-gated Causal EMA in latent embedding space**, where the forgetting factor $\mathbf{1} - \mathbf{z}_t(\mathbf{x}_t) \in (0, 1)^E$ adapts continuously per feature dimension and per time frame! In principle, this allows the model to lock its memory strongly during stationary speech ($\mathbf{z}_t \to \mathbf{0}$) while opening its input gate rapidly during genuine speaker transitions ($\mathbf{z}_t \to \mathbf{1}$)—potentially matching `C-HMM`'s chattering suppression *with lower onset detection delay*.

### 5.2 Four Practical & Theoretical Issues with `2–3` Stacked Unidirectional LSTMs

In practice, naively appending `2–3` unidirectional `nn.LSTM` layers to the end of the causal Transformer introduces four serious drawbacks:

1. **Issue 1 — Smooth Posteriors Still Chatter Under `argmax` When Trained with Pure CE:**
   Empirical evidence from frame-level DCASE Sound Event Detection (CRNNs) and EEND speaker diarization consistently shows that **an LSTM/GRU trained solely with frame-wise CE still produces boundary chattering** whenever posterior probabilities cross near $0.50$. Recurrence smooths noisy feature variance, **but does not encode a discrete state-switching penalty**: if true acoustic evidence for $K=1$ vs. $K=2$ fluctuates gently around $0.49 \leftrightarrow 0.51$, a smooth LSTM output trajectory still crosses the `argmax` boundary repeatedly unless combined with $\mathcal{L}_{\mathrm{stay}} / \mathcal{L}_{\mathrm{smooth}}$ or an HMM switching head.
2. **Issue 2 — Severe Throughput Bottleneck & Parameter Inflation at `subsample=1` ($T = 700$):**
   At native $10\,\mathrm{ms}$ frame rate ($T = 700$ frames per $7.0\,\mathrm{s}$ training chunk), $L = 3$ stacked `LSTM(384, 384)` layers execute $3 \times 700 = 2{,}100$ sequential cuDNN steps per batch (destroying parallel frame throughput across time during training) and add $3 \times 8 \times 384^2 \approx \mathbf{3.55\,\mathrm{M}}$ parameters ($+62\%$ over causal `LogMel`'s $5.77\,\mathrm{M}$). Moreover, placing un-wrapped recurrent layers directly after a Pre-LN Transformer disrupts residual gradient flow (`x = mha(LN(x)) + x`), slowing convergence unless wrapped in a Pre-LN residual block.
3. **Issue 3 — Infinite-Horizon State Drift vs. Existing `causal_burnin` Chunking:**
   `LSTM` layers trained on fixed $7.0\,\mathrm{s}$ ($700$-frame) chunks starting from $\mathbf{c}_0 = \mathbf{0}$ can suffer cell-state drift $\mathbf{c}_t$ when evaluated statefully over continuous $30$-minute ($180{,}000$-frame) AMI meetings if forget gates saturate near $1$. Note, however, that `OSCmodule` evaluates strictly causal models with `7.0 s` windows and `2.0 s` `causal_burnin` overlap trimming ([osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py#L473-L478)): resetting $(\mathbf{h}_0, \mathbf{c}_0) = \mathbf{0}$ per `7.0 s` window preserves exact `train = eval` horizon parity ($T = 700$) and keeps total algorithmic framing latency unchanged at $10.0\,\mathrm{ms}$.
4. **Issue 4 — Variable-$M$ Placement Invariant for Upcoming Architectures:**
   In the upcoming variable-$M$ interleaved `MultiChannelTransformerEstimator` (operating on unflattened `[B, C, E, T]` tensors across $M \in \{3, \dots, 8\}$ microphones), any recurrent temporal smoothing head **must be placed strictly *after* masked cross-channel pooling** on the pooled single-stream scene representation `[B, E, T]`. Running an LSTM before pooling would scale sequential bottleneck FLOPs linearly with $M$ while needlessly memorizing per-microphone channel artifacts rather than global active speaker state transitions.

### 5.3 Concrete Recommendation for Recurrent Heads

Do **not** stack `2–3` bare LSTM layers. If evaluating neural recurrence at all:
- Use **at most 1 Pre-LN Residual Causal GRU layer** placed after masked channel pooling (`[B, E, T] -> [B, E, T]`):
  $$\mathbf{h}^{\mathrm{out}}_{1:T} = \mathbf{h}_{1:T} + \mathbf{W}_{\mathrm{proj}}\,\operatorname{Dropout}\!\Big(\operatorname{GRU}_{\mathrm{causal}}\!\big(\operatorname{LN}(\mathbf{h}_{1:T})\big)\Big),$$
  initializing $\mathbf{W}_{\mathrm{proj}}$ near zero so training begins smoothly from the calibrated Transformer representation ($\sim 0.88\,\mathrm{M}$ parameters for $E=384$ vs. $3.55\,\mathrm{M}$ for 3 LSTMs, and $3\times$ fewer sequential steps).
- **Crucially, never run the GRU under plain CE alone:** always pair it with $\mathcal{L}_{\mathrm{stay}} + \mathcal{L}_{\mathrm{LA\text{-}CE}} + \mathcal{L}_{\mathrm{ord}}$ so the GRU update gate $\mathbf{z}_t$ explicitly learns to hold state across uncertain steady frames and reset cleanly at real acoustic events.

---

## 6. Dimension 5 (Unifying Synthesis): Context-Gated Differentiable Neural HMM Head

Comparing Dimensions 1, 2, and 4 exposes a clean, parameter-efficient synthesis that retains the exact mathematical strengths of Markov discrete state persistence **without** either `C-HMM`'s $+85\,\mathrm{ms}$ stationary confirmation lag or a `3.55 M` LSTM bottleneck.

### 6.1 Mathematical Formulation of the Switching Markov Head

From the channel-pooled causal Transformer hidden state $\mathbf{h}_t \in \mathbb{R}^{E \times 1}$, causal representation change $\Delta\mathbf{h}_t = \mathbf{h}_t - \mathbf{h}_{t-1}$, and causal raw logit flux $\Delta\boldsymbol{\ell}_t = \boldsymbol{\ell}_t - \boldsymbol{\ell}_{t-1}$ (with $\Delta\mathbf{h}_1 = \mathbf{0}, \Delta\boldsymbol{\ell}_1 = \mathbf{0}$), compute a single causal **boundary transition gate** $g_t \in (0, 1)$ (or two directional gates $g_t^{\mathrm{act}}, g_t^{\mathrm{deact}}$):

$$
g_t = \sigma\!\left(\mathbf{w}_g^{\mathrm{T}} \big[\operatorname{LN}(\mathbf{h}_t);\, \Delta\mathbf{h}_t;\, \Delta\boldsymbol{\ell}_t\big] + b_g\right) \in (0, 1),
$$

which dynamically interpolates the Markov self-transition probability between high stationary persistence $p_{\max}$ (e.g., $0.999$) and nimble onset switching $p_{\min}$ (e.g., $0.50$):

$$
p_{\mathrm{stay}, t} = p_{\min} + (p_{\max} - p_{\min})(1 - g_t),
\qquad
A_{j,j}^{(t)} = p_{\mathrm{stay}, t},
\qquad
A_{j,k}^{(t)} = \begin{cases}
\dfrac{1 - p_{\mathrm{stay}, t}}{|\mathcal{N}(j)|}, & |k - j| = 1, \\[4pt]
\varepsilon_{\mathrm{jump}}, & |k - j| \ge 2,
\end{cases}
$$

(optionally step-restricted / tridiagonal in $\mathbf{A}^{(t)}$ with tiny jump floor $\varepsilon_{\mathrm{jump}} = 10^{-4}$ so multi-speaker jumps $|\Delta K| \ge 2$ remain penalized), initializing bias $b_g = -4.0$ ($g_t \approx 0.018 \implies p_{\mathrm{stay}, t} \approx 0.990$) and bounding $[p_{\min}, p_{\max}] = [0.50, 0.999]$.

### 6.2 Why This Unifies Dimensions 1, 2, and 4 Simultaneously

1. **Zero Extra Computational Complexity Beyond Dimension 1:** Because our $O(\log T)$ parallel associative log-matrix scan (Section 2.4) already forms a distinct $(5 \times 5)$ log-transition block $\mathbf{L}^{(t)}_{k,j} = \log e_{k,t} + \log A^{(t)}_{j,k}$ at every frame $t$, making $\mathbf{A}^{(t)}$ time-varying adds **zero algorithmic depth**, $< 1{,}000$ trainable parameters (vs. $3.55\,\mathrm{M}$ for 3 LSTMs), and strictly $0\,\mathrm{ms}$ added look-ahead!
2. **Eliminating the Lag–Chattering Trade-Off:** During stationary segments ($\Delta\mathbf{h}_t \approx \mathbf{0}$, steady spatial/spectral coherence), $g_t \to 0$ drives $p_{\mathrm{stay},t} \to 0.999$, giving stronger chattering suppression than static `C-HMM`. At genuine acoustic onsets/offsets (especially when fed directional activation and deactivation coherence from bidirectional `wGMSC`!), $\Delta\mathbf{h}_t$ spikes, opening $g_t \to 1$ ($p_{\mathrm{stay},t} \to 0.50$) and allowing $\log \boldsymbol{\alpha}_t$ to jump within $10\text{--}30\,\mathrm{ms}$ instead of waiting $100\text{--}200\,\mathrm{ms}$ for stationary belief accumulation!
3. **Bounded Persistence Eliminates Collapse:** Clamping $p_{\mathrm{stay}, t} \in [0.50, 0.999]$ prevents the transition matrix from collapsing to either identity ($p_{\mathrm{stay}}=1$) or memoryless noise, while pairing with Dual Supervision ($\mathcal{L}_{\mathrm{dual}}$) plus a tiny sparsity penalty $+\lambda_g \frac{1}{T}\sum_t g_t$ ($\lambda_g \approx 10^{-3}$) keeps the gate quiet except at true acoustic change points.

---

## 7. Architecture Blueprint & Cross-Dimension Interaction Analysis

### 7.1 Unified Decoupled Architecture

```mermaid
flowchart LR
    Pool["Channel-Pooled Causal Transformer [B, E, T]"] --> Head["Calibrated Emission Head (logits l_t)"]
    Head --> RawAP["Raw Stream -> AP Metrics (mAP, AP_OSD)"]
    Head --> LossRaw["Raw Supervision: L_LA-CE + L_ord + L_stay + L_flux"]
    Pool -.-> Gate["Optional Boundary Gate g_t (from h_t, dh_t, dl_t)"]
    Gate -.-> Scan["O(log T) Diff. Causal HMM Scan (log alpha_t)"]
    Head --> Scan
    Scan --> LossHMM["Filtered Supervision: L_NLL(log alpha_t)"]
    Scan --> CountOut["Online Discrete Output K_tilde_t = argmax(log alpha_t)"]
    Pool -.-> GRU["Alt. Branch: 1-Layer Pre-LN Residual Causal GRU"]
```

Notice the strict **dual-stream separation**: threshold-free soft-score evaluation (`mAP`, `AP_OSD`) can always query the calibrated emission head $\boldsymbol{\ell}_t$, while discrete frame/event decisions ($\widetilde{K}_t$) consume the stabilized temporal head ($\log \boldsymbol{\alpha}_t$)—avoiding any soft-score lag trade-off.

### 7.2 Multi-Dimension Interaction Matrix

| Combination | Interaction Type | Mechanistic Diagnosis & Expected Outcome |
| :--- | :--- | :--- |
| **Diff. Static HMM + Filtered $\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$ Only** | **Conflicting** | Triggers lazy-interior vanishing gradients inside plateaus and hyper-spiky emission logits at transitions; degrades raw `mAP` and `AP_OSD`. |
| **Diff. Static or Gated HMM + Dual Loss ($\mathcal{L}_{\mathrm{raw}} + \mathcal{L}_{\alpha}$)** | **Strongly Synergistic** | Preserves well-calibrated raw acoustic posteriors (`mAP`) while training the backbone to suppress transient chattering spikes and sharpen real transitions. |
| **Trainable $(T_{\mathrm{pp}}, \gamma_{\pi})$ + Unweighted Frame CE** | **Conflicting** | Exact affine non-identifiability with $(\mathbf{W}_{\mathrm{out}}, \mathbf{b}_{\mathrm{out}})$ creates weight-decay arbitrage; unweighted CE pushes $\gamma_{\pi} \to 0$, erasing rare-class $K \in \{3, 4\}$ recall. |
| **Logit-Adjusted CE ($\tau_{\pi}$) + Ordinal BCE + Causal-Collar $\mathcal{L}_{\mathrm{stay}}$** | **Strongly Synergistic (0 Cost)** | Pushes $50/50$ hovering posteriors to commit decisively without harming onset latency, boosts $K=3,4$ balanced recall and `AP_OSD`, at $0$ extra parameters or inference latency. |
| **2–3 Stacked LSTMs + Diff. HMM Head** | **Redundant & Over-Damped** | Stacks two slow temporal integrators in series; increases computational cost, induces $+150\text{--}250\,\mathrm{ms}$ lag, and absorbs short $K=3,4$ overlaps. |
| **1-Layer Residual GRU + Unmodified Frame CE** | **Incomplete** | Reduces frame-to-frame feature noise, but lacks a discrete switching penalty; posterior crossings near $0.50$ still trigger $\mathrm{FP}/\mathrm{GT} > 1.5\times$ without $\mathcal{L}_{\mathrm{stay}}$ or HMM filtering. |
| **End-to-End Temporal Head + Post-Hoc `val` Calibration** | **Complementary Check** | Running [run_postprocessing.py](file:///data4/Henri/MuSE-Toolbox/scripts/run_postprocessing.py) on `val/test` logits quantifies how much boundary stabilization was absorbed natively vs. remaining `TolerantEventF1` alignment gain. |

---

## 8. Strategic Recommendations & Phased Ablation Roadmap for Journal 3

In alignment with the coupled specification/implementation roadmap in [PROJECT_OVERVIEW.md](file:///data4/Henri/MuSE-Toolbox/agent_history/PROJECT_OVERVIEW.md), **do not entangle loss or output-head changes with the core multi-channel/geometry architecture ablation prematurely**. First finalize and benchmark the variable-$M$ interleaved causal `MultiChannelTransformerEstimator` (Steps 3–5 in `PROJECT_OVERVIEW.md`) under the baseline `CrossEntropy` + post-hoc `C-HMM` protocol so spatial-feature (`LogMel`, `CSIPD`, `PSC`, `GMSC`, `wGMSC`) and geometry-conditioning comparisons remain 100% fair against the Cornell baselines.

Once the interleaved architecture is established, execute a clean **3-Tier Post-Processing & Loss Integration Ablation** on AMI (`strictly causal`, `subsample=1`):

1. **Tier 1 — Zero-Inference-Cost `CompositeSourceCountingLoss` (Highest Priority / Immediate Gain):**
   Refactor sequence-loss dispatch in [base_model.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/base_model.py) / [osc.py](file:///data4/Henri/MuSE-Toolbox/src/muse_toolbox/models/source_counting/osc.py) to pass `(B, T, C)` tensors + `valid_frames` cleanly (never flat concatenated batches!), and benchmark:
   $$\mathcal{L}_{\mathrm{Tier1}} = \mathcal{L}_{\mathrm{LA\text{-}CE}}(\boldsymbol{\ell}_{1:T}, K_{1:T};\, \tau_{\pi}=0.25) + 0.2\,\mathcal{L}_{\mathrm{ord}}(\widehat{\mathbf{p}}_{1:T}, K_{1:T}) + 0.15\,\mathcal{L}_{\mathrm{stay}}(\widehat{\mathbf{p}}_{1:T};\, m^{\mathrm{causal}}, \Delta_{\mathrm{on}}=20) + 0.1\,\mathcal{L}_{\mathrm{flux}}(\widehat{\mu}_{1:T}, K_{1:T};\, W=20).$$
   - *Scientific question:* How far does temporal + ordinal + prior-adjusted training alone shrink raw $\mathrm{FP}/\mathrm{GT}$ ($3.94\times \to ?$), raise raw Exact Event $\mathrm{F1}$ ($22.7\% \to ?$), and reduce the delay of lightweight post-hoc `C-HMM` calibration?
   - *Key advantage:* **Zero extra model parameters, zero added GPU/CPU inference FLOPs, and guaranteed $10.0\,\mathrm{ms}$ strict causality.**

2. **Tier 2 — $O(\log T)$ Context-Gated Differentiable Causal Neural HMM Head (Primary Novel Sequence Head):**
   Attach the lightweight switching Markov head ($\mathbf{A}^{(t)}$ with scalar boundary gate $g_t$, $T_{\mathrm{pp}}=1.0$ fixed, $T_{\mathrm{burn}}=50$ frames, $p_{\mathrm{stay}, t} \in [0.50, 0.999]$) after channel pooling, supervised with Dual Loss ($\lambda_{\mathrm{raw}} = 0.5\,\mathcal{L}_{\mathrm{Tier1\text{-}base}} + \lambda_{\alpha} = 0.5\,\mathcal{L}_{\mathrm{NLL}}^{(\alpha)}$) alongside a static-$\mathbf{A}$ ablation ($p_{\mathrm{stay}} = 0.995$).
   - *Scientific question:* Does end-to-end context-gated Markov filtering achieve $\mathrm{FP}/\mathrm{GT} \le 0.5\times$ and Exact Event $\mathrm{F1} > 51\%$ **while cutting `C-HMM`'s $349\,\mathrm{ms}$ detection delay back toward $\le 270\,\mathrm{ms}$** and preserving raw `mAP`?

3. **Tier 3 — Targeted Recurrent Reference Comparison (`1-Layer Pre-LN Residual Causal GRU`):**
   Replace the proposed `2–3` bare LSTM stack with a single clean `1-Layer Pre-LN Residual Causal GRU` (`+0.88 M` params) trained under $\mathcal{L}_{\mathrm{Tier1}}$, directly benchmarking:
   `Baseline CE + Post-Hoc C-HMM` vs. `Tier-1 Loss Only (Raw & +C-HMM)` vs. `Tier-1 + 1-Layer Residual GRU` vs. `Context-Gated Differentiable Causal Neural HMM`.
   Compare every variant holistically across **$\mathrm{mAP}$, $\mathrm{AP}_{\mathrm{OSD}}$, Balanced Accuracy, Exact Event $\mathrm{F1}$, $\mathrm{FP}/\mathrm{GT}$, Exact $\overline{|\Delta t_e|}$, `GFLOP/s`, stitched CPU/GPU `RTF`, and `CausalityCheckCallback` ($10.0\,\mathrm{ms}$ latency verification)**.
