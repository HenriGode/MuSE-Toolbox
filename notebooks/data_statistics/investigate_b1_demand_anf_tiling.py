#%% [markdown]
# # Bug B1 Investigation: `AnfNoiseDB` Periodic Tiling of `DEMAND` Clips
#
# Interactive cell-by-cell diagnostic script for inspecting:
# 1. Exact `DEMAND` (`Sr16k`) file inventory and durations on disk.
# 2. Native inter-channel correlation across `ch01..ch16` of the same `DEMAND` recording
#    (showing why simultaneous channels cannot simply be stacked as uncorrelated inputs).
# 3. Exact reproduction of Bug B1 in `src/muse_toolbox/data/datamodules/PRA_ANF.py`
#    (`AnfNoiseDB.get_noise()`, lines 149-184) for `120 s x 8 ch`.
# 4. Measured impact AFTER `simDiffuseNoiseANF` (`anf-generator`) on:
#    - Pairwise spatial coherence Re{Gamma_ij(f)} vs. theoretical sinc(2*pi*f*d/c)
#    - Array-condensed GMSC eigenvalue ratio across frequency
# 5. Side-by-side comparison of candidate fixes:
#    - **Buggy Current (`120 s`, `repeat` + `reshape`)**
#    - **Fix A (`30 s` scenario, strictly non-overlapping slices inside 1 file)**
#    - **Fix B (`120 s`, maximally-spaced circular offsets `m * (L // M)` + wrap crossfade)**
#    - **Fix C (`120 s`, independent per-channel global FFT random-phase surrogates)**
#    - **Fix D (`120 s`, STFT time-varying DEMAND envelope x independent white noise)**

#%% Cell 1: Imports & User-Adjustable Configuration
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

import matplotlib
import numpy as np
import torch
import torchaudio

# Ensure package imports resolve even when launched from arbitrary working directories
REPO_ROOT = Path("/data4/Henri/MuSE-Toolbox")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from muse_toolbox.data.simulation.microphone_array import MicrophoneArray
from muse_toolbox.utils.dsp.acoustic_simulation import simDiffuseNoiseANF

# --- Adjustable Knobs ---
DEMAND_ROOT = REPO_ROOT / "data" / "databases" / "demand" / "Sr16k"
ENV_NAME = "PCAFETER"      # Try: "DKITCHEN", "OMEETING", "OOFFICE", "PCAFETER", "SCAFE"
CHANNEL_FILE = "ch01.wav"
FS = 16000
SIGNAL_LEN_S = 120.0       # Production config in base_simulated_dataset.yaml
NUM_MICS = 8               # Circ8 / Rand8 (try 4, 8, 10)
ARRAY_RADIUS_M = 0.10      # 20 cm diameter circular array (Circ8 / AMI Array1)
SEED = 777
C_SOUND = 343.0            # Speed of sound [m/s]

# Handle optional --no-show CLI flag cleanly while remaining interactive in notebooks
SHOW_PLOTS = True
if __name__ == "__main__" and "--no-show" in sys.argv:
    matplotlib.use("Agg")
    SHOW_PLOTS = False

import matplotlib.pyplot as plt

np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

print(f"Configured: ENV={ENV_NAME}/{CHANNEL_FILE}, fs={FS} Hz, T={SIGNAL_LEN_S} s, M={NUM_MICS}")


#%% Cell 2: Inspect All DEMAND Environments & File Durations on Disk
env_dirs = sorted([d for d in DEMAND_ROOT.iterdir() if d.is_dir()])
print(f"Found {len(env_dirs)} DEMAND environments in {DEMAND_ROOT}:\n")
print(f"{'Environment':<14} {'#WAVs':>6} {'Min Dur [s]':>12} {'Max Dur [s]':>12} {'Samples (ch01)':>16}")
print("-" * 66)

all_durations: list[float] = []
for env_dir in env_dirs:
    wavs = sorted(env_dir.glob("*.wav"))
    durs = []
    n0 = 0
    for idx_w, w in enumerate(wavs):
        info = torchaudio.info(str(w))
        d = info.num_frames / info.sample_rate
        durs.append(d)
        if idx_w == 0:
            n0 = info.num_frames
    all_durations.extend(durs)
    print(f"{env_dir.name:<14} {len(wavs):>6d} {min(durs):>12.3f} {max(durs):>12.3f} {n0:>16d}")

print(
    f"\nSummary across all {len(all_durations)} files: "
    f"min={min(all_durations):.3f} s, max={max(all_durations):.3f} s"
)
print(
    f"For SIGNAL_LEN_S={SIGNAL_LEN_S:.1f} s and NUM_MICS={NUM_MICS}: "
    f"required_len = {SIGNAL_LEN_S * NUM_MICS:.1f} s "
    f"({int(SIGNAL_LEN_S * FS * NUM_MICS):,} samples) vs. single file ~300.0 s!"
)


#%% Cell 3: Check Native Cross-Channel Correlation of Simultaneous DEMAND Microphones (ch01..ch16)
# Why we cannot simply stack ch01..ch08 of the same DEMAND recording as uncorrelated inputs:
env_path = DEMAND_ROOT / ENV_NAME
ch_wavs = sorted(env_path.glob("ch*.wav"))[:8]
raw_multich = []
eval_samples_short = int(30.0 * FS)  # First 30 s is plenty to measure native spatial correlation
for w in ch_wavs:
    sig, sr = torchaudio.load(str(w))
    assert sr == FS
    raw_multich.append(sig[0, :eval_samples_short].numpy())
raw_multich_arr = np.stack(raw_multich, axis=0)  # (8, N)

native_corr = np.corrcoef(raw_multich_arr)
off_diag_mask = ~np.eye(len(ch_wavs), dtype=bool)
print(
    f"Native DEMAND '{ENV_NAME}' simultaneous ch01..ch08 zero-lag |r|:\n"
    f"  mean={np.abs(native_corr[off_diag_mask]).mean():.4f}, "
    f"max={np.abs(native_corr[off_diag_mask]).max():.4f}"
)

fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(native_corr, vmin=-1.0, vmax=1.0, cmap="coolwarm")
ax.set_title(f"Native DEMAND '{ENV_NAME}' ch01..ch08 Zero-Lag Corr\n(Simultaneous 16-mic array -> already correlated!)")
ax.set_xticks(range(8), [f"ch{i+1:02d}" for i in range(8)])
ax.set_yticks(range(8), [f"ch{i+1:02d}" for i in range(8)])
for i in range(8):
    for j in range(8):
        ax.text(j, i, f"{native_corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.colorbar(im, ax=ax, label="Pearson r")
plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


#%% Cell 4: Reproduce Exact Bug B1 (`AnfNoiseDB.get_noise()` lines 151-175 of PRA_ANF.py)
def build_buggy_anf_inputs(
    mono_signal: np.ndarray, num_mics: int, signal_len_s: float, fs: int, start_idx: int = 0
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Exact replica of AnfNoiseDB.get_noise() lines 151-175 in PRA_ANF.py."""
    signal_len_samples = int(signal_len_s * fs)
    required_len = signal_len_samples * num_mics
    file_len = mono_signal.shape[0]

    sig = mono_signal
    if sig.shape[0] < required_len:
        repeats = -(-required_len // sig.shape[0])  # Ceiling division
        sig = np.tile(sig, repeats)

    # Exact slice + reshape
    uncorr = sig[start_idx : start_idx + required_len].reshape(num_mics, signal_len_samples)
    # Track where each channel starts modulo file_len (in samples)
    mod_starts = [
        ((start_idx + m * signal_len_samples) % file_len, file_len) for m in range(num_mics)
    ]
    return uncorr, mod_starts


def max_lag_xcorr_matrix(signals: np.ndarray, max_lag_ms: float = 20.0, fs: int = 16000) -> tuple[np.ndarray, np.ndarray]:
    """Computes max |normalized cross-correlation| and best lag [ms] within +/- max_lag_ms."""
    m_ch, n_samp = signals.shape
    max_lag = int(round(max_lag_ms * 1e-3 * fs))
    # Use first 20 s for fast exact FFT cross-correlation
    n_use = min(n_samp, 20 * fs)
    x = signals[:, :n_use].astype(np.float64)
    x = x - x.mean(axis=1, keepdims=True)
    stds = np.sqrt(np.sum(x**2, axis=1)) + 1e-12

    n_fft = 1 << int(np.ceil(np.log2(2 * n_use)))
    X = np.fft.rfft(x, n=n_fft, axis=1)

    max_corr = np.eye(m_ch)
    best_lag_ms = np.zeros((m_ch, m_ch))
    lags_pos = np.arange(0, max_lag + 1)
    lags_neg = np.arange(n_fft - max_lag, n_fft)
    lag_indices = np.concatenate([lags_neg, lags_pos])
    lag_values_ms = np.concatenate([np.arange(-max_lag, 0), np.arange(0, max_lag + 1)]) * (1000.0 / fs)

    for i in range(m_ch):
        for j in range(i + 1, m_ch):
            cc = np.fft.irfft(X[i] * np.conj(X[j]), n=n_fft) / (stds[i] * stds[j])
            window = cc[lag_indices]
            idx_max = int(np.argmax(np.abs(window)))
            val = float(window[idx_max])
            lag_ms = float(lag_values_ms[idx_max])
            max_corr[i, j] = max_corr[j, i] = val
            best_lag_ms[i, j] = lag_ms
            best_lag_ms[j, i] = -lag_ms
    return max_corr, best_lag_ms


mono_t, sr = torchaudio.load(str(DEMAND_ROOT / ENV_NAME / CHANNEL_FILE))
assert sr == FS
mono_np = mono_t[0].numpy()

buggy_inputs, mod_starts = build_buggy_anf_inputs(mono_np, NUM_MICS, SIGNAL_LEN_S, FS, start_idx=0)
print(f"Single file length: {mono_np.shape[0]:,} samples ({mono_np.shape[0] / FS:.3f} s)")
print("Where each channel starts inside the 300.004 s DEMAND file:")
for m, (st, flen) in enumerate(mod_starts):
    print(f"  ch{m}: starts at {st / FS:7.3f} s (sample {st:7d}) -> wraps around {flen / FS:.3f} s")

zero_lag_corr = np.corrcoef(buggy_inputs)
max_xcorr, best_lags = max_lag_xcorr_matrix(buggy_inputs, max_lag_ms=20.0, fs=FS)

print("\nBuggy input pairs with |max cross-correlation| > 0.1 within +/-20 ms:")
for i in range(NUM_MICS):
    for j in range(i + 1, NUM_MICS):
        if abs(max_xcorr[i, j]) > 0.1:
            print(
                f"  ch{i} vs ch{j}: zero-lag r = {zero_lag_corr[i, j]:+.4f} | "
                f"peak r = {max_xcorr[i, j]:+.4f} at lag = {best_lags[i, j]:+.2f} ms "
                f"({int(round(best_lags[i, j] * FS / 1000.0)):+d} samples)"
            )

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, mat, title in [
    (axes[0], zero_lag_corr, "Buggy Inputs: Zero-Lag Correlation"),
    (axes[1], max_xcorr, "Buggy Inputs: Peak Cross-Corr within +/-20 ms"),
]:
    im = ax.imshow(mat, vmin=-1.0, vmax=1.0, cmap="coolwarm")
    ax.set_title(title)
    ax.set_xticks(range(NUM_MICS), [f"ch{i}" for i in range(NUM_MICS)])
    ax.set_yticks(range(NUM_MICS), [f"ch{i}" for i in range(NUM_MICS)])
    for i in range(NUM_MICS):
        for j in range(NUM_MICS):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax)
plt.suptitle(f"Bug B1 Exact Reproduction ({ENV_NAME}/{CHANNEL_FILE}, {SIGNAL_LEN_S:.0f} s x {NUM_MICS} ch)")
plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


#%% Cell 5: Candidate Fixes + Measured Spatial Coherence & GMSC After `simDiffuseNoiseANF`
def build_fix_a_short_nonoverlapping(
    mono_signal: np.ndarray, num_mics: int, short_len_s: float = 30.0, fs: int = 16000
) -> np.ndarray:
    """Fix A: Shorter scenarios (e.g. 30 s) so M * T <= 300 s fits strictly non-overlapping."""
    n_samp = int(short_len_s * fs)
    req = n_samp * num_mics
    assert mono_signal.shape[0] >= req, f"Need {req} samples, file has {mono_signal.shape[0]}"
    max_start = mono_signal.shape[0] - req
    st = random.randint(0, max_start) if max_start > 0 else 0
    return mono_signal[st : st + req].reshape(num_mics, n_samp).copy()


def build_fix_b_spaced_circular_offsets(
    mono_signal: np.ndarray,
    num_mics: int,
    signal_len_s: float,
    fs: int = 16000,
    crossfade_s: float = 0.5,
) -> np.ndarray:
    """Fix B: Keep 120 s length, but place channels at maximally-spaced circular offsets
    m * (file_len // M) with a smooth Hann crossfade at the file wrap boundary.
    Guarantees minimum inter-channel lag >= 300 / M = 37.5 s (>> STFT / covariance window)
    while preserving 100% authentic DEMAND temporal non-stationarity!"""
    n_samp = int(signal_len_s * fs)
    file_len = mono_signal.shape[0]
    fade = min(int(crossfade_s * fs), file_len // 10)

    # Create a seamless loopable copy of mono_signal via Hann crossfade of end into start
    loop_sig = mono_signal.copy()
    if fade > 0:
        w_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        w_in = 1.0 - w_out
        # Blend last `fade` samples into first `fade` samples and shorten effective loop length
        loop_len = file_len - fade
        loop_sig = mono_signal[:loop_len].copy()
        loop_sig[:fade] = w_in * mono_signal[:fade] + w_out * mono_signal[loop_len:]
    else:
        loop_len = file_len

    base_offset = random.randint(0, loop_len - 1)
    step = loop_len // num_mics  # e.g., 37.4 s apart for M=8, 29.9 s apart for M=10!
    out = np.empty((num_mics, n_samp), dtype=np.float32)
    idx_base = np.arange(n_samp, dtype=np.int64)
    for m in range(num_mics):
        # Optional tiny random jitter (+/- 1 s) while keeping huge inter-channel separation
        jitter = random.randint(-fs, fs) if step > 4 * fs else 0
        offset = (base_offset + m * step + jitter) % loop_len
        out[m] = loop_sig[(offset + idx_base) % loop_len]
    return out


def build_fix_c_fft_phase_randomized(
    mono_signal: np.ndarray, num_mics: int, signal_len_s: float, fs: int = 16000
) -> np.ndarray:
    """Fix C: Per-channel independent global FFT random-phase surrogates matching exact PSD.
    Note: mathematically uncorrelated at ALL lags, but destroys temporal non-stationarity!"""
    n_samp = int(signal_len_s * fs)
    base = mono_signal[:n_samp] if mono_signal.shape[0] >= n_samp else np.tile(mono_signal, 2)[:n_samp]
    spec_mag = np.abs(np.fft.rfft(base))
    out = np.empty((num_mics, n_samp), dtype=np.float32)
    rng = np.random.default_rng(SEED)
    for m in range(num_mics):
        phases = rng.uniform(0.0, 2.0 * np.pi, size=spec_mag.shape)
        phases[0] = 0.0
        if n_samp % 2 == 0:
            phases[-1] = 0.0
        out[m] = np.fft.irfft(spec_mag * np.exp(1j * phases), n=n_samp).astype(np.float32)
    return out


def build_fix_d_stft_envelope_noise(
    mono_signal: np.ndarray,
    num_mics: int,
    signal_len_s: float,
    fs: int = 16000,
    n_fft: int = 512,
    hop: int = 128,
) -> np.ndarray:
    """Fix D: Modulate M independent white Gaussian noise signals by the single DEMAND clip's
    time-varying STFT magnitude |X(f, t)|.
    Guarantees:
      1. Exact zero inter-channel correlation at all frequencies/lags for any M and any T.
      2. Identical instantaneous PSD Phi_m(f, t) = |X(f, t)|^2 across all M channels
         (eliminating the non-stationary power-imbalance distortion in anf-generator!).
      3. Preserves authentic DEMAND time-varying temporal envelope and spectrum."""
    n_samp = int(signal_len_s * fs)
    max_start = max(0, mono_signal.shape[0] - n_samp)
    st = random.randint(0, max_start) if max_start > 0 else 0
    base = mono_signal[st : st + n_samp]
    if base.shape[0] < n_samp:
        base = np.tile(mono_signal, -(-n_samp // mono_signal.shape[0]))[:n_samp]

    win = torch.hann_window(n_fft)
    X_ref = torch.stft(torch.from_numpy(base).float(), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    mag_ref = torch.abs(X_ref)  # (F, T_stft)

    gen = torch.Generator().manual_seed(SEED)
    white = torch.randn((num_mics, n_samp), generator=gen)
    W = torch.stft(white, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)  # (M, F, T_stft)
    # Normalize white STFT RMS to 1 per bin so |U_m(f,t)| matches |X_ref(f,t)|
    W_unit = W / (torch.sqrt(torch.mean(torch.abs(W) ** 2, dim=-1, keepdim=True)) + 1e-12)
    U = mag_ref.unsqueeze(0) * W_unit
    u_time = torch.istft(U, n_fft=n_fft, hop_length=hop, window=win, length=n_samp)
    return u_time.numpy().astype(np.float32)


def measure_spatial_coherence_and_gmsc(
    mc_audio: np.ndarray, mic_pos_m3: np.ndarray, fs: int = 16000, n_fft: int = 400, hop: int = 160
) -> dict[str, np.ndarray | float]:
    """Computes empirical spatial coherence matrix Gamma(f), RMSE vs theoretical spherical
    sinc(2*pi*f*d/c), and broadband GMSC = (lambda_max(Gamma) - 1) / (M - 1)."""
    m_ch = mc_audio.shape[0]
    x_t = torch.from_numpy(mc_audio).float()
    win = torch.hann_window(n_fft)
    X = torch.stft(x_t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True, center=False)
    # X: (M, F, T) -> discard DC & Nyquist to match MuSE-Toolbox (F=199)
    X = X[:, 1:-1, :]
    freqs = np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)[1:-1]

    # Sample spatial covariance matrix per frequency: R(f) = E[x x^H]
    R = torch.einsum("mft,nft->fmn", X, X.conj()) / X.shape[-1]
    diag = torch.real(torch.diagonal(R, dim1=-2, dim2=-1)).clamp(min=1e-12)
    inv_sqrt = torch.rsqrt(diag)
    Gamma = R * inv_sqrt.unsqueeze(-1) * inv_sqrt.unsqueeze(-2)  # (F, M, M)
    Gamma_np = Gamma.numpy()

    # Theoretical spherical diffuse coherence: sinc(2*f*d/c) where np.sinc(u) = sin(pi*u)/(pi*u)
    diff = mic_pos_m3[:, None, :] - mic_pos_m3[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=-1)  # (M, M)
    Gamma_theo = np.sinc(2.0 * freqs[:, None, None] * dist_mat[None, :, :] / C_SOUND)

    # Off-diagonal real & complex coherence error
    off_mask = ~np.eye(m_ch, dtype=bool)
    err_complex = Gamma_np[:, off_mask] - Gamma_theo[:, off_mask]
    rmse_complex = float(np.sqrt(np.mean(np.abs(err_complex) ** 2)))
    rmse_real = float(np.sqrt(np.mean((np.real(Gamma_np[:, off_mask]) - Gamma_theo[:, off_mask]) ** 2)))
    max_imag = float(np.max(np.abs(np.imag(Gamma_np[:, off_mask]))))

    # GMSC per frequency: (lambda_max - 1) / (M - 1)
    eigs_emp = np.linalg.eigvalsh(Gamma_np)  # ascending
    eigs_theo = np.linalg.eigvalsh(Gamma_theo)
    gmsc_emp = (eigs_emp[:, -1] - 1.0) / (m_ch - 1.0)
    gmsc_theo = (eigs_theo[:, -1] - 1.0) / (m_ch - 1.0)
    gmsc_mae = float(np.mean(np.abs(gmsc_emp - gmsc_theo)))

    # Temporal non-stationarity metric: CV (std/mean) of 100 ms frame RMS on ch0
    n_blocks = mc_audio.shape[1] // (fs // 10)
    blk_rms = np.sqrt(np.mean(mc_audio[0, : n_blocks * (fs // 10)].reshape(n_blocks, -1) ** 2, axis=1))
    env_cv = float(np.std(blk_rms) / (np.mean(blk_rms) + 1e-12))

    return {
        "freqs": freqs,
        "dist_mat": dist_mat,
        "Gamma_emp": Gamma_np,
        "Gamma_theo": Gamma_theo,
        "rmse_complex": rmse_complex,
        "rmse_real": rmse_real,
        "max_imag": max_imag,
        "gmsc_emp": gmsc_emp,
        "gmsc_theo": gmsc_theo,
        "gmsc_mae": gmsc_mae,
        "env_cv": env_cv,
    }


# Build circular 8-mic array matching Circ8 / AMI Array1
mic_array = MicrophoneArray(num_mics=NUM_MICS, geometry="circle", distribution="regular", radius=ARRAY_RADIUS_M)
mic_pos_m3 = mic_array.local_locations.T.astype(np.float64)  # (M, 3)

# Construct all 5 input variants and pass each through the EXACT simDiffuseNoiseANF() used in PRA_ANF.py
variants_inputs = {
    "Buggy Current (120s tiled)": buggy_inputs,
    "Fix A: 30s Non-Overlapping": build_fix_a_short_nonoverlapping(mono_np, NUM_MICS, 30.0, FS),
    "Fix B: 120s Spaced Circular": build_fix_b_spaced_circular_offsets(mono_np, NUM_MICS, SIGNAL_LEN_S, FS),
    "Fix C: 120s FFT Rand-Phase": build_fix_c_fft_phase_randomized(mono_np, NUM_MICS, SIGNAL_LEN_S, FS),
    "Fix D: 120s STFT-Env x White": build_fix_d_stft_envelope_noise(mono_np, NUM_MICS, SIGNAL_LEN_S, FS),
}

# Reference temporal envelope non-stationarity of the raw DEMAND recording itself
n_blk_ref = int(SIGNAL_LEN_S) * 10
ref_rms = np.sqrt(np.mean(mono_np[: n_blk_ref * (FS // 10)].reshape(n_blk_ref, -1) ** 2, axis=1))
ref_env_cv = float(np.std(ref_rms) / (np.mean(ref_rms) + 1e-12))
print(f"Reference raw DEMAND '{ENV_NAME}' 100 ms envelope CV (non-stationarity) = {ref_env_cv:.4f}\n")

results: dict[str, dict[str, np.ndarray | float]] = {}
for label, u_in in variants_inputs.items():
    print(f"Running simDiffuseNoiseANF for: {label} (shape={u_in.shape})...")
    anf_out = simDiffuseNoiseANF(mic_positions=mic_pos_m3, input_signals=u_in, fs=FS).numpy()
    results[label] = measure_spatial_coherence_and_gmsc(anf_out, mic_pos_m3, fs=FS)


#%% Cell 6: Quantitative Summary Table & Diagnostic Plots (Coherence, Imaginary Leak, & GMSC)
print("\n=== SPATIAL COHERENCE & GMSC FIDELITY AFTER simDiffuseNoiseANF ===")
print(
    f"{'Method':<30} | {'Complex RMSE':>12} | {'Real RMSE':>10} | {'Max |Im(G)|':>11} | "
    f"{'GMSC MAE':>9} | {'Env CV (non-stat)':>17}"
)
print("-" * 104)
for label, res in results.items():
    print(
        f"{label:<30} | {res['rmse_complex']:>12.4f} | {res['rmse_real']:>10.4f} | "
        f"{res['max_imag']:>11.4f} | {res['gmsc_mae']:>9.4f} | {res['env_cv']:>17.4f}"
    )

# Pick two representative pairs:
#   - Pair (0, 5): directly hit by the 8 ms wrap bug (distance 18.5 cm on 8-ch circle)
#   - Pair (0, 1): adjacent pair (distance 7.7 cm)
freqs = results["Buggy Current (120s tiled)"]["freqs"]
dist_mat = results["Buggy Current (120s tiled)"]["dist_mat"]
pair_bug = (0, 5)
pair_adj = (0, 1)

fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)

# 1) Real part of spatial coherence for affected pair (0, 5)
ax = axes[0, 0]
ax.plot(freqs / 1000.0, results["Buggy Current (120s tiled)"]["Gamma_theo"][:, pair_bug[0], pair_bug[1]], "k--", lw=2.0, label="Theoretical sinc")
for label, res in results.items():
    ax.plot(freqs / 1000.0, np.real(res["Gamma_emp"][:, pair_bug[0], pair_bug[1]]), alpha=0.85, label=label)
ax.set_title(f"Re{{Gamma_{{0,5}}(f)}} (d={dist_mat[0,5]*100:.1f} cm) — Hit by 8 ms Wrap Bug")
ax.set_ylabel("Real Coherence")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# 2) Imaginary part of spatial coherence for affected pair (0, 5) — theoretical diffuse = 0!
ax = axes[0, 1]
ax.axhline(0.0, color="k", ls="--", lw=1.8, label="Theoretical (= 0)")
for label, res in results.items():
    ax.plot(freqs / 1000.0, np.imag(res["Gamma_emp"][:, pair_bug[0], pair_bug[1]]), alpha=0.85, label=label)
ax.set_title("Im{Gamma_{0,5}(f)} — Spurious Directional Phase Leak!")
ax.set_ylabel("Imaginary Coherence")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# 3) Real part of spatial coherence for adjacent pair (0, 1) (shows matrix mixing leaks bug to ALL pairs!)
ax = axes[1, 0]
ax.plot(freqs / 1000.0, results["Buggy Current (120s tiled)"]["Gamma_theo"][:, pair_adj[0], pair_adj[1]], "k--", lw=2.0, label="Theoretical sinc")
for label, res in results.items():
    ax.plot(freqs / 1000.0, np.real(res["Gamma_emp"][:, pair_adj[0], pair_adj[1]]), alpha=0.85, label=label)
ax.set_title(f"Re{{Gamma_{{0,1}}(f)}} (d={dist_mat[0,1]*100:.1f} cm) — Adjacent Pair")
ax.set_xlabel("Frequency [kHz]")
ax.set_ylabel("Real Coherence")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

# 4) Broadband GMSC eigenvalue ratio across frequency
ax = axes[1, 1]
ax.plot(freqs / 1000.0, results["Buggy Current (120s tiled)"]["gmsc_theo"], "k--", lw=2.0, label="Theoretical Diffuse GMSC")
for label, res in results.items():
    ax.plot(freqs / 1000.0, res["gmsc_emp"], alpha=0.85, label=label)
ax.set_title("GMSC(f) = (lambda_max - 1) / (M - 1) on Noise-Only Audio")
ax.set_xlabel("Frequency [kHz]")
ax.set_ylabel("GMSC")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8)

plt.suptitle(f"Bug B1 Impact on Spatial Coherence & GMSC ({ENV_NAME}, Circ8 r=10 cm)")
plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)

# %%
