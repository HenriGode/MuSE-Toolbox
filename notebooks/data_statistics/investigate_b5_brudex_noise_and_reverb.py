#%% [markdown]
# # Bug B5 Investigation: `BRUDEX` `19.99 s` Noise Recordings, Tiling Seams & Reverb Condition Matching
#
# Interactive cell-by-cell script inspecting:
# 1. All raw `BRUDEX` `.mat` noise & RIR files (`noise/`, `noise_short/`, `rir/`) plus `cleanSignals/*.wav`.
# 2. Why multi-channel `BRUDEX` noise recordings are `19.99 s` (`README.txt` line 50) despite
#    `cleanSignals/cafeteria_noise.wav` being `173.08 s` (`~2.9 min`).
# 3. Verification of `reverb_condition` matching between RIRs and noise inside `BrudexScenarioGeneratorDataset`
#    and `BaseScenarioGenerator` (confirming config vs. code behavior).
# 4. Exact reproduction of the `26 dB` (`50-75 ms`) startup ramp dropout repeated 5-6x per `120 s`
#    scenario under `base_scenario_generator.py` line 384 vs. our equal-power crossfade fix.

#%% Cell 1: Imports & User-Adjustable Configuration
from __future__ import annotations

from pathlib import Path
import random
import sys

import mat73
import matplotlib
import numpy as np
import pyroomacoustics as pra
import torch
import torchaudio

REPO_ROOT = Path("/data4/Henri/MuSE-Toolbox")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

# --- Adjustable Knobs ---
BRUDEX_ROOT = REPO_ROOT / "data" / "databases" / "brudex"
REVERB_COND = "low"        # Try: "low", "medium", "high"
NOISE_TYPE = "White"       # Try: "White", "Babble", "Cafeteria" (White shows ramp most cleanly!)
MIC_SUBSET = "BTE_IE"      # First 6 channels (0..5: BTE Lf/Lr/Rf/Rr + IE L/R)
TARGET_FS = 16000
SCENARIO_LEN_S = 120.0
TRIM_HEAD_MS = 100.0       # Trim startup ramp (first ~75 ms in BRUDEX) before looping
CROSSFADE_S = 0.50         # Equal-power cos/sin crossfade duration
SEED = 777

SHOW_PLOTS = True
if __name__ == "__main__" and "--no-show" in sys.argv:
    matplotlib.use("Agg")
    SHOW_PLOTS = False

import matplotlib.pyplot as plt

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print(f"Configured: reverb={REVERB_COND}, noise={NOISE_TYPE}, subset={MIC_SUBSET}, T={SCENARIO_LEN_S} s")


#%% Cell 2: Inspect Official BRUDEX Raw Assets (`cleanSignals/*.wav` & `noise/` `.mat` Files)
print("=== 1. BRUDEX cleanSignals/*.wav (source files played over 4 loudspeakers) ===")
for w in sorted((BRUDEX_ROOT / "cleanSignals").glob("*.wav")):
    info = torchaudio.info(str(w))
    print(
        f"  {w.name:<22s} | ch={info.num_channels} | sr={info.sample_rate} Hz | "
        f"dur={info.num_frames / info.sample_rate:6.2f} s ({info.num_frames:,} samples)"
    )

print("\n=== 2. BRUDEX recorded multi-channel noise/*.mat (`noiseBabble/Cafeteria/White_av_*`) ===")
print(f"{'Filename':<34s} | {'Shape (48kHz)':<16s} | {'Dur [s]':>7} | {'RMS':>7} | {'Head 50ms/RMS':>13} | {'Tail 50ms/RMS':>13}")
print("-" * 102)
for rev in ["low", "medium", "high"]:
    for ntype in ["Babble", "Cafeteria", "White"]:
        fpath = BRUDEX_ROOT / "noise" / f"rev_{rev}" / f"noise{ntype}_av_{rev}.mat"
        arr = mat73.loadmat(str(fpath))["data"]  # (T, 42)
        rms = float(np.sqrt(np.mean(arr[:, :6] ** 2)))
        h50 = float(np.sqrt(np.mean(arr[: int(0.05 * 48000), :6] ** 2))) / rms
        t50 = float(np.sqrt(np.mean(arr[-int(0.05 * 48000) :, :6] ** 2))) / rms
        print(f"{fpath.name:<34s} | {str(arr.shape):<16s} | {arr.shape[0]/48000:7.2f} | {rms:7.4f} | {h50:13.3f} | {t50:13.3f}")

# Also show README.txt excerpt line 50 & line 17 explicitly
readme_lines = (BRUDEX_ROOT / "README.txt").read_text().splitlines()
print("\nFrom README.txt line 17:", readme_lines[16])
print("From README.txt line 50:", readme_lines[49])


#%% Cell 3: Measure Reverberation Properties Across `rev_low`, `rev_medium`, `rev_high` & Verify Code Matching
print("=== RIR vs Noise Reverb Condition Consistency & Acoustics ===")
# Note: in BRUDEX, configurations like ["low", "medium", "high"] are sampled ONCE in
# BrudexScenarioGeneratorDataset._sample_scenario_parameters() (brudex.py line 156) as:
#   scenario_params["reverb_condition"] = sample_parameter(self.brudex_config.reverb_conditions)
# and passed identically to BOTH:
#   self.rir_db.get_rir(**scenario_params, **source_info)     (base_scenario_generator.py line 371)
#   self.noise_db.get_noise(**scenario_params)                  (base_scenario_generator.py line 377)
# -> RIR and Noise reverb_condition are ALWAYS strictly matched per scenario in code!

fig_rir, ax_rir = plt.subplots(figsize=(9.5, 4.0))
for rev, col in [("low", "tab:green"), ("medium", "tab:orange"), ("high", "tab:red")]:
    # Check noise RMS scaling vs reverb & RIR Schroeder decay curve at DOA 0 deg
    noise_mat = mat73.loadmat(str(BRUDEX_ROOT / "noise" / f"rev_{rev}" / f"noise{NOISE_TYPE}_av_{rev}.mat"))["data"][:, :6]
    rir_mat = mat73.loadmat(str(BRUDEX_ROOT / "rir" / f"rev_{rev}" / f"RIR_av_{rev}_DOA_0deg.mat"))["data"][:, :6]
    t60_48 = [pra.experimental.measure_rt60(rir_mat[:, c], fs=48000) for c in range(6)]
    t60_16 = [
        pra.experimental.measure_rt60(
            torchaudio.functional.resample(torch.from_numpy(rir_mat[:, c]).float(), 48000, 16000).numpy(),
            fs=16000,
        )
        for c in range(6)
    ]
    print(
        f"  rev_{rev:<6s} | noise RMS={np.sqrt(np.mean(noise_mat**2)):.4f} | "
        f"DOA 0 RIR med T60@48k={np.median(t60_48):.3f} s | med T60@16k={np.median(t60_16):.3f} s"
    )
    # Schroeder energy decay curve (ch0)
    edc = np.cumsum((rir_mat[::-1, 0] ** 2))[::-1]
    edc_db = 10.0 * np.log10(edc / (edc[0] + 1e-12) + 1e-12)
    t_ax = np.arange(len(edc_db)) / 48000.0
    ax_rir.plot(t_ax, edc_db, color=col, lw=1.8, label=f"rev_{rev} (T60@16k med={np.median(t60_16):.2f} s)")

ax_rir.set_xlabel("Time [s]")
ax_rir.set_ylabel("Schroeder Energy Decay [dB]")
ax_rir.set_title("BRUDEX Measured RIR Decay Curves Across All 3 Disk Reverb Conditions (DOA 0 deg, BTE Front-Left)")
ax_rir.set_ylim(-65, 2)
ax_rir.grid(True, alpha=0.3)
ax_rir.legend()
plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig_rir)


#%% Cell 4: Reproduce Hard Repeat Seams (`base_scenario_generator.py:L383-384`) vs. Equal-Power Crossfade Loop
def tile_buggy_current(raw_noise: torch.Tensor, target_samples: int) -> torch.Tensor:
    """Exact replica of base_scenario_generator.py lines 383-384."""
    repeats = (target_samples // raw_noise.shape[1]) + 1
    return raw_noise.repeat(1, repeats)[:, :target_samples]


def tile_equal_power_crossfade(
    raw_noise: torch.Tensor,
    target_samples: int,
    fs: int = 16000,
    trim_head_ms: float = 100.0,
    crossfade_s: float = 0.50,
) -> torch.Tensor:
    """Trims startup fade-in and tiles via equal-power cos/sin crossfade + random start offset."""
    trim_s = min(int(round(trim_head_ms * 1e-3 * fs)), raw_noise.shape[1] // 10)
    trimmed = raw_noise[:, trim_s:] if trim_s > 0 else raw_noise
    src_len = trimmed.shape[1]
    fade = min(int(round(crossfade_s * fs)), src_len // 4)
    hop = src_len - fade
    if hop <= 0:
        return tile_buggy_current(trimmed, target_samples)

    # Equal-power fade curves: cos^2(theta) + sin^2(theta) == 1 identically!
    theta = torch.linspace(0.0, 0.5 * np.pi, fade, device=trimmed.device, dtype=trimmed.dtype)
    w_out = torch.cos(theta)
    w_in = torch.sin(theta)

    # Build a seamless period buffer of length `hop` where end->start already crossfaded
    seam = trimmed[:, :fade] * w_in + trimmed[:, hop:] * w_out
    seamless_period = torch.cat([seam, trimmed[:, fade:hop]], dim=1)  # length = hop (~19.39 s)

    offset = random.randint(0, hop - 1)
    reps = ((target_samples + offset) // hop) + 2
    looped = seamless_period.repeat(1, reps)[:, offset : offset + target_samples]
    return looped


# Load chosen noise recording (BTE+IE 6 channels) and resample 48 kHz -> TARGET_FS
mat_file = BRUDEX_ROOT / "noise" / f"rev_{REVERB_COND}" / f"noise{NOISE_TYPE}_av_{REVERB_COND}.mat"
raw_48 = torch.from_numpy(mat73.loadmat(str(mat_file))["data"][:, :6].T).float()
raw_16 = torchaudio.functional.resample(raw_48, orig_freq=48000, new_freq=TARGET_FS)

target_samples = int(round(SCENARIO_LEN_S * TARGET_FS))
noise_buggy = tile_buggy_current(raw_16, target_samples)
noise_fixed = tile_equal_power_crossfade(raw_16, target_samples, TARGET_FS, TRIM_HEAD_MS, CROSSFADE_S)

# Check RMS envelope flatness across 20 ms windows
blk = int(0.02 * TARGET_FS)  # 20 ms
n_blk = target_samples // blk
rms_bug = np.sqrt(np.mean(noise_buggy[0, : n_blk * blk].numpy().reshape(n_blk, blk) ** 2, axis=1))
rms_fix = np.sqrt(np.mean(noise_fixed[0, : n_blk * blk].numpy().reshape(n_blk, blk) ** 2, axis=1))
g_rms_bug = float(np.sqrt(np.mean(noise_buggy[0].numpy() ** 2)))
g_rms_fix = float(np.sqrt(np.mean(noise_fixed[0].numpy() ** 2)))

print(
    f"20 ms Block RMS/Global | Buggy min={rms_bug.min()/g_rms_bug:.3f} (-{abs(20*np.log10(rms_bug.min()/g_rms_bug+1e-9)):.1f} dB dropout!) | "
    f"Fixed min={rms_fix.min()/g_rms_fix:.3f} (-{abs(20*np.log10(rms_fix.min()/g_rms_fix+1e-9)):.1f} dB)"
)

t_blk = (np.arange(n_blk) + 0.5) * 0.02
fig, axes = plt.subplots(2, 1, figsize=(12, 6.5))

# Top: full 120 s 20 ms energy trace in dB showing periodic dropouts every 19.99 s
axes[0].plot(t_blk, 20.0 * np.log10(rms_bug / g_rms_bug + 1e-9), color="tab:red", lw=1.0, label="Buggy Repeat (.repeat(1, 7)) — Periodic Dip Every 19.99 s!")
axes[0].plot(t_blk, 20.0 * np.log10(rms_fix / g_rms_fix + 1e-9), color="tab:blue", lw=1.0, alpha=0.85, label=f"Equal-Power Crossfade Fix ({TRIM_HEAD_MS:.0f} ms trim + {CROSSFADE_S:.2f} s cos/sin)")
for k in range(1, 6):
    axes[0].axvline(k * (raw_16.shape[1] / TARGET_FS), color="k", ls=":", alpha=0.5)
axes[0].set_ylabel("20 ms RMS / Global [dB]")
axes[0].set_xlabel("Time [s]")
axes[0].set_title(f"BRUDEX 120 s Tiled Noise Energy Trace ({mat_file.name}, ch0)")
axes[0].legend(loc="lower right", fontsize=8.5)
axes[0].grid(True, alpha=0.3)

# Bottom: waveform zoom right around the first 19.99 s splice seam (+/- 150 ms)
seam_s = raw_16.shape[1] / TARGET_FS
z0, z1 = int((seam_s - 0.15) * TARGET_FS), int((seam_s + 0.15) * TARGET_FS)
t_z = np.arange(z0, z1) / TARGET_FS
axes[1].plot(t_z, noise_buggy[0, z0:z1].numpy(), color="tab:red", lw=0.8, label="Buggy Repeat Seam (tail -> 30 ms silence + fade-in)")
axes[1].axvline(seam_s, color="k", ls=":", lw=1.5, label=f"Seam at {seam_s:.2f} s")
axes[1].set_xlabel("Time [s]")
axes[1].set_ylabel("Amplitude (ch0)")
axes[1].set_title("Waveform Zoom Across First Repeat Seam (+/- 150 ms)")
axes[1].legend(loc="upper right", fontsize=8.5)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)
