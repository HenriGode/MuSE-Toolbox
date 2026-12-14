#%% [markdown]
# # Bug B2 Investigation: Abrupt Reverb-Tail Truncation on Deactivation & Coupled Oracle VAD Stretch
#
# Interactive cell-by-cell diagnostic script inspecting:
# 1. Exact reproduction of Bug B2 in:
#    - `src/muse_toolbox/utils/dsp/acoustic_simulation.py` (`convolve_clean2microphone`, lines 19-35)
#    - `src/muse_toolbox/data/simulation/base_scenario_generator.py` (`_render_and_place_sources`, lines 433-457)
# 2. Visual & quantitative comparison of the acoustic cliff at deactivation (`t_end`):
#    - Buggy Current (per-segment truncated convolution + `=` overwrite)
#    - Fix 1 (place dry speech turns on full timeline w/ optional micro-fade -> single full RIR convolution)
#    - Fix 2 (per-segment full-tail convolution + `+=` overlap-add, supporting future moving RIRs)
# 3. Direct-path propagation delay (PRA vs. BRUDEX) and the critical coupled effect on Oracle VAD:
#    - What happens when `vad_opt_fast_gen` runs on the **reverberant** full-tail signal (label stretches +150..+450 ms late!)
#    - vs. running `vad_opt_fast_gen` on **direct-path-aligned clean speech** (natural reverb tail in audio + exact physical onset/offset labels).

#%% Cell 1: Imports & User-Adjustable Configuration
from __future__ import annotations

from pathlib import Path
import sys

import mat73
import matplotlib
import numpy as np
import torch
import torchaudio

REPO_ROOT = Path("/data4/Henri/MuSE-Toolbox")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from muse_toolbox.data.simulation.microphone_array import MicrophoneArray
from muse_toolbox.utils.dsp.acoustic_simulation import (
    convolve_clean2microphone,
    simRIR_shoebox_PRA,
)
from muse_toolbox.utils.dsp.vad_spp import vad_opt_fast_gen
from muse_toolbox.utils.math.windowing import torchaudio_functional_fftconvolve_complex

# --- Adjustable Knobs ---
FS = 16000
TOTAL_DURATION_S = 10.0
TURN_INTERVALS_S = [(1.5, 4.5), (5.0, 7.5)]  # Two turns separated by 0.5 s gap (tests tail overlap!)
ROOM_DIMS = [6.0, 5.5, 3.0]
RT60_DEMO_S = 0.60                           # Try 0.25, 0.40, 0.60, 0.80
MICRO_FADE_MS = 10.0                         # Gentle Hann splice fade-in/out to prevent mid-phoneme clicks
VAD_THR_DB = -30.0                           # Current config: vad_threshold2define_oracle = -30
VAD_MIN_ON_S = 0.30                          # Try 1.0 (current config) vs 0.30 (tighter conversational collar)

SHOW_PLOTS = True
if __name__ == "__main__" and "--no-show" in sys.argv:
    matplotlib.use("Agg")
    SHOW_PLOTS = False

import matplotlib.pyplot as plt

torch.manual_seed(777)
np.random.seed(777)

print(
    f"Configured: fs={FS} Hz, T={TOTAL_DURATION_S} s, turns={TURN_INTERVALS_S}, "
    f"RT60={RT60_DEMO_S} s, micro_fade={MICRO_FADE_MS} ms, VAD_min_on={VAD_MIN_ON_S} s"
)


#%% Cell 2: Load Real LibriSpeech Speech + PRA & BRUDEX RIRs (Inspect Direct-Path Delay!)
def load_real_librispeech_speech(required_s: float, fs: int = 16000) -> torch.Tensor:
    """Concatenates consecutive clean utterances from LibriSpeech test-clean."""
    ls_root = REPO_ROOT / "data" / "databases" / "librispeech" / "test-clean"
    flacs = sorted(ls_root.rglob("*.flac"))
    assert flacs, f"No LibriSpeech .flac files found under {ls_root}"
    chunks: list[torch.Tensor] = []
    n_req = int(round(required_s * fs))
    tot = 0
    for fpath in flacs:
        wav, sr = torchaudio.load(str(fpath))
        if sr != fs:
            wav = torchaudio.functional.resample(wav, sr, fs)
        chunks.append(wav[0])
        tot += wav.shape[-1]
        if tot >= n_req:
            break
    full = torch.cat(chunks)[:n_req]
    # Trim leading silence so speech is actively speaking right through the slice boundaries
    vad_init = vad_opt_fast_gen(full.unsqueeze(0), fs=fs, thr=-30.0, min_on=0.1).squeeze()
    first_active = int(torch.nonzero(vad_init, as_tuple=True)[0][0].item())
    if full.shape[0] - first_active >= n_req // 2:
        full = full[first_active:]
    if full.shape[0] < n_req:
        full = torch.cat([full, full])[:n_req]
    return full.float()


def load_brudex_rir_16k(reverb: str = "low", doa: int = 0) -> torch.Tensor:
    """Loads a real measured BRUDEX BTE+IE (6-ch) RIR and resamples 48 kHz -> 16 kHz."""
    mat_path = REPO_ROOT / "data" / "databases" / "brudex" / "rir" / f"rev_{reverb}" / f"RIR_av_{reverb}_DOA_{doa}deg.mat"
    raw = torch.from_numpy(mat73.loadmat(str(mat_path))["data"]).float()  # (T_48k, 42)
    bte_ie = raw[:, :6].T.contiguous()  # (6, T_48k)
    return torchaudio.functional.resample(bte_ie, orig_freq=48000, new_freq=16000)


# Generate PRA RIR on Circ8 array (source ~2.4 m from array center)
ma = MicrophoneArray(num_mics=8, geometry="circle", distribution="regular", radius=0.10)
mic_pos = ma.place(ROOM_DIMS, 1.5, restrict_rot_2_xy_plane=True, fix_height=1.5, fixed_position=[3.0, 2.75, 1.5], fixed_rotation=True)
src_pos = [1.0, 1.5, 1.5]
dist_m = float(np.linalg.norm(np.array(src_pos) - np.mean(mic_pos, axis=1)))

rir_pra = simRIR_shoebox_PRA(ROOM_DIMS, mic_pos, [src_pos], rt60=RT60_DEMO_S, fs=FS).squeeze(0).float()  # (8, L_rir)
rir_brudex_low = load_brudex_rir_16k("low", doa=0)
rir_brudex_high = load_brudex_rir_16k("high", doa=0)

for name, rir in [
    (f"PRA (RT60={RT60_DEMO_S:.2f}s, d={dist_m:.2f}m)", rir_pra),
    ("BRUDEX rev_low (DOA 0deg)", rir_brudex_low),
    ("BRUDEX rev_high (DOA 0deg)", rir_brudex_high),
]:
    peak_samples = torch.argmax(torch.abs(rir), dim=-1)
    dp_ms = peak_samples.float().mean().item() * 1000.0 / FS
    print(
        f"{name:34s} | shape={tuple(rir.shape)} ({rir.shape[-1]/FS:.3f} s) | "
        f"direct-path delay mean={dp_ms:.2f} ms (min={peak_samples.min().item()*1000/FS:.2f}, max={peak_samples.max().item()*1000/FS:.2f} ms)"
    )

# Prepare speech segments for TURN_INTERVALS_S
total_samples = int(round(TOTAL_DURATION_S * FS))
turn_sample_pairs = [(int(round(s * FS)), int(round(e * FS))) for s, e in TURN_INTERVALS_S]
req_speech_s = sum(e - s for s, e in TURN_INTERVALS_S) + 1.0
speech_pool = load_real_librispeech_speech(req_speech_s, fs=FS)

# Ensure turn 1 ends RIGHT in the middle of active speech (worst-case realistic offset!)
speech_segments: list[torch.Tensor] = []
cursor = 0
for s_idx, e_idx in turn_sample_pairs:
    seg_len = e_idx - s_idx
    seg = speech_pool[cursor : cursor + seg_len].clone()
    speech_segments.append(seg)
    cursor += seg_len

print(
    f"\nTurn 1 end-of-segment RMS (last 50 ms): "
    f"{float(torch.sqrt(torch.mean(speech_segments[0][-800:] ** 2))):.4f} (active speech cut!)"
)


#%% Cell 3: Reproduce Bug B2 vs. Clean Full-Tail Rendering (Fix 1 & Fix 2)
def apply_micro_fade(seg: torch.Tensor, fade_ms: float, fs: int = 16000) -> torch.Tensor:
    """Applies a gentle raised-cosine Hann micro-fade at both ends of a spliced speech turn."""
    n_fade = min(int(round(fade_ms * 1e-3 * fs)), seg.shape[-1] // 4)
    if n_fade <= 1:
        return seg
    out = seg.clone()
    ramp = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, np.pi, n_fade, device=seg.device, dtype=seg.dtype)))
    out[..., :n_fade] *= ramp
    out[..., -n_fade:] *= ramp.flip(0)
    return out


def render_buggy_current(
    segments: list[torch.Tensor], intervals: list[tuple[int, int]], rir: torch.Tensor, n_total: int
) -> torch.Tensor:
    """Exact replica of BaseScenarioGenerator._render_and_place_sources (lines 437-455)."""
    num_ch = rir.shape[0]
    full_sig = torch.zeros(num_ch, n_total, dtype=rir.dtype)
    for seg, (start_s, _end_s) in zip(segments, intervals):
        # BUG 1: convolve_clean2microphone truncates to seg.shape[-1] (kills entire reverb tail!)
        conv = convolve_clean2microphone(seg.unsqueeze(0), rir)
        end_s = min(start_s + conv.shape[1], n_total)
        # BUG 2: '=' overwrite instead of '+=' overlap-add!
        full_sig[:, start_s:end_s] = conv[:, : end_s - start_s]
    return full_sig


def render_fix1_dry_timeline(
    segments: list[torch.Tensor],
    intervals: list[tuple[int, int]],
    rir: torch.Tensor,
    n_total: int,
    fade_ms: float = 10.0,
    fs: int = 16000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fix 1 (static RIR): Place micro-faded dry turns on full timeline, convolve ONCE (full tail kept up to n_total)."""
    dry_timeline = torch.zeros(1, n_total, dtype=rir.dtype)
    for seg, (start_s, end_s) in zip(segments, intervals):
        seg_faded = apply_micro_fade(seg, fade_ms, fs)
        seg_len = min(seg_faded.shape[0], n_total - start_s)
        dry_timeline[0, start_s : start_s + seg_len] += seg_faded[:seg_len]
    # Single FFT convolution keeping tails naturally up to n_total
    reverb_full = torchaudio_functional_fftconvolve_complex(dry_timeline, rir, mode="full")[..., :n_total]
    return dry_timeline.squeeze(0), reverb_full


def render_fix2_per_segment_full_tail(
    segments: list[torch.Tensor],
    intervals: list[tuple[int, int]],
    rir: torch.Tensor,
    n_total: int,
    fade_ms: float = 10.0,
    fs: int = 16000,
) -> torch.Tensor:
    """Fix 2 (generalizes to piecewise-moving RIRs): Full-tail convolution per turn + '+=' overlap-add."""
    num_ch = rir.shape[0]
    full_sig = torch.zeros(num_ch, n_total, dtype=rir.dtype)
    for seg, (start_s, _end_s) in zip(segments, intervals):
        seg_faded = apply_micro_fade(seg, fade_ms, fs)
        conv_full = torchaudio_functional_fftconvolve_complex(seg_faded.unsqueeze(0), rir, mode="full")
        end_s = min(start_s + conv_full.shape[1], n_total)
        full_sig[:, start_s:end_s] += conv_full[:, : end_s - start_s]
    return full_sig


sig_buggy = render_buggy_current(speech_segments, turn_sample_pairs, rir_pra, total_samples)
dry_timeline, sig_fix1 = render_fix1_dry_timeline(speech_segments, turn_sample_pairs, rir_pra, total_samples, MICRO_FADE_MS, FS)
sig_fix2 = render_fix2_per_segment_full_tail(speech_segments, turn_sample_pairs, rir_pra, total_samples, MICRO_FADE_MS, FS)

max_diff_1_2 = float(torch.max(torch.abs(sig_fix1 - sig_fix2)).item())
print(f"Equivalence check |Fix 1 (dry timeline) - Fix 2 (per-segment +=)| max abs diff = {max_diff_1_2:.2e}")

# Measure energy right after deactivation t = 4.5 s (+0..500 ms window)
t_off_idx = turn_sample_pairs[0][1]
for offset_ms in [10, 50, 100, 200, 350, 480]:
    idx0 = t_off_idx + int(offset_ms * FS / 1000)
    idx1 = idx0 + int(20 * FS / 1000)
    ref_pow = float(torch.mean(sig_fix1[:, t_off_idx - 3200 : t_off_idx] ** 2)) + 1e-12
    p_bug = float(torch.mean(sig_buggy[:, idx0:idx1] ** 2))
    p_fix = float(torch.mean(sig_fix1[:, idx0:idx1] ** 2))
    db_bug = 10.0 * np.log10(p_bug / ref_pow + 1e-12)
    db_fix = 10.0 * np.log10(p_fix / ref_pow + 1e-12)
    print(f"  t_off + {offset_ms:3d} ms | Buggy energy = {db_bug:7.1f} dB (cliff!) | Fixed full-tail = {db_fix:7.1f} dB")

# Plot waveform + dB envelope + spectrogram zoom around deactivation t = 4.5 s (and gap to 5.0 s!)
zoom_s = (4.1, 5.3)
z0, z1 = int(zoom_s[0] * FS), int(zoom_s[1] * FS)
t_zoom = np.arange(z0, z1) / FS

fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True)

# (1) Waveform (ch0)
axes[0].plot(t_zoom, sig_fix1[0, z0:z1].numpy(), color="tab:blue", alpha=0.85, lw=0.8, label="Fixed Full-Tail (Natural Reverb Decay)")
axes[0].plot(t_zoom, sig_buggy[0, z0:z1].numpy(), color="tab:red", alpha=0.75, lw=0.8, ls="--", label="Buggy Current (Truncated Cliff)")
axes[0].axvline(TURN_INTERVALS_S[0][1], color="k", ls=":", lw=1.5, label=f"Scheduled Offset ({TURN_INTERVALS_S[0][1]:.1f} s)")
axes[0].axvline(TURN_INTERVALS_S[1][0], color="green", ls=":", lw=1.5, label=f"Next Onset ({TURN_INTERVALS_S[1][0]:.1f} s)")
axes[0].set_ylabel("Amplitude (ch0)")
axes[0].set_title(f"Bug B2 Deactivation Zoom (PRA RT60={RT60_DEMO_S:.2f} s) — Abrupt Cutoff vs. Physical Reverb Tail")
axes[0].legend(loc="upper right", fontsize=8)
axes[0].grid(True, alpha=0.3)

# (2) Short-time 10 ms frame energy in dB (relative to 99.9% peak, matching VAD!)
win_s = 160  # 10 ms
n_f = (z1 - z0) // win_s
t_f = zoom_s[0] + (np.arange(n_f) + 0.5) * (win_s / FS)
ref_e = float(torch.quantile(torch.abs(sig_fix1[0]), 0.999).item() ** 2) + 1e-12
e_bug_db = 10.0 * np.log10(np.mean(sig_buggy[0, z0 : z0 + n_f * win_s].numpy().reshape(n_f, win_s) ** 2, axis=1) / ref_e + 1e-10)
e_fix_db = 10.0 * np.log10(np.mean(sig_fix1[0, z0 : z0 + n_f * win_s].numpy().reshape(n_f, win_s) ** 2, axis=1) / ref_e + 1e-10)
axes[1].plot(t_f, e_fix_db, color="tab:blue", lw=1.8, label="Fixed Full-Tail Energy [dB]")
axes[1].plot(t_f, e_bug_db, color="tab:red", lw=1.8, ls="--", label="Buggy Truncated Energy [dB]")
axes[1].axhline(VAD_THR_DB, color="orange", ls="-.", lw=1.3, label=f"Oracle VAD Threshold ({VAD_THR_DB:.0f} dB)")
axes[1].axvline(TURN_INTERVALS_S[0][1], color="k", ls=":", lw=1.5)
axes[1].axvline(TURN_INTERVALS_S[1][0], color="green", ls=":", lw=1.5)
axes[1].set_ylim(-85, 5)
axes[1].set_ylabel("Rel. Energy [dB]")
axes[1].legend(loc="lower left", fontsize=8)
axes[1].grid(True, alpha=0.3)

# (3) Side-by-side / Difference Log-Spectrogram (Fixed - Buggy) showing missing tail energy!
win_t = torch.hann_window(400)
S_bug = 20.0 * torch.log10(torch.abs(torch.stft(sig_buggy[0, z0:z1], 400, 80, window=win_t, return_complex=True)) + 1e-6).numpy()
S_fix = 20.0 * torch.log10(torch.abs(torch.stft(sig_fix1[0, z0:z1], 400, 80, window=win_t, return_complex=True)) + 1e-6).numpy()
im = axes[2].imshow(
    S_fix - S_bug,
    aspect="auto",
    origin="lower",
    extent=[zoom_s[0], zoom_s[1], 0, FS / 2000.0],
    vmin=0.0,
    vmax=45.0,
    cmap="magma",
)
axes[2].axvline(TURN_INTERVALS_S[0][1], color="cyan", ls=":", lw=1.5)
axes[2].axvline(TURN_INTERVALS_S[1][0], color="lime", ls=":", lw=1.5)
axes[2].set_xlabel("Time [s]")
axes[2].set_ylabel("Freq [kHz]")
axes[2].set_title("Missing Reverberant Tail Spectrogram Energy: |STFT(Fixed)|_dB - |STFT(Buggy)|_dB")
plt.colorbar(im, ax=axes[2], label="Missing Energy [dB]")

plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)


#%% Cell 4: Critical Coupled Effect — Reverberant VAD vs. Direct-Path-Aligned Clean VAD!
def compute_direct_path_clean_vad(
    dry_1d: torch.Tensor, rir: torch.Tensor, fs: int = 16000, thr_db: float = -30.0, min_on_s: float = 0.30
) -> tuple[torch.Tensor, int]:
    """Computes oracle VAD on anechoic clean speech and shifts it by mean direct-path delay."""
    clean_vad = vad_opt_fast_gen(
        dry_1d.unsqueeze(0).unsqueeze(0), fs=fs, thr=thr_db, min_on=min_on_s, mode="highpass", cutoff_freq=80.0
    ).squeeze()
    # Mean direct-path arrival sample across microphones
    dp_samples = int(round(torch.argmax(torch.abs(rir), dim=-1).float().mean().item()))
    shifted = torch.zeros_like(clean_vad)
    if dp_samples == 0:
        shifted = clean_vad.clone()
    elif dp_samples < clean_vad.shape[0]:
        shifted[dp_samples:] = clean_vad[:-dp_samples]
    return shifted, dp_samples


print(f"\n=== COUPLED ORACLE VAD STRETCH TABLE (thr={VAD_THR_DB} dB, min_on={VAD_MIN_ON_S} s, turn 1 offset={TURN_INTERVALS_S[0][1]:.2f} s) ===")
print(
    f"{'Acoustic Condition':<28} | {'DP Delay [ms]':>13} | {'Clean-VAD Off [s]':>17} | "
    f"{'Reverb-VAD Off [s]':>18} | {'Reverb Stretch [ms]':>19}"
)
print("-" * 107)

# Test single isolated turn (1.5 -> 4.5 s) so Turn 2 doesn't merge via morphological closing
single_turn_seg = [speech_segments[0]]
single_turn_int = [turn_sample_pairs[0]]

test_rirs = [
    ("PRA RT60 = 0.25 s", simRIR_shoebox_PRA(ROOM_DIMS, mic_pos, [src_pos], rt60=0.25, fs=FS).squeeze(0).float()),
    ("PRA RT60 = 0.40 s", simRIR_shoebox_PRA(ROOM_DIMS, mic_pos, [src_pos], rt60=0.40, fs=FS).squeeze(0).float()),
    ("PRA RT60 = 0.60 s", rir_pra),
    ("PRA RT60 = 0.80 s", simRIR_shoebox_PRA(ROOM_DIMS, mic_pos, [src_pos], rt60=0.80, fs=FS).squeeze(0).float()),
    ("BRUDEX rev_low (DOA 0)", rir_brudex_low),
    ("BRUDEX rev_medium (DOA 0)", load_brudex_rir_16k("medium", doa=0)),
    ("BRUDEX rev_high (DOA 0)", rir_brudex_high),
]

demo_vads = {}
for cond_name, rir_cur in test_rirs:
    dry_1, rev_full = render_fix1_dry_timeline(single_turn_seg, single_turn_int, rir_cur, total_samples, MICRO_FADE_MS, FS)
    rev_bug = render_buggy_current(single_turn_seg, single_turn_int, rir_cur, total_samples)

    vad_clean_dp, dp_samp = compute_direct_path_clean_vad(dry_1, rir_cur, FS, VAD_THR_DB, VAD_MIN_ON_S)
    vad_rev_full = vad_opt_fast_gen(rev_full.unsqueeze(0), fs=FS, thr=VAD_THR_DB, min_on=VAD_MIN_ON_S, mode="highpass", cutoff_freq=80.0).squeeze()
    vad_rev_bug = vad_opt_fast_gen(rev_bug.unsqueeze(0), fs=FS, thr=VAD_THR_DB, min_on=VAD_MIN_ON_S, mode="highpass", cutoff_freq=80.0).squeeze()

    # Last active sample of Turn 1
    off_clean = int(torch.nonzero(vad_clean_dp, as_tuple=True)[0][-1].item()) / FS
    off_rev = int(torch.nonzero(vad_rev_full, as_tuple=True)[0][-1].item()) / FS
    stretch_ms = (off_rev - off_clean) * 1000.0
    print(
        f"{cond_name:<28} | {dp_samp * 1000 / FS:>13.2f} | {off_clean:>17.3f} | "
        f"{off_rev:>18.3f} | {stretch_ms:>+19.1f}"
    )
    if cond_name == "PRA RT60 = 0.60 s":
        demo_vads = {
            "rev_full": rev_full,
            "vad_clean_dp": vad_clean_dp,
            "vad_rev_full": vad_rev_full,
            "vad_rev_bug": vad_rev_bug,
        }

# Plot VAD masks around offset t = 4.5 s on PRA RT60 = 0.60 s
z_off = (4.2, 5.2)
a0, a1 = int(z_off[0] * FS), int(z_off[1] * FS)
t_ax = np.arange(a0, a1) / FS

fig, ax = plt.subplots(figsize=(11, 4.2))
wf = demo_vads["rev_full"][0, a0:a1].numpy()
wf = wf / (np.max(np.abs(wf)) + 1e-12)
ax.plot(t_ax, wf, color="gray", alpha=0.55, lw=0.7, label="Fixed Full-Tail Reverb Waveform (ch0)")
ax.plot(t_ax, demo_vads["vad_rev_bug"][a0:a1].float().numpy() * 0.95, "r--", lw=2.0, label="Buggy Truncated + Reverb VAD (artificial cutoff)")
ax.plot(t_ax, demo_vads["vad_rev_full"][a0:a1].float().numpy() * 0.85, "orange", lw=2.2, label="Fixed Full-Tail + Reverb VAD (STRETCHED by tail!)")
ax.plot(t_ax, demo_vads["vad_clean_dp"][a0:a1].float().numpy() * 0.75, "b-", lw=2.2, label="Fixed Full-Tail + Direct-Path Clean VAD (PROPOSED)")
ax.axvline(TURN_INTERVALS_S[0][1], color="k", ls=":", lw=1.5, label="Physical Speaker Stop (4.50 s)")
ax.set_xlabel("Time [s]")
ax.set_ylabel("Normalized Waveform / VAD")
ax.set_title(f"Oracle VAD Alignment at Deactivation (PRA RT60={RT60_DEMO_S:.2f} s, thr={VAD_THR_DB} dB)")
ax.legend(loc="upper right", fontsize=8.5)
ax.grid(True, alpha=0.3)
plt.tight_layout()
if SHOW_PLOTS:
    plt.show()
else:
    plt.close(fig)
