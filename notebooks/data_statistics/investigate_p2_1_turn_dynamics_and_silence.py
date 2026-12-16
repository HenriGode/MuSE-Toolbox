#%% [markdown]
# # Phase 2 (`P2-1`) Inspection & Listening Booth: Turn-Taking Dynamics & Clean Silence Compression
#
# Interactive `#%%` cell script to inspect, print, visualize, and **listen** side-by-side to:
# 1. **Clean Speech Silence Handling (Cell 2):**
#    - **Current (`remove_silence=False`)**: Raw continuous `LibriSpeech` stream (~27% internal silences `> 0.25 s`).
#    - **Legacy Naive (`remove_silence=True` in `librispeech.py`)**: Hard `wav[vad_mask]` indexing (`0 ms` gaps, splice clicks, and `max_pool1d` boundary erosion).
#    - **Proposed (`compress_clean_silences`)**: $O(N)$ active-run detection + protective `±50 ms` collar + `10 ms` half-Hann crossfade inside quiet collars (retaining natural `~90 ms < 0.25 s` breath micro-pauses with ~99% contiguous oracle VAD coverage and zero clicks).
# 2. **Activity Pattern Printing & Gantt Schedules (Cell 3):**
#    - Prints chronological event logs, episode floor-partition transitions, per-speaker turn intervals, and ASCII Gantt timelines comparing the **Current Uniform Random Walk** (`[0.05, 10.0] s`) against the **Proposed Simplified Coupled-Floor Model** across natural, calm, and lively scenarios.
# 3. **Full Multi-Channel Acoustic Scenario Rendering (Cells 4 & 5):**
#    - Renders full `120 s` scenarios using real `LibriSpeech` speech + either **`PRA-ANF` (`Circ8` shoebox hybrid ISM+RT + `ANF` diffuse `DEMAND` noise)** or **`BRUDEX` (6-ch KEMAR dummy-head measured RIRs + recorded room noise)**, keeping identical speakers, RIRs, SIRs, noise, and SNR between **Current** and **Proposed**.
#    - Plots per-speaker scheduled turns vs. actual clean speech & direct-path oracle VAD, scheduled vs. actual $K_t$ timelines (plus episode regime spans), and mixture spectrograms.
# 4. **Interactive Listening Booth & WAV Export (Cell 6, commented out by default):**
#    - Inline `IPython.display.Audio` players + exported `.wav` files if uncommented.
# 5. **Corpus-Level Statistical Comparison vs. Real Empirical `AMI` (Cell 7):**
#    - Compares 6 empirical distributions against all 168 real `AMI` meetings + `AMI 170% Aug`: class shares $K=0..4$, overlap duration CDFs, all-state segment duration CDFs, `events/min` histograms (including the `0–20/min` low-transition tail), individual turn-length CDFs, and speaker-to-speaker turn-taking $\Delta t$ CDFs.

#%% Cell 1: Imports & User-Adjustable Configuration
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import matplotlib

IN_INTERACTIVE = bool(
    "ipykernel" in sys.modules
    or "IPython" in sys.modules
    or "VSCODE_PID" in os.environ
)
if __name__ == "__main__" and "--no-show" in sys.argv:
    matplotlib.use("Agg")
    IN_INTERACTIVE = False

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import soundfile as sf
import torch
import torchaudio

REPO_ROOT = Path("/data4/Henri/MuSE-Toolbox")
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from muse_toolbox.data.databases.brudex_dbs import BrudexNoiseDB, BrudexRIRsDB, get_brudex_mic_pos
from muse_toolbox.data.databases.demand import DemandDatabase
from muse_toolbox.data.databases.librispeech import LibrispeechDatabase
from muse_toolbox.data.datamodules.PRA_ANF import AnfNoiseDB, PraRIRsDB
from muse_toolbox.data.simulation.microphone_array import MicrophoneArray
from muse_toolbox.utils import (
    STFTtransform,
    convolve_clean2microphone,
    db2amp,
    loop_noise_equal_power,
    normalize_components,
    vad_opt_fast_gen,
)

# ==============================================================================
# USER CONFIGURATION KNOBS (Adjust freely and re-run cells!)
# ==============================================================================
DATASET_ACOUSTICS: str = "pra_anf"  # "pra_anf" (Circ8 shoebox + ANF DEMAND) | "brudex" (6-ch KEMAR + room noise)
SPLIT: str = "test"                 # "train" | "val" | "test"
SCENARIO_SEED: int = 777            # Change seed (e.g. 777, 42, 101, 2026) to explore different speakers/rooms/turns
DURATION_S: float = 120.0           # Scenario duration [s] (switching back to 120 s allows ~5-6 drifting episodes/file!)
FS: int = 16000                     # Sampling rate [Hz]
MAX_SOURCES: int = 4                # Number of conversational participants in scenario
SNR_DB: float = 15.0                # Scenario SNR [dB] (Phase 1 range: [5.0, 25.0] dB)
SIR_STD_DB: float = 4.0             # Clamped zero-mean Gaussian SIR std [dB] in [-10, +10] dB

# Acoustic parameters when DATASET_ACOUSTICS == "pra_anf"
PRA_ROOM_DIMS: list[float] = [6.8, 5.4, 3.1]  # [L, W, H] in meters
PRA_RT60_S: float = 0.45                      # Target RT60 [s]

# Acoustic parameters when DATASET_ACOUSTICS == "brudex"
BRUDEX_REVERB: str = "medium"                 # "low" (~0.31s) | "medium" (~0.51s) | "high" (~1.30s)
BRUDEX_DOAS: list[int] = [0, 30, -60, 120]    # Disjoint test DOAs (or choose from [-150,-120,-90,-30,60,90,150,180])
BRUDEX_NOISE_TYPE: str = "cafeteria"          # "babble" | "white" | "cafeteria"

# Optional overrides for Cell 4/5 proposed example:
#   None -> draw uniformly from F in {1..MAX_SOURCES} and log-uniformly from turn_duration_median_range_s (recommended!)
INSPECT_INITIAL_FLOORS_OVERRIDE: int | None = None
INSPECT_TURN_MEDIAN_S_OVERRIDE: float | None = None

# Proposed Silence-Compression Knobs (Part a)
VAD_THR_DB: float = -30.0           # Clean speech & oracle energy threshold [dB] relative to 99.9th quantile
ORACLE_BRIDGE_S: float = 0.25       # Phase-1 neglect_silence4oracle_sa [s]
CLEAN_SPEECH_COLLAR_S: float = 0.05 # 50 ms protective collar around active speech runs (~90 ms < 0.25 s breath gap)
CLEAN_SPEECH_CROSSFADE_S: float = 0.01  # 10 ms half-Hann crossfade inside quiet collars (zero clicks)


# Proposed Simplified Coupled-Floor Conversational Scheduler Knobs (Part b)
@dataclass
class ConversationalTurnConfig:
    """Minimal round-number hyperparameters for the coupled-floor conversational turn generator."""

    initial_noise_range_s: tuple[float, float] = (0.5, 3.0)
    episode_duration_range_s: tuple[float, float] = (15.0, 30.0)
    episode_stay_prob: float = 0.5
    turn_duration_median_range_s: tuple[float, float] = (2.5, 15.0)
    turn_duration_log_std: float = 1.0
    handoff_overlap_prob: float = 0.5
    handoff_overlap_median_s: float = 0.5
    handoff_gap_median_s: float = 1.5
    handoff_log_std: float = 1.0
    backchannel_prob: float = 0.5
    backchannel_median_s: float = 0.5
    backchannel_log_std: float = 0.5
    min_turn_duration_s: float = 0.25
    min_same_speaker_gap_s: float = 0.35


CONV_CFG = ConversationalTurnConfig()

# Listening & Output Export Knobs
LISTEN_WINDOW_S: tuple[float, float] = (0.0, 120.0) # Slice [t_start, t_end] in seconds for inline audio players
LISTEN_STEREO: bool = True                          # True -> stereo pair ([0,4] on Circ8, [4,5] IE binaural on BRUDEX)
EXPORT_WAVS: bool = False                           # Cell 6 is commented out; set True if you uncomment Cell 6
OUT_DIR: Path = (
    REPO_ROOT
    / "outputs"
    / "analysis"
    / "p2_1_turn_dynamics_inspection"
    / f"{DATASET_ACOUSTICS}_{SPLIT}_seed{SCENARIO_SEED}_unified_T{int(DURATION_S)}"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SPEAKER_COLORS: list[str] = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def show_fig(fig: plt.Figure, save_name: str | None = None) -> None:
    """Saves figure preview PNG and renders inline in Antigravity / IPython cells."""
    if save_name is not None:
        png_path = OUT_DIR / save_name
        fig.savefig(png_path, dpi=180, bbox_inches="tight")
        print(f"Saved figure -> {png_path}")
    if IN_INTERACTIVE:
        try:
            from IPython.display import display

            display(fig)
        except Exception:
            plt.show()
    plt.close(fig)


def present_audio(
    waveform: torch.Tensor | np.ndarray,
    label: str,
    filename: str | None = None,
    fs: int = FS,
    window_s: tuple[float, float] | None = LISTEN_WINDOW_S,
    normalize_for_player: bool = False,
) -> Path | None:
    """Saves WAV to disk and displays an inline playable Audio widget in interactive cells."""
    arr = (
        waveform.detach().cpu().float().numpy()
        if isinstance(waveform, torch.Tensor)
        else np.asarray(waveform, dtype=np.float32)
    )
    if arr.ndim == 1:
        arr_2d = arr[None, :]
    else:
        arr_2d = arr

    if window_s is not None:
        i0 = max(0, int(round(window_s[0] * fs)))
        i1 = min(arr_2d.shape[1], int(round(window_s[1] * fs)))
        arr_2d = arr_2d[:, i0:i1]

    # Peak-protect (without distorting relative levels unless normalize_for_player=True)
    peak = float(np.max(np.abs(arr_2d))) if arr_2d.size > 0 else 0.0
    play_arr = arr_2d.copy()
    if normalize_for_player and peak > 1e-8:
        play_arr = 0.85 * (play_arr / peak)
    elif peak > 0.98:
        play_arr = 0.98 * (play_arr / peak)

    saved_path: Path | None = None
    if EXPORT_WAVS and filename is not None:
        saved_path = OUT_DIR / filename
        sf.write(str(saved_path), play_arr.T, samplerate=fs, subtype="PCM_16")

    rms_dbfs = 20.0 * math.log10(float(np.sqrt(np.mean(arr_2d**2))) + 1e-12)
    path_note = f" | WAV: {saved_path}" if saved_path is not None else ""
    print(f"🔊 {label:<56s} | RMS={rms_dbfs:6.1f} dBFS | Peak={peak:.3f}{path_note}")

    if IN_INTERACTIVE:
        try:
            from IPython.display import Audio, HTML, display

            display(HTML(f"<b>{label}</b> <small>(RMS: {rms_dbfs:.1f} dBFS)</small>"))
            # IPython Audio expects (N,) for mono or (2, N) for stereo
            audio_in = play_arr[0] if play_arr.shape[0] == 1 else play_arr[:2]
            display(Audio(data=audio_in, rate=fs, normalize=False))
        except Exception:
            pass
    return saved_path


print(
    f"Ready! Acoustics='{DATASET_ACOUSTICS}', split='{SPLIT}', seed={SCENARIO_SEED}, "
    f"duration={DURATION_S}s, initial_floors_override={INSPECT_INITIAL_FLOORS_OVERRIDE}, "
    f"turn_median_override={INSPECT_TURN_MEDIAN_S_OVERRIDE}\n"
    f"Output folder: {OUT_DIR}"
)


#%% Cell 2: Clean Speech Silence-Handling Comparison (Raw vs. Legacy remove_silence vs. Proposed Collar Compression)
def detect_active_runs_o_n(
    wav_1d: torch.Tensor,
    fs: int = FS,
    thr_db: float = -30.0,
    cutoff_hz: float = 80.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Detects sample-level active speech runs [start, end) in O(N) without max_pool1d edge erosion."""
    if wav_1d.numel() == 0:
        empty = torch.empty(0, dtype=torch.long)
        return empty, empty, torch.zeros(0, dtype=torch.bool)

    hp = torchaudio.functional.highpass_biquad(
        wav_1d.unsqueeze(0).float(), fs, cutoff_hz
    ).squeeze(0)
    ref_peak = torch.quantile(torch.abs(hp), 0.999)
    thr_lin = 10.0 ** (thr_db / 10.0)
    raw_vad = (hp.pow(2) / (ref_peak.pow(2) + 1e-16)) >= thr_lin

    padded = torch.nn.functional.pad(raw_vad.to(torch.int8), (1, 1), value=0)
    diffs = padded[1:] - padded[:-1]
    starts = torch.nonzero(diffs == 1, as_tuple=False).squeeze(-1)
    ends = torch.nonzero(diffs == -1, as_tuple=False).squeeze(-1)
    return starts, ends, hp


def close_short_gaps_o_n(raw_vad: torch.Tensor, min_gap_samples: int) -> torch.Tensor:
    """Bridges internal False gaps <= min_gap_samples in pure vectorized O(N) time via index_add_ + cumsum."""
    if min_gap_samples <= 1 or raw_vad.numel() == 0:
        return raw_vad.clone()
    padded = torch.nn.functional.pad(raw_vad.to(torch.int8), (1, 1), value=0)
    diffs = padded[1:] - padded[:-1]
    starts = torch.nonzero(diffs == 1, as_tuple=False).squeeze(-1)
    ends = torch.nonzero(diffs == -1, as_tuple=False).squeeze(-1)
    if starts.numel() <= 1:
        return raw_vad.clone()
    gap_s = ends[:-1]
    gap_e = starts[1:]
    keep = (gap_e - gap_s) <= min_gap_samples
    gs = gap_s[keep]
    ge = gap_e[keep]
    if gs.numel() == 0:
        return raw_vad.clone()
    delta = torch.zeros(raw_vad.numel() + 1, dtype=torch.int32, device=raw_vad.device)
    ones = torch.ones_like(gs, dtype=torch.int32)
    delta.index_add_(0, gs, ones)
    delta.index_add_(0, ge, -ones)
    return raw_vad | (torch.cumsum(delta[:-1], dim=0) > 0)


def compress_clean_silences(
    wav_1d: torch.Tensor,
    fs: int = FS,
    thr_db: float = VAD_THR_DB,
    collar_s: float = CLEAN_SPEECH_COLLAR_S,
    crossfade_s: float = CLEAN_SPEECH_CROSSFADE_S,
) -> torch.Tensor:
    """Proposed P2-1(a): Collar-protected silence compression with half-Hann crossfading inside quiet collars.

    - Preserves +-collar_s (~50 ms) around every active speech run so soft unvoiced plosives/fricatives
      are never clipped and natural intra-phrase pauses <= ~100 ms remain bit-exact untouched.
    - Excises dead-air silences > 2*collar_s and crossfades (10 ms) inside the quiet collars, leaving a
      natural ~90 ms (< 0.25 s) breath micro-pause with zero splice clicks.
    """
    n_total = int(wav_1d.numel())
    if n_total == 0:
        return wav_1d

    starts, ends, _ = detect_active_runs_o_n(wav_1d, fs=fs, thr_db=thr_db)
    if starts.numel() == 0:
        return wav_1d[:0]

    collar = int(round(collar_s * fs))
    cf_samples = int(round(crossfade_s * fs))

    # Expand active runs by protective collar and merge overlapping/touching runs
    s_list = starts.tolist()
    e_list = ends.tolist()
    merged: list[tuple[int, int]] = []
    for s_raw, e_raw in zip(s_list, e_list):
        s_pad = max(0, int(s_raw) - collar)
        e_pad = min(n_total, int(e_raw) + collar)
        if merged and s_pad <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_pad))
        else:
            merged.append((s_pad, e_pad))

    # Stitch merged islands using half-Hann crossfade inside the quiet collar margins
    collected: list[torch.Tensor] = []
    for s_pad, e_pad in merged:
        chunk = wav_1d[s_pad:e_pad]
        if chunk.numel() > 0:
            LibrispeechDatabase._append_with_crossfade(collected, chunk, cf_samples)

    if not collected:
        return wav_1d[:0]
    return torch.cat(collected, dim=0) if len(collected) > 1 else collected[0]


def load_proposed_clean_stream_slice(
    ls_db: LibrispeechDatabase,
    split: str,
    speaker_id: str,
    start_frame: int,
    required_samples: int,
    target_fs: int = FS,
) -> torch.Tensor:
    """Loads >= required_samples of collar-compressed clean speech from a speaker stream."""
    # Pull with a 1.75x buffer so trimming ~27% dead air still yields >= required_samples in one pass
    raw_pull = int(math.ceil(required_samples * 1.75)) + target_fs
    collected: list[torch.Tensor] = []
    got = 0
    cursor = start_frame
    cf_samples = int(round(CLEAN_SPEECH_CROSSFADE_S * target_fs))
    stream_len = ls_db.get_speaker_stream_lengths(split)[speaker_id]

    for _ in range(6):
        raw_chunk = ls_db.load_speaker_stream_slice(
            split=split,
            speaker_id=speaker_id,
            start_frame=cursor,
            required_samples=raw_pull,
            target_fs=target_fs,
            remove_silence=False,
        )
        comp = compress_clean_silences(raw_chunk, fs=target_fs)
        if comp.numel() > 0:
            got += LibrispeechDatabase._append_with_crossfade(collected, comp, cf_samples)
        if got >= required_samples:
            break
        cursor = (cursor + raw_pull) % max(stream_len, 1)

    if not collected:
        return torch.zeros(required_samples, dtype=torch.float32)
    out = torch.cat(collected, dim=0) if len(collected) > 1 else collected[0]
    if out.numel() < required_samples:
        out = torch.nn.functional.pad(out, (0, required_samples - out.numel()))
    return out[:required_samples].contiguous()


# --- Run 15-second single-speaker clean silence comparison ---
ls_db = LibrispeechDatabase(root_dir=REPO_ROOT / "data" / "databases", signal_lengths=DURATION_S)
ls_db.prepare_data()
speaker_lengths = ls_db.get_speaker_stream_lengths(SPLIT)
all_spk_ids = sorted(speaker_lengths.keys())

rng_demo = random.Random(SCENARIO_SEED)
demo_spk = all_spk_ids[0]
demo_start = rng_demo.randint(0, speaker_lengths[demo_spk] - 1)
DEMO_CLEAN_S = 15.0
demo_samples = int(round(DEMO_CLEAN_S * FS))

clean_raw = ls_db.load_speaker_stream_slice(
    SPLIT, demo_spk, demo_start, demo_samples, FS, remove_silence=False
)
clean_legacy = ls_db.load_speaker_stream_slice(
    SPLIT,
    demo_spk,
    demo_start,
    demo_samples,
    FS,
    remove_silence=True,
    vad_thr_db=VAD_THR_DB,
    bridge_gaps_s=ORACLE_BRIDGE_S,
)
clean_proposed = load_proposed_clean_stream_slice(
    ls_db, SPLIT, demo_spk, demo_start, demo_samples, FS
)

print(f"\n=== CELL 2: SINGLE-SPEAKER CLEAN SPEECH SILENCE COMPARISON (Speaker {demo_spk}, {DEMO_CLEAN_S:.1f} s) ===")
print(
    f"{'Mode':<42} | {'Raw -30dB Duty':>14} | {'Oracle 0.25s VAD':>16} | {'Mid-Turn Dropouts':>17} | {'Max Sample Jump':>15}"
)
print("-" * 116)

clean_demo_traces: list[tuple[str, torch.Tensor, torch.Tensor, str]] = []
for mode_label, wav_1d, fname in [
    ("1. Current (remove_silence=False)", clean_raw, "cell2_clean_1_current_raw.wav"),
    ("2. Legacy Naive (remove_silence=True)", clean_legacy, "cell2_clean_2_legacy_hard_cut.wav"),
    ("3. Proposed (Collar + 10ms Crossfade)", clean_proposed, "cell2_clean_3_proposed_collar.wav"),
]:
    _, _, hp = detect_active_runs_o_n(wav_1d, fs=FS, thr_db=VAD_THR_DB)
    ref_pk = torch.quantile(torch.abs(hp), 0.999)
    raw_mask = (hp.pow(2) / (ref_pk.pow(2) + 1e-16)) >= (10.0 ** (VAD_THR_DB / 10.0))
    oracle_mask = close_short_gaps_o_n(raw_mask, int(round(ORACLE_BRIDGE_S * FS)))

    # Count internal False dropouts inside oracle_mask
    pad_m = torch.nn.functional.pad(oracle_mask.to(torch.int8), (1, 1), value=0)
    n_runs = int(torch.sum((pad_m[1:] - pad_m[:-1]) == 1).item())
    dropouts = max(0, n_runs - 1)
    max_jump = float(torch.max(torch.abs(wav_1d[1:] - wav_1d[:-1])).item())
    print(
        f"{mode_label:<42} | {100.0*raw_mask.float().mean().item():>13.1f}% | "
        f"{100.0*oracle_mask.float().mean().item():>15.1f}% | {dropouts:>17d} | {max_jump:>15.4f}"
    )
    clean_demo_traces.append((mode_label, wav_1d, oracle_mask, fname))

fig, axes = plt.subplots(3, 1, figsize=(13, 6.2), sharex=True)
t_demo = np.arange(demo_samples) / FS
for ax, (mode_label, wav_1d, oracle_mask, _) in zip(axes, clean_demo_traces):
    w_np = wav_1d.numpy()
    w_norm = w_np / (np.max(np.abs(w_np)) + 1e-12)
    ax.plot(t_demo, w_norm, color="#2b5c8f", lw=0.6, alpha=0.8, label="Clean Waveform (norm)")
    ax.fill_between(
        t_demo,
        -1.0,
        1.0,
        where=~oracle_mask.numpy(),
        color="#d62728",
        alpha=0.18,
        label="Unplanned Mid-Turn VAD Dropout (>0.25s silence)",
    )
    ax.plot(t_demo, oracle_mask.float().numpy() * 0.88, color="#2ca02c", lw=1.6, label="Oracle 0.25s VAD")
    ax.set_ylim(-1.08, 1.08)
    ax.set_ylabel("Amp / VAD")
    ax.set_title(mode_label, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.25)
axes[0].legend(loc="upper right", ncol=3, fontsize=8.5)
axes[-1].set_xlabel("Time within Scheduled Continuous Turn [s]")
plt.tight_layout()
show_fig(fig, "cell2_clean_silence_comparison.png")

print("\n--- Listen to the 3 Clean Speech Modes (15 s continuous turn) ---")
for mode_label, wav_1d, _, fname in clean_demo_traces:
    present_audio(wav_1d, mode_label, filename=fname, window_s=None, normalize_for_player=True)


#%% Cell 3: Activity Pattern Generators & Printed Turn Schedules (Current vs. Proposed 3 Regimes)
def generate_current_random_walk_events(
    source_ids: list[str],
    duration_s: float,
    rng: random.Random,
    init_noise_range_s: tuple[float, float] = (0.5, 3.0),
    tbe_range_s: tuple[float, float] = (0.05, 10.0),
) -> list[dict[str, Any]]:
    """Exact replica of BaseScenarioGenerator._generate_activation_pattern (Phase 1 baseline)."""
    event_log: list[dict[str, Any]] = []
    available = list(source_ids)
    active: list[str] = []
    t = rng.uniform(*init_noise_range_s)
    max_event_time = duration_s - tbe_range_s[0]

    while t < max_event_time:
        actions: list[str] = []
        if len(active) < len(source_ids) and available:
            actions.append("activation")
        if active:
            actions.append("deactivation")
        if not actions:
            break
        act = rng.choice(actions)
        if act == "activation":
            ev_type = 1
            sid = rng.choice(available)
            active.append(sid)
            available.remove(sid)
        else:
            ev_type = -1
            sid = rng.choice(active)
            available.append(sid)
            active.remove(sid)
        event_log.append(
            {
                "time": float(t),
                "type": ev_type,
                "source_id": sid,
                "num_sources": len(active),
                "active_sources": list(active),
            }
        )
        t += rng.uniform(*tbe_range_s)
    return event_log


def _log_uniform(rng: random.Random, low: float, high: float) -> float:
    """Samples from a log-uniform distribution on [low, high] (heavy-tailed toward short durations)."""
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _try_add_speaker_interval(
    tracks: dict[str, list[tuple[float, float]]],
    sid: str,
    t0: float,
    t1: float,
    duration_s: float,
    min_gap_s: float,
    min_dur_s: float,
) -> bool:
    """Adds [t0, t1) to tracks[sid] if >= min_dur_s and separated by >= min_gap_s from same speaker's turns."""
    t0 = max(0.0, float(t0))
    t1 = min(float(duration_s), float(t1))
    if t1 - t0 < min_dur_s:
        return False
    for a, b in tracks[sid]:
        if not (t1 + min_gap_s <= a or t0 >= b + min_gap_s):
            return False
    tracks[sid].append((t0, t1))
    tracks[sid].sort()
    return True


def _sample_log_normal(
    rng: random.Random,
    median_val: float,
    log_std: float,
    min_val: float = 0.0,
) -> float:
    """Samples a Log-Normal variate parameterized by median and log-space standard deviation."""
    val = float(median_val) * math.exp(rng.gauss(0.0, float(log_std)))
    return max(float(min_val), val)


def _partition_speakers_into_floors(
    shuffled_sids: list[str],
    num_floors: int,
) -> tuple[list[list[str]], str]:
    """Divides shuffled_sids evenly across F concurrent conversational floors."""
    f_clamped = max(1, min(len(shuffled_sids), int(num_floors)))
    groups = [shuffled_sids[i::f_clamped] for i in range(f_clamped)]
    if len(shuffled_sids) == 4:
        labels = {
            1: "F=1 (Group 4)",
            2: "F=2 (Dyads 2+2)",
            3: "F=3 (2+1+1)",
            4: "F=4 (4 Indep.)",
        }
        return groups, labels[f_clamped]
    sizes = "+".join(str(len(g)) for g in groups)
    return groups, f"F={f_clamped} ({sizes})"


def _run_conversational_floor(
    tracks: dict[str, list[tuple[float, float]]],
    group_sids: list[str],
    t_start: float,
    t_stop: float,
    turn_median_s: float,
    duration_s: float,
    rng: random.Random,
    cfg: ConversationalTurnConfig,
    explicit_handoff_dts: list[float] | None = None,
) -> None:
    """Runs one conversational floor over a group (len>=2) or independent solo speaker (len==1)."""
    t = t_start
    if len(group_sids) == 1:
        sid = group_sids[0]
        while t < min(t_stop, duration_s - cfg.min_turn_duration_s):
            dur = _sample_log_normal(
                rng,
                turn_median_s,
                cfg.turn_duration_log_std,
                min_val=cfg.min_turn_duration_s,
            )
            t_end = min(duration_s, t + dur)
            _try_add_speaker_interval(
                tracks,
                sid,
                t,
                t_end,
                duration_s,
                min_gap_s=cfg.min_same_speaker_gap_s,
                min_dur_s=cfg.min_turn_duration_s,
            )
            gap = _sample_log_normal(
                rng,
                cfg.handoff_gap_median_s,
                cfg.handoff_log_std,
                min_val=cfg.min_same_speaker_gap_s,
            )
            t = t_end + gap
        return

    cur_sid = rng.choice(group_sids)
    while t < min(t_stop, duration_s - cfg.min_turn_duration_s):
        dur = _sample_log_normal(
            rng,
            turn_median_s,
            cfg.turn_duration_log_std,
            min_val=cfg.min_turn_duration_s,
        )
        t_end = min(duration_s, t + dur)
        if t_end - t < cfg.min_turn_duration_s:
            break
        _try_add_speaker_interval(
            tracks,
            cur_sid,
            t,
            t_end,
            duration_s,
            min_gap_s=cfg.min_same_speaker_gap_s,
            min_dur_s=cfg.min_turn_duration_s,
        )
        others = [s for s in group_sids if s != cur_sid]
        span = t_end - t
        if others and span > 1.0 and rng.random() < cfg.backchannel_prob:
            bc_sid = rng.choice(others)
            bc_t0 = rng.uniform(t + 0.20, max(t + 0.25, t_end - 0.15))
            bc_dur = _sample_log_normal(
                rng,
                cfg.backchannel_median_s,
                cfg.backchannel_log_std,
                min_val=cfg.min_turn_duration_s,
            )
            _try_add_speaker_interval(
                tracks,
                bc_sid,
                bc_t0,
                min(t_end, bc_t0 + bc_dur),
                duration_s,
                min_gap_s=cfg.min_same_speaker_gap_s,
                min_dur_s=cfg.min_turn_duration_s,
            )

        if rng.random() < cfg.handoff_overlap_prob:
            ov = min(
                0.8 * span,
                _sample_log_normal(
                    rng,
                    cfg.handoff_overlap_median_s,
                    cfg.handoff_log_std,
                ),
            )
            dt = -ov
        else:
            dt = _sample_log_normal(
                rng,
                cfg.handoff_gap_median_s,
                cfg.handoff_log_std,
            )

        if explicit_handoff_dts is not None:
            explicit_handoff_dts.append(float(dt))
        if others:
            cur_sid = rng.choice(others)
        t = t_end + dt


def intervals_to_event_log(
    tracks: dict[str, list[tuple[float, float]]],
    duration_s: float,
) -> list[dict[str, Any]]:
    """Converts per-speaker (t_on, t_off) intervals into BaseScenarioGenerator's chronological event_log."""
    raw_boundaries: list[tuple[float, int, str]] = []
    for sid, ivs in tracks.items():
        for t_on, t_off in ivs:
            raw_boundaries.append((float(t_on), 1, sid))
            if t_off < duration_s - 1e-6:
                raw_boundaries.append((float(t_off), -1, sid))

    # Sort chronologically; process deactivations (-1) before activations (+1) at identical timestamps
    raw_boundaries.sort(key=lambda item: (item[0], item[1]))
    active: list[str] = []
    event_log: list[dict[str, Any]] = []
    for t_ev, ev_type, sid in raw_boundaries:
        if ev_type == 1 and sid not in active:
            active.append(sid)
        elif ev_type == -1 and sid in active:
            active.remove(sid)
        else:
            continue
        event_log.append(
            {
                "time": t_ev,
                "type": ev_type,
                "source_id": sid,
                "num_sources": len(active),
                "active_sources": list(active),
            }
        )
    return event_log


def generate_proposed_conversational_events(
    source_ids: list[str],
    duration_s: float,
    rng: random.Random,
    cfg: ConversationalTurnConfig = CONV_CFG,
    initial_floors_override: int | None = None,
    turn_median_override: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Proposed P2-1(b): Simplified round-number coupled-floor conversational turn generator."""
    tracks: dict[str, list[tuple[float, float]]] = {sid: [] for sid in source_ids}
    turn_median_s = (
        float(turn_median_override)
        if turn_median_override is not None
        else _log_uniform(rng, *cfg.turn_duration_median_range_s)
    )
    num_floors = (
        max(1, min(len(source_ids), int(initial_floors_override)))
        if initial_floors_override is not None
        else rng.randint(1, max(1, len(source_ids)))
    )
    shuffled = list(source_ids)
    rng.shuffle(shuffled)
    t_ep = rng.uniform(*cfg.initial_noise_range_s)

    episodes: list[dict[str, Any]] = []
    explicit_handoff_dts: list[float] = []
    while t_ep < duration_s - 0.5:
        ep_len = rng.uniform(*cfg.episode_duration_range_s)
        t_next = min(duration_s, t_ep + ep_len)
        groups, f_label = _partition_speakers_into_floors(shuffled, num_floors)
        episodes.append(
            {
                "t_start": float(t_ep),
                "t_end": float(t_next),
                "num_floors": len(groups),
                "floor_label": f_label,
                "groups": [list(g) for g in groups],
            }
        )
        for g_idx, grp in enumerate(groups):
            latest_busy = max((tracks[s][-1][1] for s in grp if tracks[s]), default=0.0)
            stagger = rng.uniform(0.0, 2.0) if (latest_busy == 0.0 and g_idx > 0) else 0.0
            t_floor = max(t_ep, latest_busy) + stagger
            _run_conversational_floor(
                tracks,
                grp,
                t_floor,
                t_next,
                turn_median_s,
                duration_s,
                rng,
                cfg,
                explicit_handoff_dts=explicit_handoff_dts,
            )
        t_ep = t_next
        if len(source_ids) > 1 and rng.random() >= cfg.episode_stay_prob:
            num_floors = max(1, min(len(source_ids), num_floors + rng.choice([-1, 1])))
            rng.shuffle(shuffled)

    meta_info = {
        "initial_floors": int(episodes[0]["num_floors"]) if episodes else int(num_floors),
        "turn_median_s": float(turn_median_s),
        "episodes": episodes,
        "explicit_handoff_dts": explicit_handoff_dts,
    }
    return intervals_to_event_log(tracks, duration_s), meta_info


def event_log_to_speaker_intervals(
    event_log: list[dict[str, Any]],
    source_ids: list[str],
    duration_s: float,
) -> dict[str, list[tuple[float, float]]]:
    """Extracts per-speaker [(t_on, t_off), ...] intervals from an event_log."""
    raw_times: dict[str, list[float]] = {sid: [] for sid in source_ids}
    for ev in event_log:
        raw_times[ev["source_id"]].append(float(ev["time"]))
    out: dict[str, list[tuple[float, float]]] = {}
    for sid in source_ids:
        ts = sorted(raw_times[sid])
        if len(ts) % 2 != 0:
            ts.append(duration_s)
        out[sid] = [(ts[i], ts[i + 1]) for i in range(0, len(ts), 2) if ts[i + 1] > ts[i]]
    return out


def print_activity_pattern_summary(
    title: str,
    event_log: list[dict[str, Any]],
    source_ids: list[str],
    duration_s: float = DURATION_S,
    max_events_to_print: int = 24,
    episodes: list[dict[str, Any]] | None = None,
) -> None:
    """Prints episode partition timeline, ASCII Gantt chart, per-speaker turn table, and event log."""
    ivs = event_log_to_speaker_intervals(event_log, source_ids, duration_s)
    width = 60  # Fixed 60-col ASCII timeline (each char = duration_s / 60 s, i.e. 2 s at 120 s)
    print(f"\n{'=' * 104}")
    print(f"📋 {title}  |  Scheduled Events: {len(event_log)} ({len(event_log) * 60.0 / duration_s:.1f} events/min)")
    print(f"{'=' * 104}")

    if episodes:
        ep_strs = [
            f"[{ep['t_start']:5.1f}–{ep['t_end']:5.1f}s] {ep['floor_label']}"
            for ep in episodes
        ]
        print("Episodes  : " + "  ->  ".join(ep_strs))

    # 1. ASCII Timeline
    tick_step = max(10, int(round(duration_s / 6.0)))
    header = f"Time [s]  : {'0':<10s}" + "".join(
        f"{t:<10d}" if t < int(duration_s) else f"{t}"
        for t in range(tick_step, int(duration_s) + 1, tick_step)
    )
    print(header)
    k_per_col = [0] * width
    for sid in source_ids:
        row = ["·"] * width
        covered_cols: set[int] = set()
        for t0, t1 in ivs[sid]:
            c0 = max(0, min(width - 1, int(math.floor(t0 / duration_s * width))))
            c1 = max(c0 + 1, min(width, int(math.ceil(t1 / duration_s * width))))
            char = "▪" if (t1 - t0) < 1.0 else "█"
            for c in range(c0, c1):
                if row[c] != "█":
                    row[c] = char
                covered_cols.add(c)
        for c in covered_cols:
            k_per_col[c] += 1
        tot_s = sum(b - a for a, b in ivs[sid])
        n_short = sum(1 for a, b in ivs[sid] if (b - a) < 1.0)
        print(
            f"{sid:<10s}: |{''.join(row)}|  ({len(ivs[sid]):2d} turns, {n_short:2d} <1s, {tot_s:5.1f}s total)"
        )
    k_str = "".join(str(min(k, 9)) if k > 0 else "·" for k in k_per_col)
    print(f"Sched K_t : |{k_str}|")

    # 2. Chronological event table
    print(f"\n  {'#':>3} | {'Time [s]':>8} | {'Action':<14} | {'Speaker':<10} | {'New K':>5} | {'Active Speakers'}")
    print("  " + "-" * 78)
    for idx, ev in enumerate(event_log[:max_events_to_print]):
        act_str = "+1 ON " if ev["type"] == 1 else "-1 OFF"
        print(
            f"  {idx + 1:>3d} | {ev['time']:>8.2f} | {act_str:<14} | {ev['source_id']:<10} | "
            f"{ev['num_sources']:>5d} | {', '.join(ev['active_sources']) or '(silence)'}"
        )
    if len(event_log) > max_events_to_print:
        print(f"  ... ({len(event_log) - max_events_to_print} more events up to {duration_s:.1f} s)")


demo_sids = [f"Spk_{i}" for i in range(MAX_SOURCES)]
cur_events = generate_current_random_walk_events(demo_sids, DURATION_S, random.Random(SCENARIO_SEED))
print_activity_pattern_summary(
    f"CURRENT PHASE-1: Uniform Random Walk (tbe ∈ [0.05, 10.0] s, T={DURATION_S:.0f}s)",
    cur_events,
    demo_sids,
)

for desc_lbl, f0_val, tm_val in [
    ("PROPOSED SIMPLIFIED (Natural Draw, Drifting [15,30]s Episodes)", INSPECT_INITIAL_FLOORS_OVERRIDE, INSPECT_TURN_MEDIAN_S_OVERRIDE),
    ("PROPOSED SIMPLIFIED (Calm Group F0=1, μ_turn=12.0s)", 1, 12.0),
    ("PROPOSED SIMPLIFIED (Lively Multi-Floor F0=3, μ_turn=3.0s)", 3, 3.0),
]:
    ev_u, meta_u = generate_proposed_conversational_events(
        demo_sids,
        DURATION_S,
        random.Random(SCENARIO_SEED),
        CONV_CFG,
        initial_floors_override=f0_val,
        turn_median_override=tm_val,
    )
    print_activity_pattern_summary(
        f"{desc_lbl} | F0={meta_u['initial_floors']}, μ_turn={meta_u['turn_median_s']:.2f}s",
        ev_u,
        demo_sids,
        episodes=meta_u["episodes"],
    )


#%% Cell 4: Full Acoustic Rendering (Clean, Convolved RIRs, Noise & Mixture) — Current vs. Proposed
def build_shared_acoustic_scene(seed: int = SCENARIO_SEED) -> dict[str, Any]:
    """Builds one shared set of speakers, RIRs, SIRs, and background noise so Current vs. Proposed is apples-to-apples."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32 - 1))

    transform = STFTtransform(
        window_type="hann", frame_length=0.025, frame_shift=0.010, sampling_frequency=FS
    )
    chosen_spks = rng.sample(all_spk_ids, MAX_SOURCES)
    start_frames = [rng.randint(0, speaker_lengths[s] - 1) for s in chosen_spks]

    # Zero-centered clamped Gaussian SIRs in [-10, +10] dB (matching BaseScenarioGenerator._sample_source_sirs)
    raw_sirs = [rng.gauss(0.0, SIR_STD_DB) for _ in range(MAX_SOURCES)]
    mean_sir = sum(raw_sirs) / MAX_SOURCES
    sirs_db = [max(-10.0, min(10.0, v - mean_sir)) for v in raw_sirs]

    total_samples = int(round(DURATION_S * FS))

    if DATASET_ACOUSTICS == "brudex":
        rir_db = BrudexRIRsDB(root_dir=REPO_ROOT / "data" / "databases", sampling_frequency=FS)
        noise_db = BrudexNoiseDB(root_dir=REPO_ROOT / "data" / "databases", sampling_frequency=FS)
        rir_db.prepare_data()
        noise_db.prepare_data()
        doas = list(BRUDEX_DOAS[:MAX_SOURCES])
        rirs = {
            f"Spk_{i}": rir_db.get_rir(
                reverb_condition=BRUDEX_REVERB, doa=doas[i], microphone_array="BTE_IE"
            ).float()
            for i in range(MAX_SOURCES)
        }
        raw_noise = noise_db.get_noise(
            reverb_condition=BRUDEX_REVERB,
            noise_type=BRUDEX_NOISE_TYPE,
            microphone_array="BTE_IE",
        ).float()
        noise = loop_noise_equal_power(
            raw_noise, target_samples=total_samples, crossfade_samples=int(0.5 * FS)
        )
        mic_pos = get_brudex_mic_pos("BTE_IE")
        stereo_pair = [4, 5]  # In-Ear Left & Right binaural pair!
        scene_desc = f"BRUDEX 6-ch BTE_IE (reverb={BRUDEX_REVERB}, noise={BRUDEX_NOISE_TYPE}, DOAs={doas})"
    else:
        ma = MicrophoneArray(num_mics=8, geometry="circle", distribution="regular", radius=0.10)
        mic_pos = ma.place(
            PRA_ROOM_DIMS,
            0.5,
            restrict_rot_2_xy_plane=True,
            fix_height=0.80,
            fixed_position=[PRA_ROOM_DIMS[0] / 2.0, PRA_ROOM_DIMS[1] / 2.0, 0.80],
            fixed_rotation=True,
        )
        # 4 distinct seated/standing speakers around the table
        src_positions = [
            [1.4, 1.4, 1.25],
            [PRA_ROOM_DIMS[0] - 1.3, 1.5, 1.30],
            [PRA_ROOM_DIMS[0] - 1.4, PRA_ROOM_DIMS[1] - 1.3, 1.65],
            [1.5, PRA_ROOM_DIMS[1] - 1.4, 1.20],
        ][:MAX_SOURCES]
        pra_rir_db = PraRIRsDB(root_dir=REPO_ROOT / "data" / "databases", sampling_frequency=FS)
        scen_stub = {
            "room_dims": PRA_ROOM_DIMS,
            "mic_pos": mic_pos,
            "rt60": PRA_RT60_S,
            "sources": [{"id": f"Spk_{i}", "source_pos": src_positions[i]} for i in range(MAX_SOURCES)],
        }
        rirs = {k: v.float() for k, v in pra_rir_db.get_scenario_rirs(scen_stub).items()}

        demand_db = DemandDatabase(
            root_dir=REPO_ROOT / "data" / "databases",
            sampling_rate=FS,
            train_envs=["DKITCHEN", "OOFFICE"],
            val_envs=["TCAR"],
            test_envs=["STRAFFIC", "SCAFE"],
        )
        demand_db.prepare_data()
        anf_db = AnfNoiseDB(
            root_dir=REPO_ROOT / "data" / "databases",
            noise_source_db=demand_db,
            sampling_frequency=FS,
        )
        noise_files = demand_db.noise_files_per_split[SPLIT] or demand_db.noise_files_per_split["test"]
        nfile = rng.choice(noise_files)
        noise = anf_db.get_noise(
            mic_pos=mic_pos, signal_length=DURATION_S, noise_file_path=nfile
        ).float()[:, :total_samples]
        stereo_pair = [0, 4]  # Opposing 20 cm diameter mics on Circ8
        scene_desc = f"PRA-ANF Circ8 (room={PRA_ROOM_DIMS}m, RT60={PRA_RT60_S}s, noise={Path(nfile).parent.name})"

    return {
        "transform": transform,
        "speaker_ids": chosen_spks,
        "start_frames": start_frames,
        "sirs_db": sirs_db,
        "rirs": rirs,
        "noise_raw": noise,
        "mic_pos": mic_pos,
        "stereo_pair": stereo_pair,
        "scene_desc": scene_desc,
    }


def render_scenario_variant(
    scene: dict[str, Any],
    event_log: list[dict[str, Any]],
    use_proposed_silence_compression: bool,
) -> dict[str, Any]:
    """Renders placed clean speech, full-tail convolved RIR signals, direct-path oracle VAD, and noisy mixture."""
    transform: STFTtransform = scene["transform"]
    source_ids = [f"Spk_{i}" for i in range(MAX_SOURCES)]
    total_samples = int(round(DURATION_S * FS))
    num_mics = next(iter(scene["rirs"].values())).shape[0]
    ivs_by_spk = event_log_to_speaker_intervals(event_log, source_ids, DURATION_S)

    # Compute scheduled frame-level K_t
    sched_sample_count = torch.zeros(total_samples, dtype=torch.long)
    for sid in source_ids:
        for t0, t1 in ivs_by_spk[sid]:
            s0 = max(0, min(total_samples, int(round(t0 * FS))))
            s1 = max(s0, min(total_samples, int(round(t1 * FS))))
            sched_sample_count[s0:s1] += 1
    sched_frame_k = transform.samples2frames_quantity(sched_sample_count, dim=0)

    dry_timelines: dict[str, torch.Tensor] = {}
    convolved_scaled: dict[str, torch.Tensor] = {}
    oracle_vads: dict[str, torch.Tensor] = {}
    max_fade = int(round(0.010 * FS))

    for idx, sid in enumerate(source_ids):
        spk_real_id = scene["speaker_ids"][idx]
        start_frame = scene["start_frames"][idx]
        rir = scene["rirs"][sid]
        sir_db = scene["sirs_db"][idx]
        ivs = ivs_by_spk[sid]

        req_samples = sum(max(0, int(round((t1 - t0) * FS))) for t0, t1 in ivs)
        dry_line = torch.zeros(total_samples, dtype=torch.float32)
        sched_mask = torch.zeros(total_samples, dtype=torch.bool)
        rev_sig = torch.zeros((num_mics, total_samples), dtype=torch.float32)

        if req_samples > 0:
            if use_proposed_silence_compression:
                long_clean = load_proposed_clean_stream_slice(
                    ls_db, SPLIT, spk_real_id, start_frame, req_samples, FS
                )
            else:
                long_clean = ls_db.load_speaker_stream_slice(
                    SPLIT, spk_real_id, start_frame, req_samples, FS, remove_silence=False
                )

            cursor = 0
            for t0, t1 in ivs:
                s0 = max(0, min(total_samples, int(round(t0 * FS))))
                s1 = max(s0, min(total_samples, int(round(t1 * FS))))
                seg_len = s1 - s0
                if seg_len <= 0:
                    continue
                seg = long_clean[cursor : cursor + seg_len].clone()
                cursor += seg_len
                if seg.numel() < seg_len:
                    seg = torch.nn.functional.pad(seg, (0, seg_len - seg.numel()))

                # 10 ms half-Hann turn micro-fade (exact match to BaseScenarioGenerator._render_and_place_sources)
                fade_len = min(max_fade, seg_len // 2)
                if fade_len > 1:
                    theta = torch.linspace(0.0, math.pi, fade_len, dtype=torch.float32)
                    fi = 0.5 * (1.0 - torch.cos(theta))
                    seg[:fade_len] *= fi
                    seg[-fade_len:] *= 1.0 - fi

                dry_line[s0:s1] += seg
                sched_mask[s0:s1] = True

                conv = convolve_clean2microphone(seg.unsqueeze(0), rir, truncate_to_clean=False)
                end_s = min(s0 + int(conv.shape[1]), total_samples)
                rev_sig[:, s0:end_s] += conv[:, : end_s - s0]

        # Exact BaseScenarioGenerator._compute_clean_direct_path_vad logic
        if bool(torch.any(sched_mask)):
            hp_dry = torchaudio.functional.highpass_biquad(
                dry_line.unsqueeze(0), FS, 80.0
            ).squeeze(0)
            ref_pk = torch.quantile(torch.abs(hp_dry[sched_mask]), 0.999)
            thr_lin = 10.0 ** (VAD_THR_DB / 10.0)
            raw_vad = ((hp_dry.pow(2) / (ref_pk.pow(2) + 1e-16)) >= thr_lin) & sched_mask
            vad_dry = close_short_gaps_o_n(raw_vad, int(round(ORACLE_BRIDGE_S * FS)))
            tau_dp = int(round(float(torch.argmax(torch.abs(rir), dim=-1).float().mean().item())))
            if 0 < tau_dp < total_samples:
                vad = torch.cat([torch.zeros(tau_dp, dtype=torch.bool), vad_dry[:-tau_dp]], dim=0)
            else:
                vad = vad_dry
        else:
            vad = torch.zeros(total_samples, dtype=torch.bool)

        oracle_vads[sid] = vad
        # Normalize active reverberant source to target RMS = 0.01 and apply speaker SIR
        if bool(torch.any(vad)):
            norm_rev = normalize_components(rev_sig, vad=vad.unsqueeze(0))[0]
            norm_dry = normalize_components(dry_line.unsqueeze(0), vad=sched_mask.unsqueeze(0))[0][0]
        else:
            norm_rev = rev_sig
            norm_dry = dry_line
        amp = float(db2amp(torch.tensor(sir_db)).item())
        convolved_scaled[sid] = amp * norm_rev
        dry_timelines[sid] = amp * norm_dry

    # Scale noise to target SNR
    noise_vad = torch.ones(total_samples, dtype=torch.bool)
    norm_noise = normalize_components(scene["noise_raw"], vad=noise_vad.unsqueeze(0))[0]
    noise_scaled = float(db2amp(torch.tensor(-SNR_DB)).item()) * norm_noise

    reverb_speech_sum = torch.stack(list(convolved_scaled.values()), dim=0).sum(dim=0)
    dry_speech_sum = torch.stack(list(dry_timelines.values()), dim=0).sum(dim=0)
    noisy_mixture = reverb_speech_sum + noise_scaled

    actual_sample_k = torch.stack(list(oracle_vads.values()), dim=0).long().sum(dim=0)
    actual_frame_k = transform.samples2frames_quantity(actual_sample_k, dim=0)

    return {
        "ivs_by_spk": ivs_by_spk,
        "dry_timelines": dry_timelines,
        "convolved_scaled": convolved_scaled,
        "oracle_vads": oracle_vads,
        "reverb_speech_sum": reverb_speech_sum,
        "dry_speech_sum": dry_speech_sum,
        "noise_scaled": noise_scaled,
        "noisy_mixture": noisy_mixture,
        "sched_frame_k": sched_frame_k,
        "actual_frame_k": actual_frame_k,
    }


scene_shared = build_shared_acoustic_scene(SCENARIO_SEED)
prop_events, prop_meta = generate_proposed_conversational_events(
    demo_sids,
    DURATION_S,
    random.Random(SCENARIO_SEED),
    CONV_CFG,
    initial_floors_override=INSPECT_INITIAL_FLOORS_OVERRIDE,
    turn_median_override=INSPECT_TURN_MEDIAN_S_OVERRIDE,
)
prop_desc = f"Simplified F0={prop_meta['initial_floors']}, μ_turn={prop_meta['turn_median_s']:.1f}s"

rendered_current = render_scenario_variant(
    scene_shared, cur_events, use_proposed_silence_compression=False
)
rendered_proposed = render_scenario_variant(
    scene_shared, prop_events, use_proposed_silence_compression=True
)


def _summarize_k_trace(k_frames: torch.Tensor) -> tuple[str, int]:
    arr = k_frames.numpy()
    pcts = [100.0 * float(np.mean(arr == k)) for k in range(5)]
    n_ev = int(np.sum(np.abs(np.diff(arr))))
    return " / ".join(f"{p:4.1f}" for p in pcts), n_ev


print(f"\n=== CELL 4: RENDERED SCENARIO DIAGNOSTICS ({scene_shared['scene_desc']}) ===")
print(
    f"Speakers: {scene_shared['speaker_ids']}  |  SIRs [dB]: {[round(x, 2) for x in scene_shared['sirs_db']]}  |  SNR: {SNR_DB:.1f} dB"
)
print(f"{'Trace':<52} | {'K = 0 / 1 / 2 / 3 / 4 [%]':<34} | {'Events (/min)':>13}")
print("-" * 106)
for lbl, k_tr in [
    ("Current — Scheduled K_t", rendered_current["sched_frame_k"]),
    ("Current — Actual Ground-Truth K_t (with pauses!)", rendered_current["actual_frame_k"]),
    (f"Proposed ({prop_desc}) — Scheduled K_t", rendered_proposed["sched_frame_k"]),
    (f"Proposed ({prop_desc}) — Actual Ground-Truth K_t", rendered_proposed["actual_frame_k"]),
]:
    dist_str, n_ev = _summarize_k_trace(k_tr)
    print(f"{lbl:<52} | {dist_str:<34} | {n_ev * 60.0 / DURATION_S:>13.1f}")


#%% Cell 5: Visual Comparison — Gantt Turn Timelines, Scheduled vs. Actual K_t, & Spectrograms
fig, axes = plt.subplots(
    3,
    2,
    figsize=(16.5, 9.8),
    sharex=True,
    gridspec_kw={"height_ratios": [1.60, 1.0, 1.15]},
)

t_samples = np.arange(int(round(DURATION_S * FS))) / FS
# Subsample waveform by 32x purely for fast crisp plotting over 120s
plot_step = 32
t_sub = t_samples[::plot_step]

for col, (col_title, res) in enumerate(
    [
        ("CURRENT PHASE-1 (Uniform Random Walk + Un-Trimmed Silences)", rendered_current),
        (f"PROPOSED P2-1 ({prop_desc} + Collar Silence Compression)", rendered_proposed),
    ]
):
    # Row 0: Per-speaker Gantt scheduled boxes + actual dry waveform + actual oracle VAD bar
    ax_g = axes[0, col]
    for spk_i, sid in enumerate(demo_sids):
        y_center = spk_i
        for t0, t1 in res["ivs_by_spk"][sid]:
            ax_g.add_patch(
                Rectangle(
                    (t0, y_center - 0.38),
                    t1 - t0,
                    0.76,
                    facecolor=SPEAKER_COLORS[spk_i],
                    edgecolor="black",
                    alpha=0.18,
                    lw=0.8,
                )
            )
        dry_w = res["dry_timelines"][sid].numpy()[::plot_step]
        pk = float(np.max(np.abs(dry_w))) + 1e-12
        ax_g.plot(
            t_sub,
            y_center + 0.34 * (dry_w / pk),
            color=SPEAKER_COLORS[spk_i],
            lw=0.45,
            alpha=0.9,
        )
        vad_sub = res["oracle_vads"][sid].numpy()[::plot_step]
        ax_g.fill_between(
            t_sub,
            y_center - 0.38,
            y_center - 0.28,
            where=vad_sub,
            color=SPEAKER_COLORS[spk_i],
            alpha=0.95,
        )

    ax_g.set_yticks(range(MAX_SOURCES))
    ax_g.set_yticklabels([f"Spk {i}\n(ID {scene_shared['speaker_ids'][i]})" for i in range(MAX_SOURCES)])
    ax_g.set_ylim(-0.6, MAX_SOURCES - 0.15)
    ax_g.set_title(col_title, fontsize=10.5, fontweight="bold")
    ax_g.grid(True, alpha=0.25)
    if col == 1:
        for ep in prop_meta["episodes"]:
            ax_g.axvline(ep["t_start"], color="black", ls=":", lw=1.0, alpha=0.55)
            ax_g.text(
                0.5 * (ep["t_start"] + ep["t_end"]),
                MAX_SOURCES - 0.28,
                ep["floor_label"],
                ha="center",
                va="center",
                fontsize=7.4,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#f5f5f5", "edgecolor": "#bbbbbb", "alpha": 0.9},
            )
    if col == 0:
        ax_g.legend(
            handles=[
                Patch(facecolor="#1f77b4", alpha=0.22, edgecolor="k", label="Scheduled Turn Box"),
                Patch(facecolor="#1f77b4", alpha=0.95, label="Actual Direct-Path Oracle VAD"),
            ],
            loc="upper right",
            fontsize=8,
        )

    # Row 1: Scheduled K_t vs. Actual Oracle K_t
    ax_k = axes[1, col]
    n_fr = res["actual_frame_k"].numel()
    t_fr = np.arange(1, n_fr + 1) * 0.010
    ax_k.step(
        t_fr,
        res["sched_frame_k"].numpy(),
        where="post",
        color="black",
        ls="--",
        lw=1.3,
        alpha=0.75,
        label="Scheduled K_t",
    )
    ax_k.fill_between(
        t_fr,
        0,
        res["actual_frame_k"].numpy(),
        step="post",
        color="#ff7f0e" if col == 0 else "#2ca02c",
        alpha=0.35,
        label="Actual Oracle K_t",
    )
    ax_k.step(
        t_fr,
        res["actual_frame_k"].numpy(),
        where="post",
        color="#d62728" if col == 0 else "#1b7837",
        lw=1.1,
    )
    ax_k.set_ylim(-0.15, 4.35)
    ax_k.set_yticks([0, 1, 2, 3, 4])
    ax_k.set_ylabel("Speaker Count K_t")
    ax_k.legend(loc="upper right", fontsize=8.5)
    ax_k.grid(True, alpha=0.3)

    # Row 2: Mixture Log-Power Spectrogram (ch0)
    ax_s = axes[2, col]
    mix_ch0 = res["noisy_mixture"][0]
    stft = torch.stft(
        mix_ch0,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=torch.hann_window(400),
        return_complex=True,
    )
    spec_db = 20.0 * torch.log10(torch.abs(stft) + 1e-6).numpy()
    vmax = float(np.percentile(spec_db, 99.5))
    ax_s.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, DURATION_S, 0.0, FS / 2000.0],
        vmin=vmax - 65.0,
        vmax=vmax,
        cmap="magma",
    )
    ax_s.set_ylabel("Frequency [kHz]")
    ax_s.set_xlabel("Time [s]")

plt.tight_layout()
show_fig(fig, "cell5_scenario_gantt_k_spectrogram_comparison.png")


# #%% Cell 6: Interactive Listening Booth (Mixtures, Reverb Sums, Clean Sums, Per-Speaker Tracks & Noise)
# def _select_listen_channels(multich_tensor: torch.Tensor, stereo_pair: list[int]) -> torch.Tensor:
#     """Selects stereo microphone pair (or mono ch0) for headphone listening."""
#     if LISTEN_STEREO and multich_tensor.shape[0] >= 2:
#         c0, c1 = stereo_pair[0], stereo_pair[1]
#         return torch.stack([multich_tensor[c0], multich_tensor[c1]], dim=0)
#     return multich_tensor[:1]


# stereo_pair = scene_shared["stereo_pair"]
# ch_desc = f"stereo ch{stereo_pair}" if LISTEN_STEREO else "mono ch0"

# print(f"\n{'=' * 104}")
# print(f"🎧 CELL 6: LISTENING BOOTH ({scene_shared['scene_desc']} | {ch_desc} | window={LISTEN_WINDOW_S}s)")
# print(f"{'=' * 104}")

# # 1. Head-to-head full mixtures & speech-only sums (normalized to equal reference gain so relative SIR/SNR is preserved!)
# ref_peak = max(
#     float(torch.max(torch.abs(rendered_current["noisy_mixture"])).item()),
#     float(torch.max(torch.abs(rendered_proposed["noisy_mixture"])).item()),
#     1e-6,
# )
# gain = 0.85 / ref_peak

# print("\n--- A. Full Noisy Mixtures & Speech-Only Mixtures (Current vs. Proposed) ---")
# present_audio(
#     _select_listen_channels(rendered_current["noisy_mixture"] * gain, stereo_pair),
#     "1A. CURRENT — Final Noisy Mixture",
#     filename="01_current_noisy_mixture.wav",
# )
# present_audio(
#     _select_listen_channels(rendered_proposed["noisy_mixture"] * gain, stereo_pair),
#     f"1B. PROPOSED ({prop_desc}) — Final Noisy Mixture",
#     filename="02_proposed_noisy_mixture.wav",
# )
# present_audio(
#     _select_listen_channels(rendered_current["reverb_speech_sum"] * gain, stereo_pair),
#     "2A. CURRENT — Convolved Reverberant Speech Sum (No Noise)",
#     filename="03_current_reverb_speech_sum.wav",
# )
# present_audio(
#     _select_listen_channels(rendered_proposed["reverb_speech_sum"] * gain, stereo_pair),
#     f"2B. PROPOSED ({prop_desc}) — Convolved Reverberant Speech Sum (No Noise)",
#     filename="04_proposed_reverb_speech_sum.wav",
# )
# present_audio(
#     rendered_current["dry_speech_sum"] * gain,
#     "3A. CURRENT — Dry Anechoic Clean Speech Sum (Mono)",
#     filename="05_current_dry_clean_sum.wav",
# )
# present_audio(
#     rendered_proposed["dry_speech_sum"] * gain,
#     f"3B. PROPOSED ({prop_desc}) — Dry Anechoic Clean Speech Sum (Mono)",
#     filename="06_proposed_dry_clean_sum.wav",
# )
# present_audio(
#     _select_listen_channels(rendered_proposed["noise_scaled"] * gain, stereo_pair),
#     f"4. Shared Background Noise Track (SNR = {SNR_DB:.1f} dB)",
#     filename="07_shared_background_noise.wav",
# )

# print("\n--- B. Individual Speakers: Dry Clean Timeline vs. Convolved Reverberant Timeline ---")
# for idx, sid in enumerate(demo_sids):
#     spk_id = scene_shared["speaker_ids"][idx]
#     sir_val = scene_shared["sirs_db"][idx]
#     tag = f"{sid} (LibriSpeech {spk_id}, SIR={sir_val:+.1f}dB)"
#     present_audio(
#         rendered_current["dry_timelines"][sid] * gain,
#         f"CURRENT  {tag} — Dry Clean",
#         filename=f"10_current_{sid.lower()}_dry_clean.wav",
#     )
#     present_audio(
#         _select_listen_channels(rendered_current["convolved_scaled"][sid] * gain, stereo_pair),
#         f"CURRENT  {tag} — Convolved Reverb",
#         filename=f"11_current_{sid.lower()}_convolved_reverb.wav",
#     )
#     present_audio(
#         rendered_proposed["dry_timelines"][sid] * gain,
#         f"PROPOSED {tag} — Dry Clean",
#         filename=f"20_proposed_{sid.lower()}_dry_clean.wav",
#     )
#     present_audio(
#         _select_listen_channels(rendered_proposed["convolved_scaled"][sid] * gain, stereo_pair),
#         f"PROPOSED {tag} — Convolved Reverb",
#         filename=f"21_proposed_{sid.lower()}_convolved_reverb.wav",
#     )


#%% Cell 7: Corpus-Level Statistical Comparison vs. Real Empirical AMI Distributions
N_STATS_SCENARIOS = 240       # Simulated real-LibriSpeech scenarios (240 x 120s = 8 hours = 480 windows)
RECOMPUTE_AMI_CACHE = False   # Set True to force re-scanning on-disk data/datasets/ami/*/*_sad.npy
AMI_CACHE_PATH = (
    REPO_ROOT
    / "outputs"
    / "analysis"
    / "p2_1_turn_dynamics_inspection"
    / "ami_empirical_turn_distributions_cache_v2.npz"
)


def _extract_speaker_turns_and_handoffs(
    spk_frames: np.ndarray,
    max_abs_dt_s: float = 10.0,
) -> tuple[list[float], list[float]]:
    """Extracts per-speaker turn durations and consecutive distinct-speaker handoff dt = t_next_on - t_prev_off."""
    turn_durs: list[float] = []
    all_turns: list[tuple[float, float, int]] = []
    for s_idx in range(spk_frames.shape[0]):
        row = spk_frames[s_idx]
        pad = np.pad(row.astype(np.int8), (1, 1), constant_values=0)
        df = np.diff(pad)
        starts_s = np.where(df == 1)[0] * 0.010
        ends_s = np.where(df == -1)[0] * 0.010
        for a, b in zip(starts_s.tolist(), ends_s.tolist()):
            if b > a:
                turn_durs.append(float(b - a))
                all_turns.append((float(a), float(b), s_idx))

    all_turns.sort()
    handoff_dts: list[float] = []
    for i in range(len(all_turns) - 1):
        _, b0, s0 = all_turns[i]
        for j in range(i + 1, min(i + 6, len(all_turns))):
            a1, _, s1 = all_turns[j]
            if s1 != s0:
                dt = a1 - b0
                if -max_abs_dt_s <= dt <= max_abs_dt_s:
                    handoff_dts.append(float(dt))
                break
    return turn_durs, handoff_dts


def _extract_k_trace_stats(
    frame_k_list: list[np.ndarray],
    window_frames_for_ev_rate: int = 6000,  # 60.0 s at 10 ms shift (apples-to-apples across AMI & 120s sim!)
    turn_durs: list[float] | None = None,
    handoff_dts: list[float] | None = None,
    within_floor_dts: list[float] | None = None,
) -> dict[str, np.ndarray]:
    """Computes exact class shares, 60s events/min, segment durations, turn lengths, and handoff dt arrays."""
    counts_hist = np.zeros(5, dtype=np.int64)
    ev_rates: list[float] = []
    all_durs: list[float] = []
    ov_durs: list[float] = []

    for frame_k in frame_k_list:
        if frame_k.size == 0:
            continue
        for k in range(5):
            counts_hist[k] += int(np.sum(frame_k == k))

        if frame_k.size >= window_frames_for_ev_rate:
            n_win = frame_k.size // window_frames_for_ev_rate
            for w_idx in range(n_win):
                w_slice = frame_k[w_idx * window_frames_for_ev_rate : (w_idx + 1) * window_frames_for_ev_rate]
                ev_rates.append(float(np.sum(np.abs(np.diff(w_slice)))) * 60.0 / (window_frames_for_ev_rate * 0.010))
        elif frame_k.size > 1:
            dur_s = frame_k.size * 0.010
            ev_rates.append(float(np.sum(np.abs(np.diff(frame_k)))) * 60.0 / dur_s)

        chg = np.where(np.diff(frame_k) != 0)[0] + 1
        bounds = np.concatenate(([0], chg, [frame_k.size]))
        lengths_s = (bounds[1:] - bounds[:-1]) * 0.010
        seg_k = frame_k[bounds[:-1]]
        all_durs.extend(lengths_s.tolist())
        ov_mask = seg_k >= 2
        if np.any(ov_mask):
            ov_durs.extend(lengths_s[ov_mask].tolist())

    shares = 100.0 * counts_hist / max(1, int(counts_hist.sum()))
    out = {
        "shares": shares.astype(np.float64),
        "ev_rates": np.asarray(ev_rates, dtype=np.float64),
        "all_durs": np.asarray(all_durs, dtype=np.float64),
        "ov_durs": np.asarray(ov_durs, dtype=np.float64) if ov_durs else np.zeros(1, dtype=np.float64),
        "turn_durs": np.asarray(turn_durs, dtype=np.float64) if turn_durs else np.zeros(1, dtype=np.float64),
        "handoff_dts": np.asarray(handoff_dts, dtype=np.float64) if handoff_dts else np.zeros(1, dtype=np.float64),
    }
    if within_floor_dts:
        out["within_floor_dts"] = np.asarray(within_floor_dts, dtype=np.float64)
    return out


def load_or_compute_empirical_ami_distributions(
    recompute: bool = RECOMPUTE_AMI_CACHE,
    cache_path: Path = AMI_CACHE_PATH,
    aug_chunk_s: float = 7.0,
    aug_factor: float = 0.70,
    seed: int = 777,
) -> dict[str, dict[str, np.ndarray]]:
    """Loads full empirical distributions directly from on-disk AMI *_sad.npy files (cached in .npz)."""
    required_prefixes = (
        "ami_natural_all",
        "ami_natural_train",
        "ami_natural_val",
        "ami_natural_test",
        "ami_aug_170_train",
    )
    required_keys = ("shares", "ev_rates", "all_durs", "ov_durs", "turn_durs", "handoff_dts")
    if cache_path.exists() and not recompute:
        data = np.load(cache_path)
        if all(f"{p}__{k}" in data for p in required_prefixes for k in required_keys):
            return {
                p: {k: data[f"{p}__{k}"] for k in required_keys}
                for p in required_prefixes
            }

    print("Scanning on-disk AMI *_sad.npy meetings to build exact empirical AMI distributions (cached after 1st run)...")
    ami_root = REPO_ROOT / "data" / "datasets" / "ami"
    hop = 160  # Exact 10 ms STFT frame shift (offset 159 matches STFTtransform.samples2frames_quantity)

    split_k_traces: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_turn_durs: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    split_handoff_dts: dict[str, list[float]] = {"train": [], "val": [], "test": []}
    train_spk_frames: list[np.ndarray] = []

    for sp in ("train", "val", "test"):
        seen_meetings: set[str] = set()
        for sad_path in sorted((ami_root / sp).glob("*_sad.npy")):
            meeting_id = sad_path.name.split("_")[0]
            if meeting_id in seen_meetings:
                continue
            seen_meetings.add(meeting_id)
            mm = np.load(sad_path, mmap_mode="r")
            n_frames = int(mm.shape[1]) // hop
            if n_frames <= 1:
                continue
            spk_fr = np.asarray(mm[:, 159 : n_frames * hop : hop], dtype=np.int8)
            k_fr = np.minimum(spk_fr.sum(axis=0), 4).astype(np.int16)
            t_durs, h_dts = _extract_speaker_turns_and_handoffs(spk_fr)
            split_k_traces[sp].append(k_fr)
            split_turn_durs[sp].extend(t_durs)
            split_handoff_dts[sp].extend(h_dts)
            if sp == "train":
                train_spk_frames.append(spk_fr)

    out: dict[str, dict[str, np.ndarray]] = {
        "ami_natural_train": _extract_k_trace_stats(
            split_k_traces["train"], turn_durs=split_turn_durs["train"], handoff_dts=split_handoff_dts["train"]
        ),
        "ami_natural_val": _extract_k_trace_stats(
            split_k_traces["val"], turn_durs=split_turn_durs["val"], handoff_dts=split_handoff_dts["val"]
        ),
        "ami_natural_test": _extract_k_trace_stats(
            split_k_traces["test"], turn_durs=split_turn_durs["test"], handoff_dts=split_handoff_dts["test"]
        ),
        "ami_natural_all": _extract_k_trace_stats(
            split_k_traces["train"] + split_k_traces["val"] + split_k_traces["test"],
            turn_durs=split_turn_durs["train"] + split_turn_durs["val"] + split_turn_durs["test"],
            handoff_dts=split_handoff_dts["train"] + split_handoff_dts["val"] + split_handoff_dts["test"],
        ),
    }

    # Exact empirical AMI 170% dynamic-augmented training distribution on real AMI train SADs
    rng = np.random.RandomState(seed)
    chunk_fr = int(round(aug_chunk_s / 0.010))
    hop_fr = int(round((aug_chunk_s - 2.0) / 0.010))
    meeting_solo_pools: dict[int, list[tuple[int, int]]] = {}
    meeting_lengths = np.array([tr.shape[1] for tr in train_spk_frames], dtype=np.float64)
    valid_m_indices = np.where(meeting_lengths > chunk_fr)[0]
    m_probs = meeting_lengths[valid_m_indices] / meeting_lengths[valid_m_indices].sum()

    for m_idx in valid_m_indices.tolist():
        spk_mat = train_spk_frames[m_idx]
        k_vec = spk_mat.sum(axis=0)
        solo_cands: list[tuple[int, int]] = []
        for start in range(0, spk_mat.shape[1] - chunk_fr + 1, hop_fr):
            k_win = k_vec[start : start + chunk_fr]
            if np.all(k_win <= 1) and float(np.mean(k_win == 1)) >= 0.50:
                spk_sums = spk_mat[:, start : start + chunk_fr].sum(axis=1)
                active_spks = np.where(spk_sums > 0)[0]
                if active_spks.size == 1:
                    solo_cands.append((int(active_spks[0]), start))
        if solo_cands:
            meeting_solo_pools[m_idx] = solo_cands

    solo_m_indices = np.array(sorted(meeting_solo_pools.keys()), dtype=np.int64)
    solo_m_probs = meeting_lengths[solo_m_indices] / meeting_lengths[solo_m_indices].sum()

    n_base_chunks = 4000
    n_aug_chunks = int(round(n_base_chunks * aug_factor))
    aug_epoch_chunks: list[np.ndarray] = []
    aug_turn_durs: list[float] = []
    aug_handoff_dts: list[float] = []

    for _ in range(n_base_chunks):
        m_idx = int(rng.choice(valid_m_indices, p=m_probs))
        spk_mat = train_spk_frames[m_idx]
        st = int(rng.randint(0, spk_mat.shape[1] - chunk_fr + 1))
        sub_mat = spk_mat[:, st : st + chunk_fr]
        aug_epoch_chunks.append(np.minimum(sub_mat.sum(axis=0), 4).astype(np.int16))
        td, hd = _extract_speaker_turns_and_handoffs(sub_mat)
        aug_turn_durs.extend(td)
        aug_handoff_dts.extend(hd)

    for _ in range(n_aug_chunks):
        m_idx = int(rng.choice(solo_m_indices, p=solo_m_probs))
        spk_mat = train_spk_frames[m_idx]
        cands = meeting_solo_pools[m_idx]
        n_mix = int(rng.choice([2, 3, 4]))
        by_spk: dict[int, list[int]] = defaultdict(list)
        for s_id, st in cands:
            by_spk[s_id].append(st)
        avail_spks = list(by_spk.keys())
        chosen_spks = rng.choice(avail_spks, size=n_mix, replace=(len(avail_spks) < n_mix))
        rows = [
            spk_mat[int(s_id), by_spk[int(s_id)][int(rng.randint(0, len(by_spk[int(s_id)])))] :][:chunk_fr]
            for s_id in chosen_spks
        ]
        # Ensure exact chunk_fr length
        rows = [
            spk_mat[int(s_id), st : st + chunk_fr]
            for s_id in chosen_spks
            for st in [by_spk[int(s_id)][int(rng.randint(0, len(by_spk[int(s_id)])))]]
        ]
        sub_mat = np.stack(rows, axis=0)
        aug_epoch_chunks.append(np.minimum(sub_mat.sum(axis=0), 4).astype(np.int16))
        td, hd = _extract_speaker_turns_and_handoffs(sub_mat)
        aug_turn_durs.extend(td)
        aug_handoff_dts.extend(hd)

    perm = rng.permutation(len(aug_epoch_chunks))
    shuffled_chunks = [aug_epoch_chunks[i] for i in perm]
    aug_stats = _extract_k_trace_stats(
        shuffled_chunks,
        window_frames_for_ev_rate=chunk_fr,
        turn_durs=aug_turn_durs,
        handoff_dts=aug_handoff_dts,
    )
    per_chunk_rates = aug_stats["ev_rates"]
    group_sz = 8
    n_grp = per_chunk_rates.size // group_sz
    aug_stats["ev_rates"] = per_chunk_rates[: n_grp * group_sz].reshape(n_grp, group_sz).mean(axis=1)
    out["ami_aug_170_train"] = aug_stats

    flat_payload: dict[str, np.ndarray] = {}
    for p, d in out.items():
        for k, arr in d.items():
            flat_payload[f"{p}__{k}"] = arr
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **flat_payload)
    print(f"Cached empirical AMI distributions -> {cache_path}")
    return out


def build_real_librispeech_vad_pools(
    n_speakers: int = 20,
    stream_duration_s: float = 30.0,
    seed: int = 12345,
) -> tuple[list[str], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Decodes real LibriSpeech raw & collar-compressed VAD streams once for fast Cell 7 sweeps."""
    rng = random.Random(seed)
    cache_samples = int(round(stream_duration_s * FS))
    spk_pool = all_spk_ids[: min(n_speakers, len(all_spk_ids))]
    vad_raw_pool: dict[str, torch.Tensor] = {}
    vad_prop_pool: dict[str, torch.Tensor] = {}
    for spk in spk_pool:
        st = rng.randint(0, max(1, speaker_lengths[spk] - 1))
        wav_raw = ls_db.load_speaker_stream_slice(SPLIT, spk, st, cache_samples, FS, remove_silence=False)
        wav_prop = load_proposed_clean_stream_slice(ls_db, SPLIT, spk, st, cache_samples, FS)
        for wav, target_dict in [(wav_raw, vad_raw_pool), (wav_prop, vad_prop_pool)]:
            _, _, hp = detect_active_runs_o_n(wav, fs=FS, thr_db=VAD_THR_DB)
            ref_pk = torch.quantile(torch.abs(hp), 0.999)
            target_dict[spk] = (hp.pow(2) / (ref_pk.pow(2) + 1e-16)) >= (10.0 ** (VAD_THR_DB / 10.0))
    return spk_pool, vad_raw_pool, vad_prop_pool


def evaluate_corpus_turn_statistics(
    mode: str,
    spk_pool: list[str],
    vad_pool: dict[str, torch.Tensor],
    n_scenarios: int = N_STATS_SCENARIOS,
    seed: int = 12345,
    initial_floors_override: int | None = None,
    turn_median_override: float | None = None,
) -> dict[str, np.ndarray]:
    """Evaluates actual frame-level K_t, turn durations, and handoffs using real LibriSpeech + 0.25s oracle VAD."""
    rng = random.Random(seed)
    transform = STFTtransform(
        window_type="hann", frame_length=0.025, frame_shift=0.010, sampling_frequency=FS
    )
    total_samples = int(round(DURATION_S * FS))
    min_gap_samples = int(round(ORACLE_BRIDGE_S * FS))
    hop = 160
    frame_k_traces: list[np.ndarray] = []
    all_turn_durs: list[float] = []
    all_handoff_dts: list[float] = []
    all_within_floor_dts: list[float] = []
    distinct_floors_per_scene: list[int] = []

    for _ in range(n_scenarios):
        sids = [f"Spk_{i}" for i in range(MAX_SOURCES)]
        spks = rng.sample(spk_pool, MAX_SOURCES)
        if mode == "current":
            ev_log = generate_current_random_walk_events(sids, DURATION_S, rng)
        else:
            ev_log, m_info = generate_proposed_conversational_events(
                sids,
                DURATION_S,
                rng,
                CONV_CFG,
                initial_floors_override=initial_floors_override,
                turn_median_override=turn_median_override,
            )
            all_within_floor_dts.extend(m_info["explicit_handoff_dts"])
            distinct_floors_per_scene.append(len({ep["num_floors"] for ep in m_info["episodes"]}))
        ivs_map = event_log_to_speaker_intervals(ev_log, sids, DURATION_S)

        spk_frame_rows: list[np.ndarray] = []
        for idx, sid in enumerate(sids):
            raw_v = vad_pool[spks[idx]]
            cur = rng.randint(0, max(1, raw_v.numel() - 1))
            timeline_raw = torch.zeros(total_samples, dtype=torch.bool)
            for t0, t1 in ivs_map[sid]:
                s0 = max(0, min(total_samples, int(round(t0 * FS))))
                s1 = max(s0, min(total_samples, int(round(t1 * FS))))
                need = s1 - s0
                if need <= 0:
                    continue
                idx_vec = (torch.arange(need) + cur) % raw_v.numel()
                timeline_raw[s0:s1] = raw_v[idx_vec]
                cur = (cur + need) % raw_v.numel()
            closed_v = close_short_gaps_o_n(timeline_raw, min_gap_samples)
            closed_fr = transform.samples2frames_quantity(closed_v.long(), dim=0).numpy().astype(np.int8)
            spk_frame_rows.append(closed_fr)

        spk_mat = np.stack(spk_frame_rows, axis=0)
        frame_k_traces.append(np.minimum(spk_mat.sum(axis=0), 4).astype(np.int16))
        td, hd = _extract_speaker_turns_and_handoffs(spk_mat)
        all_turn_durs.extend(td)
        all_handoff_dts.extend(hd)

    stats = _extract_k_trace_stats(
        frame_k_traces,
        window_frames_for_ev_rate=int(round(60.0 / 0.010)),  # 60 s window parity even when DURATION_S == 120 s!
        turn_durs=all_turn_durs,
        handoff_dts=all_handoff_dts,
        within_floor_dts=all_within_floor_dts,
    )
    if distinct_floors_per_scene:
        stats["mean_distinct_floors"] = np.array([float(np.mean(distinct_floors_per_scene))])
    return stats


ami_emp = load_or_compute_empirical_ami_distributions()
ami_nat = ami_emp["ami_natural_all"]
ami_nat_split = ami_emp[f"ami_natural_{SPLIT}"]
ami_aug = ami_emp["ami_aug_170_train"]

spk_pool_c7, vad_raw_c7, vad_prop_c7 = build_real_librispeech_vad_pools()
stats_current = evaluate_corpus_turn_statistics("current", spk_pool_c7, vad_raw_c7)
stats_proposed = evaluate_corpus_turn_statistics("proposed", spk_pool_c7, vad_prop_c7)
stats_calm = evaluate_corpus_turn_statistics(
    "proposed", spk_pool_c7, vad_prop_c7, n_scenarios=80, initial_floors_override=1, turn_median_override=12.0
)
stats_lively = evaluate_corpus_turn_statistics(
    "proposed", spk_pool_c7, vad_prop_c7, n_scenarios=80, initial_floors_override=3, turn_median_override=3.0
)

print(
    f"\n=== CELL 7A: MACRO COUNTING & SEGMENT STATS ({N_STATS_SCENARIOS} × {DURATION_S:.0f}s sim vs. 168 AMI meetings) ==="
)
print(
    f"{'Dataset / Regime':<36} | {'K = 0 / 1 / 2 / 3 / 4 [%]':<32} | {'K>=2':>6} | "
    f"{'Ev/min (P5/10/50/90 | <20)':>26} | {'Ov P25/Med/P75 [s]':>18} | {'Ov <0.5 / <1s':>14}"
)
print("-" * 148)
for name, st in [
    ("Current Phase-1 (Walk, No Trim)", stats_current),
    ("Proposed P2-1 (Simplified)", stats_proposed),
    ("  ├─ Calm Slice (F0=1, μ=12s)", stats_calm),
    ("  └─ Lively Slice (F0=3, μ=3s)", stats_lively),
    ("AMI Natural (All 168 Meetings)", ami_nat),
    (f"AMI Natural ({SPLIT} split only)", ami_nat_split),
    ("AMI 170% Aug Train (7s Chunks)", ami_aug),
]:
    sh = " / ".join(f"{x:4.1f}" for x in st["shares"])
    ev = st["ev_rates"]
    ov = st["ov_durs"]
    e5, e10, e50, e90 = np.percentile(ev, [5, 10, 50, 90])
    pct_lt20 = 100.0 * np.mean(ev < 20.0)
    o25, o50, o75 = np.percentile(ov, [25, 50, 75])
    print(
        f"{name:<36} | {sh:<32} | {st['shares'][2:].sum():>5.1f}% | "
        f"{e5:3.0f}/{e10:3.0f}/{e50:4.1f}/{e90:3.0f} ({pct_lt20:4.1f}%) | "
        f"{o25:4.2f} / {o50:4.2f} / {o75:4.2f} | "
        f"{100*np.mean(ov < 0.5):>5.1f}%/{100*np.mean(ov < 1.0):>5.1f}%"
    )
if "mean_distinct_floors" in stats_proposed:
    print(
        f"Mean distinct floor-partition configurations visited per {DURATION_S:.0f}s recording: "
        f"{stats_proposed['mean_distinct_floors'][0]:.2f} / 4"
    )

print("\n=== CELL 7B: INDIVIDUAL TURN LENGTHS & SPEAKER-TO-SPEAKER HANDOFF Δt ===")
print(
    f"{'Dataset / Regime':<36} | {'Turn Mean':>9} | {'Turn P10/25/50/75/90 [s]':<28} | "
    f"{'Turn <1s':>8} | {'%Ov(Δt<0)':>9} | {'Handoff Δt P10/25/50/75/90 [s]'}"
)
print("-" * 136)
for name, st in [
    ("Current Phase-1 (Walk, No Trim)", stats_current),
    ("Proposed P2-1 (Simplified)", stats_proposed),
    ("AMI Natural (All 168 Meetings)", ami_nat),
    ("AMI 170% Aug Train (7s Chunks)", ami_aug),
]:
    td = st["turn_durs"]
    hd = st["handoff_dts"]
    tq = " ".join(f"{x:4.2f}" for x in np.percentile(td, [10, 25, 50, 75, 90]))
    hq = " ".join(f"{x:+5.2f}" for x in np.percentile(hd, [10, 25, 50, 75, 90]))
    print(
        f"{name:<36} | {td.mean():>8.2f}s | {tq:<28} | {100*np.mean(td < 1.0):>7.1f}% | "
        f"{100*np.mean(hd < 0):>8.1f}% | {hq}"
    )
if "within_floor_dts" in stats_proposed:
    wdt = stats_proposed["within_floor_dts"]
    hq = " ".join(f"{x:+5.2f}" for x in np.percentile(wdt, [10, 25, 50, 75, 90]))
    print(
        f"{'  └─ Proposed Within-Floor Δt only':<36} | {'—':>9} | {'—':<28} | {'—':>8} | "
        f"{100*np.mean(wdt < 0):>8.1f}% | {hq}"
    )

fig, axes = plt.subplots(3, 2, figsize=(15.5, 13.8))

# Panel (a): Speaker-Count Class Distribution
ax_a = axes[0, 0]
x_k = np.arange(5)
w = 0.20
ax_a.bar(x_k - 1.5 * w, stats_current["shares"], width=w, color="#d62728", alpha=0.85, label="Current Phase-1")
ax_a.bar(x_k - 0.5 * w, stats_proposed["shares"], width=w, color="#2ca02c", alpha=0.90, label="Proposed P2-1 Simplified")
ax_a.bar(x_k + 0.5 * w, ami_aug["shares"], width=w, color="#1f77b4", alpha=0.88, label="AMI 170% Aug Train (Empirical)")
ax_a.bar(x_k + 1.5 * w, ami_nat["shares"], width=w, color="#333333", alpha=0.78, label="AMI Natural (Empirical, 168 mtgs)")
ax_a.set_xticks(x_k)
ax_a.set_xticklabels([f"K={k}" for k in range(5)])
ax_a.set_ylabel("Frame Share [%]")
ax_a.set_title("(a) Speaker-Count Class Distribution", fontweight="bold")
ax_a.legend(fontsize=8.5)
ax_a.grid(True, axis="y", alpha=0.3)

# Panel (b): Overlapped Segment (K >= 2) Duration Empirical CDFs
ax_b = axes[0, 1]
for st, lbl, col_c, ls_c, lw_c in [
    (ami_nat, f"AMI Natural (med={np.median(ami_nat['ov_durs']):.2f}s, n={ami_nat['ov_durs'].size:,})", "#111111", "-", 2.4),
    (ami_aug, f"AMI 170% Aug Train (med={np.median(ami_aug['ov_durs']):.2f}s)", "#1f77b4", "-.", 2.0),
    (stats_current, f"Current Phase-1 (med={np.median(stats_current['ov_durs']):.2f}s)", "#d62728", "--", 2.0),
    (stats_proposed, f"Proposed P2-1 Simplified (med={np.median(stats_proposed['ov_durs']):.2f}s)", "#2ca02c", "-", 2.3),
]:
    ov_sorted = np.sort(st["ov_durs"])
    cdf = np.arange(1, ov_sorted.size + 1) / ov_sorted.size
    step = max(1, ov_sorted.size // 2500)
    ax_b.plot(ov_sorted[::step], 100.0 * cdf[::step], color=col_c, ls=ls_c, lw=lw_c, label=lbl)
ax_b.axvline(0.5, color="gray", ls=":", lw=1.0)
ax_b.axvline(1.0, color="gray", ls=":", lw=1.0)
ax_b.set_xlim(0.0, 6.0)
ax_b.set_ylim(0.0, 100.0)
ax_b.set_xlabel("Overlapped Segment Duration (K >= 2) [s]")
ax_b.set_ylabel("Empirical CDF [%]")
ax_b.set_title("(b) Overlap (K >= 2) Duration Empirical CDFs", fontweight="bold")
ax_b.legend(loc="lower right", fontsize=8)
ax_b.grid(True, alpha=0.3)

# Panel (c): All-State (K in {0..4}) Segment Duration Empirical CDFs
ax_c = axes[1, 0]
for st, lbl, col_c, ls_c, lw_c in [
    (ami_nat, f"AMI Natural (med={np.median(ami_nat['all_durs']):.2f}s, n={ami_nat['all_durs'].size:,})", "#111111", "-", 2.4),
    (ami_aug, f"AMI 170% Aug Train (med={np.median(ami_aug['all_durs']):.2f}s)", "#1f77b4", "-.", 2.0),
    (stats_current, f"Current Phase-1 (med={np.median(stats_current['all_durs']):.2f}s)", "#d62728", "--", 2.0),
    (stats_proposed, f"Proposed P2-1 Simplified (med={np.median(stats_proposed['all_durs']):.2f}s)", "#2ca02c", "-", 2.3),
]:
    all_sorted = np.sort(st["all_durs"])
    cdf = np.arange(1, all_sorted.size + 1) / all_sorted.size
    step = max(1, all_sorted.size // 2500)
    ax_c.plot(all_sorted[::step], 100.0 * cdf[::step], color=col_c, ls=ls_c, lw=lw_c, label=lbl)
ax_c.axvline(0.5, color="gray", ls=":", lw=1.0)
ax_c.axvline(1.0, color="gray", ls=":", lw=1.0)
ax_c.set_xlim(0.0, 8.0)
ax_c.set_ylim(0.0, 100.0)
ax_c.set_xlabel("All-State Constant-K Segment Duration [s]")
ax_c.set_ylabel("Empirical CDF [%]")
ax_c.set_title("(c) All-State (K = 0..4) Segment Duration Empirical CDFs", fontweight="bold")
ax_c.legend(loc="lower right", fontsize=8)
ax_c.grid(True, alpha=0.3)

# Panel (d): Transition Event Rate (events / min across 60s windows) Empirical Distributions
ax_d = axes[1, 1]
bins = np.linspace(0, 100, 26)
for st, lbl, col_c, fill_a, lw_c in [
    (ami_nat, f"AMI Natural 60s Windows (med={np.median(ami_nat['ev_rates']):.1f}, <20={100*np.mean(ami_nat['ev_rates']<20):.0f}%)", "#111111", 0.16, 2.2),
    (ami_aug, f"AMI 170% Aug Train (med={np.median(ami_aug['ev_rates']):.1f}, <20={100*np.mean(ami_aug['ev_rates']<20):.0f}%)", "#1f77b4", 0.18, 1.9),
    (stats_current, f"Current Phase-1 (med={np.median(stats_current['ev_rates']):.1f}, <20={100*np.mean(stats_current['ev_rates']<20):.0f}%)", "#d62728", 0.25, 1.9),
    (stats_proposed, f"Proposed P2-1 Simplified (med={np.median(stats_proposed['ev_rates']):.1f}, <20={100*np.mean(stats_proposed['ev_rates']<20):.0f}%)", "#2ca02c", 0.30, 2.2),
]:
    weights = np.full(st["ev_rates"].size, 100.0 / max(1, st["ev_rates"].size))
    ax_d.hist(st["ev_rates"], bins=bins, weights=weights, alpha=fill_a, color=col_c)
    ax_d.hist(st["ev_rates"], bins=bins, weights=weights, histtype="step", lw=lw_c, color=col_c, label=lbl)
ax_d.set_xlabel("Ground-Truth Transitions per 60s Window [events / min]")
ax_d.set_ylabel("Share of 60s Windows [%]")
ax_d.set_title("(d) Transition Event Rate Distribution (60s Windows)", fontweight="bold")
ax_d.legend(loc="upper right", fontsize=7.6)
ax_d.grid(True, alpha=0.3)

# Panel (e): Individual Speaker Turn Lengths Empirical CDFs
ax_e = axes[2, 0]
for st, lbl, col_c, ls_c, lw_c in [
    (ami_nat, f"AMI Natural Turns (med={np.median(ami_nat['turn_durs']):.2f}s, n={ami_nat['turn_durs'].size:,})", "#111111", "-", 2.4),
    (ami_aug, f"AMI 170% Aug Turns (med={np.median(ami_aug['turn_durs']):.2f}s)", "#1f77b4", "-.", 2.0),
    (stats_current, f"Current Phase-1 (med={np.median(stats_current['turn_durs']):.2f}s)", "#d62728", "--", 2.0),
    (stats_proposed, f"Proposed P2-1 Simplified (med={np.median(stats_proposed['turn_durs']):.2f}s)", "#2ca02c", "-", 2.3),
]:
    td_sorted = np.sort(st["turn_durs"])
    cdf = np.arange(1, td_sorted.size + 1) / td_sorted.size
    step = max(1, td_sorted.size // 2500)
    ax_e.plot(td_sorted[::step], 100.0 * cdf[::step], color=col_c, ls=ls_c, lw=lw_c, label=lbl)
ax_e.axvline(1.0, color="gray", ls=":", lw=1.0)
ax_e.set_xlim(0.0, 20.0)
ax_e.set_ylim(0.0, 100.0)
ax_e.set_xlabel("Individual Speaker Turn Duration [s]")
ax_e.set_ylabel("Empirical CDF [%]")
ax_e.set_title("(e) Individual Speaker Turn Duration Empirical CDFs", fontweight="bold")
ax_e.legend(loc="lower right", fontsize=8)
ax_e.grid(True, alpha=0.3)

# Panel (f): Speaker-to-Speaker Turn-Taking Delta-t Empirical CDFs
ax_f = axes[2, 1]
for arr, lbl, col_c, ls_c, lw_c in [
    (ami_nat["handoff_dts"], f"AMI Natural Handoffs (med={np.median(ami_nat['handoff_dts']):+.2f}s, {100*np.mean(ami_nat['handoff_dts']<0):.0f}% ov)", "#111111", "-", 2.4),
    (ami_aug["handoff_dts"], f"AMI 170% Aug Handoffs (med={np.median(ami_aug['handoff_dts']):+.2f}s)", "#1f77b4", "-.", 2.0),
    (stats_current["handoff_dts"], f"Current Phase-1 All-Turns Δt (med={np.median(stats_current['handoff_dts']):+.2f}s)", "#d62728", "--", 2.0),
    (stats_proposed["handoff_dts"], f"Proposed All-Turns Δt (med={np.median(stats_proposed['handoff_dts']):+.2f}s)", "#2ca02c", "-", 2.3),
    (stats_proposed["within_floor_dts"], f"Proposed Within-Floor Δt (med={np.median(stats_proposed['within_floor_dts']):+.2f}s)", "#17becf", ":", 2.1),
]:
    hd_sorted = np.sort(arr)
    cdf = np.arange(1, hd_sorted.size + 1) / hd_sorted.size
    step = max(1, hd_sorted.size // 2500)
    ax_f.plot(hd_sorted[::step], 100.0 * cdf[::step], color=col_c, ls=ls_c, lw=lw_c, label=lbl)
ax_f.axvline(0.0, color="black", ls="--", lw=1.1, alpha=0.6)
ax_f.set_xlim(-7.0, 7.0)
ax_f.set_ylim(0.0, 100.0)
ax_f.set_xlabel("Turn Transition Δt = t_next_on - t_prev_off [s]  (<0: overlap, >0: gap)")
ax_f.set_ylabel("Empirical CDF [%]")
ax_f.set_title("(f) Speaker-to-Speaker Turn Transition Δt Empirical CDFs", fontweight="bold")
ax_f.legend(loc="lower right", fontsize=7.6)
ax_f.grid(True, alpha=0.3)

plt.tight_layout()
show_fig(fig, "cell7_corpus_statistics_vs_ami.png")
