"""Broadband Voice Activity Detection (VAD) and Frequency-Dependent Speech Presence Probability (SPP)"""

import logging
import math

import numpy as np
import torch
import torchaudio
from matplotlib import pyplot as plt

log = logging.getLogger(__name__)


def close_short_gaps_1d(raw_vad: torch.Tensor, min_gap_samples: int) -> torch.Tensor:
    """Bridges internal ``False`` silence gaps up to ``min_gap_samples`` in exact O(N) time.

    Fills strictly internal ``False`` intervals separating adjacent ``True`` runs without
    expanding or eroding active speech boundaries at the signal edges.

    Args:
        raw_vad (torch.Tensor): 1D boolean activity mask of shape ``(num_samples,)``.
        min_gap_samples (int): Maximum silence gap duration (in samples) to bridge.

    Returns:
        torch.Tensor: 1D boolean mask of identical shape and device with short gaps closed.

    Raises:
        ValueError: If ``raw_vad`` is not a 1D tensor.
    """
    if raw_vad.ndim != 1:
        raise ValueError(
            f"close_short_gaps_1d expects a 1D tensor, got shape {tuple(raw_vad.shape)}."
        )

    mask_bool = raw_vad.to(dtype=torch.bool)
    if int(min_gap_samples) <= 1 or int(mask_bool.numel()) == 0:
        return mask_bool.clone()

    padded = torch.nn.functional.pad(mask_bool.to(dtype=torch.int8), (1, 1), value=0)
    diffs = padded[1:] - padded[:-1]
    starts = torch.nonzero(diffs == 1, as_tuple=False).squeeze(-1)
    ends = torch.nonzero(diffs == -1, as_tuple=False).squeeze(-1)
    if int(starts.numel()) <= 1:
        return mask_bool.clone()

    gap_starts = ends[:-1]
    gap_ends = starts[1:]
    keep = (gap_ends - gap_starts) <= int(min_gap_samples)
    gs = gap_starts[keep]
    ge = gap_ends[keep]
    if int(gs.numel()) == 0:
        return mask_bool.clone()

    delta = torch.zeros(
        int(mask_bool.numel()) + 1, dtype=torch.int32, device=mask_bool.device
    )
    ones = torch.ones_like(gs, dtype=torch.int32)
    delta.index_add_(0, gs, ones)
    delta.index_add_(0, ge, -ones)
    return mask_bool | (torch.cumsum(delta[:-1], dim=0) > 0)


def _append_1d_with_crossfade(
    segments: list[torch.Tensor],
    new_seg: torch.Tensor,
    crossfade_samples: int,
) -> int:
    """Appends a 1D audio chunk with a half-Hann equal-sum crossfade over the previous tail.

    Args:
        segments (list[torch.Tensor]): Mutable accumulator list of 1D audio tensors.
        new_seg (torch.Tensor): Next 1D audio tensor to stitch onto ``segments``.
        crossfade_samples (int): Nominal crossfade length in samples.

    Returns:
        int: Net number of newly added samples appended to the stream.
    """
    n_new = int(new_seg.shape[0])
    if n_new == 0:
        return 0
    if not segments or crossfade_samples <= 0:
        segments.append(new_seg)
        return n_new

    prev = segments[-1]
    cf = min(int(crossfade_samples), int(prev.shape[0]) // 2, n_new // 2)
    if cf <= 1:
        segments.append(new_seg)
        return n_new

    theta = torch.linspace(
        0.0, math.pi, cf, device=new_seg.device, dtype=torch.float32
    )
    fade_in = 0.5 * (1.0 - torch.cos(theta))
    fade_out = 1.0 - fade_in
    blended = prev[-cf:].to(dtype=torch.float32) * fade_out + (
        new_seg[:cf].to(dtype=torch.float32) * fade_in
    )
    segments[-1] = prev[:-cf]
    segments.append(
        torch.cat(
            [blended.to(dtype=prev.dtype), new_seg[cf:].to(dtype=prev.dtype)],
            dim=0,
        )
    )
    return n_new - cf


def compress_clean_silences(
    audio_1d: torch.Tensor,
    fs: float = 16000.0,
    thr_db: float = -30.0,
    collar_s: float = 0.05,
    crossfade_s: float = 0.01,
    cutoff_freq: float = 80.0,
    ref_peak: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Excises long dead-air silences from clean speech using protective collars and Hann crossfades.

    Detects sample-level active speech runs via 80 Hz high-pass energy thresholding,
    expands each detected run symmetrically by ``collar_s`` (preserving consonant onsets,
    plosives, and short natural intra-phrase breath pauses), merges overlapping intervals,
    and splices disjoint active islands with a ``crossfade_s`` half-Hann seam.

    Args:
        audio_1d (torch.Tensor): 1D clean speech waveform ``(num_samples,)``.
        fs (float, optional): Sampling frequency in Hz. Defaults to ``16000.0``.
        thr_db (float, optional): Energy threshold in dB relative to the 99.9th high-passed
            amplitude percentile. Defaults to ``-30.0``.
        collar_s (float, optional): Protective pre/post speech collar duration in seconds.
            Defaults to ``0.05``.
        crossfade_s (float, optional): Half-Hann crossfade duration in seconds between
            disjoint active islands. Defaults to ``0.01``.
        cutoff_freq (float, optional): High-pass biquad cutoff frequency in Hz. Defaults to ``80.0``.
        ref_peak (torch.Tensor | float | None, optional): Optional external peak reference
            amplitude (used when slicing into trailing silence of a longer utterance).
            Defaults to ``None``.

    Returns:
        torch.Tensor: 1D float silence-compressed waveform with preserved natural micro-pauses.

    Raises:
        ValueError: If ``audio_1d`` is not a 1D tensor.
    """
    if audio_1d.ndim != 1:
        raise ValueError(
            f"compress_clean_silences expects a 1D tensor, got shape {tuple(audio_1d.shape)}."
        )
    n_total = int(audio_1d.numel())
    if n_total == 0:
        return audio_1d.clone()

    hp = torchaudio.functional.highpass_biquad(
        audio_1d.unsqueeze(0).to(dtype=torch.float32),
        int(round(float(fs))),
        float(cutoff_freq),
    ).squeeze(0)

    if ref_peak is not None:
        pk = torch.as_tensor(ref_peak, dtype=hp.dtype, device=hp.device)
    else:
        abs_hp = torch.abs(hp)
        max_q_elems = 16_000_000
        if int(abs_hp.numel()) > max_q_elems:
            step = (int(abs_hp.numel()) // max_q_elems) + 1
            abs_hp = abs_hp[::step]
        pk = torch.quantile(abs_hp, 0.999)

    if float(pk.item()) <= 1e-8:
        return audio_1d[:0].clone()

    thr_lin = 10.0 ** (float(thr_db) / 10.0)
    raw_vad = (hp.pow(2) / (pk.pow(2) + 1e-16)) >= thr_lin
    padded = torch.nn.functional.pad(raw_vad.to(dtype=torch.int8), (1, 1), value=0)
    diffs = padded[1:] - padded[:-1]
    starts = torch.nonzero(diffs == 1, as_tuple=False).squeeze(-1)
    ends = torch.nonzero(diffs == -1, as_tuple=False).squeeze(-1)
    if int(starts.numel()) == 0:
        return audio_1d[:0].clone()

    collar = max(0, int(round(float(collar_s) * float(fs))))
    cf_samples = max(0, int(round(float(crossfade_s) * float(fs))))

    merged: list[tuple[int, int]] = []
    for s_raw, e_raw in zip(starts.tolist(), ends.tolist()):
        s_pad = max(0, int(s_raw) - collar)
        e_pad = min(n_total, int(e_raw) + collar)
        if merged and s_pad <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e_pad))
        else:
            merged.append((s_pad, e_pad))

    collected: list[torch.Tensor] = []
    for s_pad, e_pad in merged:
        chunk = audio_1d[s_pad:e_pad]
        if int(chunk.numel()) > 0:
            _append_1d_with_crossfade(collected, chunk, cf_samples)

    if not collected:
        return audio_1d[:0].clone()
    out = torch.cat(collected, dim=0) if len(collected) > 1 else collected[0]
    return out.to(dtype=audio_1d.dtype)

def vad_opt_fast_gen(
    audio: torch.Tensor,
    fs: float = 16000.0,
    thr: float = -30,
    min_on: float = 50e-3,
    mode: str = "highpass",
    cutoff_freq: float = 80.0,
) -> torch.Tensor:
    """
    Generalized Voice Activity Detection with gap bridging.
    Optimized: Uses linear energy comparison to avoid expensive log10() on tensors.

    Args:
        audio (torch.Tensor): Input audio signal of shape `(..., num_channels, num_samples)`.
        fs (float): Sampling frequency in Hz. Defaults to 16000.0.
        thr (float): Threshold in dB. Defaults to -30.
        min_on (float): Minimum duration of silence to bridge in seconds. Defaults to 50e-3.
        mode (str): 'normal', 'highpass', or 'zeromask'. Defaults to 'highpass'.
        cutoff_freq (float): Cutoff frequency for highpass mode. Defaults to 80.0.
        
    Returns:
        torch.Tensor: Boolean VAD mask.
    """
    log.debug(f"Computing generalized VAD (mode: {mode}).")
    # 1. Normalization & Energy Computation (Linear Domain)

    if mode == "normal":
        # Standard DC removal
        audio_centered = audio - torch.mean(audio, dim=-1, keepdim=True)

    elif mode == "highpass":
        # Highpass filter (Biquad) instead of simple DC subtraction
        # Ensure audio is float for filtering
        # Note: torchaudio.functional.highpass_biquad expects tensor
        # If input is double/half, we cast to float for stability in IIR
        audio_float = audio.float()
        audio_centered = torchaudio.functional.highpass_biquad(
            audio_float, int(fs), cutoff_freq
        )
        if audio.dtype != audio_centered.dtype:
            audio_centered = audio_centered.to(dtype=audio.dtype)

    elif mode == "zeromask":
        # Identify non-zeros (perfect zeros are padding)
        mask = audio != 0

        # Compute mean on non-zeros
        # Sum over last dim (time)
        sum_vals = torch.sum(audio, dim=-1, keepdim=True)
        count_vals = torch.sum(mask, dim=-1, keepdim=True).float()

        # Avoid div by zero
        count_vals = count_vals.clamp(min=1.0)
        mean_vals = sum_vals / count_vals

        # Subtract mean ONLY from non-zero values. Zeros remain 0.
        # If mask is False (zero), result is 0 (since mask sets it to audio, which is 0).
        # audio - mean where mask is true, else audio (0)
        audio_centered = torch.where(mask, audio - mean_vals, audio)

    else:
        raise ValueError(f"Unknown VAD mode: {mode}")

    # Calculate Max per signal per channel for normalization
    # Shape: [num_signals, num_channels, 1]
    # max_vals = torch.max(torch.abs(audio_centered), dim=-1, keepdim=True)[0]
    max_vals = torch.quantile(torch.abs(audio_centered), 0.999, dim=-1, keepdim=True)

    # Denominator for normalization (max^2)
    # Add small epsilon to prevent division by zero
    denom = max_vals.pow(2) + 1e-16

    # Normalized Energy per channel/sample: (x^2) / (max^2)
    # Then take mean over channels
    # Shape: [num_signals, 1, num_samples]
    energy_norm = torch.mean(audio_centered.pow(2) / denom, dim=-2, keepdim=True)

    # 2. Thresholding (Linear Domain)
    # Convert dB threshold to linear power ratio
    # Formula: 10 * log10(E) >= thr_db  <==>  E >= 10^(thr_db / 10)
    # Note: We subtract the epsilon used in the original log formulation (1e-8),
    # but it's usually negligible compared to typical thresholds (e.g., -30dB = 1e-3).
    thr_lin = 10.0 ** (thr / 10.0)

    vad = energy_norm >= thr_lin

    # 3. Exact O(N) Gap Closing (bridges internal False gaps <= min_gap_samples without edge erosion)
    min_gap_samples = round(min_on * fs)
    if min_gap_samples <= 1 or int(vad.shape[-1]) == 0:
        return vad

    flat_vad = vad.reshape(-1, int(vad.shape[-1]))
    closed_rows = [
        close_short_gaps_1d(flat_vad[row_idx], min_gap_samples)
        for row_idx in range(int(flat_vad.shape[0]))
    ]
    return torch.stack(closed_rows, dim=0).reshape(vad.shape)


def vad_opt_original(
    audio: torch.Tensor, fs: float = 16000.0, thr: float = -30, min_on: float = 50e-3
) -> torch.Tensor:
    """
    Original non-optimized Voice Activity Detection.

    Args:
        audio (torch.Tensor): audio is a tensor of shape [..., num_channels, num_samples].
        fs (float): Sampling frequency.
        thr (float): Threshold in dB.
        min_on (float): Minimum duration of silence to bridge in seconds.
        
    Returns:
        torch.Tensor: Boolean VAD mask.
    """
    log.debug("Computing original VAD.")
    # audio is a tensor of shape [num_signals, num_channels, num_samples]

    # Normalisation
    audio = audio - torch.mean(audio, dim=-1, keepdim=True)
    audio = audio / torch.max(torch.abs(audio), dim=-1, keepdim=True)[0]

    # Compute energy in dB
    energy_db = 10 * torch.log10(
        torch.mean(audio.pow(2), dim=1, keepdim=True) + 1e-8
    )  # Add epsilon for stability

    # Detect voice activity using threshold
    vad = torch.ge(energy_db, thr)

    # --- REPLACEMENT START ---
    # Extend each active period efficiently using cumulative sum
    min_period = round(min_on * fs)
    if min_period <= 1:
        return vad

    vad_float = vad.to(audio.dtype)
    num_samples = vad_float.shape[-1]

    # Find the start of each active segment.
    # A segment starts if the current value is 1 and the previous was 0.
    padded_vad = torch.nn.functional.pad(vad_float, (1, 0), "constant", 0)
    is_start = (padded_vad[..., 1:] > padded_vad[..., :-1]).to(audio.dtype)

    # Create markers: +1 at the start of an extension, -1 at the end.
    markers = torch.zeros_like(vad_float)
    markers += is_start  # Add +1 at the start

    # Create the -1 markers for the end of the extension period
    end_markers = torch.nn.functional.pad(is_start, (min_period, 0))[..., :num_samples]
    markers -= end_markers

    # The cumulative sum will create blocks of '1's where VAD should be active.
    vad_extended = torch.cumsum(markers, dim=-1) > 0
    # --- REPLACEMENT END ---

    return vad_extended


def vad_opt_slow(
    audio: torch.Tensor, fs: float = 16000.0, thr: float = -30, min_on: float = 50e-3
) -> torch.Tensor:
    """
    Slow Voice Activity Detection using conv1d for morphological closing.

    Args:
        audio (torch.Tensor): audio is a tensor of shape [..., num_channels, num_samples].
        fs (float): Sampling frequency.
        thr (float): Threshold in dB.
        min_on (float): Minimum duration of silence to bridge in seconds.
        
    Returns:
        torch.Tensor: Boolean VAD mask.
    """
    log.debug("Computing slow VAD.")
    # audio is a tensor of shape [num_signals, num_channels, num_samples]

    # Normalisation
    audio = audio - torch.mean(audio, dim=-1, keepdim=True)
    audio = audio / torch.max(torch.abs(audio), dim=-1, keepdim=True)[0]

    # Compute energy in dB
    energy_db = 10 * torch.log10(torch.mean(audio.pow(2), dim=1, keepdim=True))

    # Detect voice activity using threshold
    vad = torch.ge(energy_db, thr)

    # Extend each active period
    min_period = round(min_on * fs)
    extension = torch.ones((1, 1, min_period), device=audio.device, dtype=audio.dtype)
    vad_extended = (
        torch.nn.functional.conv1d(
            vad.to(audio.dtype), extension, padding=min_period - 1
        )
        > 0
    )

    return vad_extended[:, :, : audio.shape[-1]]


def gerkmannSPP_STFT(stft_sig: torch.Tensor, inti_frames: int = 8) -> torch.Tensor:
    """
    Calculates the frequency-dependent Speech Presence Probability (SPP) based on Gerkmann & Hendriks (2012).

    Args:
        stft_sig (torch.Tensor): The STFT of the input signal.
        inti_frames (int): Number of initial frames used to estimate the noise floor. Defaults to 8.

    Returns:
        torch.Tensor: The estimated Speech Presence Probability per time-frequency bin.
    """
    log.debug("Computing Gerkmann SPP.")
    PH1mean = 0.5
    alphaPH1mean = 0.9
    alphaPSD = 0.8

    # Constants for a posteriori SPP
    q = 0.5
    priorFact = q / (1 - q)
    xiOptDb = 15
    xiOpt = 10 ** (xiOptDb / 10)
    logGLRFact = np.log(1 / (1 + xiOpt))
    GLRexp = xiOpt / (1 + xiOpt)

    noisyPer = stft_sig.abs() ** 2
    noisePow = noisyPer[..., :inti_frames].mean(dim=-1, keepdim=True)
    spp = torch.zeros(size=stft_sig.shape, device=noisyPer.device, dtype=noisyPer.dtype)

    for indFr in range(noisyPer.shape[-1]):
        noisyPerframe = noisyPer[..., [indFr]]
        snrPost1 = noisyPerframe / noisePow
        GLR = priorFact * torch.exp(
            torch.clamp(logGLRFact + GLRexp * snrPost1, max=200)
        )
        PH1 = GLR / (1 + GLR)
        # spp[..., indFr] = PH1[...,0]

        PH1mean = alphaPH1mean * PH1mean + (1 - alphaPH1mean) * PH1

        PH1[PH1mean > 0.99] = torch.clamp(PH1[PH1mean > 0.99], max=0.99)
        spp[..., indFr] = PH1[..., 0]

        estimate = PH1 * noisePow + (1 - PH1) * noisyPerframe
        noisePow = alphaPSD * noisePow + (1 - alphaPSD) * estimate

    return spp


def plot_vad_debug(audio_signal: torch.Tensor, vad_mask: torch.Tensor, save_path: str):
    """
    Plots audio channels and the VAD mask to verify alignment.

    Args:
        audio_signal: [M, N] tensor (M channels, N samples)
        vad_mask: [N] tensor (N samples), binary (0 or 1) or boolean
        save_path: File path to save the plot (include extension like .png)
    """
    # 1. Data Preparation
    # Ensure CPU and Numpy
    if audio_signal.ndim == 1:
        audio_signal = audio_signal.unsqueeze(0)

    M, N = audio_signal.shape
    audio_np = audio_signal.detach().cpu().numpy()
    mask_np = vad_mask.detach().cpu().float().numpy()

    # Normalize audio to [-1, 1] for visualization scaling
    max_val = np.abs(audio_np).max()
    if max_val > 0:
        audio_np = audio_np / max_val

    time_axis = np.arange(N)

    # 2. Plotting
    plt.figure(figsize=(12, 6))

    # Plot Audio Channels
    # If many channels, plot first one bold, others faint
    if M > 1:
        for m in range(1, M):
            plt.plot(time_axis, audio_np[m], color="gray", alpha=0.3, linewidth=0.5)
        plt.plot(
            time_axis,
            audio_np[0],
            color="black",
            alpha=0.8,
            linewidth=1.0,
            label="Ch 0 Audio",
        )
    else:
        plt.plot(
            time_axis,
            audio_np[0],
            color="black",
            alpha=0.8,
            linewidth=1.0,
            label="Audio",
        )

    # Plot Mask Overlay (Green Shading)
    # where=mask_np>0.5 handles both boolean and float masks
    plt.fill_between(
        time_axis,
        -1,
        1,
        where=(mask_np > 0.5),  # type: ignore
        color="green",
        alpha=0.2,
        label="VAD Active (Region)",
    )

    # Plot Mask Line (Red Step)
    plt.plot(
        time_axis,
        mask_np * 0.9,
        color="red",
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label="VAD Mask (Signal)",
    )

    # 3. Styling
    plt.ylim(-1.1, 1.1)
    plt.title(f"Audio Signal (Normalized) vs VAD Mask\nChannels: {M}, Samples: {N}")
    plt.xlabel("Sample Index")
    plt.ylabel("Normalized Amplitude")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)

    # 4. Save
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()  # Free memory
    print(f"VAD Plot saved to: {save_path}")
