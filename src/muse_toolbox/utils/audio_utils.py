import logging
from pathlib import Path

import soundfile as sf
import torch
import torchaudio

log = logging.getLogger(__name__)


def load_audio(
    filename: str | Path,
    signal_len: float | None = None,
    sampling_frequency: float = 16000.0,
) -> tuple[torch.Tensor, float]:
    """Loads an audio file, resamples, removes DC offset, and optionally truncates it.

    Uses ``torchcodec.decoders.AudioDecoder`` when available and falls back to
    ``soundfile`` + ``torchaudio.functional.resample`` if ``torchcodec`` / system
    FFmpeg shared libraries are unavailable (e.g., on minimal HPC compute nodes).

    Args:
        filename (str | Path): Path to the audio file.
        signal_len (float | None, optional): Desired duration in seconds. If ``None``,
            the full audio file is loaded. Defaults to ``None``.
        sampling_frequency (float, optional): Target sampling rate in Hz.
            Defaults to ``16000.0``.

    Returns:
        tuple[torch.Tensor, float]: A tuple containing:
            - Mean-normalized audio tensor of shape ``(C, T)``.
            - Effective sampling rate in Hz.
    """
    target_fs = int(sampling_frequency)
    try:
        from torchcodec.decoders import AudioDecoder

        decoder = AudioDecoder(source=filename, sample_rate=target_fs)
        samples = decoder.get_samples_played_in_range(stop_seconds=signal_len)
        audio_tensor = samples.data
        actual_sampling_rate = samples.sample_rate
    except (ImportError, OSError) as exc:
        log.debug(
            "torchcodec unavailable (%s); falling back to soundfile for %s.",
            exc,
            filename,
        )
        max_frames = (
            int(round(signal_len * target_fs)) if signal_len is not None else None
        )
        data, orig_sr = sf.read(str(filename), dtype="float32", always_2d=True)
        audio_tensor = torch.from_numpy(data.T.copy())
        if int(orig_sr) != target_fs:
            audio_tensor = torchaudio.functional.resample(
                audio_tensor, int(orig_sr), target_fs
            )
            actual_sampling_rate = float(target_fs)
        else:
            actual_sampling_rate = float(orig_sr)
        if max_frames is not None and audio_tensor.shape[-1] > max_frames:
            audio_tensor = audio_tensor[:, :max_frames]

    mean_normalized_audio = audio_tensor - audio_tensor.mean(dim=-1, keepdim=True)
    return mean_normalized_audio, actual_sampling_rate
