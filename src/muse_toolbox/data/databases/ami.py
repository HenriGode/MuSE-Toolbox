import logging
from pathlib import Path

import numpy as np
import torch

from muse_toolbox.data.databases.ami_label_parsers import BaseAMILabelParser
from muse_toolbox.utils.audio_utils import load_audio

log = logging.getLogger(__name__)

AMI_CIRCULAR_RADIUS_M: float = 0.10
AMI_TNO_LINEAR_SPACING_M: float = 0.10


def get_ami_array_mic_pos(
    meeting_id: str,
    array_id: str,
    channel_indices: list[int] | None = None,
    num_mics: int | None = None,
) -> np.ndarray:
    """Returns canonical 3D microphone coordinates ``(3, M)`` for an AMI array.

    Supports all AMI distant microphone topologies:
    - 8-channel uniform circular arrays (``r = 0.10`` m, ``z = 0.0``): ``Array1``
      across all rooms and Edinburgh (``EN*`` / ``ES*``) ``Array2``.
    - 4-channel uniform circular ceiling arrays (``r = 0.10`` m, ``z = 0.0``):
      Idiap (``IS*`` / ``IB*`` / ``IN*``) ``Array2``.
    - 10-channel uniform linear arrays (``delta = 0.10`` m centered along x-axis):
      TNO (``TS*``) ``Array2``, including ``TS3009d`` where physical channel ``09``
      (0-based index ``8``) is absent in the official release.

    Args:
        meeting_id (str): AMI meeting identifier (e.g., ``"EN2001a"``, ``"TS3009d"``).
        array_id (str): Array identifier (``"Array1"`` or ``"Array2"``).
        channel_indices (list[int] | None, optional): Loaded 0-based physical
            channel slot indices. Defaults to ``None`` (all slots, or TS3009d
            9-channel mapping when ``num_mics == 9``).
        num_mics (int | None, optional): Number of channels loaded for fallback
            resolution when ``channel_indices`` is omitted. Defaults to ``None``.

    Returns:
        np.ndarray: Microphone coordinates of shape ``(3, M)`` in meters
            (``np.float32``).
    """
    max_slot = max(channel_indices) + 1 if channel_indices else 0
    if array_id == "Array1" or (
        array_id == "Array2" and meeting_id.startswith(("EN", "ES"))
    ):
        total_slots = max(8, max_slot)
        angles = np.linspace(0.0, 2.0 * np.pi, num=total_slots, endpoint=False)
        full_coords = np.zeros((3, total_slots), dtype=np.float32)
        full_coords[0, :] = AMI_CIRCULAR_RADIUS_M * np.cos(angles)
        full_coords[1, :] = AMI_CIRCULAR_RADIUS_M * np.sin(angles)
    elif array_id == "Array2" and meeting_id.startswith(("IS", "IB", "IN")):
        total_slots = max(4, max_slot)
        angles = np.linspace(0.0, 2.0 * np.pi, num=total_slots, endpoint=False)
        full_coords = np.zeros((3, total_slots), dtype=np.float32)
        full_coords[0, :] = AMI_CIRCULAR_RADIUS_M * np.cos(angles)
        full_coords[1, :] = AMI_CIRCULAR_RADIUS_M * np.sin(angles)
    elif array_id == "Array2" and meeting_id.startswith("TS"):
        total_slots = max(10, max_slot)
        full_coords = np.zeros((3, total_slots), dtype=np.float32)
        slots = np.arange(total_slots, dtype=np.float32)
        full_coords[0, :] = (slots - 0.5 * (total_slots - 1)) * AMI_TNO_LINEAR_SPACING_M
    else:
        total_slots = max(int(num_mics or 8), max_slot, 1)
        angles = np.linspace(0.0, 2.0 * np.pi, num=total_slots, endpoint=False)
        full_coords = np.zeros((3, total_slots), dtype=np.float32)
        full_coords[0, :] = AMI_CIRCULAR_RADIUS_M * np.cos(angles)
        full_coords[1, :] = AMI_CIRCULAR_RADIUS_M * np.sin(angles)

    if channel_indices is None:
        if meeting_id == "TS3009d" and array_id == "Array2" and num_mics == 9:
            resolved_indices = [0, 1, 2, 3, 4, 5, 6, 7, 9]
        else:
            count = int(num_mics) if num_mics is not None else total_slots
            resolved_indices = list(range(count))
    else:
        resolved_indices = [int(idx) for idx in channel_indices]

    return full_coords[:, resolved_indices].astype(np.float32, copy=True)


class AMIDatabase:
    """Manages raw AMI audio files and parses ground truth labels."""

    def __init__(
        self,
        data_dir: str | Path,
        label_parser: BaseAMILabelParser,
        sampling_frequency: int,
    ) -> None:
        """Initializes the AMI database manager.

        Args:
            data_dir (str | Path): Path to the AMI database root.
            label_parser (BaseAMILabelParser): Instantiated label parser.
            sampling_frequency (int): Target sampling frequency in Hz.
        """
        self.data_dir = Path(data_dir)
        self.label_parser = label_parser
        self.fs = int(sampling_frequency)
        self.last_channel_indices: list[int] = []

    def get_meeting(
        self, meeting_id: str, array_id: str
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Loads multi-channel audio and sample-level SAD arrays for a meeting and array.

        Supports all AMI array topologies: 8-channel circular arrays (all rooms
        ``Array1`` and Edinburgh ``Array2``), 4-channel ceiling circular arrays
        (Idiap ``Array2``), and 10-channel linear arrays (TNO ``Array2``, or 9
        valid channels in ``TS3009d`` where channel ``09`` is an empty 44-byte
        WAV file in the official AMI release). Missing, empty, or unreadable
        individual channel files are skipped with a warning, and the 0-based
        physical channel indices loaded in the last call are stored in
        ``self.last_channel_indices``.

        Args:
            meeting_id (str): AMI meeting identifier (e.g., ``"EN2001a"``).
            array_id (str): Array identifier (e.g., ``"Array1"`` or ``"Array2"``).

        Returns:
            tuple[torch.Tensor, dict[str, torch.Tensor]]:
                - ``audio``: Audio waveform of shape ``(num_mics, num_samples)``.
                - ``sad_samples``: Dictionary mapping speaker IDs to boolean activity arrays.

        Raises:
            FileNotFoundError: If no valid audio channels are found for the meeting array.
        """
        meeting_dir = self.data_dir / meeting_id / "audio"

        channels: list[torch.Tensor] = []
        channel_indices: list[int] = []
        # AMI arrays have up to 10 microphones (TNO Array2 has 10; Idiap Array2 has 4; others 8).
        for i in range(1, 11):
            wav_path = meeting_dir / f"{meeting_id}.{array_id}-{i:02d}.wav"
            if not wav_path.exists():
                continue
            if wav_path.stat().st_size <= 44:
                log.warning(
                    "Skipping empty WAV file (%d bytes): %s",
                    wav_path.stat().st_size,
                    wav_path,
                )
                continue

            try:
                waveform, _ = load_audio(wav_path, sampling_frequency=self.fs)
            except Exception as exc:
                log.warning(
                    "Skipping unreadable/empty channel file %s: %s", wav_path, exc
                )
                continue

            if waveform.numel() == 0 or waveform.shape[-1] == 0:
                log.warning("Skipping zero-sample decoded channel file: %s", wav_path)
                continue

            channels.append(waveform[0])
            channel_indices.append(i - 1)

        if not channels:
            raise FileNotFoundError(
                f"No valid audio channels found for {meeting_id} {array_id} in {meeting_dir}"
            )

        lengths = {int(ch.shape[-1]) for ch in channels}
        if len(lengths) > 1:
            min_len = min(lengths)
            log.warning(
                "Channel length mismatch in %s %s (%s); trimming to %d samples.",
                meeting_id,
                array_id,
                sorted(lengths),
                min_len,
            )
            channels = [ch[:min_len] for ch in channels]

        self.last_channel_indices = channel_indices
        audio = torch.stack(channels, dim=0)
        total_samples = int(audio.shape[1])
        sad_samples = self.label_parser.get_sad_samples(meeting_id, total_samples)

        return audio, sad_samples
