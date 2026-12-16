"""Abstract database managers for MuSE-Toolbox.

Provides the foundational classes for source, noise, and RIR databases.
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger(__name__)


class BaseDB(ABC):
    """The fundamental abstract base class for all database managers.

    It enforces that every database manager must have a root directory and
    a `prepare_data` method, which handles one-time setup like downloading
    or pre-processing.
    """

    def __init__(self, root_dir: str | Path) -> None:
        """Initializes the base database manager.

        Args:
            root_dir (Union[str, Path]): Path to the database root directory.
        """
        self.root_dir = Path(root_dir)

    @abstractmethod
    def prepare_data(self) -> None:
        """Performs all one-time setup for the database.
        
        This can include downloading, unzipping, pre-processing, or creating cache files.
        This method should be idempotent (safe to run multiple times).
        """
        pass


class BaseSourceDB(BaseDB, ABC):
    """Abstract base class for databases that provide clean source signals (e.g., speech)."""

    supports_continuous_speaker_stream: bool = False

    def __init__(
        self,
        root_dir: str | Path,
        signal_lengths: float,
    ) -> None:
        """Initializes the base source database manager.

        Args:
            root_dir (str | Path): Path to the database root directory.
            signal_lengths (float): Default length of signals to generate.
        """
        super().__init__(root_dir)
        self.signal_lengths = signal_lengths

    @abstractmethod
    def get_speaker_clips(self, split: str) -> dict[str, list[Any]]:
        """Returns a dictionary of speaker clips for a given split.

        Args:
            split (str): The dataset split (e.g., 'train', 'val', 'test').

        Returns:
            dict[str, list[Any]]: Dictionary where keys are unique speaker IDs and
                values are lists of clips.
        """
        pass

    def get_speaker_stream_lengths(self, split: str) -> dict[str, int]:
        """Returns native total frame counts per speaker for continuous-stream DBs.

        Args:
            split (str): Generic dataset split identifier (``"train"``, ``"val"``, ``"test"``).

        Returns:
            dict[str, int]: Mapping from speaker ID to total available frames in ``split``.

        Raises:
            NotImplementedError: If the database does not support continuous speaker streaming.
        """
        _ = split
        raise NotImplementedError(
            f"{type(self).__name__} does not support continuous speaker streaming."
        )

    def load_speaker_stream_slice(
        self,
        split: str,
        speaker_id: str,
        start_frame: int,
        required_samples: int,
        target_fs: int,
        remove_silence: bool = False,
        vad_thr_db: float = -30.0,
        bridge_gaps_s: float = 0.25,
        wrap_crossfade_ms: float = 10.0,
        clean_speech_collar_s: float = 0.05,
        clean_speech_crossfade_s: float = 0.01,
    ) -> torch.Tensor:
        """Loads a continuous cyclic audio slice for a speaker at ``target_fs``.

        Args:
            split (str): Generic dataset split identifier (``"train"``, ``"val"``, ``"test"``).
            speaker_id (str): Speaker identifier within ``split``.
            start_frame (int): Starting frame index in the native speaker stream.
            required_samples (int): Desired number of output samples at ``target_fs``.
            target_fs (int): Target sampling frequency in Hz.
            remove_silence (bool, optional): Whether to strip silence using energy VAD.
                Defaults to ``False``.
            vad_thr_db (float, optional): Silence removal threshold in dB. Defaults to ``-30.0``.
            bridge_gaps_s (float, optional): Pause bridging duration for silence removal.
                Defaults to ``0.25``.
            wrap_crossfade_ms (float, optional): Half-Hann crossfade duration in ms when
                wrapping around the end of the speaker stream. Defaults to ``10.0``.
            clean_speech_collar_s (float, optional): Protective pre/post speech collar
                duration in seconds when ``remove_silence=True``. Defaults to ``0.05``.
            clean_speech_crossfade_s (float, optional): Half-Hann crossfade duration in
                seconds when splicing silence-compressed speech runs. Defaults to ``0.01``.

        Returns:
            torch.Tensor: 1D float32 audio tensor of shape ``(required_samples,)``.

        Raises:
            NotImplementedError: If the database does not support continuous speaker streaming.
        """
        _ = (
            split,
            speaker_id,
            start_frame,
            required_samples,
            target_fs,
            remove_silence,
            vad_thr_db,
            bridge_gaps_s,
            wrap_crossfade_ms,
            clean_speech_collar_s,
            clean_speech_crossfade_s,
        )
        raise NotImplementedError(
            f"{type(self).__name__} does not support continuous speaker streaming."
        )


class BaseRIRsDB(BaseDB, ABC):
    """Abstract base class for databases that provide Room Impulse Responses (RIRs)."""

    @property
    @abstractmethod
    def reverb_conditions(self) -> list[str] | list[float] | tuple[float, ...]:
        """Provides the available reverb conditions.

        Returns:
            list[str] | list[float] | tuple[float, ...]: Available reverb condition
                identifiers (e.g., ``['low', 'medium', 'high']``).
        """
        pass

    @abstractmethod
    def get_rir(self, **kwargs: Any) -> torch.Tensor:
        """Returns the RIR tensor data based on given criteria.

        Args:
            **kwargs: Arbitrary keyword arguments filtering the RIR selection.

        Returns:
            torch.Tensor: The selected RIR tensor.
        """
        pass

    def get_scenario_rirs(self, scenario_params: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Retrieves or simulates RIR tensors for all sources in a scenario.

        Args:
            scenario_params (dict[str, Any]): Scenario parameter dictionary containing
                ``"sources"``.

        Returns:
            dict[str, torch.Tensor]: Mapping from ``source["id"]`` to RIR tensor
                of shape ``(M, taps)``.
        """
        rirs: dict[str, torch.Tensor] = {}
        for source_info in scenario_params.get("sources", []):
            merged_kwargs = {**scenario_params, **source_info}
            rirs[str(source_info["id"])] = self.get_rir(**merged_kwargs)
        return rirs


class BaseNoiseDB(BaseDB, ABC):
    """Abstract base class for databases that provide noise signals."""

    @abstractmethod
    def get_noise(self, **kwargs: Any) -> torch.Tensor:
        """Returns the noise tensor data based on given criteria.

        The specific keyword arguments depend on the concrete implementation
        (e.g., reverb_condition, noise_type, microphone_array).

        Args:
            **kwargs: Arbitrary keyword arguments filtering the noise selection.

        Returns:
            torch.Tensor: The selected noise tensor.
        """
        pass
