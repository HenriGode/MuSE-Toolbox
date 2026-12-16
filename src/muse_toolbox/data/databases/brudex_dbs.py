from collections.abc import Sequence
import logging
import os
from pathlib import Path
from typing import TypedDict, Unpack

import mat73
import numpy as np
import torch
import torchaudio
from tqdm import tqdm

from muse_toolbox.data.databases.base_DBs import BaseNoiseDB, BaseRIRsDB

log = logging.getLogger(__name__)


class BrudexRirKwargs(TypedDict):
    """Defines the required keyword arguments for getting a BRUDEX RIR."""

    reverb_condition: str
    doa: int
    microphone_array: str


class BrudexNoiseKwargs(TypedDict):
    """Defines the required keyword arguments for getting a BRUDEX noise."""

    reverb_condition: str
    noise_type: str
    microphone_array: str

BRUDEX_ORIGINAL_SAMPLING_FREQUENCY = 48000  # [Hz]
MICROPHONE_CHANNEL_MAPPING = {
    "BTE_IE": [0, 1, 2, 3, 4, 5],
    "BTE": [0, 1, 2, 3],
    "IE": [4, 5],
    "BTE_front": [0, 2],
    "BTE_rear": [1, 3],
    "BTE_left": [0, 1],
    "BTE_right": [2, 3],
    "BTE_front_IE": [0, 2, 4, 5],
    "BTE_rear_IE": [1, 3, 4, 5],
    "BTE_left_IE_left": [0, 1, 4],
    "BTE_right_IE_right": [2, 3, 5],
    "BTE_left_IE_right": [0, 1, 5],
    "BTE_right_IE_left": [2, 3, 4],
    "BTE_IE_EM": list(range(42)),
    "6_emics_centered": [20, 21, 26, 27, 32, 33],  # [15, 16, 21, 22, 27, 28],
}


def _build_brudex_channel_coords_m() -> np.ndarray:
    """Builds canonical 3D coordinates ``(3, 42)`` for all BRUDEX channels in meters.

    Coordinate frame origin ``(0, 0, 0)`` is placed at the center of the G.R.A.S.
    KEMAR 45 BM inter-aural axis (midpoint between left and right ear-canal entrances,
    at lab height ``~1.50 m``), with ``+x`` right, ``+y`` front (``0 deg`` DOA), and
    ``+z`` upward:

    - **In-ear microphones (``H5``, ``H6`` / channels 4, 5):** ``x = +-71.5 mm``
      (``143 mm`` ANSI S3.36 / IEC 60318-7 KEMAR bitragion breadth), ``y = 0.0 mm``,
      ``z = 0.0 mm``.
    - **Behind-the-ear microphones (``H1``–``H4`` / channels 0–3):** Mounted on the
      Oldenburg BTE hearing-aid shells resting over the KEMAR anthropometric pinnae
      at lateral breadth ``x = +-80.0 mm`` (``160 mm`` inter-BTE breadth). Acoustic
      direct-path TOA analysis on BRUDEX ``0 deg`` / ``180 deg`` RIRs confirms that
      the front BTE ports (``H1``, ``H3``) align horizontally with the ear-canal
      entrance (``y = 0.0 mm``), while the rear BTE ports (``H2``, ``H4``) sit
      ``15.2 mm`` posterior (``y = -15.2 mm``, matching BRUDEX README ``~15 mm`` and
      Oldenburg BTE shell span ``7.6 + 7.6 = 15.2 mm``, Kayser et al. 2009 / Denk
      et al. 2018). Vertically, the front BTE ports sit at the top of the KEMAR
      pinna arch (``z = +25.0 mm``) and the rear BTE ports sit ``4.7 mm`` lower along
      the curved BTE housing (``z = +20.3 mm``, Kayser et al. 2009: ``2.1 + 2.6 mm``),
      giving a 3D Euclidean front-to-rear spacing of ``15.9 mm`` and ipsilateral
      BTE-to-IE distances of ``26.4 mm`` (front) and ``26.7 mm`` (rear).
    - **External microphones (``E1``–``E36`` / channels 6–41):** Uniform ``6 x 6``
      grid with ``0.95 m`` spacing at height ``z = 0.0 m`` (``~1.50 m`` from floor)
      relative to KEMAR at ``(2.90, 3.50) m`` in the ``6 x 7 m`` laboratory.

    Returns:
        np.ndarray: Coordinate array of shape ``(3, 42)`` (``np.float32``).
    """
    coords = np.zeros((3, 42), dtype=np.float32)
    # 0-3: H1 BTE front left, H2 BTE rear left, H3 BTE front right, H4 BTE rear right
    coords[:, 0] = [-0.0800, 0.0000, 0.0250]
    coords[:, 1] = [-0.0800, -0.0152, 0.0203]
    coords[:, 2] = [0.0800, 0.0000, 0.0250]
    coords[:, 3] = [0.0800, -0.0152, 0.0203]
    # 4-5: H5 in-ear left, H6 in-ear right (143 mm KEMAR 45 BM bitragion breadth)
    coords[:, 4] = [-0.0715, 0.0000, 0.0000]
    coords[:, 5] = [0.0715, 0.0000, 0.0000]
    # 6-41: External microphones E1..E36 (6x6 grid with 0.95 m spacing, z = 0.0 m)
    for e_idx in range(36):
        row = e_idx // 6
        col = e_idx % 6
        coords[0, 6 + e_idx] = (0.75 + 0.95 * col) - 2.90
        coords[1, 6 + e_idx] = (0.80 + 0.95 * row) - 3.50
        coords[2, 6 + e_idx] = 0.0
    return coords


BRUDEX_CHANNEL_COORDS_M: np.ndarray = _build_brudex_channel_coords_m()

BRUDEX_INDICES_TO_ARRAY_NAME: dict[tuple[int, ...], str] = {
    tuple(int(c) for c in indices): name
    for name, indices in MICROPHONE_CHANNEL_MAPPING.items()
}

BRUDEX_PREDEFINED_SUBARRAYS: tuple[str, ...] = (
    "BTE_IE",
    "BTE",
    "BTE_front_IE",
    "BTE_rear_IE",
    "BTE_left_IE_right",
    "BTE_right_IE_left",
    "BTE_front",
    "BTE_rear",
    "IE",
)


def resolve_brudex_array_name(channel_indices: Sequence[int]) -> str:
    """Resolves a sequence of physical BRUDEX channel IDs to a canonical array name.

    Matches both exact order and sorted physical channel indices against
    ``MICROPHONE_CHANNEL_MAPPING``, falling back to ``"custom_<id1>-<id2>..."``
    for arbitrary non-standard channel combinations.

    Args:
        channel_indices (Sequence[int]): Physical BRUDEX channel indices (0..5 or 0..41).

    Returns:
        str: Canonical array identifier (e.g., ``"IE"``, ``"BTE_front"``, or
            ``"custom_0-3-5"``).

    Raises:
        ValueError: If ``channel_indices`` is empty.
    """
    key = tuple(int(i) for i in channel_indices)
    if not key:
        raise ValueError("channel_indices cannot be empty.")
    if key in BRUDEX_INDICES_TO_ARRAY_NAME:
        return BRUDEX_INDICES_TO_ARRAY_NAME[key]
    sorted_key = tuple(sorted(key))
    if sorted_key in BRUDEX_INDICES_TO_ARRAY_NAME:
        return BRUDEX_INDICES_TO_ARRAY_NAME[sorted_key]
    return "custom_" + "-".join(str(i) for i in key)


def resolve_brudex_subarray_local_indices(
    target_array: str, base_array: str = "BTE_IE"
) -> list[int]:
    """Resolves local channel slice indices for ``target_array`` inside ``base_array``.

    Args:
        target_array (str): Target sub-array key in ``MICROPHONE_CHANNEL_MAPPING``.
        base_array (str, optional): Stored base array key in ``MICROPHONE_CHANNEL_MAPPING``.
            Defaults to ``"BTE_IE"``.

    Returns:
        list[int]: Local 0-based channel indices slicing ``base_array`` into ``target_array``.

    Raises:
        KeyError: If either ``target_array`` or ``base_array`` is unknown.
        ValueError: If ``target_array`` contains channels not present in ``base_array``.
    """
    if target_array not in MICROPHONE_CHANNEL_MAPPING:
        raise KeyError(
            f"Unknown BRUDEX target_array '{target_array}'. "
            f"Valid options: {sorted(MICROPHONE_CHANNEL_MAPPING.keys())}"
        )
    if base_array not in MICROPHONE_CHANNEL_MAPPING:
        raise KeyError(
            f"Unknown BRUDEX base_array '{base_array}'. "
            f"Valid options: {sorted(MICROPHONE_CHANNEL_MAPPING.keys())}"
        )
    base_pos = {
        int(phys_ch): local_idx
        for local_idx, phys_ch in enumerate(MICROPHONE_CHANNEL_MAPPING[base_array])
    }
    missing = [
        int(phys_ch)
        for phys_ch in MICROPHONE_CHANNEL_MAPPING[target_array]
        if int(phys_ch) not in base_pos
    ]
    if missing:
        raise ValueError(
            f"BRUDEX target_array '{target_array}' requires physical channels {missing} "
            f"which are not present in base_array '{base_array}' "
            f"({MICROPHONE_CHANNEL_MAPPING[base_array]})."
        )
    return [base_pos[int(phys_ch)] for phys_ch in MICROPHONE_CHANNEL_MAPPING[target_array]]


def get_brudex_mic_pos(microphone_array: str) -> np.ndarray:
    """Returns 3D coordinates ``(3, M)`` in meters for a BRUDEX microphone subset.

    Args:
        microphone_array (str): Array subset name from ``MICROPHONE_CHANNEL_MAPPING``
            (e.g., ``"BTE_IE"``, ``"BTE"``, ``"BTE_front"``, ``"BTE_left_IE_right"``).

    Returns:
        np.ndarray: Coordinate array of shape ``(3, M)`` (``np.float32``).

    Raises:
        KeyError: If ``microphone_array`` is not in ``MICROPHONE_CHANNEL_MAPPING``.
    """
    if microphone_array not in MICROPHONE_CHANNEL_MAPPING:
        raise KeyError(
            f"Unknown BRUDEX microphone_array '{microphone_array}'. "
            f"Valid options: {sorted(MICROPHONE_CHANNEL_MAPPING.keys())}"
        )
    mic_indices = MICROPHONE_CHANNEL_MAPPING[microphone_array]
    return BRUDEX_CHANNEL_COORDS_M[:, mic_indices].astype(np.float32, copy=True)


class BrudexRIRsDB(BaseRIRsDB):
    """
    Manages and provides paths to BRUDEX RIR files. Inherits from BaseRIRsDB.
    Handles pre-processing of original .mat files into specialized .pt files.
    """

    def __init__(
        self,
        root_dir: str | Path,
        sampling_frequency: int,
        reverb_conditions: list[str],
        doas: list[int],
        microphone_arrays: list[str],
    ):
        super().__init__(root_dir=root_dir)
        self.sampling_frequency = sampling_frequency
        self._reverb_conditions = reverb_conditions
        self.doas = doas
        self.microphone_arrays = microphone_arrays
        self._mat_rirs = self._scan_for_mat_files()
        log.info(f"Found {len(self._mat_rirs)} RIR .mat files to consider.")

    @property
    def reverb_conditions(self) -> list[str]:
        """Returns the list of reverb conditions this database was configured with."""
        return self._reverb_conditions

    def _scan_for_mat_files(self) -> dict[tuple[str, int], Path]:
        """Scans for original RIR .mat files."""
        mat_rirs = {}
        rir_root = self.root_dir / "rir"
        for reverb in self.reverb_conditions:
            for doa in self.doas:
                stem = BrudexDatabase.construct_rir_filename_stem(reverb, doa)
                mat_path = rir_root / f"rev_{reverb}" / f"{stem}.mat"
                if mat_path.exists():
                    mat_rirs[(reverb, doa)] = mat_path
        return mat_rirs

    def prepare_data(self):
        """Converts original BRUDEX RIR .mat files into specialized .pt files."""
        log.info("Starting BRUDEX RIR .mat to .pt pre-processing...")
        if not self._mat_rirs:
            log.info("No RIR .mat files found to pre-process. Skipping.")
            return

        BrudexDatabase._process_mat_files(
            mat_files=set(self._mat_rirs.values()),
            sampling_frequency=self.sampling_frequency,
            microphone_arrays=self.microphone_arrays,
            desc="Pre-processing BRUDEX RIRs",
        )

    def get_rir(
        self, **kwargs: Unpack[BrudexRirKwargs]
    ) -> torch.Tensor:  # <-- Use the specific type
        """
        Retrieves the path for a specific RIR and loads it into a tensor.
        This method is now type-safe using the BrudexRirKwargs TypedDict.
        """
        # The old try-except block can be removed.
        reverb_condition = kwargs["reverb_condition"]
        doa = kwargs["doa"]
        microphone_array = kwargs["microphone_array"]

        rir_path = BrudexDatabase._get_specialized_path_from_key(
            key=(reverb_condition, doa),
            mic_array=microphone_array,
            mat_map=self._mat_rirs,
            sampling_frequency=self.sampling_frequency,
            file_type="RIR",
        )
        return torch.load(rir_path, map_location="cpu")


class BrudexNoiseDB(BaseNoiseDB):
    """
    Manages and provides paths to BRUDEX noise files. Inherits from BaseNoiseDB.
    Handles pre-processing of original .mat files into specialized .pt files.
    """

    def __init__(
        self,
        root_dir: str | Path,
        sampling_frequency: int,
        reverb_conditions: list[str],
        noise_types: list[str],
        microphone_arrays: list[str],
    ):
        super().__init__(root_dir=root_dir)
        self.sampling_frequency = sampling_frequency
        self.reverb_conditions = reverb_conditions
        self.noise_types = noise_types
        self.microphone_arrays = microphone_arrays
        self._mat_noises = self._scan_for_mat_files()
        log.info(f"Found {len(self._mat_noises)} noise .mat files to consider.")

    def _scan_for_mat_files(self) -> dict[tuple[str, str], Path]:
        """Scans for original noise .mat files."""
        mat_noises = {}
        noise_root = self.root_dir / "noise"
        for reverb in self.reverb_conditions:
            for noise_type in self.noise_types:
                stem = BrudexDatabase.construct_noise_filename_stem(reverb, noise_type)
                mat_path = noise_root / f"rev_{reverb}" / f"{stem}.mat"
                if mat_path.exists():
                    mat_noises[(reverb, noise_type)] = mat_path
        return mat_noises

    def prepare_data(self):
        """Converts original BRUDEX noise .mat files into specialized .pt files."""
        log.info("Starting BRUDEX noise .mat to .pt pre-processing...")
        if not self._mat_noises:
            log.info("No noise .mat files found to pre-process. Skipping.")
            return

        BrudexDatabase._process_mat_files(
            mat_files=set(self._mat_noises.values()),
            sampling_frequency=self.sampling_frequency,
            microphone_arrays=self.microphone_arrays,
            desc="Pre-processing BRUDEX Noises",
        )

    def get_noise(
        self, **kwargs: Unpack[BrudexNoiseKwargs]
    ) -> torch.Tensor:  # <-- Use the specific type
        """
        Retrieves the path for a specific noise file and loads it into a tensor.
        This method is now type-safe using the BrudexNoiseKwargs TypedDict.
        """
        # The old try-except block can be removed.
        reverb_condition = kwargs["reverb_condition"]
        noise_type = kwargs["noise_type"]
        microphone_array = kwargs["microphone_array"]

        noise_path = BrudexDatabase._get_specialized_path_from_key(
            key=(reverb_condition, noise_type),
            mic_array=microphone_array,
            mat_map=self._mat_noises,
            sampling_frequency=self.sampling_frequency,
            file_type="noise",
        )
        noise = torch.load(noise_path, map_location="cpu")
        # Trim the 100 ms BRUDEX hardware fade-in ramp before stationary looping/slicing
        trim_samples = int(round(0.10 * self.sampling_frequency))
        if noise.ndim == 2 and trim_samples > 0 and noise.shape[1] > trim_samples * 4:
            noise = noise[:, trim_samples:].contiguous()
        return noise


class BrudexDatabase:
    """
    A utility class containing static methods shared by BrudexRIRsDB and BrudexNoiseDB.
    This class is no longer instantiated directly. Its methods are used to avoid
    code duplication in the specialized DB classes.
    """

    @staticmethod
    def _process_mat_files(
        mat_files: set[Path],
        sampling_frequency: int,
        microphone_arrays: list[str],
        desc: str,
    ):
        """Generic logic to convert a set of .mat files to specialized .pt files."""
        resampler = torchaudio.transforms.Resample(
            orig_freq=BRUDEX_ORIGINAL_SAMPLING_FREQUENCY,
            new_freq=sampling_frequency,
        )
        converted_count = 0
        for mat_path in tqdm(mat_files, desc=desc):

            tensor_data = None
            for mic_array in microphone_arrays:
                specialized_pt_path = BrudexDatabase._get_specialized_path(
                    mat_path, sampling_frequency, mic_array
                )
                if specialized_pt_path.exists():
                    continue

                if tensor_data is None:
                    tensor_data = torch.from_numpy(
                        mat73.loadmat(mat_path)["data"]
                    ).float()

                try:
                    mic_indices = MICROPHONE_CHANNEL_MAPPING[mic_array]
                    channel_selected_data = tensor_data[:, mic_indices].mT
                    resampled_data = resampler(channel_selected_data)
                    torch.save(resampled_data, specialized_pt_path)
                    converted_count += 1
                except Exception as e:
                    log.error(
                        f"Error creating specialized file for {mic_array} from {mat_path}: {e}"
                    )
        if converted_count > 0:
            log.info(f"Created {converted_count} new specialized .pt files.")

    @staticmethod
    def _get_specialized_path(
        mat_path: Path, sampling_frequency: int, mic_array: str
    ) -> Path:
        """Constructs the path for a specialized .pt file from an original .mat path."""
        specialized_filename = f"{mat_path.stem}_{sampling_frequency}_{mic_array}.pt"
        return mat_path.parent / specialized_filename

    @staticmethod
    def _get_specialized_path_from_key(
        key: tuple,
        mic_array: str,
        mat_map: dict,
        sampling_frequency: int,
        file_type: str,
    ) -> Path:
        """Looks up a .mat path by key and constructs the specialized .pt path."""
        original_mat_path = mat_map.get(key)
        if not original_mat_path:
            raise FileNotFoundError(
                f"Original {file_type} .mat for key={key} not found."
            )
        path = BrudexDatabase._get_specialized_path(
            original_mat_path, sampling_frequency, mic_array
        )
        if not path.exists():
            raise FileNotFoundError(
                f"Specialized {file_type} file not found: {path}. Please run prepare_data again."
            )
        return path

    @staticmethod
    def construct_rir_filename_stem(reverb_condition: str, doa: int) -> str:
        """Constructs the standard filename stem for an averaged BRUDEX RIR file."""
        return f"RIR_av_{reverb_condition}_DOA_{doa}deg"

    @staticmethod
    def construct_noise_filename_stem(reverb_condition: str, noise_type: str) -> str:
        """Constructs the standard filename stem for an averaged BRUDEX noise file."""
        return f"noise{noise_type.capitalize()}_av_{reverb_condition}"
