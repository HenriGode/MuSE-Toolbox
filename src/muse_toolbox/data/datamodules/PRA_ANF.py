from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import logging
from pathlib import Path
import random
from typing import Any, TypedDict, Unpack

from muse_toolbox.data.datamodules.base_datamodule import BaseDataModule
import numpy as np
from omegaconf import OmegaConf
import torch
from muse_toolbox.data.databases.base_DBs import BaseDB, BaseRIRsDB, BaseNoiseDB, BaseSourceDB
from muse_toolbox.data.simulation.base_scenario_generator import BaseScenarioGenerator, ScenarioGenerationConfig
from muse_toolbox.data.simulation.microphone_array import MicrophoneArray
import muse_toolbox.data.databases as all_dbs
from muse_toolbox.utils import (
    STFTtransform,
    load_audio,
    loop_noise_equal_power,
    sample_parameter,
    simDiffuseNoiseANF,
    simRIR_shoebox_PRA,
)

log = logging.getLogger(__name__)


# --- Step 1A: Define Type-Safe Dictionaries for RIR/Noise Generation ---


class PraRirKwargs(TypedDict):
    """Defines the required keyword arguments for generating a PRA RIR."""

    room_dims: list[float]
    source_pos: list[float]
    mic_pos: list[float]
    rt60: float
    mic_array: str  # To know which microphone positions to use


class AnfNoiseKwargs(TypedDict):
    """Defines the required keyword arguments for spatializing ANF noise."""

    room_dims: list[float]
    mic_pos: list[float]
    mic_array: str
    signal_length: int  # Added for clarity
    split: str  # Added to select the correct noise file
    noise_file_path: str  # Path to the noise file to be used


@dataclass
class PraAnfConfig:
    """Configuration specific to the Pyroomacoustics + ANF DataModule."""

    # Room dimensions (can be discrete lists or {min, max} dictionaries)
    room_dims: list[Any] = field(
        default_factory=lambda: [{"min": 4.0, "max": 8.0}, {"min": 4.0, "max": 8.0}, {"min": 2.5, "max": 4.0}]
    )

    # RT60 values in seconds
    rt60s: list[float] | float = 0.4

    microphone_arrays: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "num_mics": 4,
                "geometry": "cube_volume",
                "distribution": "random",
                "max_distance": 0.10,
                "min_distance": 0.01,
                "radius": 0.10,
                "rotation": "fixed",
                "restrict_rot_2_xy_plane": False,
                "fix_height": None,
            }
        ]
    )

    # Constraints for positioning the array center
    mic_array_min_distance: float = 0.5  # [m] from walls
    mic_array_position: list[list[float]] = field(
        default_factory=lambda: [[3.2], [3.2], [1.6]]
    )  # Default position if not randomly placed
    # Source position constraints relative walls the mic array and each other
    sources_min_distance: float = 0.5  # [m]
    min_doa_between_sources: float = (
        30.0  # [°], minimum angular separation between sources as seen from the mic array center
    )

    fix_source_heights: float | None = None  # [m], None to not fix heights


class PraRIRsDB(BaseRIRsDB):
    """
    Generates RIRs on-the-fly using Pyroomacoustics.
    This class does not pre-process or load files from disk.
    """

    def __init__(self, root_dir: str | Path, sampling_frequency: int):
        super().__init__(root_dir=root_dir)
        self.fs = sampling_frequency
        # No file scanning needed as RIRs are generated dynamically.
        log.info(f"Initialized PraRIRsDB for on-the-fly RIR generation at {self.fs} Hz.")

    def prepare_data(self):
        """No data preparation is needed for generated RIRs."""
        pass

    @property
    def reverb_conditions(self) -> list[float]:
        """Returns an empty list as RT60 is sampled dynamically."""
        return []

    def get_rir(self, **kwargs: Unpack[PraRirKwargs]) -> torch.Tensor:
        """Generates a single RIR tensor based on the provided parameters."""
        rir = simRIR_shoebox_PRA(
            room_dim=kwargs["room_dims"],
            mic_positions=kwargs["mic_pos"],
            source_positions=[kwargs["source_pos"]],
            rt60=kwargs["rt60"],
            fs=self.fs,
        )
        return rir.squeeze(0)

    def get_scenario_rirs(self, scenario_params: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Simulates RIRs for all sources in a scenario in one batched ShoeBox call.

        Args:
            scenario_params (dict[str, Any]): Scenario parameter dictionary containing
                ``room_dims``, ``mic_pos``, ``rt60``, and ``sources``.

        Returns:
            dict[str, torch.Tensor]: Mapping from ``source["id"]`` to RIR tensor
                of shape ``(M, taps)``.
        """
        sources = scenario_params.get("sources", [])
        if not sources:
            return {}
        source_positions = [s["source_pos"] for s in sources]
        rirs_batch = simRIR_shoebox_PRA(
            room_dim=scenario_params["room_dims"],
            mic_positions=scenario_params["mic_pos"],
            source_positions=source_positions,
            rt60=scenario_params["rt60"],
            fs=self.fs,
        )
        return {str(s["id"]): rirs_batch[idx] for idx, s in enumerate(sources)}


class AnfNoiseDB(BaseNoiseDB):
    """
    Generates diffuse noise on-the-fly using ANF-Generator. It uses a
    BaseSourceDB instance to dynamically load single-channel noise files.
    """

    def __init__(
        self,
        root_dir: str | Path,
        noise_source_db: BaseSourceDB,
        sampling_frequency: int,
    ):
        super().__init__(root_dir=root_dir)
        self.noise_source_db: BaseSourceDB = noise_source_db
        self.fs = sampling_frequency
        log.info(
            "Initialized AnfNoiseDB to use a noise DB for on-the-fly diffuse noise generation."
        )

    def prepare_data(self):
        """No data preparation is needed here; it's handled by the source DB."""
        pass

    def get_noise(self, **kwargs: Unpack[AnfNoiseKwargs]) -> torch.Tensor:
        """Generates spatially coherent diffuse noise from an STFT-modulated DEMAND clip.

        Draws one random ``signal_length``-second mono reference segment from DEMAND,
        computes its time-varying STFT magnitude envelope ``M_ref(f, t)``, modulates ``M``
        mutually independent unit-RMS white Gaussian noise STFTs ``W_m(f, t)``,
        reconstructs ``M`` uncorrelated inputs via ISTFT, and passes them into
        ``simDiffuseNoiseANF``.

        Args:
            **kwargs (Unpack[AnfNoiseKwargs]): Scenario geometry, duration, and noise path.

        Returns:
            torch.Tensor: Diffuse noise tensor of shape ``(num_mics, signal_len_samples)``.
        """
        mic_pos_arr = np.asarray(kwargs["mic_pos"])
        num_mics = int(mic_pos_arr.shape[1])
        signal_len = kwargs["signal_length"]
        signal_len_samples = int(round(signal_len * self.fs))
        noise_file_path = kwargs["noise_file_path"]

        noise_signal, _ = load_audio(noise_file_path, sampling_frequency=self.fs)
        noise_mono = noise_signal[:1].to(dtype=torch.float32)

        if int(noise_mono.shape[1]) >= signal_len_samples:
            max_start = int(noise_mono.shape[1]) - signal_len_samples
            start_idx = random.randint(0, max_start) if max_start > 0 else 0
            x_ref = noise_mono[0, start_idx : start_idx + signal_len_samples]
        else:
            x_ref = loop_noise_equal_power(
                noise_mono,
                target_samples=signal_len_samples,
                crossfade_samples=int(round(0.5 * self.fs)),
            )[0]

        n_fft = 512
        hop = 128
        win = torch.hann_window(n_fft, dtype=torch.float32, device=x_ref.device)
        x_stft = torch.stft(
            x_ref, n_fft=n_fft, hop_length=hop, window=win, return_complex=True
        )
        mag_ref = torch.abs(x_stft)

        white = torch.randn(
            (num_mics, signal_len_samples), dtype=torch.float32, device=x_ref.device
        )
        w_stft = torch.stft(
            white, n_fft=n_fft, hop_length=hop, window=win, return_complex=True
        )
        w_rms = torch.sqrt(torch.mean(torch.abs(w_stft).pow(2), dim=-1, keepdim=True)) + 1e-12
        w_unit = w_stft / w_rms
        u_stft = mag_ref.unsqueeze(0) * w_unit
        u_time = torch.istft(
            u_stft,
            n_fft=n_fft,
            hop_length=hop,
            window=win,
            length=signal_len_samples,
        ).to(dtype=torch.float32)

        if num_mics <= 1:
            return u_time

        return simDiffuseNoiseANF(
            mic_positions=mic_pos_arr.T,
            input_signals=u_time.cpu().numpy(),
            fs=self.fs,
        )

    # --- Step 4: Implement the Scenario Generator ---


class PraAnfScenarioGeneratorDataset(BaseScenarioGenerator):
    """
    Dataset class for generating acoustic scenarios dynamically using Pyroomacoustics 
    (PRA) for RIRs and the ANF-Generator for diffuse noise.
    """
    def __init__(
        self,
        id: str,
        num_scenarios: int,
        transform: STFTtransform,
        sampling_frequency: int,
        generation_config: ScenarioGenerationConfig,
        pra_anf_config: PraAnfConfig,
        rir_db: PraRIRsDB,
        noise_db: AnfNoiseDB,
        source_dbs: dict[str, BaseSourceDB],
        seed: int | None,
        acc_device: torch.device,
    ):
        """
        Initializes the dynamic scenario generator.

        Args:
            id (str): Unique identifier for this dataset split.
            num_scenarios (int): Number of scenarios to generate.
            transform (STFTtransform): STFT configuration.
            sampling_frequency (int): Sampling frequency of the audio.
            generation_config (ScenarioGenerationConfig): Generic scenario parameters.
            pra_anf_config (PraAnfConfig): Config specific to PRA and ANF.
            rir_db (PraRIRsDB): PRA RIR generator.
            noise_db (AnfNoiseDB): ANF diffuse noise generator.
            source_dbs (dict[str, BaseSourceDB]): Clean speech databases.
            seed (int | None): Random seed.
            acc_device (torch.device): Device for accelerated generation.
        """
        self.pra_anf_config = pra_anf_config
        super().__init__(
            id=id,
            num_scenarios=num_scenarios,
            transform=transform,
            sampling_frequency=sampling_frequency,
            generation_config=generation_config,
            source_dbs=source_dbs,
            rir_db=rir_db,
            noise_db=noise_db,
            seed=seed,
            acc_device=acc_device,
        )
        self.noise_db: AnfNoiseDB = noise_db

    def _sample_scenario_parameters(self) -> dict[str, Any]:
        """
        Samples all dynamic parameters for one scenario.

        Returns:
            dict[str, Any]: Sampled scenario configuration including room dimensions, 
                RT60, mic positions, source positions, etc.
        """

        split_name = self._get_split_name()

        # Sample room dimensions and RT60
        room_dims = [sample_parameter(d) for d in self.pra_anf_config.room_dims]
        rt60 = sample_parameter(self.pra_anf_config.rt60s)

        # Sample a microphone array configuration and place it in the room
        import copy
        mic_array_config = copy.deepcopy(random.choice(self.pra_anf_config.microphone_arrays))

        rotation = mic_array_config.pop("rotation", "random")
        restrict_rot_2_xy = mic_array_config.pop("restrict_rot_2_xy_plane", False)
        fix_height = mic_array_config.pop("fix_height", None)
        mic_array = MicrophoneArray(**mic_array_config)

        # if the fixed position has ranges instead of fixed values, sample from the ranges
        if self.pra_anf_config.mic_array_position is not None:
            mic_array_position = []
            for dim in self.pra_anf_config.mic_array_position:
                if isinstance(dim, Sequence) and not isinstance(dim, (str, bytes)):
                    if len(dim) == 2:
                        mic_array_position.append(
                            float(sample_parameter((float(dim[0]), float(dim[1]))))
                        )
                    elif len(dim) == 1:
                        mic_array_position.append(float(dim[0]))
                    else:
                        mic_array_position.append(float(sample_parameter(list(dim))))
                else:
                    mic_array_position.append(float(sample_parameter(dim)))
        else:
            mic_array_position = None

        mic_pos = mic_array.place(
            room_dims,
            self.pra_anf_config.mic_array_min_distance,
            restrict_rot_2_xy_plane=restrict_rot_2_xy,
            fix_height=fix_height,
            fixed_position=mic_array_position,
            fixed_rotation=(rotation == "fixed"),
        )

        # Sample other generic parameters
        num_sources = sample_parameter(self.config.max_sources)
        # Ensure we don't request more sources than available speakers
        num_sources = min(num_sources, self.num_available_speakers)

        min_dist = float(self.pra_anf_config.sources_min_distance)
        min_doa_deg = float(self.pra_anf_config.min_doa_between_sources)

        mic_array_center = np.mean(mic_pos, axis=1)
        source_positions = []
        max_attempts = 500  # Safeguard against infinite loops

        z_margin = min(min_dist, 0.45 * float(room_dims[2]))
        xy_margin_x = min(min_dist, 0.45 * float(room_dims[0]))
        xy_margin_y = min(min_dist, 0.45 * float(room_dims[1]))

        for _ in range(num_sources):
            for attempt in range(max_attempts):
                # Sample height: Handle both fixed float or range/list
                if self.pra_anf_config.fix_source_heights is not None:
                    z = float(sample_parameter(self.pra_anf_config.fix_source_heights))
                    if not (0.0 < z < float(room_dims[2])):
                        raise ValueError(
                            f"Fixed source height {z} m is outside room height {room_dims[2]} m."
                        )
                else:
                    z = random.uniform(z_margin, float(room_dims[2]) - z_margin)

                # Sample position
                pos = np.array(
                    [
                        random.uniform(xy_margin_x, float(room_dims[0]) - xy_margin_x),
                        random.uniform(xy_margin_y, float(room_dims[1]) - xy_margin_y),
                        z,
                    ]
                )

                # Enforce minimum clearance from both array center and every individual microphone
                if np.linalg.norm(pos - mic_array_center) < min_dist:
                    continue
                if (
                    mic_pos.size > 0
                    and float(np.min(np.linalg.norm(mic_pos - pos[:, None], axis=0))) < min_dist
                ):
                    continue

                # Check distance to other sources
                dist_valid = all(
                    np.linalg.norm(pos - np.array(p)) >= min_dist
                    for p in source_positions
                )
                if not dist_valid:
                    continue

                # Check DOA separation if required
                doa_valid = True
                if min_doa_deg > 0 and len(source_positions) > 0:
                    new_vec = pos - mic_array_center
                    new_norm = np.linalg.norm(new_vec)
                    # Safe guard for zero norms
                    if new_norm < 1e-6:
                        doa_valid = False
                    else:
                        for existing_pos in source_positions:
                            existing_vec = np.array(existing_pos) - mic_array_center
                            existing_norm = np.linalg.norm(existing_vec)
                            if existing_norm < 1e-6:
                                continue

                            cos_angle = np.dot(new_vec, existing_vec) / (
                                new_norm * existing_norm
                            )
                            # Clip to valid range for arccos due to numerical noise
                            cos_angle = np.clip(cos_angle, -1.0, 1.0)
                            angle_deg = np.rad2deg(np.arccos(cos_angle))

                            if angle_deg < min_doa_deg:
                                doa_valid = False
                                break

                if dist_valid and doa_valid:
                    source_positions.append(list(pos))
                    break
            else:
                # This else belongs to the for loop, executed if the loop finishes without a break
                raise RuntimeError(
                    f"Could not place source after {max_attempts} attempts. "
                    f"Consider reducing sources_min_distance ({min_dist}m), "
                    f"min_doa_between_sources ({min_doa_deg} deg), or the number of sources."
                )



        sirs = self._sample_source_sirs(num_sources)

        noise_file = sample_parameter(
            self.noise_db.noise_source_db.noise_files_per_split[split_name]
        )

        if self.config.fix_seglen:
            fixed_time_between_events = sample_parameter(
                self.config.time_between_events
            )
        else:
            fixed_time_between_events = 0.0

        return {
            "num_sources": num_sources,
            "signal_length": sample_parameter(self.config.signal_lengths),
            "snr": sample_parameter(self.config.snrs),
            "sirs": sirs,
            "room_dims": room_dims,
            "rt60": rt60,
            "mic_array": mic_array_config.get("geometry", "UnnamedArray"),
            "mic_pos": mic_pos,
            "source_positions": source_positions,
            "noise_file_path": noise_file,
            "fixed_time_between_events": fixed_time_between_events,
        }

    def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
        """Selects clean speech streams/clips and assigns them to sampled spatial positions.

        Args:
            scenario_params (dict[str, Any]): The sampled scenario parameters.

        Returns:
            list[dict[str, Any]]: Dictionaries describing each source (id, stream/clip
                metadata, and 3D spatial position).
        """
        num_sources = scenario_params["num_sources"]
        entries = self._sample_unique_speaker_entries(num_sources)

        sources: list[dict[str, Any]] = []
        for i, entry in enumerate(entries):
            source_id = f"src{i}_{entry['speaker_key']}_pos{i}"
            sources.append(
                {
                    **entry,
                    "id": source_id,
                    "source_pos": scenario_params["source_positions"][i],
                }
            )
        return sources


class PraAnfDataModule(BaseDataModule):
    """
    Lightning DataModule orchestrating the on-the-fly generation of acoustic data
    using Pyroomacoustics (RIRs) and ANF-Generator (diffuse noise).
    """
    def __init__(
        self,
        id: str,
        data_dir: str | Path,
        batch_size: int,
        num_workers: int,
        num_scenarios: list[int],
        transform: STFTtransform,
        sampling_frequency: int,
        generation_config: ScenarioGenerationConfig,
        pra_anf_config: PraAnfConfig,
        clean_speech_databases: dict[str, dict[str, Any]],
        noise_databases: dict[str, dict[str, Any]],
        seed: int | None,
        reset: bool,
        acc_device: torch.device,
        chunk_length_s: float,
        min_context_s: float,
        train_items_per_epoch: int | None,
        augmentation: dict,
        eval_chunk_length_s: float | None = None,
        eval_min_context_s: float | None = None,
        precomputed_id: str | None = None,
        mic_count_probs: dict[int, float] | None = None,
        named_mic_arrays: Sequence[str] | Mapping[str, Any] | None = None,
        single_channel_expansion: bool | None = None,
        **kwargs: Any,
    ):
        """
        Initializes the PRA/ANF DataModule.

        Args:
            id (str): Unique module identifier.
            data_dir (str | Path): The base directory for all data.
            batch_size (int): Global batch size.
            num_workers (int): Number of dataloader workers.
            num_scenarios (list[int]): List containing the number of scenarios for [train, val, test].
            transform (STFTtransform): The STFT transformation config.
            sampling_frequency (int): Audio sampling rate.
            generation_config (ScenarioGenerationConfig): Generic config for dataset generation.
            pra_anf_config (PraAnfConfig): Config specific to PRA/ANF.
            clean_speech_databases (dict): Configurations for clean speech databases.
            noise_databases (dict): Configurations for noise databases.
            seed (int | None): Random seed.
            reset (bool): Whether to force a reset of cached data.
            acc_device (torch.device): Device used for accelerated generation.
            chunk_length_s (float): Length of the chunks to load in seconds.
            min_context_s (float): Overlap context in seconds.
            train_items_per_epoch (int | None): Number of training items per epoch.
            augmentation (dict): Augmentation configuration dictionary.
            eval_chunk_length_s (float | None): Optional evaluation sliding-window duration in seconds.
            eval_min_context_s (float | None): Optional evaluation sliding-window overlap in seconds.
            precomputed_id (str | None): Shared parent precomputed dataset ID.
            mic_count_probs (dict[int, float] | None): Microphone-count subsampling probabilities.
            single_channel_expansion (bool | None): Single-channel stream mode override.
        """
        super().__init__(
            data_dir=data_dir,
            id=id,
            transform=transform,
            batch_size=batch_size,
            num_workers=num_workers,
            num_scenarios=num_scenarios,
            sampling_frequency=sampling_frequency,
            generation_config=generation_config,
            seed=seed,
            reset=reset,
            acc_device=acc_device,
            chunk_length_s=chunk_length_s,
            min_context_s=min_context_s,
            eval_chunk_length_s=eval_chunk_length_s,
            eval_min_context_s=eval_min_context_s,
            train_items_per_epoch=train_items_per_epoch,
            augmentation=augmentation,
            precomputed_id=precomputed_id,
            mic_count_probs=mic_count_probs,
            named_mic_arrays=named_mic_arrays,
            single_channel_expansion=single_channel_expansion,
            **kwargs,
        )
        self.pra_anf_config = pra_anf_config
        self.clean_speech_databases_configs = clean_speech_databases
        self.noise_databases_configs = noise_databases

        self._init_clean_speech_dbs()
        self._init_noise_source_dbs()
        self._init_pra_anf_dbs()

    def _init_clean_speech_dbs(self) -> None:
        """Dynamically finds and instantiates clean speech database managers."""
        self.clean_speech_dbs = {}
        database_root = self.data_dir / "databases"

        for db_name, db_config in self.clean_speech_databases_configs.items():
            raw_cfg = (
                OmegaConf.to_container(db_config, resolve=True)
                if OmegaConf.is_config(db_config)
                else dict(db_config)
            )
            assert isinstance(raw_cfg, dict)
            cfg_copy = dict(raw_cfg)
            db_class_name = cfg_copy.pop("class", None)
            if not db_class_name:
                raise ValueError(
                    f"Config for speech DB '{db_name}' is missing 'class' key."
                )

            db_class = getattr(all_dbs, db_class_name, None)

            if db_class and issubclass(db_class, BaseSourceDB):
                log.info(f"Found implementation for clean speech database: {db_class_name}")
                self.clean_speech_dbs[db_name] = db_class(
                    root_dir=database_root,
                    signal_lengths=np.max(self.generation_config.signal_lengths),
                    **cfg_copy,
                )
            else:
                raise ImportError(
                    f"Could not find a valid BaseSourceDB class for '{db_name}' in databases."
                )

    def _init_noise_source_dbs(self) -> None:
        """Dynamically finds and instantiates noise source database managers."""
        self.noise_source_dbs = {}
        database_root = self.data_dir / "databases"

        for db_name, db_config in self.noise_databases_configs.items():
            raw_cfg = (
                OmegaConf.to_container(db_config, resolve=True)
                if OmegaConf.is_config(db_config)
                else dict(db_config)
            )
            assert isinstance(raw_cfg, dict)
            cfg_copy = dict(raw_cfg)
            db_class_name = cfg_copy.pop("class", None)
            if not db_class_name:
                raise ValueError(
                    f"Config for noise DB '{db_name}' is missing 'class' key."
                )

            db_class = getattr(all_dbs, db_class_name, None)

            if db_class and issubclass(db_class, BaseSourceDB):
                log.info(f"Found implementation for noise source database: {db_class_name}")
                
                # Add sampling_rate if the class needs it
                if "sampling_rate" not in cfg_copy:
                    cfg_copy["sampling_rate"] = self.sampling_frequency

                self.noise_source_dbs[db_name] = db_class(
                    root_dir=database_root,
                    **cfg_copy,
                )
            else:
                raise ImportError(
                    f"Could not find a valid BaseSourceDB class for '{db_name}' in databases."
                )

    def _init_pra_anf_dbs(self) -> None:
        """Initializes the PRA/ANF-specific RIR and Noise database managers."""
        self.rir_db = PraRIRsDB(
            root_dir=self.data_dir / "databases",
            sampling_frequency=self.sampling_frequency,
        )

        # For now, assume we use the first configured noise DB.
        # This could be extended to handle multiple noise sources.
        noise_source_db_instance = list(self.noise_source_dbs.values())[0]

        self.noise_db = AnfNoiseDB(
            root_dir=self.data_dir / "databases",
            noise_source_db=noise_source_db_instance,
            sampling_frequency=self.sampling_frequency,
        )

    def _get_database_managers(self) -> list[BaseDB]:
        """Provides all database manager objects required for this datamodule."""
        managers = list(self.clean_speech_dbs.values())
        managers.extend(list(self.noise_source_dbs.values()))
        managers.append(self.rir_db)
        managers.append(self.noise_db)
        return managers

    def _get_scenario_generator(self, split: str) -> BaseScenarioGenerator | None:
        """Provides the configured PraAnfScenarioGeneratorDataset for a given split."""
        if split == "train":
            num_scenarios = self.num_scenarios[0]
            seed_offset = 0
        elif split == "val":
            num_scenarios = self.num_scenarios[1]
            seed_offset = 1
        elif split == "test":
            num_scenarios = self.num_scenarios[2]
            seed_offset = 2
        else:
            raise ValueError(f"Unknown split: {split}")

        if num_scenarios == 0:
            return None

        return PraAnfScenarioGeneratorDataset(
            id=f"{self.id}_{split}_generator",
            num_scenarios=num_scenarios,
            transform=self.transform,
            sampling_frequency=self.sampling_frequency,
            generation_config=self.generation_config,
            pra_anf_config=self.pra_anf_config,
            rir_db=self.rir_db,
            noise_db=self.noise_db,
            source_dbs=self.clean_speech_dbs,
            seed=self.seed + seed_offset if self.seed is not None else None,
            acc_device=self.acc_device,
        )
        