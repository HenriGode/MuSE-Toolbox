from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import random
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset

import muse_toolbox.data.databases as all_dbs
from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset
from muse_toolbox.data.databases.base_DBs import BaseNoiseDB, BaseRIRsDB, BaseSourceDB
from muse_toolbox.data.databases.brudex_dbs import (
    BrudexNoiseDB,
    BrudexRIRsDB,
    get_brudex_mic_pos,
)
from muse_toolbox.data.datamodules.base_datamodule import BaseDataModule
from muse_toolbox.data.simulation.base_scenario_generator import (
    BaseScenarioGenerator,
    ScenarioGenerationConfig,
)
from muse_toolbox.utils import STFTtransform, sample_parameter

log = logging.getLogger(__name__)


def _resolve_split_reverb_conditions(
    reverb_conditions: Sequence[Any],
) -> tuple[list[str], list[str], list[str]]:
    """Normalizes flat or per-split BRUDEX ``reverb_conditions`` into ``(train, val, test)``.

    Args:
        reverb_conditions (Sequence[Any]): Either a flat list of condition names shared
            across all splits (e.g. ``["low", "medium", "high"]``) or a 3-element
            ``[train_revs, val_revs, test_revs]`` split specification.

    Returns:
        tuple[list[str], list[str], list[str]]: Reverberation condition lists for
            ``(train, val, test)``.

    Raises:
        ValueError: If ``reverb_conditions`` is empty.
    """
    rc_list = list(reverb_conditions)
    if not rc_list:
        raise ValueError("BrudexConfig.reverb_conditions cannot be empty.")

    if len(rc_list) == 3 and all(
        isinstance(item, Sequence) and not isinstance(item, (str, bytes))
        for item in rc_list
    ):
        return (
            [str(x) for x in rc_list[0]],
            [str(x) for x in rc_list[1]],
            [str(x) for x in rc_list[2]],
        )

    shared = [str(x) for x in rc_list]
    return list(shared), list(shared), list(shared)


@dataclass
class BrudexConfig:
    """Configuration specific to the BRUDEX dataset parameters."""

    reverb_conditions: list[str] | tuple[list[str], list[str], list[str]]
    microphone_arrays: list[str]
    noise_types: tuple[list[str], list[str], list[str]]
    doas: tuple[list[int], list[int], list[int]]

class BrudexScenarioGeneratorDataset(BaseScenarioGenerator):
    """
    Dataset class responsible for generating BRUDEX-specific acoustic scenarios.

    It extends the `BaseScenarioGenerator` to sample scenario parameters (e.g.,
    noise types, DOAs, reverb conditions) according to the splits defined in the 
    `BrudexConfig`.
    """
    def __init__(
        self,
        id: str,
        num_scenarios: int,
        transform: STFTtransform,
        sampling_frequency: int,
        generation_config: ScenarioGenerationConfig,
        brudex_config: BrudexConfig,
        rir_db: BrudexRIRsDB,
        noise_db: BrudexNoiseDB,
        source_dbs: dict[str, BaseSourceDB],
        seed: int | None,
        acc_device: torch.device,
    ):
        """
        Initializes the BRUDEX scenario generator dataset.

        Args:
            id (str): Unique identifier for this dataset split (e.g., 'train_generator').
            num_scenarios (int): Number of scenarios to generate.
            transform (STFTtransform): The STFT transformation config.
            sampling_frequency (int): Sampling frequency of the audio.
            generation_config (ScenarioGenerationConfig): Generic scenario parameters.
            brudex_config (BrudexConfig): BRUDEX-specific scenario parameters.
            rir_db (BrudexRIRsDB): The Room Impulse Response database manager.
            noise_db (BrudexNoiseDB): The Noise database manager.
            source_dbs (dict[str, BaseSourceDB]): Dictionary of clean speech databases.
            seed (int | None): Random seed for reproducibility.
            acc_device (torch.device): Device on which to run accelerated data generation.
        """
        self.brudex_config = brudex_config
        (
            self.train_reverb_conditions,
            self.val_reverb_conditions,
            self.test_reverb_conditions,
        ) = _resolve_split_reverb_conditions(brudex_config.reverb_conditions)
        self.train_noise_types, self.val_noise_types, self.test_noise_types = (
            brudex_config.noise_types
        )
        self.train_doas, self.val_doas, self.test_doas = brudex_config.doas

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

    # --- Implementation of Abstract Hooks ---

    def _build_stratified_condition_schedule(self) -> list[tuple[str, str, str]]:
        """Builds a deterministically balanced ``(reverb, mic_array, noise_type)`` schedule.

        Guarantees equal scenario counts (within at most ``+-1``) across all configured
        reverberation conditions in the split, and balances ``(microphone_array, noise_type)``
        pairs within and across reverberation conditions before shuffling deterministically.

        Returns:
            list[tuple[str, str, str]]: Shuffled schedule of length ``self.num_scenarios``.

        Raises:
            ValueError: If reverberation conditions, microphone arrays, or noise types
                are empty for the split.
        """
        n_total = int(self.num_scenarios)
        if n_total <= 0:
            return []

        split_name = self._get_split_name()
        reverb_conditions = (
            self.train_reverb_conditions
            if split_name == "train"
            else (
                self.val_reverb_conditions
                if split_name == "val"
                else self.test_reverb_conditions
            )
        )
        noise_types = (
            self.train_noise_types
            if split_name == "train"
            else (
                self.val_noise_types if split_name == "val" else self.test_noise_types
            )
        )

        reverbs = list(dict.fromkeys(str(r) for r in reverb_conditions))
        mic_arrays = list(dict.fromkeys(str(a) for a in self.brudex_config.microphone_arrays))
        noises = list(dict.fromkeys(str(n) for n in noise_types))

        if not reverbs:
            raise ValueError(f"No BRUDEX reverb_conditions configured for split '{split_name}'.")
        if not mic_arrays:
            raise ValueError(f"No BRUDEX microphone_arrays configured for split '{split_name}'.")
        if not noises:
            raise ValueError(f"No BRUDEX noise_types configured for split '{split_name}'.")

        if self.seed is not None:
            digest = hashlib.sha256(
                f"{self.seed}:{self.id}:brudex_condition_schedule".encode("utf-8")
            ).digest()
            rng = random.Random(int.from_bytes(digest[:8], "big"))
        else:
            rng = random.Random()

        n_rev = len(reverbs)
        base_r, rem_r = divmod(n_total, n_rev)
        extra_r = set(rng.sample(range(n_rev), rem_r)) if rem_r > 0 else set()
        reverb_quotas = [base_r + (1 if idx in extra_r else 0) for idx in range(n_rev)]

        pairs = [(arr, nt) for arr in mic_arrays for nt in noises]
        n_pairs = len(pairs)
        pair_totals = [0] * n_pairs
        schedule: list[tuple[str, str, str]] = []
        reverb_counts_summary: dict[str, int] = {}

        for rev, rev_quota in zip(reverbs, reverb_quotas):
            reverb_counts_summary[rev] = rev_quota
            base_p, rem_p = divmod(rev_quota, n_pairs)
            tie_order = list(range(n_pairs))
            rng.shuffle(tie_order)
            tie_rank = [0] * n_pairs
            for rank_pos, orig_idx in enumerate(tie_order):
                tie_rank[orig_idx] = rank_pos

            ranked_pairs = sorted(
                range(n_pairs),
                key=lambda j: (pair_totals[j], tie_rank[j]),
            )
            extra_pairs = set(ranked_pairs[:rem_p])
            for j, (arr, nt) in enumerate(pairs):
                cell_quota = base_p + (1 if j in extra_pairs else 0)
                pair_totals[j] += cell_quota
                schedule.extend([(rev, arr, nt)] * cell_quota)

        rng.shuffle(schedule)
        log.info(
            f"[BRUDEX/{split_name}] Stratified {n_total} scenarios across reverb conditions: "
            f"{reverb_counts_summary}"
        )
        return schedule

    def _construct_dataset(self) -> list[dict[str, Any]]:
        """Constructs scenarios with stratified ``(reverb, mic_array, noise_type)`` quotas.

        Returns:
            list[dict[str, Any]]: List of scenario configuration dictionaries.
        """
        self._condition_schedule: list[tuple[str, str, str]] | None = (
            self._build_stratified_condition_schedule()
        )
        self._condition_schedule_idx: int = 0
        try:
            return super()._construct_dataset()
        finally:
            self._condition_schedule = None
            self._condition_schedule_idx = 0

    def _sample_scenario_parameters(self) -> dict[str, Any]:
        """
        Samples BRUDEX-specific acoustic parameters for a single scenario.

        Returns:
            dict[str, Any]: A dictionary containing sampled parameters such as 
                the number of sources, DOAs, noise types, and reverb conditions.
        """
        if self.rir_db is None:
            raise RuntimeError("RIR database must be initialized before sampling parameters.")

        # Determine split to select correct DOAs/noise types
        if "train" in self.id:
            split_name = "train"
        elif "val" in self.id:
            split_name = "val"
        elif "test" in self.id:
            split_name = "test"
        else:
            raise ValueError(f"Unknown split in id: {self.id}")

        doas = (
            self.train_doas
            if split_name == "train"
            else (self.val_doas if split_name == "val" else self.test_doas)
        )
        noise_types = (
            self.train_noise_types
            if split_name == "train"
            else (
                self.val_noise_types if split_name == "val" else self.test_noise_types
            )
        )

        reverb_conditions = (
            self.train_reverb_conditions
            if split_name == "train"
            else (
                self.val_reverb_conditions
                if split_name == "val"
                else self.test_reverb_conditions
            )
        )

        num_sources = sample_parameter(
            self.config.max_sources
        )  # Use self.config from parent
        num_sources = min(num_sources, self.num_available_speakers, len(doas))

        sirs = self._sample_source_sirs(num_sources)

        if self.config.fix_seglen:
            fixed_time_between_events = sample_parameter(
                self.config.time_between_events
            )
        else:
            fixed_time_between_events = 0.0

        schedule = getattr(self, "_condition_schedule", None)
        sched_idx = int(getattr(self, "_condition_schedule_idx", 0))
        if schedule is not None and sched_idx < len(schedule):
            reverb_cond, mic_array, noise_type = schedule[sched_idx]
            self._condition_schedule_idx = sched_idx + 1
        else:
            reverb_cond = sample_parameter(reverb_conditions)
            mic_array = sample_parameter(
                self.brudex_config.microphone_arrays
            )  # Use self.brudex_config
            noise_type = sample_parameter(noise_types)

        return {
            "num_sources": num_sources,
            "signal_length": sample_parameter(
                self.config.signal_lengths
            ),  # Use self.config
            "reverb_condition": reverb_cond,
            "microphone_array": mic_array,
            "mic_pos": get_brudex_mic_pos(mic_array),
            "noise_type": noise_type,
            "snr": sample_parameter(self.config.snrs),  # Use self.config
            "sirs": sirs,
            "fixed_time_between_events": fixed_time_between_events,
        }

    def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
        """Selects clean speech streams/clips and assigns DOAs for the scenario sources.

        Args:
            scenario_params (dict[str, Any]): The sampled scenario parameters.

        Returns:
            list[dict[str, Any]]: Source descriptors containing unique ``id``, ``doa``,
                and continuous-stream (or legacy clip) speech metadata.
        """
        num_sources = scenario_params["num_sources"]
        split_name = self._get_split_name()

        doas = (
            self.train_doas
            if split_name == "train"
            else (self.val_doas if split_name == "val" else self.test_doas)
        )

        entries = self._sample_unique_speaker_entries(num_sources)
        sampled_doas = sample_parameter(doas, num_sources)
        if not isinstance(sampled_doas, (list, tuple, np.ndarray)):
            sampled_doas = [sampled_doas]

        sources: list[dict[str, Any]] = []
        for i, (entry, doa) in enumerate(zip(entries, sampled_doas)):
            source_id = f"src{i}_{entry['speaker_key']}_doa{doa}"
            sources.append(
                {
                    **entry,
                    "id": source_id,
                    "doa": doa,
                }
            )
        return sources


class BrudexDataModule(BaseDataModule):
    """
    Lightning DataModule for the BRUDEX dataset.

    This module handles the lifecycle of the BRUDEX data: dynamically initializing 
    the necessary Clean Speech, RIR, and Noise databases, and providing the 
    corresponding scenario generators for the train, validation, and test splits.
    """
    def __init__(
        self,
        id: str,
        data_dir: str | Path,
        transform: STFTtransform,
        batch_size: int,
        num_workers: int,
        num_scenarios: list[int],
        sampling_frequency: int,
        generation_config: ScenarioGenerationConfig,
        brudex_config: BrudexConfig,
        clean_speech_databases: dict[str, dict[str, Any]],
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
        allowed_reverb_conditions: list[str] | None = None,
        train_reverb_conditions: list[str] | None = None,
        val_reverb_conditions: list[str] | None = None,
        test_reverb_conditions: list[str] | None = None,
        **kwargs: Any,
    ):
        """
        Initializes the BrudexDataModule.

        Args:
            id (str): Unique identifier for this data module instance.
            transform (STFTtransform): The STFT transformation config.
            batch_size (int): Global batch size.
            num_workers (int): Number of dataloader workers.
            num_scenarios (list[int]): List containing the number of scenarios for [train, val, test].
            sampling_frequency (int): Audio sampling rate.
            generation_config (ScenarioGenerationConfig): Generic config for dataset generation.
            brudex_config (BrudexConfig): Config specific to the BRUDEX dataset splits.
            clean_speech_databases (dict[str, dict[str, Any]]): Configurations of the clean speech databases to load.
            seed (int | None): Random seed for reproducibility.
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
            allowed_reverb_conditions (list[str] | None): Optional global reverb condition
                filter applied when loading precomputed splits via ``DynamicChunkDataset``.
            train_reverb_conditions (list[str] | None): Optional train-only reverb condition
                filter overriding ``allowed_reverb_conditions``.
            val_reverb_conditions (list[str] | None): Optional val-only reverb condition
                filter overriding ``allowed_reverb_conditions``.
            test_reverb_conditions (list[str] | None): Optional test-only reverb condition
                filter overriding ``allowed_reverb_conditions``.
        """
        # --- Step 1: Call parent constructor and perform simple assignments ---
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
        self.brudex_config = brudex_config
        self.clean_speech_databases_configs = clean_speech_databases
        self.allowed_reverb_conditions = (
            [str(x) for x in allowed_reverb_conditions]
            if allowed_reverb_conditions is not None
            else None
        )
        self.train_reverb_conditions = (
            [str(x) for x in train_reverb_conditions]
            if train_reverb_conditions is not None
            else None
        )
        self.val_reverb_conditions = (
            [str(x) for x in val_reverb_conditions]
            if val_reverb_conditions is not None
            else None
        )
        self.test_reverb_conditions = (
            [str(x) for x in test_reverb_conditions]
            if test_reverb_conditions is not None
            else None
        )

        # --- Step 2: Delegate complex initialization to helper methods ---
        self._init_clean_speech_dbs()
        self._init_brudex_dbs()

        # --- Step 3: Final logging call ---
        self._verbose_parameters()

    def _get_allowed_keys_for_split(self, split: str) -> tuple[list[str] | None, str | None]:
        """Filters precomputed BRUDEX scenarios by configured split reverb conditions."""
        per_split = {
            "train": self.train_reverb_conditions,
            "val": self.val_reverb_conditions,
            "test": self.test_reverb_conditions,
        }.get(split)
        split_filter = (
            per_split if per_split is not None else self.allowed_reverb_conditions
        )

        if split_filter is None:
            return None, None

        allowed_set = {str(x) for x in split_filter}
        split_dir = self.precomputed_dir / split
        meta_paths = sorted(split_dir.glob("*_meta.pt"))
        if not meta_paths:
            raise FileNotFoundError(
                f"No *_meta.pt files found in {split_dir} while filtering reverb_conditions={sorted(allowed_set)}."
            )

        matched_keys: list[str] = []
        for meta_path in meta_paths:
            meta = torch.load(meta_path, weights_only=False)
            sp = meta.get("scenario_params", {}) if isinstance(meta, dict) else {}
            rev = sp.get("reverb_condition") if isinstance(sp, dict) else None
            if rev is not None and str(rev) in allowed_set:
                matched_keys.append(meta_path.name[: -len("_meta.pt")])

        if not matched_keys:
            raise ValueError(
                f"No scenarios matched reverb_conditions={sorted(allowed_set)} in {split_dir}."
            )

        tag = "rev_" + "-".join(sorted(allowed_set))
        log.info(
            f"[BRUDEX/{split}] Filtered {len(matched_keys)}/{len(meta_paths)} scenarios "
            f"for reverb_conditions={sorted(allowed_set)}."
        )
        return matched_keys, tag

    def _get_scenario_generator_dataset(self, split: str) -> Dataset:
        """Instantiates DynamicChunkDataset for a BRUDEX split with optional reverb filtering."""
        allowed_keys, index_subset_tag = self._get_allowed_keys_for_split(split)
        return DynamicChunkDataset(
            data_dir=self.precomputed_dir / split,
            split=split,
            chunk_length_s=self.chunk_length_s,
            min_context_s=self.min_context_s,
            train_items_per_epoch=self.train_items_per_epoch,
            augmentation=self.augmentation,
            fs=self.sampling_frequency,
            transform=self.transform,
            eval_chunk_length_s=self.eval_chunk_length_s,
            eval_min_context_s=self.eval_min_context_s,
            allowed_keys=allowed_keys,
            mic_count_probs=self.mic_count_probs,
            named_mic_arrays=self.named_mic_arrays,
            single_channel_expansion=self.single_channel_expansion,
            seed=self.seed if self.seed is not None else 777,
            index_subset_tag=index_subset_tag,
            include_sad_tensors=self.include_sad_tensors,
        )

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

    def _init_brudex_dbs(self) -> None:
        """Initializes the specific BRUDEX RIR and Noise databases."""
        all_doas = sorted(
            list(
                set(self.brudex_config.doas[0])
                | set(self.brudex_config.doas[1])
                | set(self.brudex_config.doas[2])
            )
        )

        all_noise_types = sorted(
            list(
                set(self.brudex_config.noise_types[0])
                | set(self.brudex_config.noise_types[1])
                | set(self.brudex_config.noise_types[2])
            )
        )

        train_revs, val_revs, test_revs = _resolve_split_reverb_conditions(
            self.brudex_config.reverb_conditions
        )
        all_reverbs = list(dict.fromkeys([*train_revs, *val_revs, *test_revs]))

        brudex_dir = self.data_dir / "databases" / "brudex"

        self.rir_db = BrudexRIRsDB(
            root_dir=brudex_dir,
            sampling_frequency=self.sampling_frequency,
            reverb_conditions=all_reverbs,
            doas=all_doas,
            microphone_arrays=self.brudex_config.microphone_arrays,
        )
        self.noise_db = BrudexNoiseDB(
            root_dir=brudex_dir,
            sampling_frequency=self.sampling_frequency,
            reverb_conditions=all_reverbs,
            noise_types=all_noise_types,
            microphone_arrays=self.brudex_config.microphone_arrays,
        )

    def _verbose_parameters(self, indent: str = "") -> None:
        """Logs the BRUDEX parameters to the standard logger."""
        log.info(f"{indent}Brudex Data Module Parameters:")
        log.info(f"{indent}  Batch Size: {self.batch_size}")
        log.info(f"{indent}  Num Workers: {self.num_workers}")
        log.info(f"{indent}  Num Scenarios: {self.num_scenarios}")
        self.transform._verbose_parameters(indent=indent + "  ")
        log.info(f"{indent}  Sampling Frequency: {self.sampling_frequency} [Hz]")
        log.info(f"{indent}  Max Sources: {self.generation_config.max_sources}")
        log.info(f"{indent}  Signal Lengths: {self.generation_config.signal_lengths} [s]")
        log.info(f"{indent}  Initial Noise Only Duration: {self.generation_config.initial_noise_only_duration} [s]")
        log.info(f"{indent}  Reverb Conditions: {self.brudex_config.reverb_conditions}")
        log.info(f"{indent}  Microphone Arrays: {self.brudex_config.microphone_arrays}")
        log.info(f"{indent}  Train Noise Types: {self.brudex_config.noise_types[0]}")
        log.info(f"{indent}  Val Noise Types: {self.brudex_config.noise_types[1]}")
        log.info(f"{indent}  Test Noise Types: {self.brudex_config.noise_types[2]}")
        log.info(f"{indent}  SNRs: {self.generation_config.snrs} [dB]")
        log.info(f"{indent}  Clean speech databases: {list(self.clean_speech_databases_configs.keys())}")
        log.info(f"{indent}  Train DOAs: {self.brudex_config.doas[0]} [°]")
        log.info(f"{indent}  Val DOAs: {self.brudex_config.doas[1]} [°]")
        log.info(f"{indent}  Test DOAs: {self.brudex_config.doas[2]} [°]")
        log.info(f"{indent}  Activity Mode: {self.generation_config.activity_mode}")
        if str(self.generation_config.activity_mode).lower() == "conversational":
            log.info(
                f"{indent}    Episode Duration: {self.generation_config.episode_duration} [s], "
                f"Turn Duration Median: {self.generation_config.turn_duration_median} [s]"
            )
        else:
            log.info(f"{indent}    Time Between Events: {self.generation_config.time_between_events} [s]")
        log.info(f"{indent}  Activations Only: {self.generation_config.activations_only}")
        log.info(f"{indent}  Seed: {self.seed}")

    def _get_database_managers(self) -> list[Any]:
        """Provides the specific database manager objects required for BRUDEX."""
        managers = list(self.clean_speech_dbs.values())
        managers.append(self.rir_db)
        managers.append(self.noise_db)
        return managers

    def _get_scenario_generator(self, split: str) -> Dataset | None:
        """Provides the configured BrudexScenarioGeneratorDataset for a given split."""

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

        return BrudexScenarioGeneratorDataset(
            id=f"{self.id}_{split}_generator",
            num_scenarios=num_scenarios,
            transform=self.transform,
            sampling_frequency=self.sampling_frequency,
            generation_config=self.generation_config,
            brudex_config=self.brudex_config,
            rir_db=self.rir_db,
            noise_db=self.noise_db,
            source_dbs=self.clean_speech_dbs,
            acc_device=self.acc_device,
            seed=self.seed + seed_offset if self.seed is not None else None,
        )
        