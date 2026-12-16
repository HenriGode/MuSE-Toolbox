import logging
import math
import random
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import lightning as pl
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset
from tqdm import tqdm

from muse_toolbox.data.databases.base_DBs import BaseNoiseDB, BaseRIRsDB, BaseSourceDB
from muse_toolbox.data.simulation.scenario_generation import identify_segments
from muse_toolbox.utils import (
    STFTtransform,
    calculate_t60,
    convolve_clean2microphone,
    db2amp,
    load_audio,
    loop_noise_equal_power,
    move2device,
    normalize_components,
    rir2rtf,
    sample_parameter,
    vad_opt_fast_gen,
)


log = logging.getLogger(__name__)


@dataclass
class ScenarioGenerationConfig:
    """Configuration for the generic scenario generation process."""

    max_sources: int | list[int] | tuple[int, int]
    signal_lengths: float | list[float] | tuple[float, float]
    initial_noise_only_duration: float | list[float] | tuple[float, float] | Any
    snrs: float | list[float] | tuple[float, float] | Any
    source_power_range: float
    time_between_events: float | list[float] | tuple[float, float] | Any
    fix_seglen: bool
    activations_only: bool
    remove_silence: bool
    neglect_silence4oracle_sa: float
    bridge_clean_speech_gaps: float
    vad_threshold2define_oracle: float
    vad_threshold2select_clean_speech: float
    save_signal_components: bool = True
    compute_oracle_rtfs: bool = True
    save_rirs: bool = True
    sir_std: float | None = None
    sir_zero_mean: bool = True



class BaseScenarioGenerator(Dataset, ABC):
    """A generic base class for creating dynamic, multi-source audio scenarios.

    This class encapsulates the project's core methodology for generating scenarios:
    1. A dynamic activation pattern where sources turn on and off.
    2. Rendering reverberant sources and placing them on a timeline.
    3. Mixing sources with noise at a specified SNR.
    4. Generating a frame-wise speaker count as the ground truth.

    It uses a template method pattern, requiring subclasses to implement a few
    hooks to provide dataset-specific ingredients.
    """

    def __init__(
        self,
        id: str,
        num_scenarios: int,
        transform: STFTtransform,
        sampling_frequency: int,
        generation_config: ScenarioGenerationConfig,
        source_dbs: dict[str, BaseSourceDB],
        rir_db: BaseRIRsDB | None,
        noise_db: BaseNoiseDB | None,
        seed: int | None,
        acc_device: torch.device,
    ) -> None:
        """Initializes the BaseScenarioGenerator.

        Args:
            id (str): Unique identifier for the generator (usually indicates split).
            num_scenarios (int): Number of scenarios to generate.
            transform (STFTtransform): Transform configuration.
            sampling_frequency (int): Target sampling frequency.
            generation_config (ScenarioGenerationConfig): Configuration parameters for scenario mixing.
            source_dbs (Dict[str, BaseSourceDB]): Dictionary of source database managers.
            rir_db (Optional[BaseRIRsDB]): Database manager for RIRs.
            noise_db (Optional[BaseNoiseDB]): Database manager for noise.
            seed (Optional[int]): Random seed for reproducibility.
            acc_device (torch.device): Torch device to use for computations.
        """
        self.id = id
        self.num_scenarios = num_scenarios
        self.transform = transform
        self.sampling_frequency = sampling_frequency
        self.config = generation_config
        self.source_dbs = source_dbs
        self.rir_db = rir_db
        self.noise_db = noise_db
        self.seed = seed
        self.acc_device = acc_device
        self.max_possible_sources = (
            max(self.config.max_sources)
            if isinstance(self.config.max_sources, (list, tuple))
            else self.config.max_sources
        )
        
        if self.seed is not None:
            pl.seed_everything(self.seed, workers=True)

        split_name = self._get_split_name()
        self.all_clips: dict[str, list[Any]] = defaultdict(list)
        self.speaker_stream_registry: dict[str, dict[str, Any]] = {}
        for db_name, db_manager in self.source_dbs.items():
            if getattr(db_manager, "supports_continuous_speaker_stream", False):
                stream_lengths = db_manager.get_speaker_stream_lengths(split_name)
                for speaker_id, total_frames in stream_lengths.items():
                    spk_key = f"{db_name}_{speaker_id}"
                    self.speaker_stream_registry[spk_key] = {
                        "db_name": db_name,
                        "speaker_id": speaker_id,
                        "split": split_name,
                        "total_frames": int(total_frames),
                    }
            else:
                clips = db_manager.get_speaker_clips(split_name)
                for speaker_id, speaker_clips in clips.items():
                    self.all_clips[f"{db_name}_{speaker_id}"].extend(speaker_clips)

        self.available_speaker_keys: list[str] = sorted(
            set(self.speaker_stream_registry.keys()) | set(self.all_clips.keys())
        )
        self.scenarios = self._construct_dataset()

    @property
    def num_available_speakers(self) -> int:
        """Returns the number of unique speakers available for the generator's split."""
        return len(self.available_speaker_keys)

    def _sample_unique_speaker_entries(self, num_sources: int) -> list[dict[str, Any]]:
        """Samples unique speakers strictly within split and assigns random stream starts.

        Args:
            num_sources (int): Number of source speakers to assign.

        Returns:
            list[dict[str, Any]]: Speaker descriptors containing either continuous-stream
                metadata (``db_name``, ``speaker_id``, ``split``, ``start_frame``) or
                legacy ``clean_speech_paths``.
        """
        n_avail = len(self.available_speaker_keys)
        if n_avail == 0 or num_sources <= 0:
            return []

        k_unique = min(num_sources, n_avail)
        chosen_keys = random.sample(self.available_speaker_keys, k_unique)
        while len(chosen_keys) < num_sources:
            chosen_keys.append(random.choice(self.available_speaker_keys))

        entries: list[dict[str, Any]] = []
        for spk_key in chosen_keys:
            if spk_key in self.speaker_stream_registry:
                reg = self.speaker_stream_registry[spk_key]
                total_frames = int(reg["total_frames"])
                start_frame = (
                    random.randint(0, total_frames - 1) if total_frames > 1 else 0
                )
                entries.append(
                    {
                        "speaker_key": spk_key,
                        "db_name": reg["db_name"],
                        "speaker_id": reg["speaker_id"],
                        "split": reg["split"],
                        "start_frame": start_frame,
                    }
                )
            else:
                entries.append(
                    {
                        "speaker_key": spk_key,
                        "clean_speech_paths": random.choice(self.all_clips[spk_key]),
                    }
                )
        return entries

    def _sample_source_sirs(self, num_sources: int) -> list[float]:
        """Samples per-source relative power offsets (SIRs) in dB.

        Supports two sampling regimes configured via :class:`ScenarioGenerationConfig`:
        1. **Uniform regime** (``sir_std is None``, legacy default): draws ``num_sources``
           independent values uniformly from
           ``[-source_power_range / 2, +source_power_range / 2]``.
        2. **Clamped Gaussian regime** (``sir_std is not None``, Cornell et al. style):
           draws ``num_sources`` values from ``N(0, sir_std**2)``, optionally centers
           their sample mean to ``0.0 dB`` (when ``sir_zero_mean=True``) so the
           scenario's nominal SNR remains unbiased across speakers, and clamps every
           offset strictly into ``[-source_power_range / 2, +source_power_range / 2]``.

        Args:
            num_sources (int): Number of speakers in the scenario.

        Returns:
            list[float]: Per-source relative power offsets in dB of length ``num_sources``.

        Raises:
            ValueError: If ``source_power_range < 0`` or ``sir_std <= 0``.
        """
        if num_sources <= 0:
            return []

        power_range = float(self.config.source_power_range)
        if power_range < 0.0:
            raise ValueError(
                f"source_power_range must be >= 0.0, got {self.config.source_power_range}."
            )
        half_range = power_range / 2.0
        if half_range == 0.0:
            return [0.0] * num_sources

        if self.config.sir_std is None:
            return [random.uniform(-half_range, half_range) for _ in range(num_sources)]

        sir_std = float(self.config.sir_std)
        if sir_std <= 0.0 or not math.isfinite(sir_std):
            raise ValueError(
                f"sir_std must be finite and > 0 when set, got {self.config.sir_std}."
            )

        raw = [random.gauss(0.0, sir_std) for _ in range(num_sources)]
        if self.config.sir_zero_mean:
            mean_val = sum(raw) / float(num_sources)
            raw = [val - mean_val for val in raw]

        return [max(-half_range, min(half_range, val)) for val in raw]

    # --- Abstract Hooks for Subclasses ---

    @abstractmethod
    def _sample_scenario_parameters(self) -> dict[str, Any]:
        """Samples all dataset-specific parameters for a single scenario.

        Returns:
            Dict[str, Any]: Must contain at least 'num_sources' and 'signal_length'.
                e.g., {'num_sources': 3, 'signal_length': 60.0, 'snr': 10, ...}
        """
        pass

    @abstractmethod
    def _get_sources_for_scenario(self, scenario_params: dict[str, Any]) -> list[dict[str, Any]]:
        """Selects clean speech clips and assigns source properties.

        Args:
            scenario_params (Dict[str, Any]): The sampled parameters for this scenario.

        Returns:
            List[Dict[str, Any]]: A list of source dictionaries. Each dict must have an 'id' key.
                e.g., [{'id': 'spk1_doa30', 'doa': 30, 'clean_speech_paths': [...]}, ...]
        """
        pass

    def _get_split_name(self) -> str:
        """Determines the current split from the ID.

        Returns:
            str: The split name ('train', 'val', or 'test').

        Raises:
            ValueError: If the split cannot be determined from the ID.
        """
        if "train" in self.id:
            return "train"
        elif "val" in self.id:
            return "val"
        elif "test" in self.id:
            return "test"
        else:
            raise ValueError(f"Unknown split in id: {self.id}")

    def _construct_dataset(self) -> list[dict[str, Any]]:
        """Constructs the list of scenario configurations.

        Returns:
            List[Dict[str, Any]]: List of scenario configuration dictionaries.
        """
        scenarios = []
        for _ in tqdm(
            range(self.num_scenarios),
            desc=f"Constructing {self.num_scenarios} scenarios for {self.id}",
        ):
            scenario_params = self._sample_scenario_parameters()
            num_sources = scenario_params["num_sources"]

            sources = self._get_sources_for_scenario(scenario_params)
            if len(sources) < num_sources:
                num_sources = len(sources)
                scenario_params["num_sources"] = num_sources

            activity_pattern, signal_length = self._generate_activation_pattern(
                sources=sources,
                max_sources=num_sources,
                scenario_params=scenario_params,
            )
            
            if self.config.activations_only:
                scenario_params["signal_length"] = signal_length
                
            scenario_params["activity_pattern"] = activity_pattern
            scenario_params["sources"] = sources
            scenario_params["transform"] = self.transform
            scenario_params["generator_id"] = self.id
            scenario_params["scenario_seed"] = random.randint(0, 2**31 - 1)
            scenarios.append(scenario_params)
            
        return scenarios

    def _generate_activation_pattern(
        self, sources: list[dict[str, Any]], max_sources: int, scenario_params: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], float]:
        """Generates the dynamic activation pattern for a scenario.

        Args:
            sources (List[Dict[str, Any]]): Available sources.
            max_sources (int): Maximum active sources.
            scenario_params (Dict[str, Any]): Parameters for the scenario.

        Returns:
            Tuple[List[Dict[str, Any]], float]: Event log and final current time.
        """
        event_log = []
        available_sources = list(sources)
        active_sources = []

        if max_sources > len(sources):
            max_sources = len(sources)

        current_time = sample_parameter(self.config.initial_noise_only_duration)
        tbe = self.config.time_between_events
        if hasattr(tbe, "keys") and "min" in tbe: # type: ignore
            min_tbe = tbe["min"] # type: ignore
        elif hasattr(tbe, "__iter__") and not isinstance(tbe, str):
            min_tbe = min(tbe) # type: ignore
        else:
            min_tbe = float(tbe) # type: ignore
            
        max_event_time = scenario_params["signal_length"] - min_tbe

        while current_time < max_event_time:
            possible_actions = []
            if len(active_sources) < max_sources and available_sources:
                possible_actions.append("activation")
            if active_sources and not self.config.activations_only:
                possible_actions.append("deactivation")
            if not possible_actions:
                break

            action = random.choice(possible_actions)

            if action == "activation":
                event_type = 1
                source_for_event = random.choice(available_sources)
                active_sources.append(source_for_event)
                available_sources.remove(source_for_event)
            else:
                event_type = -1
                source_for_event = random.choice(active_sources)
                available_sources.append(source_for_event)
                active_sources.remove(source_for_event)

            event_log.append(
                {
                    "time": current_time,
                    "type": event_type,
                    "source": source_for_event,
                    "source_id": source_for_event["id"],
                    "num_sources": len(active_sources),
                    "active_sources": active_sources.copy(),
                }
            )
            if self.config.fix_seglen:
                current_time += scenario_params["fixed_time_between_events"]
            else:
                current_time += sample_parameter(self.config.time_between_events)
                
        return event_log, current_time

    def _convert_activity_pattern2samples(
        self, activity_pattern: list[dict[str, Any]], signal_length: float
    ) -> dict[str, list[torch.Tensor]]:
        """Converts activity pattern times to sample indices.

        Args:
            activity_pattern (List[Dict[str, Any]]): Log of activation/deactivation events.
            signal_length (float): Length of the signal in seconds.

        Returns:
            Dict[str, List[torch.Tensor]]: Sample indices grouped by source ID.
        """
        event_samples_by_speaker = defaultdict(list)
        for event in activity_pattern:
            source_id = event["source_id"]
            time = event["time"]
            sample_idx = self.transform.times2samples(time)
            event_samples_by_speaker[source_id].append(sample_idx)

        for source_id in event_samples_by_speaker:
            event_samples_by_speaker[source_id].sort()
            if len(event_samples_by_speaker[source_id]) % 2 != 0:
                end_sample = self.transform.times2samples(signal_length)
                event_samples_by_speaker[source_id].append(end_sample)
                
        return dict(event_samples_by_speaker)

    def _calculate_samples_per_source(
        self, event_samples_by_speaker: dict[str, list[torch.Tensor]]
    ) -> dict[str, int]:
        """Calculates total active samples required per source.

        Args:
            event_samples_by_speaker (Dict[str, List[torch.Tensor]]): Map of source ID to event samples.

        Returns:
            Dict[str, int]: The required active sample count per source ID.
        """
        samples_per_source = {}
        for source_id, event_samples in event_samples_by_speaker.items():
            total_active_samples = 0
            for i in range(0, len(event_samples), 2):
                if i + 1 < len(event_samples):
                    activation_sample = event_samples[i]
                    deactivation_sample = event_samples[i + 1]
                    duration = deactivation_sample - activation_sample
                    total_active_samples += duration.item()
            samples_per_source[source_id] = int(total_active_samples)
        return samples_per_source

    def _get_frame_wise_source_count(
        self, source_activity: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Calculates frame-wise source count from sample-wise VAD masks.

        Args:
            source_activity (Dict[str, torch.Tensor]): Dictionary of VAD tensors per source.

        Returns:
            torch.Tensor: The estimated count of active sources per frame.
        """
        if not source_activity:
            return torch.tensor([], dtype=torch.long)
            
        total_samples = next(iter(source_activity.values())).shape[0]
        source_vads = [vad for key, vad in source_activity.items() if key != "noise"]

        if not source_vads:
            num_frames = int(self.transform.samples2frames(total_samples).item())
            return torch.zeros(num_frames, dtype=torch.long)

        sample_wise_count = torch.stack(source_vads).long().sum(dim=0)
        return self.transform.samples2frames_quantity(sample_wise_count, dim=0)

    def _load_source_materials(self, scenario_params: dict[str, Any]) -> tuple[dict, dict, torch.Tensor | None, dict]:
        """Loads clean speech, RIRs, and noise for the scenario.

        Args:
            scenario_params (Dict[str, Any]): Dictionary of scenario parameters.

        Returns:
            Tuple[Dict, Dict, Optional[torch.Tensor], Dict]: 
                Clean speeches, RIRs, noise tensor, and activity samples.
        """
        activity_samples = self._convert_activity_pattern2samples(
            scenario_params["activity_pattern"], scenario_params["signal_length"]
        )
        required_samples = self._calculate_samples_per_source(activity_samples)

        clean_speeches = {}
        for source_info in scenario_params["sources"]:
            source_id = source_info["id"]
            if source_id in required_samples and required_samples[source_id] > 0:
                clean_speeches[source_id] = self._load_clean_speech_for_source(
                    source_info, required_samples[source_id]
                )

        rirs: dict[str, torch.Tensor] = {}
        if self.rir_db:
            raw_rirs = self.rir_db.get_scenario_rirs(scenario_params)
            rirs = {
                src_id: rir.to(self.acc_device) for src_id, rir in raw_rirs.items()
            }

        noise = None
        if self.noise_db:
            raw_noise = self.noise_db.get_noise(**scenario_params).to(self.acc_device)
            target_samples = int(round(scenario_params["signal_length"] * self.sampling_frequency))
            if int(raw_noise.shape[1]) >= target_samples:
                max_start = int(raw_noise.shape[1]) - target_samples
                start_sample = random.randint(0, max_start) if max_start > 0 else 0
                noise = raw_noise[:, start_sample : start_sample + target_samples].contiguous()
            else:
                noise = loop_noise_equal_power(
                    raw_noise,
                    target_samples=target_samples,
                    crossfade_samples=int(round(0.5 * self.sampling_frequency)),
                )
            del raw_noise

        torch.cuda.empty_cache()

        return clean_speeches, rirs, noise, activity_samples

    def _compute_clean_direct_path_vad(
        self,
        dry_timeline: torch.Tensor,
        scheduled_mask: torch.Tensor,
        rir: torch.Tensor,
    ) -> torch.Tensor:
        """Computes sample-level oracle VAD on the full-timeline anechoic clean signal.

        Applies 80 Hz highpass filtering, normalizes energy by the 99.9th amplitude
        percentile computed strictly over scheduled active speech (preventing sparsity
        quantile collapse), applies ``neglect_silence4oracle_sa`` morphological closing
        after placing all turns onto the full timeline, and shifts the mask forward by
        the mean direct-path RIR propagation delay across microphones.

        Args:
            dry_timeline (torch.Tensor): 1D anechoic speech timeline ``(total_samples,)``.
            scheduled_mask (torch.Tensor): Boolean mask of scheduled active samples
                ``(total_samples,)``.
            rir (torch.Tensor): Multi-channel RIR tensor ``(M, L_rir)``.

        Returns:
            torch.Tensor: Direct-path-aligned boolean oracle VAD ``(total_samples,)``.
        """
        total_samples = int(dry_timeline.shape[0])
        if not bool(torch.any(scheduled_mask)):
            return torch.zeros(total_samples, dtype=torch.bool, device=dry_timeline.device)

        hp_dry = torchaudio.functional.highpass_biquad(
            dry_timeline.unsqueeze(0).float(),
            int(self.sampling_frequency),
            80.0,
        ).squeeze(0)

        active_abs = torch.abs(hp_dry[scheduled_mask])
        if int(active_abs.numel()) == 0:
            return torch.zeros(total_samples, dtype=torch.bool, device=dry_timeline.device)

        # Keep quantile below PyTorch's 2^24 element limit for very long signals
        max_q_elems = 16_000_000
        if int(active_abs.numel()) > max_q_elems:
            step = (int(active_abs.numel()) // max_q_elems) + 1
            active_abs = active_abs[::step]

        ref_peak = torch.quantile(active_abs, 0.999)
        denom = ref_peak.pow(2) + 1e-16
        thr_lin = 10.0 ** (float(self.config.vad_threshold2define_oracle) / 10.0)
        raw_vad = ((hp_dry.pow(2) / denom) >= thr_lin) & scheduled_mask

        min_gap_samples = int(
            round(float(self.config.neglect_silence4oracle_sa) * self.sampling_frequency)
        )
        vad_dry = raw_vad.clone()
        if min_gap_samples > 1 and total_samples > 0:
            # Exact O(N) binary gap closing (fills internal False runs <= min_gap_samples)
            # without max_pool1d's O(N*K) CPU overhead or artificial edge-padding smearing.
            padded = torch.nn.functional.pad(
                vad_dry.to(dtype=torch.int8), (1, 1), value=0
            )
            diffs = padded[1:] - padded[:-1]
            run_starts = torch.nonzero(diffs == 1, as_tuple=False).squeeze(-1)
            run_ends = torch.nonzero(diffs == -1, as_tuple=False).squeeze(-1)
            if int(run_starts.numel()) > 1:
                gap_starts = run_ends[:-1]
                gap_ends = run_starts[1:]
                fill_indices = torch.nonzero(
                    (gap_ends - gap_starts) <= min_gap_samples, as_tuple=False
                ).squeeze(-1)
                for idx in fill_indices.tolist():
                    vad_dry[int(gap_starts[idx].item()) : int(gap_ends[idx].item())] = True

        tau_dp = int(round(float(torch.argmax(torch.abs(rir), dim=-1).float().mean().item())))
        if 0 < tau_dp < total_samples:
            return torch.cat(
                [
                    torch.zeros(tau_dp, dtype=torch.bool, device=vad_dry.device),
                    vad_dry[:-tau_dp],
                ],
                dim=0,
            )
        if tau_dp >= total_samples:
            return torch.zeros_like(vad_dry)
        return vad_dry

    def _render_and_place_sources(
        self,
        clean_speeches_long: dict[str, torch.Tensor],
        rirs: dict[str, torch.Tensor],
        activity_samples: dict[str, list[torch.Tensor]],
        scenario_params: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Renders reverberant sources with full decay tails and computes clean oracle VADs.

        Applies a 10 ms half-Hann micro-fade to each spliced speech turn, renders full
        linear FFT convolution with overlap-add accumulation (``+=``) clipped only at
        ``total_samples``, and derives the direct-path-aligned oracle VAD from the
        placed anechoic timeline.

        Args:
            clean_speeches_long (dict[str, torch.Tensor]): Clean speech tensors per source.
            rirs (dict[str, torch.Tensor]): RIR tensors per source ``(M, L_rir)``.
            activity_samples (dict[str, list[torch.Tensor]]): Scheduled sample intervals.
            scenario_params (dict[str, Any]): Scenario parameters.

        Returns:
            tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                ``(full_source_signals, clean_oracle_vads)`` keyed by ``source_id``.
        """
        total_samples = int(round(scenario_params["signal_length"] * self.sampling_frequency))
        if not rirs:
            return {}, {}

        num_channels = next(iter(rirs.values())).shape[0]
        full_source_signals: dict[str, torch.Tensor] = {}
        clean_oracle_vads: dict[str, torch.Tensor] = {}

        sliced_speeches: dict[str, list[torch.Tensor]] = defaultdict(list)
        for source_id, full_speech_signal in clean_speeches_long.items():
            if source_id not in activity_samples:
                continue
            event_samples = activity_samples[source_id]
            samples_processed = 0
            for i in range(0, len(event_samples), 2):
                if i + 1 < len(event_samples):
                    segment_length = int((event_samples[i + 1] - event_samples[i]).item())
                    segment = full_speech_signal[
                        samples_processed : samples_processed + segment_length
                    ]
                    sliced_speeches[source_id].append(segment)
                    samples_processed += segment_length

        sliced_speeches = dict(sliced_speeches)
        max_fade_samples = int(round(0.010 * self.sampling_frequency))

        for source_id, speech_segments in sliced_speeches.items():
            if source_id not in rirs:
                continue

            rir_cur = rirs[source_id]
            full_source_signal = torch.zeros(
                num_channels, total_samples, device=self.acc_device
            )
            dry_timeline = torch.zeros(
                total_samples, dtype=torch.float32, device=self.acc_device
            )
            scheduled_mask = torch.zeros(
                total_samples, dtype=torch.bool, device=self.acc_device
            )
            event_samples = activity_samples[source_id]

            for i, cs_seg in enumerate(speech_segments):
                seg_len = int(cs_seg.shape[-1])
                if seg_len <= 0:
                    continue
                faded_seg = cs_seg.to(dtype=torch.float32).clone()
                fade_len = min(max_fade_samples, seg_len // 2)
                if fade_len > 1:
                    theta = torch.linspace(
                        0.0, math.pi, fade_len, device=faded_seg.device, dtype=torch.float32
                    )
                    fade_in = 0.5 * (1.0 - torch.cos(theta))
                    fade_out = 1.0 - fade_in
                    faded_seg[:fade_len] *= fade_in
                    faded_seg[-fade_len:] *= fade_out

                start_sample = int(event_samples[i * 2].item())
                if start_sample >= total_samples:
                    continue

                dry_end = min(start_sample + seg_len, total_samples)
                dry_copy = dry_end - start_sample
                dry_timeline[start_sample:dry_end] += faded_seg[:dry_copy]
                scheduled_mask[start_sample:dry_end] = True

                conv_seg = convolve_clean2microphone(
                    faded_seg.unsqueeze(0),
                    rir_cur,
                    truncate_to_clean=False,
                )
                end_sample = min(start_sample + int(conv_seg.shape[1]), total_samples)
                copy_len = end_sample - start_sample
                full_source_signal[:, start_sample:end_sample] += conv_seg[:, :copy_len]

            full_source_signals[source_id] = full_source_signal
            clean_oracle_vads[source_id] = self._compute_clean_direct_path_vad(
                dry_timeline=dry_timeline,
                scheduled_mask=scheduled_mask,
                rir=rir_cur,
            )

        return full_source_signals, clean_oracle_vads

    def _mix_and_finalize_scenario(
        self,
        full_source_signals: dict[str, torch.Tensor],
        noise: torch.Tensor | None,
        scenario_params: dict[str, Any],
        precomputed_vads: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Mixes all signals and generates the final noisy scenario.

        Args:
            full_source_signals (dict[str, torch.Tensor]): Rendered source signals.
            noise (torch.Tensor | None): Rendered noise signal.
            scenario_params (dict[str, Any]): Scenario configuration parameters.
            precomputed_vads (dict[str, torch.Tensor] | None): Optional precomputed
                clean direct-path VAD masks keyed by ``source_id``. Defaults to ``None``.

        Returns:
            tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
                The noisy signal, frame-wise source count, activity VADs, and raw signal components.

        Raises:
            RuntimeError: If scenario has no active sources and no noise.
        """
        signal_components: dict[str, torch.Tensor] = {}
        source_activity_vad: dict[str, torch.Tensor] = {}
        total_samples = int(round(scenario_params["signal_length"] * self.sampling_frequency))

        raw_sirs = list(scenario_params.get("sirs", []))
        raw_sources = scenario_params.get("sources", [])
        sir_by_id: dict[str, float] = {}
        if isinstance(raw_sources, list):
            for idx, src_meta in enumerate(raw_sources):
                if isinstance(src_meta, dict) and "id" in src_meta and idx < len(raw_sirs):
                    sir_by_id[str(src_meta["id"])] = float(raw_sirs[idx])

        for source_idx, (source_id, signal) in enumerate(full_source_signals.items()):
            if precomputed_vads is not None and source_id in precomputed_vads:
                vad = precomputed_vads[source_id].to(device=signal.device, dtype=torch.bool)
            else:
                vad = vad_opt_fast_gen(
                    signal,
                    self.sampling_frequency,
                    thr=self.config.vad_threshold2define_oracle,
                    min_on=self.config.neglect_silence4oracle_sa,
                    mode="highpass",
                    cutoff_freq=80.0,
                ).squeeze()
            source_activity_vad[source_id] = vad
            norm_source = normalize_components(signal, vad=vad.unsqueeze(0))[0]
            fallback_sir = float(raw_sirs[source_idx]) if source_idx < len(raw_sirs) else 0.0
            sir_db = sir_by_id.get(str(source_id), fallback_sir)
            signal_components[source_id] = (
                db2amp(torch.tensor(sir_db, dtype=norm_source.dtype, device=norm_source.device))
                * norm_source
            )

        if noise is not None:
            noise_vad = torch.ones(total_samples, dtype=torch.bool, device=noise.device)
            source_activity_vad["noise"] = noise_vad
            norm_noise = normalize_components(noise, vad=noise_vad.unsqueeze(0))[0]
            signal_components["noise"] = (
                db2amp(
                    torch.tensor(
                        float(scenario_params["snr"]),
                        dtype=norm_noise.dtype,
                        device=norm_noise.device,
                    )
                    * (-1.0)
                )
                * norm_noise
            )

        speech_tensors = [
            s for s_id, s in signal_components.items() if s_id != "noise"
        ]
        if speech_tensors:
            stacked_sources = torch.stack(speech_tensors, dim=0)
            noisy_signal = torch.sum(stacked_sources, dim=0)
            if "noise" in signal_components:
                noisy_signal = noisy_signal + signal_components["noise"]
        elif "noise" in signal_components:
            noisy_signal = signal_components["noise"]
        else:
            log.warning(
                f"Scenario {scenario_params.get('id', '')} has no active sources and no noise. "
                "Cannot generate a silent signal."
            )
            raise RuntimeError(
                f"Scenario {scenario_params.get('id', '')} has no active sources and no noise. "
                "Cannot generate a silent signal."
            )

        # # TODO: For J1 i change the oracle source activity definition to:
        # source_activity_vad = {
        #     k: (v != 0).all(dim=0) for k, v in signal_components.items()
        # }

        source_count = self._get_frame_wise_source_count(source_activity_vad)
        return noisy_signal, source_count, source_activity_vad, signal_components

    def _compute_oracle_rtfs(
        self, rirs: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Computes oracle RTFs for all sources in the provided RIR dictionary.

        Args:
            rirs (Dict[str, torch.Tensor]): Dictionary mapping source IDs to RIR tensors.

        Returns:
            Dict[str, torch.Tensor]: Dictionary mapping source IDs to their corresponding RTF tensors.
        """
        rtfs = {}
        for source_id, rir in rirs.items():
            # # Convolve with white noise to create a wideband signal
            # # Use a sufficient length (e.g., 100s) to get a good estimate
            # directwhite = convolve_white2microphone(rir, samples=1600000)

            # # Transform to STFT domain
            # stftsig = self.transform.encode(directwhite)

            # # Calculate Sample Covariance Matrix
            # # Shape: (F, C, C)
            # covMat = covariance_SCM(stftsig)[..., None, :, :]

            # # Extract Principal Eigenvector (RTF)
            # # Shape: (F, C)
            # test = peigvech(covMat)

            rtfs[source_id] = rir2rtf(rir.to(self.acc_device), self.transform).cpu()

        return rtfs

    def _load_clean_speech_for_source(
        self, source_info: dict[str, Any], required_samples: int
    ) -> torch.Tensor:
        """Loads continuous clean speech for a single source at target sample rate.

        Uses continuous per-speaker indexing (``db_name``, ``speaker_id``,
        ``start_frame``) when available, falling back to legacy explicit clip path
        lists for non-stream source databases.

        Args:
            source_info (dict[str, Any]): Source descriptor dictionary.
            required_samples (int): Required number of audio samples.

        Returns:
            torch.Tensor: 1D concatenated clean speech tensor of length ``required_samples``.
        """
        if (
            "db_name" in source_info
            and "speaker_id" in source_info
            and "start_frame" in source_info
        ):
            db_manager = self.source_dbs[source_info["db_name"]]
            speech_1d = db_manager.load_speaker_stream_slice(
                split=str(source_info["split"]),
                speaker_id=str(source_info["speaker_id"]),
                start_frame=int(source_info["start_frame"]),
                required_samples=int(required_samples),
                target_fs=int(self.sampling_frequency),
                remove_silence=bool(self.config.remove_silence),
                vad_thr_db=float(self.config.vad_threshold2select_clean_speech),
                bridge_gaps_s=float(self.config.bridge_clean_speech_gaps),
            )
            return speech_1d.to(self.acc_device)

        concatenated_audio = []
        current_length = 0
        all_paths = source_info["clean_speech_paths"]

        resampler = torchaudio.transforms.Resample(
            orig_freq=self.sampling_frequency, new_freq=self.sampling_frequency
        )

        while current_length < required_samples:
            for file_path in all_paths:
                if current_length >= required_samples:
                    break
                audio_tensor, sr = load_audio(file_path)
                audio_tensor = audio_tensor.to(self.acc_device)
                sr = int(sr)
                if sr != self.sampling_frequency:
                    resampler.__init__(orig_freq=sr, new_freq=self.sampling_frequency)
                    audio_tensor = resampler(audio_tensor)

                if self.config.remove_silence and audio_tensor.numel() > 0:
                    vad_mask = vad_opt_fast_gen(
                        audio_tensor.unsqueeze(0),
                        self.sampling_frequency,
                        thr=self.config.vad_threshold2select_clean_speech,
                        min_on=self.config.bridge_clean_speech_gaps,
                        mode="highpass",
                        cutoff_freq=80.0,
                    ).squeeze()
                    audio_tensor = audio_tensor[:, vad_mask]

                if audio_tensor.numel() > 0:
                    concatenated_audio.append(audio_tensor.squeeze(0))
                    current_length += audio_tensor.shape[-1]
                    audio_tensor = None

        if not concatenated_audio:
            return torch.zeros(required_samples)

        full_speech_signal = torch.cat(concatenated_audio)
        return full_speech_signal[:required_samples]

    # --- Standard Dataset Methods ---

    def __len__(self) -> int:
        return len(self.scenarios)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Retrieves and constructs a single scenario.

        Args:
            index (int): Scenario index.

        Returns:
            Dict[str, Any]: Dictionary containing 'input' and 'meta' data.
        """
        scenario_params = dict(self.scenarios[index])
        if self.seed is not None and "scenario_seed" in scenario_params:
            sc_seed = int(scenario_params["scenario_seed"])
            random.seed(sc_seed)
            np.random.seed(sc_seed % (2**32 - 1))
            torch.manual_seed(sc_seed)

        clean_speeches_long, rirs, noise, activity_samples = (
            self._load_source_materials(scenario_params)
        )

        full_source_signals, clean_oracle_vads = self._render_and_place_sources(
            clean_speeches_long, rirs, activity_samples, scenario_params
        )

        noisy_signal, source_count, sad_samples, signal_components = (
            self._mix_and_finalize_scenario(
                full_source_signals,
                noise,
                scenario_params,
                precomputed_vads=clean_oracle_vads,
            )
        )

        rtfs = (
            self._compute_oracle_rtfs(rirs)
            if self.config.compute_oracle_rtfs
            else None
        )
        rT60s = (
            torch.stack(
                [
                    calculate_t60(rir, int(self.transform.sampling_frequency))
                    for _, rir in rirs.items()
                ]
            )
            if rirs
            else torch.empty(0)
        )
        if int(rT60s.numel()) > 0:
            finite_rt60s = rT60s[torch.isfinite(rT60s)]
            if int(finite_rt60s.numel()) > 0:
                scenario_params["measured_rt60_s"] = float(finite_rt60s.mean().item())

        sad_frames = {
            k: self.transform.samples2frames_quantity(v) for k, v in sad_samples.items()
        }

        segments = identify_segments(source_count)

        meta_data: dict[str, Any] = {
            "scenario_params": scenario_params,
            "source_count": source_count,
            "scenario_id": f"{self.id}_{index}",
            "sad_samples": sad_samples,
            "sad_frames": sad_frames,
            "segments": segments,
            "rT60s": rT60s,
        }
        if rtfs is not None:
            meta_data["rtfs"] = rtfs
        if self.config.save_rirs:
            meta_data["rirs"] = rirs

        if self.config.save_signal_components:
            meta_data["references"] = signal_components

        item = move2device(
            {"input": noisy_signal, "meta": meta_data}, torch.device("cpu")
        )
        
        # Free memory
        del noisy_signal
        del rirs
        del clean_speeches_long
        del activity_samples
        del noise
        del full_source_signals
        del signal_components
        del sad_frames
        del source_count
        del rtfs
        del sad_samples
        del segments
        del meta_data
        del scenario_params

        torch.cuda.empty_cache()

        return item

    def collate_fn(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Collates items from the generator into a batch for saving.

        Args:
            batch (List[Dict[str, Any]]): List of generated scenario items.

        Returns:
            Dict[str, Any]: The collated batch.
        """
        if not batch:
            return {}

        inputs = [item["input"] for item in batch]

        collated_meta = {}
        if "meta" in batch[0]:
            for key in batch[0]["meta"].keys():
                collated_meta[key] = [d["meta"][key] for d in batch]

        return {"input": inputs, "meta": collated_meta}
