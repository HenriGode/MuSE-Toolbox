from collections.abc import Mapping, Sequence
import hashlib
import logging
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import Dataset

from muse_toolbox.data.databases.ami import get_ami_array_mic_pos
from muse_toolbox.data.databases.brudex_dbs import (
    MICROPHONE_CHANNEL_MAPPING,
    get_brudex_mic_pos,
    resolve_brudex_array_name,
)
from muse_toolbox.data.simulation.scenario_generation import Segment
from muse_toolbox.utils import STFTtransform

log = logging.getLogger(__name__)


def get_single_speaker_index_filename(
    fs: int,
    chunk_samples: int,
    hop_samples: int,
    subset_tag: str | None = None,
) -> str:
    """Returns the chunk- and subset-specific filename for the single-speaker index.

    Encoding ``fs``, ``chunk_samples``, ``hop_samples``, and an optional ``subset_tag``
    (e.g., ``"8ch_circular"``) ensures that switching chunk durations, overlaps, or
    array subsets never loads or overwrites an incompatible cached index file.

    Args:
        fs (int): Sampling frequency in Hz.
        chunk_samples (int): Training chunk length in samples.
        hop_samples (int): Sliding stride in samples used to scan solo chunks.
        subset_tag (str | None, optional): Optional subset identifier appended to the
            filename (e.g., ``"8ch_circular"``). Defaults to ``None``.

    Returns:
        str: Filename relative to the precomputed dataset root directory.
    """
    base = f"single_speaker_index_{int(fs)}Hz_chunk{int(chunk_samples)}_hop{int(hop_samples)}"
    if subset_tag:
        return f"{base}_{subset_tag}.npy"
    return f"{base}.npy"


def extract_single_speaker_chunk_starts(
    sad_array: np.ndarray,
    chunk_samples: int,
    hop_samples: int,
) -> list[int]:
    """Extracts start sample indices of single-speaker chunks via vectorized sums.

    A sliding window ``[start, start + chunk_samples)`` stepped by ``hop_samples`` is
    selected if and only if exactly one speaker is active anywhere in the window and
    that speaker is active for at least ``chunk_samples // 2`` samples.

    Args:
        sad_array (np.ndarray): Boolean speaker activity array of shape
            ``(num_speakers, num_samples)``.
        chunk_samples (int): Window length in samples.
        hop_samples (int): Stride between consecutive candidate windows in samples.

    Returns:
        list[int]: Sorted start sample indices of qualifying single-speaker chunks.

    Raises:
        ValueError: If ``chunk_samples`` or ``hop_samples`` is not strictly positive.
    """
    if chunk_samples <= 0 or hop_samples <= 0:
        raise ValueError(
            f"chunk_samples and hop_samples must be > 0, got "
            f"chunk_samples={chunk_samples}, hop_samples={hop_samples}."
        )
    if sad_array.ndim != 2:
        return []

    num_speakers, length = int(sad_array.shape[0]), int(sad_array.shape[1])
    if num_speakers == 0 or length < chunk_samples:
        return []

    min_active = chunk_samples // 2
    block_size = math.gcd(chunk_samples, hop_samples)

    if block_size >= 64:
        n_blocks = length // block_size
        w_blocks = chunk_samples // block_size
        h_blocks = hop_samples // block_size
        usable = n_blocks * block_size
        # Sum boolean activity over GCD blocks in C before computing tiny prefix sums.
        block_sums = (
            np.asarray(sad_array[:, :usable], dtype=np.bool_)
            .reshape(num_speakers, n_blocks, block_size)
            .sum(axis=-1, dtype=np.int64)
        )
        prefix = np.empty((num_speakers, n_blocks + 1), dtype=np.int64)
        prefix[:, 0] = 0
        np.cumsum(block_sums, axis=1, out=prefix[:, 1:])

        starts_b = np.arange(0, n_blocks - w_blocks + 1, h_blocks, dtype=np.int64)
        win_sums = prefix[:, starts_b + w_blocks] - prefix[:, starts_b]
        active_speakers = (win_sums > 0).sum(axis=0)
        total_active = win_sums.sum(axis=0)
        valid_mask = (active_speakers == 1) & (total_active >= min_active)
        return (starts_b[valid_mask] * block_size).tolist()

    # Exact fallback for small GCDs: accumulate speaker-by-speaker to keep peak RAM low.
    starts = np.arange(0, length - chunk_samples + 1, hop_samples, dtype=np.int64)
    active_speakers = np.zeros(starts.shape[0], dtype=np.int32)
    total_active = np.zeros(starts.shape[0], dtype=np.int64)
    cs_dtype = np.int32 if length < (1 << 31) else np.int64
    prefix_1d = np.empty(length + 1, dtype=cs_dtype)
    prefix_1d[0] = 0

    for spk_idx in range(num_speakers):
        np.cumsum(
            np.asarray(sad_array[spk_idx], dtype=np.bool_),
            dtype=cs_dtype,
            out=prefix_1d[1:],
        )
        spk_win = prefix_1d[starts + chunk_samples] - prefix_1d[starts]
        active_speakers += spk_win > 0
        total_active += spk_win

    valid_mask = (active_speakers == 1) & (total_active >= min_active)
    return starts[valid_mask].tolist()


def save_single_speaker_index(index_path: Path, chunks: list[str]) -> None:
    """Atomically writes a single-speaker chunk index to a ``.npy`` file.

    Args:
        index_path (Path): Destination ``.npy`` file path.
        chunks (list[str]): List of ``"{key}_{start_sample}"`` chunk identifiers.
    """
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=index_path.parent,
            prefix=f".{index_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            np.save(tmp_file, np.array(chunks, dtype=str))
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, index_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class DynamicChunkDataset(Dataset):
    """Universal dataset for dynamic slicing of memory-mapped recordings.

    Supports random chunk sampling with optional multi-speaker mixing augmentation
    during training (`split == "train"`), and deterministic overlapping sliding-window
    grid slicing during evaluation (`split != "train"`). Supports distinct window
    and overlap durations for training vs. evaluation so that both Cornell et al.'s
    overlapping sliding-window evaluation (e.g., 3.0 s window with 1.5 s overlap)
    and causal burn-in chunking (e.g., 7.0 s window with 2.0 s overlap) can be
    executed seamlessly on the same sample-level memory-mapped recordings.
    """

    def __init__(
        self,
        data_dir: Path,
        split: str,
        chunk_length_s: float,
        min_context_s: float,
        train_items_per_epoch: int | None,
        augmentation: dict[str, Any],
        fs: int,
        transform: STFTtransform | None = None,
        eval_chunk_length_s: float | None = None,
        eval_min_context_s: float | None = None,
        allowed_keys: set[str] | list[str] | None = None,
        mic_count_probs: Mapping[int, float] | None = None,
        named_mic_arrays: Sequence[str] | Mapping[str, Any] | None = None,
        single_channel_expansion: bool = False,
        seed: int = 777,
        index_subset_tag: str | None = None,
        include_sad_tensors: bool = True,
    ) -> None:
        """Initializes the DynamicChunkDataset.

        Args:
            data_dir (Path): Directory containing `*_audio.npy`, `*_sad.npy`, and
                `*_meta.pt` files for the requested split.
            split (str): Dataset split identifier (`"train"`, `"val"`, or `"test"`).
            chunk_length_s (float): Training chunk duration in seconds (also used for
                evaluation when `eval_chunk_length_s` is `None`).
            min_context_s (float): Training overlap/context duration in seconds (also
                used for evaluation when `eval_min_context_s` is `None`).
            train_items_per_epoch (int | None): Base virtual epoch length in chunks for
                unaugmented training sampling, or ``None`` to automatically use 100% of
                the unique corpus duration per epoch. When additive augmentation
                (``augmentation_factor``) is enabled on `"train"`, the total epoch
                length becomes ``base + round(base * augmentation_factor)``.
            augmentation (dict[str, Any]): On-the-fly dynamic mixing augmentation config.
            fs (int): Audio sampling rate in Hz.
            transform (STFTtransform | None): Optional STFT transform used to convert
                sample-level activity labels into frame-level ground-truth counts.
            eval_chunk_length_s (float | None): Optional evaluation sliding-window
                duration in seconds for `"val"` and `"test"` splits.
            eval_min_context_s (float | None): Optional evaluation sliding-window
                overlap duration in seconds for `"val"` and `"test"` splits.
            allowed_keys (set[str] | list[str] | None): Optional collection of
                recording keys (``"{meeting_id}_{array_id}"``) to include.
            mic_count_probs (Mapping[int, float] | None, optional): Optional mapping from
                microphone counts ``M >= 1`` to sampling probabilities summing to
                ``1.0`` for dynamic subsampling of precomputed arrays (e.g. ``Rand3-8``
                from ``Rand8``). Mutually exclusive with ``named_mic_arrays``.
                Defaults to ``None`` (use all channels).
            named_mic_arrays (Sequence[str] | Mapping[str, Any] | None, optional):
                Optional list of predefined BRUDEX array names (or mapping
                ``{name: weight_or_indices}``) for dynamic zero-storage sub-array
                subsampling. Mutually exclusive with ``mic_count_probs``.
                Defaults to ``None``.
            single_channel_expansion (bool, optional): If ``True``, serves single-channel
                streams: random microphone per training chunk, one deterministic-random
                microphone per recording on `"val"`, and exhaustive expansion over all
                microphones on `"test"`. Defaults to ``False``.
            seed (int, optional): Base seed used for deterministic per-recording channel
                selection on evaluation splits. Defaults to ``777``.
            index_subset_tag (str | None, optional): Optional subset identifier appended
                to the cached single-speaker augmentation index filename (e.g.,
                ``"8ch_circular"``). Defaults to ``None``.
            include_sad_tensors (bool, optional): Whether to attach per-speaker sample-
                and frame-level activity tensors (``"sad_samples"``, ``"sad_frames"``)
                to item metadata. Disable for source-counting tasks (which only consume
                ``"source_count"``) to eliminate unnecessary DataLoader IPC tensor copies.
                Defaults to ``True``.

        Raises:
            ValueError: If the active hop duration `chunk_length_s - min_context_s`
                is not strictly positive, or if `mic_count_probs` or
                `augmentation_factor` is invalid.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.train_chunk_length_s = float(chunk_length_s)
        self.train_min_context_s = float(min_context_s)
        self.eval_chunk_length_s = (
            float(eval_chunk_length_s)
            if eval_chunk_length_s is not None
            else float(chunk_length_s)
        )
        self.eval_min_context_s = (
            float(eval_min_context_s)
            if eval_min_context_s is not None
            else float(min_context_s)
        )

        if self.split == "train":
            self.chunk_length_s = self.train_chunk_length_s
            self.min_context_s = self.train_min_context_s
        else:
            self.chunk_length_s = self.eval_chunk_length_s
            self.min_context_s = self.eval_min_context_s

        self.augmentation = augmentation or {}
        self.fs = int(fs)
        self.transform = transform
        self.allowed_keys = set(allowed_keys) if allowed_keys is not None else None
        if mic_count_probs is not None and named_mic_arrays is not None:
            raise ValueError(
                "Specify at most one of 'mic_count_probs' or 'named_mic_arrays', not both."
            )
        self.mic_count_probs = (
            self._validate_and_normalize_mic_count_probs(mic_count_probs)
            if mic_count_probs is not None
            else None
        )
        self.named_mic_arrays: list[tuple[str, list[int], float]] | None = (
            self._validate_and_normalize_named_mic_arrays(named_mic_arrays)
            if named_mic_arrays is not None
            else None
        )
        self.single_channel_expansion = bool(single_channel_expansion)
        self.seed = int(seed)
        self.index_subset_tag = index_subset_tag
        self.include_sad_tensors = bool(include_sad_tensors)

        self.chunk_samples = int(round(self.chunk_length_s * self.fs))
        self.hop_samples = int(round((self.chunk_length_s - self.min_context_s) * self.fs))
        if self.hop_samples <= 0:
            raise ValueError(
                f"Sliding-window hop_samples must be > 0, got {self.hop_samples} "
                f"(chunk_length_s={self.chunk_length_s}, min_context_s={self.min_context_s})."
            )

        self.mmap_audio: dict[str, np.ndarray] = {}
        self.mmap_sad: dict[str, np.ndarray] = {}
        self.meta_data: dict[str, dict[str, Any]] = {}
        self.meeting_lengths: dict[str, int] = {}
        self.recording_num_mics: dict[str, int] = {}
        self.valid_keys: list[str] = []
        self.recording_weights: list[float] = []
        self.grid: list[tuple[str, int, bool]] = []
        self._grid_mic_override: list[list[int] | None] = []
        self._grid_array_name_override: list[str | None] = []
        self._grid_rec_id_override: list[str | None] = []
        self._eval_recording_mic_indices: dict[str, list[int]] = {}
        self._eval_mic_assignments: dict[str, tuple[list[int], str | None]] = {}

        self._init_mmaps()
        self.base_train_items_per_epoch = (
            int(train_items_per_epoch)
            if train_items_per_epoch is not None
            else self._compute_default_train_items_per_epoch()
        )
        aug_active = (
            self.split == "train"
            and bool(self.augmentation.get("enabled", False))
            and hasattr(self, "single_speaker_dict")
            and len(self.single_speaker_dict) > 0
        )
        aug_factor_raw = self.augmentation.get("augmentation_factor", None)
        if aug_active and aug_factor_raw is not None:
            aug_factor = float(aug_factor_raw)
            if aug_factor < 0.0:
                raise ValueError(
                    f"augmentation_factor must be >= 0.0, got {aug_factor}."
                )
            self._use_additive_aug_partition = True
            self.num_augmented_items = int(
                round(self.base_train_items_per_epoch * aug_factor)
            )
            self.train_items_per_epoch = (
                self.base_train_items_per_epoch + self.num_augmented_items
            )
        else:
            self._use_additive_aug_partition = False
            self.num_augmented_items = 0
            self.train_items_per_epoch = self.base_train_items_per_epoch
        self._build_deterministic_grid()

    @staticmethod
    def _validate_and_normalize_mic_count_probs(
        mic_count_probs: Mapping[int, float],
    ) -> dict[int, float]:
        """Validates and normalizes a discrete microphone-count probability table.

        Args:
            mic_count_probs (Mapping[int, float]): Mapping from positive integer
                microphone count ``M >= 1`` to probability mass summing to ``1.0``.

        Returns:
            dict[int, float]: Sorted normalized mapping `{M: probability}`.

        Raises:
            ValueError: If the mapping is empty, contains keys ``< 1``, contains
                negative probabilities, or does not sum to ``1.0``.
        """
        if not mic_count_probs:
            raise ValueError("mic_count_probs must be a non-empty dictionary.")

        parsed: dict[int, float] = {}
        for raw_m, raw_p in mic_count_probs.items():
            if isinstance(raw_m, bool):
                raise ValueError(f"Microphone count key must be int, got bool {raw_m}.")
            try:
                m_int = int(raw_m)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Microphone count key '{raw_m}' is not a valid integer."
                ) from exc
            if float(m_int) != float(raw_m) if isinstance(raw_m, float) else False:
                raise ValueError(
                    f"Microphone count key '{raw_m}' must be an integer."
                )
            if m_int < 1:
                raise ValueError(
                    f"Microphone count key {m_int} must be >= 1."
                )
            p_val = float(raw_p)
            if p_val < 0.0 or not np.isfinite(p_val):
                raise ValueError(
                    f"Probability for {m_int} mics must be finite and >= 0, got {raw_p}."
                )
            parsed[m_int] = parsed.get(m_int, 0.0) + p_val

        total_prob = sum(parsed.values())
        if abs(total_prob - 1.0) > 1e-3:
            raise ValueError(
                f"mic_count_probs must sum to 1.0 (got {total_prob:.6f})."
            )

        return {m: parsed[m] / total_prob for m in sorted(parsed.keys())}

    @staticmethod
    def _validate_and_normalize_named_mic_arrays(
        named_mic_arrays: Sequence[str] | Mapping[str, Any],
    ) -> list[tuple[str, list[int], float]]:
        """Validates and normalizes named sub-array definitions into ``(name, indices, prob)``.

        Supports both a flat sequence of array names from ``MICROPHONE_CHANNEL_MAPPING``
        (sampled uniformly) and a mapping ``{array_name: weight}`` or
        ``{array_name: [ch0, ch1, ...]}``.

        Args:
            named_mic_arrays (Sequence[str] | Mapping[str, Any]): Configured array subset
                names, weighted array names, or custom explicit channel-index mappings.

        Returns:
            list[tuple[str, list[int], float]]: Normalized list of
                ``(array_name, physical_channel_indices, probability)`` entries.

        Raises:
            ValueError: If empty, malformed, containing unknown array names, invalid
                channel indices, or non-positive weights.
        """
        raw = (
            OmegaConf.to_container(named_mic_arrays, resolve=True)
            if OmegaConf.is_config(named_mic_arrays)
            else named_mic_arrays
        )
        if isinstance(raw, (str, bytes)) or not raw:
            raise ValueError(
                "named_mic_arrays must be a non-empty list of array names or mapping."
            )

        entries: list[tuple[str, list[int], float]] = []
        if isinstance(raw, Mapping):
            first_val = next(iter(raw.values()))
            if isinstance(first_val, Sequence) and not isinstance(
                first_val, (str, bytes)
            ):
                n_items = len(raw)
                prob = 1.0 / float(n_items)
                for raw_name, raw_idxs in raw.items():
                    name = str(raw_name).strip()
                    if not name:
                        raise ValueError("Array name keys in named_mic_arrays cannot be empty.")
                    if not isinstance(raw_idxs, Sequence) or isinstance(
                        raw_idxs, (str, bytes)
                    ):
                        raise ValueError(
                            f"Expected channel index sequence for '{name}', got {type(raw_idxs)}."
                        )
                    idxs: list[int] = []
                    seen: set[int] = set()
                    for ch in raw_idxs:
                        if isinstance(ch, bool):
                            raise ValueError(f"Channel index for '{name}' cannot be bool.")
                        ch_int = int(ch)
                        if ch_int < 0 or ch_int in seen:
                            raise ValueError(
                                f"Invalid or duplicate channel index {ch_int} for '{name}'."
                            )
                        seen.add(ch_int)
                        idxs.append(ch_int)
                    if not idxs:
                        raise ValueError(f"Channel index list for '{name}' cannot be empty.")
                    entries.append((name, idxs, prob))
                return entries

            weighted: list[tuple[str, list[int], float]] = []
            total_w = 0.0
            for raw_name, raw_w in raw.items():
                name = str(raw_name).strip()
                if name not in MICROPHONE_CHANNEL_MAPPING:
                    raise ValueError(
                        f"Unknown array '{name}' in named_mic_arrays. "
                        f"Valid options: {sorted(MICROPHONE_CHANNEL_MAPPING.keys())}"
                    )
                if isinstance(raw_w, bool):
                    raise ValueError(f"Weight for '{name}' cannot be bool.")
                w_val = float(raw_w)
                if w_val < 0.0 or not np.isfinite(w_val):
                    raise ValueError(
                        f"Weight for '{name}' must be finite and >= 0, got {raw_w}."
                    )
                if w_val > 0.0:
                    weighted.append(
                        (name, list(MICROPHONE_CHANNEL_MAPPING[name]), w_val)
                    )
                    total_w += w_val
            if total_w <= 0.0 or not weighted:
                raise ValueError("named_mic_arrays weights must sum to > 0.")
            return [(n, idxs, w / total_w) for n, idxs, w in weighted]

        if isinstance(raw, Sequence):
            seen_names: set[str] = set()
            names: list[str] = []
            for item in raw:
                if not isinstance(item, str):
                    raise ValueError(
                        f"Entries in named_mic_arrays list must be strings, got {type(item)}."
                    )
                name = item.strip()
                if name not in MICROPHONE_CHANNEL_MAPPING:
                    raise ValueError(
                        f"Unknown array '{name}' in named_mic_arrays. "
                        f"Valid options: {sorted(MICROPHONE_CHANNEL_MAPPING.keys())}"
                    )
                if name in seen_names:
                    raise ValueError(f"Duplicate array '{name}' in named_mic_arrays.")
                seen_names.add(name)
                names.append(name)
            prob = 1.0 / float(len(names))
            for name in names:
                entries.append((name, list(MICROPHONE_CHANNEL_MAPPING[name]), prob))
            return entries

        raise ValueError(
            f"Unsupported type for named_mic_arrays: {type(named_mic_arrays)}"
        )

    def _get_eligible_named_array_candidates(
        self, key: str, m_avail: int
    ) -> tuple[list[tuple[str, list[int]]], list[float]]:
        """Resolves eligible ``named_mic_arrays`` entries and weights for a recording.

        Args:
            key (str): Recording identifier in ``self.meta_data``.
            m_avail (int): Number of physical channels present in the stored recording.

        Returns:
            tuple[list[tuple[str, list[int]]], list[float]]: Candidate
                ``(array_name, local_channel_indices)`` entries and their normalized weights.

        Raises:
            ValueError: If ``named_mic_arrays`` is ``None`` or no candidate sub-array fits ``key``.
        """
        if self.named_mic_arrays is None:
            raise ValueError("named_mic_arrays is not configured.")

        base_meta = self.meta_data.get(key, {})
        base_sp = base_meta.get("scenario_params", {}) if isinstance(base_meta, dict) else {}
        base_arr = base_sp.get("microphone_array") if isinstance(base_sp, dict) else None

        candidates: list[tuple[str, list[int]]] = []
        cand_weights: list[float] = []
        if (
            isinstance(base_arr, str)
            and base_arr in MICROPHONE_CHANNEL_MAPPING
            and len(MICROPHONE_CHANNEL_MAPPING[base_arr]) == m_avail
        ):
            phys_to_local = {
                int(ch): loc
                for loc, ch in enumerate(MICROPHONE_CHANNEL_MAPPING[base_arr])
            }
            for name, phys_idxs, prob in self.named_mic_arrays:
                if all(int(ch) in phys_to_local for ch in phys_idxs):
                    local_idxs = [phys_to_local[int(ch)] for ch in phys_idxs]
                    candidates.append((name, local_idxs))
                    cand_weights.append(float(prob))
        else:
            for name, idxs, prob in self.named_mic_arrays:
                if all(0 <= int(ch) < m_avail for ch in idxs):
                    candidates.append((name, [int(ch) for ch in idxs]))
                    cand_weights.append(float(prob))

        if not candidates:
            raise ValueError(
                f"None of configured named_mic_arrays fit recording '{key}' "
                f"(m_avail={m_avail}, base_array={base_arr})."
            )
        return candidates, cand_weights

    @staticmethod
    def _allocate_deterministic_quotas(
        n_items: int,
        weights: Sequence[float],
        rng: random.Random,
        cumulative_expected: list[float] | None = None,
        cumulative_assigned: list[int] | None = None,
    ) -> list[int]:
        """Allocates integer category quotas via Hamilton / largest-remainder rounding.

        Within a single call, each category ``i`` receives either ``floor(n_items * p_i)``
        or ``floor(n_items * p_i) + 1`` items so per-stratum spread is at most ``+-1``
        under uniform weights. When ``cumulative_expected`` and ``cumulative_assigned``
        are supplied across multiple strata (such as BRUDEX reverberation conditions),
        remainders prioritize categories with the largest cumulative deficit
        ``cumulative_expected[i] - tentative_assigned[i]``, preserving marginal
        ``+-1`` balance across all strata simultaneously.

        Args:
            n_items (int): Total items to allocate in this stratum.
            weights (Sequence[float]): Non-negative category weights (positive sum).
            rng (random.Random): Isolated PRNG for deterministic tie-breaking.
            cumulative_expected (list[float] | None): Optional running expected counts
                updated in place across strata.
            cumulative_assigned (list[int] | None): Optional running integer assignments
                updated in place across strata.

        Returns:
            list[int]: Non-negative integer quotas summing to ``n_items``.

        Raises:
            ValueError: If ``weights`` is empty or sums to ``<= 0``.
        """
        n_cats = len(weights)
        if n_cats == 0:
            raise ValueError("weights must be non-empty.")
        total_w = float(sum(float(w) for w in weights))
        if total_w <= 0.0:
            raise ValueError(f"weights must have strictly positive sum, got {total_w}.")
        if n_items <= 0:
            return [0] * n_cats

        probs = [float(w) / total_w for w in weights]
        exacts = [float(n_items) * p for p in probs]
        quotas = [int(math.floor(e + 1e-12)) for e in exacts]
        while sum(quotas) > n_items:
            max_idx = max(range(n_cats), key=lambda idx: quotas[idx] - exacts[idx])
            quotas[max_idx] -= 1

        rem = int(n_items - sum(quotas))
        tie_order = list(range(n_cats))
        rng.shuffle(tie_order)
        tie_rank = [0] * n_cats
        for rank_pos, orig_idx in enumerate(tie_order):
            tie_rank[orig_idx] = rank_pos

        if rem > 0:
            def _deficit_key(idx: int) -> tuple[float, int]:
                prev_exp = cumulative_expected[idx] if cumulative_expected is not None else 0.0
                prev_ass = cumulative_assigned[idx] if cumulative_assigned is not None else 0
                deficit = (prev_exp + exacts[idx]) - float(prev_ass + quotas[idx])
                return (round(deficit, 9), tie_rank[idx])

            ranked_cats = sorted(range(n_cats), key=_deficit_key, reverse=True)
            for idx in ranked_cats[:rem]:
                quotas[idx] += 1

        if cumulative_expected is not None:
            for idx in range(n_cats):
                cumulative_expected[idx] += exacts[idx]
        if cumulative_assigned is not None:
            for idx in range(n_cats):
                cumulative_assigned[idx] += quotas[idx]

        return quotas

    def _build_eval_mic_assignments(self) -> dict[str, tuple[list[int], str | None]]:
        """Pre-computes stratified ``val``/``test`` microphone or sub-array assignments.

        Stratifies recordings jointly by ``(candidate_pool, reverb_condition)`` so that
        every reverberation condition (when present) and the full evaluation split both
        receive deterministically balanced quantities across microphone counts ``M`` or
        ``named_mic_arrays`` (within ``+-1`` scenario for uniform distributions).

        Returns:
            dict[str, tuple[list[int], str | None]]: Mapping ``key -> (mic_indices, array_name)``.
        """
        if self.split == "train" or not self.valid_keys:
            return {}
        if self.mic_count_probs is None and self.named_mic_arrays is None:
            return {}

        groups_by_pool: dict[
            tuple[Any, ...], dict[str, Any]
        ] = {}
        reverb_present = False
        for key in sorted(self.valid_keys):
            m_avail = self.recording_num_mics[key]
            base_meta = self.meta_data.get(key, {})
            base_sp = (
                base_meta.get("scenario_params", {})
                if isinstance(base_meta, dict)
                else {}
            )
            raw_rev = base_sp.get("reverb_condition") if isinstance(base_sp, dict) else None
            rev_label = str(raw_rev) if raw_rev is not None else ""
            if rev_label:
                reverb_present = True

            if self.named_mic_arrays is not None:
                cands, weights = self._get_eligible_named_array_candidates(key, m_avail)
                sig: tuple[Any, ...] = (
                    "named",
                    tuple((name, tuple(idxs)) for name, idxs in cands),
                )
            else:
                assert self.mic_count_probs is not None
                elig = [
                    (m, p)
                    for m, p in self.mic_count_probs.items()
                    if m <= m_avail and p > 0.0
                ]
                if elig:
                    cands = [(str(m), [int(m)]) for m, _ in elig]
                    weights = [float(p) for _, p in elig]
                else:
                    cands = [(str(m_avail), [int(m_avail)])]
                    weights = [1.0]
                sig = ("count", tuple(c[0] for c in cands))

            if sig not in groups_by_pool:
                groups_by_pool[sig] = {
                    "cands": cands,
                    "weights": weights,
                    "by_reverb": {},
                }
            groups_by_pool[sig]["by_reverb"].setdefault(rev_label, []).append(key)

        assignments: dict[str, tuple[list[int], str | None]] = {}
        global_summary: dict[str, int] = {}
        cell_summary: dict[tuple[str, str], int] = {}

        for pool_idx, sig in enumerate(sorted(groups_by_pool.keys())):
            pool_info = groups_by_pool[sig]
            cands = pool_info["cands"]
            weights = pool_info["weights"]
            n_cats = len(cands)
            cum_expected = [0.0] * n_cats
            cum_assigned = [0] * n_cats

            for rev_label in sorted(pool_info["by_reverb"].keys()):
                stratum_keys = sorted(pool_info["by_reverb"][rev_label])
                stratum_rng = self._make_recording_rng(
                    self.seed, self.split, f"__eval_quota__:{pool_idx}:{rev_label}"
                )
                quotas = self._allocate_deterministic_quotas(
                    n_items=len(stratum_keys),
                    weights=weights,
                    rng=stratum_rng,
                    cumulative_expected=cum_expected,
                    cumulative_assigned=cum_assigned,
                )
                slots: list[int] = []
                for cat_idx, q in enumerate(quotas):
                    slots.extend([cat_idx] * q)
                stratum_rng.shuffle(slots)

                for key, cat_idx in zip(stratum_keys, slots):
                    cat_label, cat_val = cands[cat_idx]
                    if self.named_mic_arrays is not None:
                        assignments[key] = (list(cat_val), str(cat_label))
                        summary_key = str(cat_label)
                    else:
                        m_target = int(cat_val[0])
                        m_avail = self.recording_num_mics[key]
                        if m_target >= m_avail:
                            mic_list = list(range(m_avail))
                        else:
                            rec_rng = self._make_recording_rng(self.seed, self.split, key)
                            mic_list = sorted(rec_rng.sample(range(m_avail), m_target))
                        assignments[key] = (mic_list, None)
                        summary_key = f"M={m_target}"

                    global_summary[summary_key] = global_summary.get(summary_key, 0) + 1
                    if rev_label:
                        cell_summary[(rev_label, summary_key)] = (
                            cell_summary.get((rev_label, summary_key), 0) + 1
                        )

        mode_label = "named_mic_arrays" if self.named_mic_arrays is not None else "mic_count_probs"
        if reverb_present and cell_summary:
            log.info(
                f"[{self.split}] Stratified {mode_label} across {len(assignments)} recordings: "
                f"global={dict(sorted(global_summary.items()))}, "
                f"by_reverb_and_mic={dict(sorted(cell_summary.items()))}"
            )
        else:
            log.info(
                f"[{self.split}] Stratified {mode_label} across {len(assignments)} recordings: "
                f"{dict(sorted(global_summary.items()))}"
            )
        return assignments

    def _sample_mic_selection(
        self,
        key: str,
        m_avail: int,
        rng: random.Random | Any = random,
    ) -> tuple[list[int], str | None]:
        """Samples local channel slice indices and optional canonical array name.

        Args:
            key (str): Recording identifier in ``self.meta_data``.
            m_avail (int): Number of physical channels present in the stored recording.
            rng (random.Random | Any, optional): PRNG supporting ``choices``/``sample``.

        Returns:
            tuple[list[int], str | None]: Tuple ``(local_channel_indices, array_name)``.

        Raises:
            ValueError: If ``named_mic_arrays`` is configured and no candidate sub-array
                is compatible with recording ``key``.
        """
        if self.named_mic_arrays is not None:
            candidates, cand_weights = self._get_eligible_named_array_candidates(key, m_avail)
            chosen_name, chosen_local = rng.choices(
                candidates, weights=cand_weights, k=1
            )[0]
            return list(chosen_local), chosen_name

        if self.mic_count_probs is not None:
            return self._sample_mic_subset(m_avail, rng=rng), None

        return list(range(m_avail)), None

    def _sample_single_channel_selection(
        self,
        key: str,
        m_avail: int,
        rng: random.Random | Any = random,
    ) -> tuple[list[int], str | None]:
        """Samples one channel restricted to any configured ``named_mic_arrays``.

        Args:
            key (str): Recording identifier in ``self.meta_data``.
            m_avail (int): Number of physical channels present in the recording.
            rng (random.Random | Any, optional): PRNG supporting ``choice``/``randrange``.

        Returns:
            tuple[list[int], str | None]: Single-element local channel list and optional
                selected sub-array name.
        """
        if self.named_mic_arrays is not None:
            if self.split != "train" and key in self._eval_mic_assignments:
                sub_mics, arr_name = self._eval_mic_assignments[key]
            else:
                sub_mics, arr_name = self._sample_mic_selection(key, m_avail, rng=rng)
            chosen_ch = int(rng.choice(sub_mics))
            return [chosen_ch], arr_name
        return [int(rng.randrange(m_avail))], None

    def _get_test_single_channel_selections(
        self,
        key: str,
        m_avail: int,
    ) -> list[tuple[list[int], str | None]]:
        """Resolves exhaustive single-channel test streams respecting ``named_mic_arrays``.

        Args:
            key (str): Recording identifier in ``self.meta_data``.
            m_avail (int): Number of physical channels present in the recording.

        Returns:
            list[tuple[list[int], str | None]]: Ordered single-channel selections for
                exhaustive test expansion.
        """
        if self.named_mic_arrays is not None:
            if key in self._eval_mic_assignments:
                sub_mics, arr_name = self._eval_mic_assignments[key]
            else:
                rng = self._make_recording_rng(self.seed, self.split, key)
                sub_mics, arr_name = self._sample_mic_selection(key, m_avail, rng=rng)
            return [([int(ch)], arr_name) for ch in sub_mics]
        return [([int(ch)], None) for ch in range(m_avail)]

    def _resolve_effective_array_and_mic_ids(
        self,
        key: str,
        m_avail: int,
        local_mic_indices: list[int],
        chosen_array_name: str | None,
    ) -> tuple[list[int], str | None]:
        """Resolves physical channel IDs and canonical ``microphone_array`` label.

        Args:
            key (str): Recording key in ``self.meta_data``.
            m_avail (int): Channel count of the underlying precomputed audio.
            local_mic_indices (list[int]): Local slice indices applied to the tensor.
            chosen_array_name (str | None): Explicit sub-array name if sampled from
                ``named_mic_arrays``.

        Returns:
            tuple[list[int], str | None]: ``(reported_mic_ids, effective_array_name)``.
        """
        base_meta = self.meta_data.get(key, {})
        base_sp = base_meta.get("scenario_params", {}) if isinstance(base_meta, dict) else {}
        orig_arr = base_sp.get("microphone_array") if isinstance(base_sp, dict) else None

        if (
            isinstance(orig_arr, str)
            and orig_arr in MICROPHONE_CHANNEL_MAPPING
            and len(MICROPHONE_CHANNEL_MAPPING[orig_arr]) == m_avail
        ):
            base_phys = MICROPHONE_CHANNEL_MAPPING[orig_arr]
            phys_mic_ids = [int(base_phys[i]) for i in local_mic_indices]
            eff_name = (
                chosen_array_name
                if chosen_array_name is not None
                else resolve_brudex_array_name(phys_mic_ids)
            )
            return phys_mic_ids, eff_name

        eff_name = (
            chosen_array_name
            if chosen_array_name is not None
            else (str(orig_arr) if orig_arr is not None else None)
        )
        return list(local_mic_indices), eff_name

    @staticmethod
    def _make_recording_rng(seed: int, split: str, key: str) -> random.Random:
        """Builds a reproducible PRNG seeded deterministically by split and recording key.

        Args:
            seed (int): Base dataset seed.
            split (str): Dataset split identifier.
            key (str): Recording key.

        Returns:
            random.Random: Seeded random generator independent of global PRNG state.
        """
        digest = hashlib.sha256(f"{seed}:{split}:{key}".encode("utf-8")).digest()
        return random.Random(int.from_bytes(digest[:8], "big"))

    def _sample_mic_subset(
        self, m_avail: int, rng: random.Random | Any = random
    ) -> list[int]:
        """Samples an ordered subset of microphone indices according to ``mic_count_probs``.

        Args:
            m_avail (int): Number of physical channels available in the recording.
            rng (random.Random | Any, optional): PRNG instance supporting
                ``choices`` and ``sample``. Defaults to ``random``.

        Returns:
            list[int]: Ascending sorted list of selected channel indices.
        """
        if self.mic_count_probs is None:
            return list(range(m_avail))

        eligible = [(m, p) for m, p in self.mic_count_probs.items() if m <= m_avail and p > 0.0]
        if not eligible:
            m_target = m_avail
        else:
            counts = [item[0] for item in eligible]
            weights = [item[1] for item in eligible]
            m_target = int(rng.choices(counts, weights=weights, k=1)[0])

        if m_target >= m_avail:
            return list(range(m_avail))
        return sorted(rng.sample(range(m_avail), m_target))

    @staticmethod
    def _slice_mic_pos(
        mic_pos: Any, mic_indices: list[int], total_mics: int
    ) -> Any:
        """Slices stored array microphone coordinates to match subsampled channel indices.

        Prioritizes ``(3, total_mics)`` when ``total_mics == 3`` so 3-channel arrays
        remain unambiguous under channel-last coordinate storage.

        Args:
            mic_pos (Any): Coordinates tensor, array, or nested list.
            mic_indices (list[int]): Selected microphone indices.
            total_mics (int): Original microphone count prior to subsampling.

        Returns:
            Any: Coordinate structure sliced along its microphone axis.
        """
        if isinstance(mic_pos, (np.ndarray, torch.Tensor)):
            if mic_pos.ndim == 2 and mic_pos.shape[0] == 3 and mic_pos.shape[1] == total_mics:
                return mic_pos[:, mic_indices]
            if mic_pos.ndim == 2 and mic_pos.shape[0] == total_mics and mic_pos.shape[1] == 3 and total_mics != 3:
                return mic_pos[mic_indices, :]
            if mic_pos.ndim == 2 and mic_pos.shape[1] == total_mics:
                return mic_pos[:, mic_indices]
            if mic_pos.ndim == 2 and mic_pos.shape[0] == total_mics:
                return mic_pos[mic_indices, :]
        elif isinstance(mic_pos, list) and mic_pos:
            if (
                isinstance(mic_pos[0], list)
                and len(mic_pos) == 3
                and len(mic_pos[0]) == total_mics
            ):
                return [[row[i] for i in mic_indices] for row in mic_pos]
            if len(mic_pos) == total_mics:
                return [mic_pos[i] for i in mic_indices]
        return mic_pos

    @staticmethod
    def _to_channel_first_mic_pos(
        mic_pos: Any, num_mics: int
    ) -> torch.Tensor | None:
        """Converts coordinate metadata into a ``torch.float32`` tensor of shape ``(M, 3)``.

        Args:
            mic_pos (Any): Coordinates stored as ``(3, M)`` or ``(M, 3)`` array, tensor,
                or nested list.
            num_mics (int): Number of microphone channels ``M`` in the output item.

        Returns:
            torch.Tensor | None: Tensor of shape ``(num_mics, 3)`` or ``None`` if
                unavailable or malformed.
        """
        if mic_pos is None or num_mics < 1:
            return None
        t = torch.as_tensor(mic_pos, dtype=torch.float32)
        if t.ndim != 2:
            return None
        if t.shape == (3, num_mics):
            return t.transpose(0, 1).contiguous()
        if t.shape == (num_mics, 3):
            return t.contiguous()
        return None

    def _init_mmaps(self) -> None:
        """Initializes memory-mapped audio and SAD arrays and single-speaker lookup tables."""
        audio_files = sorted(self.data_dir.glob("*_audio.npy"))
        if not audio_files:
            log.warning(f"No *_audio.npy files found in {self.data_dir}")

        for audio_path in audio_files:
            key = audio_path.name.replace("_audio.npy", "")
            if self.allowed_keys is not None and key not in self.allowed_keys:
                continue
            sad_path = self.data_dir / f"{key}_sad.npy"
            meta_path = self.data_dir / f"{key}_meta.pt"

            if sad_path.exists() and meta_path.exists():
                audio_mmap = np.load(audio_path, mmap_mode="r")
                sad_mmap = np.load(sad_path, mmap_mode="r")
                m_avail = int(audio_mmap.shape[0])
                meta = torch.load(meta_path, weights_only=False)

                scenario_params = dict(meta.get("scenario_params", {}))
                if scenario_params.get("mic_pos") is None:
                    if meta.get("mic_pos") is not None:
                        scenario_params["mic_pos"] = meta["mic_pos"]
                    elif "meeting_id" in meta and "array_id" in meta:
                        scenario_params["mic_pos"] = get_ami_array_mic_pos(
                            str(meta["meeting_id"]),
                            str(meta["array_id"]),
                            channel_indices=meta.get("channel_indices"),
                            num_mics=m_avail,
                        )
                    elif (
                        isinstance(scenario_params.get("microphone_array"), str)
                        and scenario_params["microphone_array"]
                        in MICROPHONE_CHANNEL_MAPPING
                    ):
                        brudex_coords = get_brudex_mic_pos(
                            scenario_params["microphone_array"]
                        )
                        if brudex_coords.shape[1] == m_avail:
                            scenario_params["mic_pos"] = brudex_coords
                if scenario_params:
                    meta["scenario_params"] = scenario_params

                self.mmap_audio[key] = audio_mmap
                self.mmap_sad[key] = sad_mmap
                self.meta_data[key] = meta
                self.meeting_lengths[key] = int(audio_mmap.shape[1])
                self.recording_num_mics[key] = m_avail
                self.valid_keys.append(key)
            else:
                log.warning(f"Missing precomputed sad/meta data for {key}")

        self.recording_weights = [
            float(max(1, self.meeting_lengths[k] - self.chunk_samples + 1))
            for k in self.valid_keys
        ]

        # Load (or build on-demand) single-speaker index if augmentation is enabled
        if (
            self.augmentation
            and self.augmentation.get("enabled", False)
            and self.split == "train"
        ):
            idx_filename = get_single_speaker_index_filename(
                self.fs,
                self.chunk_samples,
                self.hop_samples,
                subset_tag=self.index_subset_tag,
            )
            idx_path = self.data_dir.parent / idx_filename
            if idx_path.exists():
                self.single_speaker_index = np.load(idx_path).tolist()
            else:
                log.info(
                    f"Single-speaker index '{idx_filename}' not found; scanning "
                    "precomputed *_sad.npy files for current chunk/hop settings..."
                )
                built_chunks: list[str] = []
                for key in self.valid_keys:
                    sad_mmap = self.mmap_sad[key]
                    starts = extract_single_speaker_chunk_starts(
                        sad_mmap, self.chunk_samples, self.hop_samples
                    )
                    built_chunks.extend(f"{key}_{start_idx}" for start_idx in starts)
                self.single_speaker_index = built_chunks
                if (
                    self.allowed_keys is None or self.index_subset_tag is not None
                ) and built_chunks:
                    save_single_speaker_index(idx_path, built_chunks)
                    log.info(
                        f"Saved {len(built_chunks)} single-speaker chunks to {idx_path}"
                    )

            self.single_speaker_dict: dict[str, dict[int, list[int]]] = {}
            for item in self.single_speaker_index:
                parts = item.rsplit("_", 1)
                if len(parts) != 2:
                    continue
                key, s_idx = parts
                start_idx = int(s_idx)
                end_idx = start_idx + self.chunk_samples

                if key in self.mmap_sad and end_idx <= self.mmap_sad[key].shape[-1]:
                    sad_chunk = self.mmap_sad[key][:, start_idx:end_idx]
                    active_speaker = int(np.argmax(sad_chunk.sum(axis=1)))

                    if key not in self.single_speaker_dict:
                        self.single_speaker_dict[key] = {}
                    if active_speaker not in self.single_speaker_dict[key]:
                        self.single_speaker_dict[key][active_speaker] = []

                    self.single_speaker_dict[key][active_speaker].append(start_idx)

    def _compute_default_train_items_per_epoch(self) -> int:
        """Computes 100% unique corpus duration per epoch in training chunks.

        Multi-array recordings sharing a ``meeting_id`` in metadata are grouped
        so an epoch equals one full pass over unique session audio rather than
        multiplying epoch size by the number of simultaneous arrays.

        Returns:
            int: Computed virtual epoch length (at least ``1``).
        """
        if not self.valid_keys:
            return 1
        grouped_lengths: dict[str, int] = {}
        for key in self.valid_keys:
            meta = self.meta_data.get(key, {})
            group_id = str(meta.get("meeting_id", key))
            grouped_lengths[group_id] = max(
                grouped_lengths.get(group_id, 0), self.meeting_lengths[key]
            )
        total_chunks = sum(
            max(1, length // self.chunk_samples)
            for length in grouped_lengths.values()
        )
        return max(1, total_chunks)

    def _build_deterministic_grid(self) -> None:
        """Builds the ordered sliding-window chunk grid for validation and test splits."""
        self.grid = []
        self._grid_mic_override = []
        self._grid_array_name_override = []
        self._grid_rec_id_override = []
        self._eval_recording_mic_indices = {}
        self._eval_mic_assignments = self._build_eval_mic_assignments()
        if self.split != "train":
            min_valid_samples = (
                int(self.transform.hop_length) if self.transform is not None else 1
            )
            for key in self.valid_keys:
                length = self.meeting_lengths[key]
                m_avail = self.recording_num_mics[key]
                starts: list[int] = []
                start_idx = 0
                while start_idx + self.chunk_samples <= length:
                    starts.append(start_idx)
                    start_idx += self.hop_samples
                covered_end = (starts[-1] + self.chunk_samples) if starts else 0
                if (length - covered_end) >= min_valid_samples and start_idx < length:
                    starts.append(start_idx)
                num_chunks = len(starts)

                if self.single_channel_expansion:
                    if self.split == "val":
                        rng = self._make_recording_rng(self.seed, self.split, key)
                        mic_list, arr_name = self._sample_single_channel_selection(
                            key, m_avail, rng=rng
                        )
                        self._eval_recording_mic_indices[key] = mic_list
                        rep_ids, _ = self._resolve_effective_array_and_mic_ids(
                            key, m_avail, mic_list, arr_name
                        )
                        ch_tag = rep_ids[0] if rep_ids else mic_list[0]
                        rec_id = f"{key}_ch{ch_tag}"
                        for chunk_pos, s_idx in enumerate(starts):
                            is_last_chunk = chunk_pos == (num_chunks - 1)
                            self.grid.append((key, s_idx, is_last_chunk))
                            self._grid_mic_override.append(mic_list)
                            self._grid_array_name_override.append(arr_name)
                            self._grid_rec_id_override.append(rec_id)
                    else:
                        for mic_list, arr_name in self._get_test_single_channel_selections(
                            key, m_avail
                        ):
                            rep_ids, _ = self._resolve_effective_array_and_mic_ids(
                                key, m_avail, mic_list, arr_name
                            )
                            ch_tag = rep_ids[0] if rep_ids else mic_list[0]
                            rec_id = f"{key}_ch{ch_tag}"
                            for chunk_pos, s_idx in enumerate(starts):
                                is_last_chunk = chunk_pos == (num_chunks - 1)
                                self.grid.append((key, s_idx, is_last_chunk))
                                self._grid_mic_override.append(mic_list)
                                self._grid_array_name_override.append(arr_name)
                                self._grid_rec_id_override.append(rec_id)
                else:
                    if key in self._eval_mic_assignments:
                        mic_list, arr_name = self._eval_mic_assignments[key]
                        mic_list = list(mic_list)
                    elif self.named_mic_arrays is not None or self.mic_count_probs is not None:
                        rng = self._make_recording_rng(self.seed, self.split, key)
                        mic_list, arr_name = self._sample_mic_selection(
                            key, m_avail, rng=rng
                        )
                    else:
                        mic_list, arr_name = list(range(m_avail)), None
                    self._eval_recording_mic_indices[key] = mic_list
                    for chunk_pos, s_idx in enumerate(starts):
                        is_last_chunk = chunk_pos == (num_chunks - 1)
                        self.grid.append((key, s_idx, is_last_chunk))
                        self._grid_mic_override.append(mic_list)
                        self._grid_array_name_override.append(arr_name)
                        self._grid_rec_id_override.append(key)

    def __len__(self) -> int:
        """Returns the number of chunks in the dataset epoch or evaluation grid.

        Returns:
            int: Dataset length.
        """
        if self.split == "train":
            return self.train_items_per_epoch
        return len(self.grid)

    def _get_random_single_speaker_chunk(
        self,
        key: str,
        speaker_id: int,
        mic_indices: list[int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Samples a random single-speaker audio and SAD slice for a given recording and speaker.

        Args:
            key (str): Recording identifier (`"{meeting_id}_{array_id}"`).
            speaker_id (int): Speaker index within the recording's SAD matrix.
            mic_indices (list[int] | None, optional): Subset of channel indices to copy
                after slicing the temporal window. Defaults to ``None`` (all channels).

        Returns:
            tuple[np.ndarray | None, np.ndarray | None]: Tuple of `(audio_chunk, sad_row)`.
        """
        if not hasattr(self, "single_speaker_dict") or not self.single_speaker_dict:
            return None, None

        start_idx = random.choice(self.single_speaker_dict[key][speaker_id])
        end_idx = start_idx + self.chunk_samples

        # Slice temporal window first before indexing channels to avoid full-mmap reads on long files
        audio_window = self.mmap_audio[key][:, start_idx:end_idx]
        m_avail = self.recording_num_mics.get(key, int(audio_window.shape[0]))
        if mic_indices is not None and len(mic_indices) != m_avail:
            audio_chunk = audio_window[mic_indices, :].copy()
        else:
            audio_chunk = audio_window.copy()
        sad_chunk = self.mmap_sad[key][:, start_idx:end_idx].copy()

        return audio_chunk, sad_chunk[speaker_id, :]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Retrieves a waveform chunk and its associated frame-level and sample-level metadata.

        Args:
            idx (int): Dataset item index.

        Returns:
            dict[str, Any]: Dictionary with `"input"` (`torch.Tensor` of shape `(M, T_samples)`)
                and `"meta"` containing ground-truth labels and sliding-window coordinates.
        """
        apply_aug = False
        if (
            self.split == "train"
            and bool(self.augmentation.get("enabled", False))
            and hasattr(self, "single_speaker_dict")
            and len(self.single_speaker_dict) > 0
        ):
            if self._use_additive_aug_partition:
                apply_aug = idx >= self.base_train_items_per_epoch
            else:
                prob_aug = float(self.augmentation.get("prob_augmentation", 0.5))
                apply_aug = random.random() < prob_aug

        # Augmentation logic (length-weighted across meetings having sufficient speakers)
        if apply_aug:
            probs = [
                self.augmentation.get("prob_1spk", 0.25),
                self.augmentation.get("prob_2spk", 0.25),
                self.augmentation.get("prob_3spk", 0.25),
                self.augmentation.get("prob_4spk", 0.25),
            ]
            num_speakers = random.choices([1, 2, 3, 4], weights=probs, k=1)[0]

            valid_keys = [
                k
                for k, spk_dict in self.single_speaker_dict.items()
                if len(spk_dict) >= num_speakers
            ]
            if not valid_keys:
                valid_keys = [
                    k for k, spk_dict in self.single_speaker_dict.items() if len(spk_dict) > 0
                ]
                if valid_keys:
                    aug_weights = [
                        float(max(1, self.meeting_lengths.get(k, 1))) for k in valid_keys
                    ]
                    key = random.choices(valid_keys, weights=aug_weights, k=1)[0]
                    num_speakers = min(num_speakers, len(self.single_speaker_dict[key]))
                else:
                    apply_aug = False
            else:
                aug_weights = [
                    float(max(1, self.meeting_lengths.get(k, 1))) for k in valid_keys
                ]
                key = random.choices(valid_keys, weights=aug_weights, k=1)[0]

        chosen_array_name: str | None = None
        if apply_aug:
            m_avail = self.recording_num_mics[key]
            if self.single_channel_expansion:
                mic_indices, chosen_array_name = self._sample_single_channel_selection(
                    key, m_avail, rng=random
                )
            elif self.named_mic_arrays is not None or self.mic_count_probs is not None:
                mic_indices, chosen_array_name = self._sample_mic_selection(
                    key, m_avail, rng=random
                )
            else:
                mic_indices = list(range(m_avail))

            speaker_ids = random.sample(
                list(self.single_speaker_dict[key].keys()), num_speakers
            )
            first_aud, first_act = self._get_random_single_speaker_chunk(
                key, speaker_ids[0], mic_indices=mic_indices
            )

            mixed_audio = np.zeros_like(first_aud, dtype=np.float32)
            mixed_sad = np.zeros(
                (4, self.chunk_samples), dtype=np.bool_
            )  # Max 4 speakers

            mixed_audio += first_aud
            mixed_sad[0, :] = first_act

            sir_min, sir_max = self.augmentation.get("relative_sir_range", [-10.0, 10.0])
            sir_std = self.augmentation.get("sir_std", 4.0)

            for i in range(1, num_speakers):
                aud, act = self._get_random_single_speaker_chunk(
                    key, speaker_ids[i], mic_indices=mic_indices
                )
                db_shift = random.gauss(0.0, sir_std)
                db_shift = max(sir_min, min(db_shift, sir_max))
                gain = 10.0 ** (db_shift / 20.0)
                mixed_audio += aud * gain
                mixed_sad[i, :] = act

            max_peak = np.max(np.abs(mixed_audio))
            if max_peak > 0.99:
                target_peak = random.uniform(0.5, 0.99)
                mixed_audio = mixed_audio * (target_peak / max_peak)

            audio_tensor = torch.from_numpy(mixed_audio).float()
            sad_tensor = torch.from_numpy(mixed_sad)
            start_idx = 0
            is_first_chunk = True
            is_last_chunk = True
            if self.single_channel_expansion:
                rep_ids_aug, _ = self._resolve_effective_array_and_mic_ids(
                    key, m_avail, mic_indices, chosen_array_name
                )
                ch_tag_aug = rep_ids_aug[0] if rep_ids_aug else mic_indices[0]
                recording_id = f"aug_{key}_ch{ch_tag_aug}_{idx}"
            else:
                recording_id = f"aug_{key}_{idx}"
            base_meta = self.meta_data[key].copy()
        else:
            if self.split == "train":
                key = random.choices(
                    self.valid_keys, weights=self.recording_weights, k=1
                )[0]
                m_avail = self.recording_num_mics[key]
                length = self.meeting_lengths[key]
                if length > self.chunk_samples:
                    start_idx = random.randint(0, length - self.chunk_samples)
                else:
                    start_idx = 0
                is_first_chunk = start_idx == 0
                is_last_chunk = (start_idx + self.chunk_samples) >= length

                if self.single_channel_expansion:
                    mic_indices, chosen_array_name = self._sample_single_channel_selection(
                        key, m_avail, rng=random
                    )
                    rep_ids_tr, _ = self._resolve_effective_array_and_mic_ids(
                        key, m_avail, mic_indices, chosen_array_name
                    )
                    ch_tag_tr = rep_ids_tr[0] if rep_ids_tr else mic_indices[0]
                    recording_id = f"{key}_ch{ch_tag_tr}"
                elif (
                    self.named_mic_arrays is not None
                    or self.mic_count_probs is not None
                ):
                    mic_indices, chosen_array_name = self._sample_mic_selection(
                        key, m_avail, rng=random
                    )
                    recording_id = key
                else:
                    mic_indices = list(range(m_avail))
                    recording_id = key
            else:
                key, start_idx, is_last_chunk = self.grid[idx]
                m_avail = self.recording_num_mics[key]
                mic_override = self._grid_mic_override[idx]
                mic_indices = (
                    list(mic_override)
                    if mic_override is not None
                    else list(range(m_avail))
                )
                chosen_array_name = self._grid_array_name_override[idx]
                recording_id = self._grid_rec_id_override[idx] or key
                is_first_chunk = start_idx == 0

            end_idx = min(start_idx + self.chunk_samples, self.meeting_lengths[key])
            # Slice temporal window first before indexing channels (safe for long AMI mmap files)
            audio_window = self.mmap_audio[key][:, start_idx:end_idx]
            if len(mic_indices) != m_avail or mic_indices != list(range(m_avail)):
                audio_chunk = audio_window[mic_indices, :].copy()
            else:
                audio_chunk = audio_window.copy()
            sad_chunk = self.mmap_sad[key][:, start_idx:end_idx].copy()

            audio_tensor = torch.from_numpy(audio_chunk).float()
            sad_tensor = torch.from_numpy(sad_chunk)
            base_meta = self.meta_data[key].copy()

        num_mics = len(mic_indices)
        reported_mic_ids, effective_array_name = (
            self._resolve_effective_array_and_mic_ids(
                key=key,
                m_avail=m_avail,
                local_mic_indices=mic_indices,
                chosen_array_name=chosen_array_name,
            )
        )
        scenario_params = dict(base_meta.get("scenario_params", {}))
        scenario_params["augmentation_applied"] = bool(apply_aug)
        scenario_params["num_mics"] = num_mics
        scenario_params["mic_indices"] = list(reported_mic_ids)
        if effective_array_name is not None:
            scenario_params["microphone_array"] = effective_array_name
        scenario_params["recording_id"] = recording_id
        if "mic_pos" in scenario_params and scenario_params["mic_pos"] is not None:
            if len(mic_indices) != m_avail or mic_indices != list(range(m_avail)):
                scenario_params["mic_pos"] = self._slice_mic_pos(
                    scenario_params["mic_pos"], mic_indices, m_avail
                )
        base_meta["scenario_params"] = scenario_params

        # Shift and crop the segments relative to the chunk timeframe
        actual_chunk_s = float(audio_tensor.shape[-1]) / float(self.fs)
        start_time = start_idx / self.fs
        end_time = start_time + actual_chunk_s

        if "segments" in base_meta:
            new_segments = []
            for seg in base_meta["segments"]:
                if seg.start < end_time and seg.end > start_time:
                    new_start = max(0.0, seg.start - start_time)
                    new_end = min(actual_chunk_s, seg.end - start_time)
                    new_segments.append(
                        Segment(
                            start=new_start,
                            end=new_end,
                            num_sources=seg.num_sources,
                            event_type=seg.event_type,
                        )
                    )
            base_meta["segments"] = new_segments

        # Generate downstream ground-truth labels mathematically from sample-level SAD
        sad_frames: torch.Tensor | None = None
        if self.transform is not None:
            if self.include_sad_tensors:
                sad_frames = self.transform.samples2frames_quantity(sad_tensor, dim=1)
                source_count = sad_frames.sum(dim=0)
            else:
                # samples2frames_quantity selects exact causal right-edge indices along time,
                # so summing across speakers before vs. after indexing is identical.
                source_count = self.transform.samples2frames_quantity(
                    sad_tensor.sum(dim=0), dim=0
                )
        else:
            source_count = sad_tensor.sum(dim=0)

        rev_cond_raw = scenario_params.get("reverb_condition")
        meta_updates: dict[str, Any] = {
            "scenario_id": f"{recording_id}_{start_time:.2f}",
            "recording_id": recording_id,
            "num_mics": num_mics,
            "mic_indices": list(reported_mic_ids),
            "microphone_array": effective_array_name,
            "reverb_condition": (
                str(rev_cond_raw) if rev_cond_raw is not None else None
            ),
            "start_time": start_time,
            "start_sample": int(start_idx),
            "hop_samples": int(self.hop_samples),
            "chunk_samples": int(audio_tensor.shape[-1]),
            "is_first_chunk": bool(is_first_chunk),
            "is_last_chunk": bool(is_last_chunk),
            "source_count": source_count,
        }
        if self.include_sad_tensors:
            meta_updates["sad_samples"] = sad_tensor
            meta_updates["sad_frames"] = sad_frames

        base_meta.update(meta_updates)

        mic_pos_tensor = self._to_channel_first_mic_pos(
            scenario_params.get("mic_pos"), num_mics
        )
        item_dict: dict[str, Any] = {"input": audio_tensor, "meta": base_meta}
        if mic_pos_tensor is not None:
            item_dict["mic_pos"] = mic_pos_tensor
        return item_dict
