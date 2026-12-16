import bisect
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
import torchaudio
from tqdm import tqdm

from muse_toolbox.data.databases.base_DBs import BaseSourceDB
from muse_toolbox.utils import compress_clean_silences, load_audio

log = logging.getLogger(__name__)


def _natural_sort_key(value: str) -> tuple[int, int | str]:
    """Builds a numeric-first sort key for LibriSpeech speaker/chapter/utterance IDs."""
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


class LibrispeechDatabase(BaseSourceDB):
    """Manages downloading and continuous stream indexing of the LibriSpeech corpus.

    Builds a lightweight per-split ``speaker_utterance_index.pt`` mapping every speaker
    strictly within that split to their naturally sorted ``(chapter, utterance)``
    ``.flac`` cumulative frame offsets, enabling uniform random-offset slicing and
    seamless cyclic wrap-around without discarding short chapters.
    """

    supports_continuous_speaker_stream: bool = True
    INDEX_FILENAME: str = "speaker_utterance_index.pt"
    INDEX_SCHEMA_VERSION: int = 1

    SPLIT_NAME_MAPPING: dict[str, str] = {
        "train": "train-clean-360",
        "val": "dev-clean",
        "test": "test-clean",
    }

    def __init__(
        self,
        root_dir: str | Path,
        signal_lengths: float,
        splits: list[str] | None = None,
    ) -> None:
        """Initializes the LibrispeechDatabase.

        Args:
            root_dir (str | Path): Path to the databases root directory.
            signal_lengths (float): Nominal scenario signal length in seconds.
            splits (list[str] | None): Specific LibriSpeech splits to manage.
                Defaults to ``["train-clean-360", "dev-clean", "test-clean"]``.
        """
        super().__init__(
            root_dir=Path(root_dir) / "librispeech", signal_lengths=signal_lengths
        )

        if splits is not None:
            self.splits_to_use = list(splits)
        else:
            self.splits_to_use = ["train-clean-360", "dev-clean", "test-clean"]

        self._loaded_indices: dict[str, dict[str, Any]] = {}
        log.info(f"LibrispeechDatabase initialized to use splits: {self.splits_to_use}")

    def download(self) -> None:
        """Downloads the required LibriSpeech splits if they do not exist."""
        log.info("Checking for LibriSpeech data...")
        for split in self.splits_to_use:
            if not (self.root_dir / split).exists():
                url = split
                if not url:
                    log.warning(f"Unknown LibriSpeech split '{split}'. Cannot download.")
                    continue

                log.info(f"Split '{split}' not found. Downloading...")
                self.root_dir.parent.mkdir(parents=True, exist_ok=True)
                torchaudio.datasets.LIBRISPEECH(
                    root=self.root_dir.parent, url=url, download=True
                )
                log.info(f"'{split}' download complete.")
        log.info("LibriSpeech data is ready.")

    def prepare_data(self) -> None:
        """Ensures splits are present and builds portable speaker stream indices."""
        self.download()

        log.info("Checking/Creating LibriSpeech speaker utterance indices...")
        for split in self.splits_to_use:
            split_path = self.root_dir / split
            if not split_path.exists():
                log.warning(
                    f"LibriSpeech split '{split}' not found at {split_path}. "
                    "Skipping index creation."
                )
                continue
            self._create_speaker_index_cache(split_path)

    def _create_speaker_index_cache(self, split_path: Path) -> dict[str, Any]:
        """Scans a LibriSpeech split and atomically caches cumulative speaker offsets.

        Args:
            split_path (Path): Path to the internal split folder (e.g., ``dev-clean``).

        Returns:
            dict[str, Any]: Loaded or newly created speaker index dictionary.
        """
        cache_file = split_path / self.INDEX_FILENAME
        if cache_file.exists():
            try:
                existing = torch.load(cache_file, weights_only=False)
                if (
                    isinstance(existing, dict)
                    and existing.get("schema_version") == self.INDEX_SCHEMA_VERSION
                    and isinstance(existing.get("speakers"), dict)
                    and len(existing["speakers"]) > 0
                ):
                    log.info(
                        f"Speaker utterance index already exists for {split_path.name} "
                        f"({len(existing['speakers'])} speakers)."
                    )
                    return existing
            except Exception as exc:
                log.warning(
                    f"Existing speaker index {cache_file} unreadable ({exc}); rebuilding."
                )

        log.info(f"Creating portable speaker utterance index for {split_path.name}...")
        speakers_index: dict[str, dict[str, Any]] = {}
        speaker_dirs = sorted(
            (p for p in split_path.iterdir() if p.is_dir()),
            key=lambda p: _natural_sort_key(p.name),
        )

        for speaker_path in tqdm(speaker_dirs, desc=f"Indexing {split_path.name}"):
            chapter_dirs = sorted(
                (p for p in speaker_path.iterdir() if p.is_dir()),
                key=lambda p: _natural_sort_key(p.name),
            )
            rel_paths: list[str] = []
            num_frames: list[int] = []
            cum_end_frames: list[int] = []
            sample_rate: int | None = None
            running_total = 0

            for chapter_path in chapter_dirs:
                utt_files = sorted(
                    chapter_path.glob("*.flac"),
                    key=lambda f: _natural_sort_key(f.stem.split("-")[-1]),
                )
                for file_path in utt_files:
                    info = sf.info(str(file_path))
                    n_frames = int(info.frames)
                    sr = int(info.samplerate)
                    if n_frames <= 0:
                        continue
                    if sample_rate is None:
                        sample_rate = sr
                    rel_paths.append(file_path.relative_to(split_path).as_posix())
                    num_frames.append(n_frames)
                    running_total += n_frames
                    cum_end_frames.append(running_total)

            if running_total > 0 and sample_rate is not None:
                speakers_index[speaker_path.name] = {
                    "rel_paths": rel_paths,
                    "num_frames": num_frames,
                    "cum_end_frames": cum_end_frames,
                    "total_frames": running_total,
                    "sample_rate": sample_rate,
                }

        payload: dict[str, Any] = {
            "schema_version": self.INDEX_SCHEMA_VERSION,
            "split": split_path.name,
            "speakers": speakers_index,
        }

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=split_path,
                prefix=f".{self.INDEX_FILENAME}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fp:
                tmp_path = Path(tmp_fp.name)
                torch.save(payload, tmp_fp)
                tmp_fp.flush()
                os.fsync(tmp_fp.fileno())
            os.replace(tmp_path, cache_file)
        except Exception:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        log.info(
            f"Saved speaker utterance index for {split_path.name}: "
            f"{len(speakers_index)} speakers -> {cache_file}"
        )
        return payload

    def _resolve_split_path(self, split: str) -> Path:
        """Resolves a generic split ('train'/'val'/'test') strictly to its disk path."""
        internal_split_name = self.SPLIT_NAME_MAPPING.get(split)
        if not internal_split_name:
            raise ValueError(
                f"Split '{split}' is not a valid generic split for LibriSpeech. "
                f"Use one of {list(self.SPLIT_NAME_MAPPING.keys())}."
            )
        return self.root_dir / internal_split_name

    def _get_split_index(self, split: str) -> tuple[Path, dict[str, Any]]:
        """Loads and memoizes the per-split speaker utterance index."""
        split_path = self._resolve_split_path(split)
        if split in self._loaded_indices:
            return split_path, self._loaded_indices[split]

        cache_file = split_path / self.INDEX_FILENAME
        if cache_file.exists():
            payload = torch.load(cache_file, weights_only=False)
            if (
                isinstance(payload, dict)
                and payload.get("schema_version") == self.INDEX_SCHEMA_VERSION
                and isinstance(payload.get("speakers"), dict)
            ):
                self._loaded_indices[split] = payload
                return split_path, payload

        if not split_path.exists():
            raise FileNotFoundError(
                f"LibriSpeech split directory not found at {split_path}. Run prepare_data first."
            )

        payload = self._create_speaker_index_cache(split_path)
        self._loaded_indices[split] = payload
        return split_path, payload

    def get_speaker_stream_lengths(self, split: str) -> dict[str, int]:
        """Returns total native audio frames per speaker strictly within ``split``.

        Args:
            split (str): Generic split name (``'train'``, ``'val'``, ``'test'``).

        Returns:
            dict[str, int]: Mapping ``{speaker_id: total_frames}`` containing 100% of
                speakers present in ``split``.
        """
        _, payload = self._get_split_index(split)
        speakers = payload["speakers"]
        return {
            spk_id: int(entry["total_frames"])
            for spk_id, entry in speakers.items()
            if int(entry["total_frames"]) > 0
        }

    def get_speaker_clips(self, split: str) -> dict[str, list[list[Path]]]:
        """Returns speaker utterance path lists strictly within ``split``.

        Preserved for compatibility with generic callers expecting clip lists while
        retaining 100% of speakers without chapter-duration discarding.

        Args:
            split (str): Generic split name (``'train'``, ``'val'``, ``'test'``).

        Returns:
            dict[str, list[list[Path]]]: Mapping ``{speaker_id: [[utt_paths...]]}``.
        """
        split_path, payload = self._get_split_index(split)
        speakers = payload["speakers"]
        return {
            spk_id: [[split_path / rel_p for rel_p in entry["rel_paths"]]]
            for spk_id, entry in speakers.items()
            if entry["rel_paths"]
        }

    @staticmethod
    def _append_with_crossfade(
        collected: list[torch.Tensor],
        chunk: torch.Tensor,
        cf_samples: int,
    ) -> int:
        """Appends a 1D chunk, blending ``cf_samples`` with a half-Hann crossfade."""
        if not collected or cf_samples <= 1:
            collected.append(chunk)
            return int(chunk.shape[0])

        prev = collected[-1]
        cf = min(cf_samples, int(prev.shape[0]) // 2, int(chunk.shape[0]) // 2)
        if cf <= 1:
            collected.append(chunk)
            return int(chunk.shape[0])

        theta = torch.linspace(0.0, math.pi, cf, dtype=torch.float32)
        fade_in = 0.5 * (1.0 - torch.cos(theta))
        fade_out = 1.0 - fade_in
        blended = prev[-cf:] * fade_out + chunk[:cf] * fade_in
        collected[-1] = torch.cat([prev[:-cf], blended], dim=0)
        tail = chunk[cf:]
        if int(tail.shape[0]) > 0:
            collected.append(tail)
        return int(tail.shape[0])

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

        Decodes only the ``.flac`` utterances overlapping ``[start_frame, start_frame +
        required_native)`` across chapters, wrapping seamlessly to frame ``0`` of the
        same speaker with a half-Hann crossfade only when the required duration exceeds
        the remaining stream length.

        Args:
            split (str): Generic split name (``'train'``, ``'val'``, ``'test'``).
            speaker_id (str): LibriSpeech speaker ID within ``split``.
            start_frame (int): Starting frame index in the speaker's native stream.
            required_samples (int): Number of samples needed at ``target_fs``.
            target_fs (int): Target sampling frequency in Hz.
            remove_silence (bool, optional): Compress internal dead-air silences via
                collar-protected VAD and half-Hann crossfading before concatenation.
                Defaults to ``False``.
            vad_thr_db (float, optional): Threshold in dB when ``remove_silence=True``.
                Defaults to ``-30.0``.
            bridge_gaps_s (float, optional): Legacy compatibility argument retained for
                base interface parity. Defaults to ``0.25``.
            wrap_crossfade_ms (float, optional): Half-Hann crossfade duration in ms at
                wrap-around seams. Defaults to ``10.0``.
            clean_speech_collar_s (float, optional): Protective pre/post speech collar
                duration in seconds when ``remove_silence=True``. Defaults to ``0.05``.
            clean_speech_crossfade_s (float, optional): Half-Hann crossfade duration in
                seconds inside collars and across utterances when ``remove_silence=True``.
                Defaults to ``0.01``.

        Returns:
            torch.Tensor: 1D float32 speech tensor of length ``required_samples``.

        Raises:
            KeyError: If ``speaker_id`` does not exist in ``split``.
        """
        _ = bridge_gaps_s
        if required_samples <= 0:
            return torch.zeros(0, dtype=torch.float32)

        split_path, payload = self._get_split_index(split)
        speakers = payload["speakers"]
        if speaker_id not in speakers:
            raise KeyError(
                f"Speaker '{speaker_id}' not found in LibriSpeech split '{split}'."
            )

        entry = speakers[speaker_id]
        rel_paths: list[str] = entry["rel_paths"]
        cum_end_frames: list[int] = entry["cum_end_frames"]
        total_frames = int(entry["total_frames"])
        native_sr = int(entry["sample_rate"])
        if total_frames <= 0 or not rel_paths:
            return torch.zeros(required_samples, dtype=torch.float32)

        cursor = int(start_frame) % total_frames
        required_native = int(
            math.ceil(required_samples * float(native_sr) / float(target_fs))
        ) + (64 if native_sr != target_fs else 0)
        wrap_cf_samples = int(round((wrap_crossfade_ms / 1000.0) * native_sr))
        silence_cf_samples = max(
            0, int(round(float(clean_speech_crossfade_s) * native_sr))
        )

        utt_idx = bisect.bisect_right(cum_end_frames, cursor)
        if utt_idx >= len(rel_paths):
            utt_idx = 0
            intra_offset = 0
        else:
            prev_end = cum_end_frames[utt_idx - 1] if utt_idx > 0 else 0
            intra_offset = cursor - prev_end

        collected: list[torch.Tensor] = []
        collected_frames = 0
        pending_wrap_cf = False
        effective_total = max(1, int(total_frames * (0.65 if remove_silence else 1.0)))
        max_utterance_reads = len(rel_paths) * max(
            4, (required_native // effective_total) + 4
        )
        reads = 0

        while collected_frames < required_native and reads < max_utterance_reads:
            reads += 1
            audio_tensor, file_sr = load_audio(split_path / rel_paths[utt_idx])
            if int(file_sr) != native_sr:
                audio_tensor = torchaudio.functional.resample(
                    audio_tensor, orig_freq=int(file_sr), new_freq=native_sr
                )
            wav_1d = audio_tensor.mean(dim=0).to(dtype=torch.float32)

            full_ref_peak: torch.Tensor | None = None
            if intra_offset > 0:
                if remove_silence and int(wav_1d.numel()) > 0:
                    hp_full = torchaudio.functional.highpass_biquad(
                        wav_1d.unsqueeze(0), native_sr, 80.0
                    ).squeeze(0)
                    full_ref_peak = torch.quantile(torch.abs(hp_full), 0.999)
                wav_1d = wav_1d[intra_offset:]
                intra_offset = 0

            if remove_silence and int(wav_1d.numel()) > 0:
                wav_1d = compress_clean_silences(
                    wav_1d,
                    fs=float(native_sr),
                    thr_db=vad_thr_db,
                    collar_s=clean_speech_collar_s,
                    crossfade_s=clean_speech_crossfade_s,
                    cutoff_freq=80.0,
                    ref_peak=full_ref_peak,
                )

            if int(wav_1d.numel()) > 0:
                if pending_wrap_cf:
                    collected_frames += self._append_with_crossfade(
                        collected, wav_1d, wrap_cf_samples
                    )
                    pending_wrap_cf = False
                elif remove_silence and len(collected) > 0:
                    collected_frames += self._append_with_crossfade(
                        collected, wav_1d, silence_cf_samples
                    )
                else:
                    collected.append(wav_1d)
                    collected_frames += int(wav_1d.shape[0])

            utt_idx += 1
            if utt_idx >= len(rel_paths):
                utt_idx = 0
                pending_wrap_cf = len(collected) > 0

        if not collected:
            return torch.zeros(required_samples, dtype=torch.float32)

        stream = torch.cat(collected, dim=0) if len(collected) > 1 else collected[0]
        if native_sr != target_fs:
            stream = torchaudio.functional.resample(
                stream.unsqueeze(0), orig_freq=native_sr, new_freq=int(target_fs)
            ).squeeze(0)

        if int(stream.shape[0]) < required_samples:
            pad_len = required_samples - int(stream.shape[0])
            stream = torch.nn.functional.pad(stream, (0, pad_len))

        return stream[:required_samples].contiguous()
