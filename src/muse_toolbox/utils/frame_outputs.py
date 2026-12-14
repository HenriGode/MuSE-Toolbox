"""Utilities for buffering, saving, loading, and verifying stitched frame-level outputs.

Stores continuous per-recording unnormalized class logits (default ``float16``) alongside
aligned ground-truth source counts (``int16``) and CSR-style recording boundary offsets
in a single compact ``.npz`` archive per dataset split (e.g.,
``val/predictions/val_frame_outputs.npz`` and ``test/predictions/test_frame_outputs.npz``).

Storing unnormalized logits rather than post-softmax probabilities or hard ``argmax``
counts preserves full dynamic range without ``float16`` tail underflow while allowing
instant recovery of:
  1. Hard discrete source-count estimates via ``logits.argmax(axis=-1)``.
  2. Calibrated or uncalibrated posterior probabilities via ``softmax(logits / T)``.
  3. Exact frame-level cross-entropy loss, threshold-free ``AveragePrecision``,
     ``ConfusionMatrix``, ``TolerantEventF1``, and post-processing decoders on CPU.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

log = logging.getLogger(__name__)

_FP16_SAFE_LIMIT: float = 65000.0


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Computes numerically stable row-wise softmax in ``float32``.

    Args:
        logits (np.ndarray): Unnormalized logit array of shape ``(..., C)``.
        temperature (float, optional): Positive softmax temperature ``T``.
            Defaults to ``1.0``.

    Returns:
        np.ndarray: Float32 probability array of shape ``(..., C)`` summing to ``1.0``.

    Raises:
        ValueError: If ``temperature <= 0``.
    """
    if temperature <= 0.0:
        raise ValueError(f"Softmax temperature must be > 0, got {temperature}.")
    scaled = logits.astype(np.float32, copy=False)
    if temperature != 1.0:
        scaled = scaled / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def _extract_item_num_mics(meta: dict[str, Any], idx: int) -> int:
    """Extracts integer ``num_mics`` for batch item ``idx``, or ``-1`` if unavailable.

    Args:
        meta (dict[str, Any]): Batch metadata dictionary.
        idx (int): Item index within the batch.

    Returns:
        int: Active microphone count for item ``idx``, or ``-1`` when unknown.
    """
    if not isinstance(meta, dict):
        return -1
    val: Any = None
    top_mics = meta.get("num_mics")
    if isinstance(top_mics, list) and idx < len(top_mics):
        val = top_mics[idx]
    elif isinstance(top_mics, torch.Tensor) and idx < top_mics.numel():
        val = int(top_mics.reshape(-1)[idx].item())
    else:
        sp_list = meta.get("scenario_params")
        if (
            isinstance(sp_list, list)
            and idx < len(sp_list)
            and isinstance(sp_list[idx], dict)
        ):
            val = sp_list[idx].get("num_mics")
    if val is None:
        return -1
    try:
        return int(val)
    except (TypeError, ValueError):
        return -1


def _extract_item_reverb_condition(meta: dict[str, Any], idx: int) -> str:
    """Extracts string ``reverb_condition`` for batch item ``idx``, or ``""`` if absent.

    Args:
        meta (dict[str, Any]): Batch metadata dictionary.
        idx (int): Item index within the batch.

    Returns:
        str: Reverberation condition label (e.g., ``"low"``) or empty string.
    """
    if not isinstance(meta, dict):
        return ""
    val: Any = None
    top_rev = meta.get("reverb_condition")
    if isinstance(top_rev, list) and idx < len(top_rev):
        val = top_rev[idx]
    elif isinstance(top_rev, str):
        val = top_rev
    if val is None:
        sp_list = meta.get("scenario_params")
        if (
            isinstance(sp_list, list)
            and idx < len(sp_list)
            and isinstance(sp_list[idx], dict)
        ):
            val = sp_list[idx].get("reverb_condition")
    if val is None:
        return ""
    s_val = str(val).strip()
    return "" if s_val.lower() in {"", "none", "nan"} else s_val


def _extract_item_mic_indices(meta: dict[str, Any], idx: int) -> tuple[int, ...]:
    """Extracts physical channel index tuple for batch item ``idx``, or ``()`` if absent."""
    if not isinstance(meta, dict):
        return ()
    val: Any = None
    top_mi = meta.get("mic_indices")
    if isinstance(top_mi, list) and idx < len(top_mi):
        val = top_mi[idx]
    elif isinstance(top_mi, torch.Tensor) and idx < top_mi.shape[0]:
        val = top_mi[idx].tolist()
    if val is None:
        sp_list = meta.get("scenario_params")
        if (
            isinstance(sp_list, list)
            and idx < len(sp_list)
            and isinstance(sp_list[idx], dict)
        ):
            val = sp_list[idx].get("mic_indices")
    if val is None:
        return ()
    if isinstance(val, torch.Tensor):
        val = val.detach().cpu().tolist()
    if isinstance(val, np.ndarray):
        val = val.tolist()
    if isinstance(val, (list, tuple)):
        out: list[int] = []
        for ch in val:
            try:
                out.append(int(ch))
            except (TypeError, ValueError):
                return ()
        return tuple(out)
    return ()


def _extract_item_microphone_array(meta: dict[str, Any], idx: int) -> str:
    """Extracts string ``microphone_array`` identifier for item ``idx``, or ``""``."""
    if not isinstance(meta, dict):
        return ""
    val: Any = None
    top_ma = meta.get("microphone_array")
    if isinstance(top_ma, list) and idx < len(top_ma):
        val = top_ma[idx]
    elif isinstance(top_ma, str):
        val = top_ma
    if val is None:
        sp_list = meta.get("scenario_params")
        if (
            isinstance(sp_list, list)
            and idx < len(sp_list)
            and isinstance(sp_list[idx], dict)
        ):
            val = sp_list[idx].get("microphone_array")
    if val is None:
        return ""
    s_val = str(val).strip()
    return "" if s_val.lower() in {"", "none", "nan"} else s_val


def _format_mic_indices_str(indices: Sequence[int]) -> str:
    """Formats a sequence of channel indices cleanly as a CSV token string."""
    return ",".join(str(int(i)) for i in indices) if indices else ""


def _parse_mic_indices_str(raw: str) -> list[int]:
    """Parses a comma-separated string of channel indices back into a list of ints."""
    cleaned = str(raw).strip()
    if not cleaned:
        return []
    out: list[int] = []
    for tok in cleaned.split(","):
        s = tok.strip()
        if s:
            out.append(int(s))
    return out


class FrameOutputBuffer:
    """Accumulates stitched frame-level evaluation logits and targets grouped by recording.

    Chunks are immediately detached, cast to ``float16`` (or ``float32``) on CPU, and
    compacted per recording whenever ``is_last_chunk`` arrives so memory overhead stays
    minimal even across large single-channel-expanded corpora (~40M frames).
    """

    def __init__(self, dtype: str = "float16") -> None:
        """Initializes an empty frame-output accumulator.

        Args:
            dtype (str, optional): Storage dtype for logits (``"float16"`` or
                ``"float32"``). Defaults to ``"float16"``.

        Raises:
            ValueError: If ``dtype`` is not ``"float16"`` or ``"float32"``.
        """
        norm_dtype = dtype.strip().lower()
        if norm_dtype in {"float16", "fp16", "half"}:
            self.torch_dtype = torch.float16
            self.np_dtype = np.float16
        elif norm_dtype in {"float32", "fp32", "float"}:
            self.torch_dtype = torch.float32
            self.np_dtype = np.float32
        else:
            raise ValueError(
                f"Unsupported predictions_dtype='{dtype}'. Expected 'float16' or 'float32'."
            )

        self._rec_logits: dict[str, list[np.ndarray]] = {}
        self._rec_targets: dict[str, list[np.ndarray]] = {}
        self._rec_num_mics: dict[str, int] = {}
        self._rec_mic_indices: dict[str, tuple[int, ...]] = {}
        self._rec_mic_array: dict[str, str] = {}
        self._rec_reverb_cond: dict[str, str] = {}
        self._rec_order: list[str] = []
        self._has_targets: bool = False

    @property
    def has_data(self) -> bool:
        """Returns ``True`` if at least one non-empty frame sequence has been buffered."""
        return len(self._rec_order) > 0

    def update(
        self,
        estimates: list[torch.Tensor] | torch.Tensor,
        targets: list[torch.Tensor] | torch.Tensor | None,
        meta: dict[str, Any],
        dataloader_idx: int = 0,
    ) -> None:
        """Appends a batch of stitched frame logits and aligned targets.

        Args:
            estimates (list[torch.Tensor] | torch.Tensor): Stitched per-item logit
                tensors of shape ``(T_i, C)`` (or ``(T_i,)``).
            targets (list[torch.Tensor] | torch.Tensor | None): Optional stitched
                per-item integer ground-truth tensors of shape ``(T_i,)``.
            meta (dict[str, Any]): Metadata dictionary containing ``"recording_id"``
                (or ``"scenario_id"``) and optional ``"is_last_chunk"`` / ``"num_mics"``.
            dataloader_idx (int, optional): Active dataloader index for fallback IDs.
                Defaults to ``0``.
        """
        est_list = (
            [estimates] if isinstance(estimates, torch.Tensor) else list(estimates)
        )
        if not est_list:
            return

        tgt_list: list[torch.Tensor] | None
        if targets is None:
            tgt_list = None
        elif isinstance(targets, torch.Tensor):
            tgt_list = [targets]
        else:
            tgt_list = list(targets)
            if not tgt_list:
                tgt_list = None

        raw_rec_ids = meta.get("recording_id") or meta.get("scenario_id")
        if isinstance(raw_rec_ids, list) and len(raw_rec_ids) == len(est_list):
            rec_ids = [str(rid) for rid in raw_rec_ids]
        else:
            rec_ids = [f"rec_{dataloader_idx}_{i}" for i in range(len(est_list))]

        raw_last_flags = meta.get("is_last_chunk")
        if isinstance(raw_last_flags, list) and len(raw_last_flags) == len(est_list):
            last_flags = [bool(flag) for flag in raw_last_flags]
        else:
            last_flags = [False] * len(est_list)

        with (
            torch.no_grad(),
            torch.amp.autocast(device_type="cpu", enabled=False),
            torch.amp.autocast(device_type="cuda", enabled=False),
        ):
            for idx, (est_i, rec_id, is_last) in enumerate(
                zip(est_list, rec_ids, last_flags)
            ):
                est_det = est_i.detach()
                if est_det.ndim == 1:
                    est_det = est_det.unsqueeze(-1)
                t_len = int(est_det.shape[0])

                tgt_np: np.ndarray | None = None
                if (
                    tgt_list is not None
                    and idx < len(tgt_list)
                    and tgt_list[idx] is not None
                ):
                    t_raw = tgt_list[idx].detach().reshape(-1)
                    t_len = min(t_len, int(t_raw.numel()))
                    if t_len > 0:
                        tgt_np = (
                            t_raw[:t_len]
                            .to(dtype=torch.int16, device="cpu")
                            .numpy()
                            .copy()
                        )
                        self._has_targets = True

                if t_len <= 0:
                    continue

                est_slice = est_det[:t_len]
                if self.torch_dtype == torch.float16:
                    est_np = (
                        est_slice.float()
                        .clamp(min=-_FP16_SAFE_LIMIT, max=_FP16_SAFE_LIMIT)
                        .to(dtype=torch.float16, device="cpu")
                        .numpy()
                        .copy()
                    )
                else:
                    est_np = (
                        est_slice.to(dtype=torch.float32, device="cpu")
                        .numpy()
                        .copy()
                    )

                if rec_id not in self._rec_logits:
                    self._rec_logits[rec_id] = []
                    self._rec_targets[rec_id] = []
                    self._rec_order.append(rec_id)
                    self._rec_num_mics[rec_id] = _extract_item_num_mics(meta, idx)
                    self._rec_mic_indices[rec_id] = _extract_item_mic_indices(meta, idx)
                    self._rec_mic_array[rec_id] = _extract_item_microphone_array(
                        meta, idx
                    )
                    self._rec_reverb_cond[rec_id] = _extract_item_reverb_condition(
                        meta, idx
                    )
                else:
                    if self._rec_num_mics[rec_id] < 0:
                        nm = _extract_item_num_mics(meta, idx)
                        if nm >= 0:
                            self._rec_num_mics[rec_id] = nm
                    if not self._rec_mic_indices.get(rec_id):
                        mi = _extract_item_mic_indices(meta, idx)
                        if mi:
                            self._rec_mic_indices[rec_id] = mi
                    if not self._rec_mic_array.get(rec_id):
                        ma = _extract_item_microphone_array(meta, idx)
                        if ma:
                            self._rec_mic_array[rec_id] = ma
                    if not self._rec_reverb_cond.get(rec_id):
                        rc = _extract_item_reverb_condition(meta, idx)
                        if rc:
                            self._rec_reverb_cond[rec_id] = rc

                self._rec_logits[rec_id].append(est_np)
                if tgt_np is not None:
                    self._rec_targets[rec_id].append(tgt_np)

                # Compact finished recording chunks immediately to bound Python list overhead
                if is_last and len(self._rec_logits[rec_id]) > 1:
                    self._rec_logits[rec_id] = [
                        np.concatenate(self._rec_logits[rec_id], axis=0)
                    ]
                    if len(self._rec_targets[rec_id]) > 1:
                        self._rec_targets[rec_id] = [
                            np.concatenate(self._rec_targets[rec_id], axis=0)
                        ]

    def iter_recordings(
        self,
        as_probs: bool = False,
        temperature: float = 1.0,
    ) -> Iterator[dict[str, Any]]:
        """Yields concatenated per-recording frame outputs directly from memory.

        Matches the dictionary schema produced by :func:`iter_recording_frame_outputs`
        without requiring an intermediate disk read, allowing live callbacks and
        offline ``.npz`` evaluators to share identical downstream processing.

        Args:
            as_probs (bool, optional): Include ``"probs"`` per recording computed via
                numerically stable float32 softmax. Defaults to ``False``.
            temperature (float, optional): Softmax temperature when ``as_probs=True``.
                Defaults to ``1.0``.

        Yields:
            dict[str, Any]: Per-recording dictionary containing ``"recording_id"``,
                ``"logits"``, ``"preds"``, ``"targets"`` (or ``None``), ``"num_mics"``,
                ``"num_frames"``, and optional ``"probs"``.
        """
        for rec_id in self._rec_order:
            logits_chunks = self._rec_logits.get(rec_id, [])
            if not logits_chunks:
                continue
            logits_arr = (
                np.concatenate(logits_chunks, axis=0)
                if len(logits_chunks) > 1
                else logits_chunks[0]
            )
            preds = (
                np.argmax(logits_arr, axis=-1).astype(np.int64)
                if logits_arr.size > 0
                else np.zeros((0,), dtype=np.int64)
            )
            tgt_chunks = self._rec_targets.get(rec_id, [])
            if self._has_targets and tgt_chunks:
                tgt_raw = (
                    np.concatenate(tgt_chunks, axis=0)
                    if len(tgt_chunks) > 1
                    else tgt_chunks[0]
                )
                tgt_arr: np.ndarray | None = tgt_raw.astype(np.int64, copy=False)
            else:
                tgt_arr = None

            item: dict[str, Any] = {
                "recording_id": rec_id,
                "logits": logits_arr,
                "preds": preds,
                "targets": tgt_arr,
                "num_mics": int(self._rec_num_mics.get(rec_id, -1)),
                "mic_indices": list(self._rec_mic_indices.get(rec_id, ())),
                "microphone_array": self._rec_mic_array.get(rec_id, ""),
                "reverb_condition": self._rec_reverb_cond.get(rec_id, ""),
                "num_frames": int(logits_arr.shape[0]),
            }
            if as_probs:
                item["probs"] = (
                    _softmax_np(logits_arr, temperature=temperature)
                    if logits_arr.size > 0
                    else np.zeros_like(logits_arr, dtype=np.float32)
                )
            yield item

    def save_npz(
        self,
        out_path: str | Path,
        dataset_name: str,
        split: str,
        frame_shift_s: float = 0.01,
        compress: bool = True,
    ) -> dict[str, Any]:
        """Packs buffered per-recording sequences into an atomic CSR-indexed ``.npz`` file.

        Args:
            out_path (str | Path): Destination ``.npz`` path.
            dataset_name (str): Dataset identifier stored in archive metadata.
            split (str): Split identifier (``"val"`` or ``"test"``).
            frame_shift_s (float, optional): STFT frame shift in seconds. Defaults to ``0.01``.
            compress (bool, optional): Whether to use ``np.savez_compressed`` (smaller disk
                footprint) versus ``np.savez``. Defaults to ``True``.

        Returns:
            dict[str, Any]: Summary metadata dictionary describing the written archive.
        """
        dest = Path(out_path)
        if dest.suffix != ".npz":
            dest = dest.with_suffix(".npz")
        dest.parent.mkdir(parents=True, exist_ok=True)

        per_rec_logits: list[np.ndarray] = []
        per_rec_targets: list[np.ndarray] = []
        rec_ids: list[str] = []
        start_frames: list[int] = []
        num_frames: list[int] = []
        num_mics_list: list[int] = []
        mic_indices_list: list[str] = []
        mic_array_list: list[str] = []
        reverb_cond_list: list[str] = []

        cursor = 0
        max_classes = max(
            (int(chunks[0].shape[-1]) for chunks in self._rec_logits.values() if chunks),
            default=0,
        )

        for rec_id in self._rec_order:
            l_chunks = self._rec_logits.get(rec_id, [])
            if not l_chunks:
                continue
            rec_log = (
                l_chunks[0]
                if len(l_chunks) == 1
                else np.concatenate(l_chunks, axis=0)
            )
            if int(rec_log.shape[-1]) < max_classes:
                pad_c = max_classes - int(rec_log.shape[-1])
                rec_log = np.pad(
                    rec_log,
                    ((0, 0), (0, pad_c)),
                    mode="constant",
                    constant_values=self.np_dtype(-_FP16_SAFE_LIMIT),
                )

            t_len = int(rec_log.shape[0])
            if t_len <= 0:
                continue

            if self._has_targets:
                t_chunks = self._rec_targets.get(rec_id, [])
                if t_chunks:
                    rec_tgt = (
                        t_chunks[0]
                        if len(t_chunks) == 1
                        else np.concatenate(t_chunks, axis=0)
                    )
                    if int(rec_tgt.size) < t_len:
                        t_len = int(rec_tgt.size)
                        rec_log = rec_log[:t_len]
                    else:
                        rec_tgt = rec_tgt[:t_len]
                    per_rec_targets.append(rec_tgt.astype(np.int16, copy=False))
                else:
                    per_rec_targets.append(np.full((t_len,), -1, dtype=np.int16))

            per_rec_logits.append(rec_log.astype(self.np_dtype, copy=False))
            rec_ids.append(rec_id)
            start_frames.append(cursor)
            num_frames.append(t_len)
            num_mics_list.append(int(self._rec_num_mics.get(rec_id, -1)))
            mic_indices_list.append(
                _format_mic_indices_str(self._rec_mic_indices.get(rec_id, ()))
            )
            mic_array_list.append(self._rec_mic_array.get(rec_id, ""))
            reverb_cond_list.append(self._rec_reverb_cond.get(rec_id, ""))
            cursor += t_len

        if per_rec_logits:
            all_logits = np.concatenate(per_rec_logits, axis=0)
        else:
            all_logits = np.zeros((0, max_classes), dtype=self.np_dtype)

        if self._has_targets and per_rec_targets:
            all_targets = np.concatenate(per_rec_targets, axis=0)
        else:
            all_targets = np.zeros((0,), dtype=np.int16)

        payload: dict[str, np.ndarray] = {
            "logits": all_logits,
            "targets": all_targets,
            "recording_ids": np.asarray(rec_ids, dtype=str),
            "start_frames": np.asarray(start_frames, dtype=np.int64),
            "num_frames": np.asarray(num_frames, dtype=np.int64),
            "num_mics": np.asarray(num_mics_list, dtype=np.int32),
            "mic_indices": np.asarray(mic_indices_list, dtype=str),
            "microphone_arrays": np.asarray(mic_array_list, dtype=str),
            "reverb_conditions": np.asarray(reverb_cond_list, dtype=str),
            "dataset": np.asarray(str(dataset_name)),
            "split": np.asarray(str(split)),
            "frame_shift_s": np.asarray(float(frame_shift_s), dtype=np.float64),
            "num_classes": np.asarray(int(max_classes), dtype=np.int32),
        }

        tmp_path = dest.parent / f".tmp_{os.getpid()}_{dest.name}"
        save_fn = np.savez_compressed if compress else np.savez
        try:
            save_fn(tmp_path, **payload)
            os.replace(tmp_path, dest)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        size_mb = dest.stat().st_size / (1024.0**2)
        log.info(
            f"Saved stitched {split} frame outputs for '{dataset_name}' to {dest} "
            f"({len(rec_ids)} recordings, {cursor:,} frames, {max_classes} classes, "
            f"{all_logits.dtype}, {size_mb:.2f} MiB)"
        )
        return {
            "path": str(dest),
            "dataset": str(dataset_name),
            "split": str(split),
            "num_recordings": len(rec_ids),
            "total_frames": cursor,
            "num_classes": int(max_classes),
            "dtype": str(all_logits.dtype),
            "file_size_mb": round(size_mb, 3),
        }

    def reset(self) -> None:
        """Clears all buffered tensors and metadata."""
        self._rec_logits.clear()
        self._rec_targets.clear()
        self._rec_num_mics.clear()
        self._rec_mic_indices.clear()
        self._rec_mic_array.clear()
        self._rec_reverb_cond.clear()
        self._rec_order.clear()
        self._has_targets = False


def load_frame_outputs(
    path: str | Path,
    as_probs: bool = False,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Loads a saved ``*_frame_outputs*.npz`` archive into NumPy arrays.

    Args:
        path (str | Path): Path to the ``.npz`` archive.
        as_probs (bool, optional): If ``True``, also computes ``"probs"`` in ``float32``
            via ``softmax(logits / temperature)``. Defaults to ``False``.
        temperature (float, optional): Softmax temperature used when ``as_probs=True``.
            Defaults to ``1.0``.

    Returns:
        dict[str, Any]: Dictionary containing:
            - ``"logits"``: ``np.ndarray`` of shape ``(T_total, C)``
            - ``"preds"``: ``np.ndarray`` of shape ``(T_total,)`` (``int64`` argmax counts)
            - ``"targets"``: ``np.ndarray`` of shape ``(T_total,)`` (``int64``) or ``None``
            - ``"probs"``: ``np.ndarray`` of shape ``(T_total, C)`` (only if ``as_probs=True``)
            - ``"recording_ids"``: ``list[str]`` of length ``N_rec``
            - ``"start_frames"``: ``np.ndarray`` ``(N_rec,)``
            - ``"num_frames"``: ``np.ndarray`` ``(N_rec,)``
            - ``"num_mics"``: ``np.ndarray`` ``(N_rec,)``
            - ``"dataset"``, ``"split"``, ``"frame_shift_s"``, ``"num_classes"``
    """
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as archive:
        logits = archive["logits"]
        raw_targets = archive["targets"]
        targets = (
            raw_targets.astype(np.int64) if raw_targets.size > 0 else None
        )
        recording_ids = [str(x) for x in archive["recording_ids"].tolist()]
        start_frames = archive["start_frames"].astype(np.int64)
        num_frames = archive["num_frames"].astype(np.int64)
        num_mics = archive["num_mics"].astype(np.int32)
        if "mic_indices" in archive:
            mic_indices = [
                _parse_mic_indices_str(str(x)) for x in archive["mic_indices"].tolist()
            ]
        else:
            mic_indices = [[] for _ in recording_ids]
        if "microphone_arrays" in archive:
            microphone_arrays = [str(x) for x in archive["microphone_arrays"].tolist()]
        else:
            microphone_arrays = [""] * len(recording_ids)
        if "reverb_conditions" in archive:
            reverb_conditions = [str(x) for x in archive["reverb_conditions"].tolist()]
        else:
            reverb_conditions = [""] * len(recording_ids)
        dataset = str(archive["dataset"].item()) if "dataset" in archive else ""
        split = str(archive["split"].item()) if "split" in archive else ""
        frame_shift_s = (
            float(archive["frame_shift_s"].item())
            if "frame_shift_s" in archive
            else 0.01
        )
        num_classes = (
            int(archive["num_classes"].item())
            if "num_classes" in archive
            else (int(logits.shape[1]) if logits.ndim == 2 else 0)
        )

    preds = (
        np.argmax(logits, axis=-1).astype(np.int64)
        if logits.size > 0
        else np.zeros((0,), dtype=np.int64)
    )
    result: dict[str, Any] = {
        "logits": logits,
        "preds": preds,
        "targets": targets,
        "recording_ids": recording_ids,
        "start_frames": start_frames,
        "num_frames": num_frames,
        "num_mics": num_mics,
        "mic_indices": mic_indices,
        "microphone_arrays": microphone_arrays,
        "reverb_conditions": reverb_conditions,
        "dataset": dataset,
        "split": split,
        "frame_shift_s": frame_shift_s,
        "num_classes": num_classes,
    }
    if as_probs:
        result["probs"] = (
            _softmax_np(logits, temperature=temperature)
            if logits.size > 0
            else np.zeros_like(logits, dtype=np.float32)
        )
    return result


def iter_recording_frame_outputs(
    loaded_or_path: dict[str, Any] | str | Path,
    as_probs: bool = False,
    temperature: float = 1.0,
) -> Iterator[dict[str, Any]]:
    """Iterates over per-recording slices from a frame-outputs archive.

    Args:
        loaded_or_path (dict[str, Any] | str | Path): Either an already-loaded dict
            from :func:`load_frame_outputs` or a path to a ``.npz`` file.
        as_probs (bool, optional): Include ``"probs"`` per recording. Defaults to ``False``.
        temperature (float, optional): Softmax temperature when ``as_probs=True``.
            Defaults to ``1.0``.

    Yields:
        dict[str, Any]: Per-recording dictionary with keys ``"recording_id"``,
            ``"logits"``, ``"preds"``, ``"targets"`` (or ``None``), ``"num_mics"``,
            ``"num_frames"``, and optional ``"probs"``.
    """
    if isinstance(loaded_or_path, (str, Path)):
        data = load_frame_outputs(
            loaded_or_path, as_probs=as_probs, temperature=temperature
        )
    else:
        data = loaded_or_path
        if as_probs and "probs" not in data:
            logits_all = data["logits"]
            data = {
                **data,
                "probs": (
                    _softmax_np(logits_all, temperature=temperature)
                    if logits_all.size > 0
                    else np.zeros_like(logits_all, dtype=np.float32)
                ),
            }

    logits = data["logits"]
    preds = data["preds"]
    targets = data["targets"]
    probs = data.get("probs")
    reverb_conds = data.get("reverb_conditions")
    if not isinstance(reverb_conds, list) or len(reverb_conds) != len(data["recording_ids"]):
        reverb_conds = [""] * len(data["recording_ids"])
    mic_indices_all = data.get("mic_indices")
    if not isinstance(mic_indices_all, list) or len(mic_indices_all) != len(data["recording_ids"]):
        mic_indices_all = [[] for _ in data["recording_ids"]]
    mic_arrays_all = data.get("microphone_arrays")
    if not isinstance(mic_arrays_all, list) or len(mic_arrays_all) != len(data["recording_ids"]):
        mic_arrays_all = [""] * len(data["recording_ids"])

    for rec_id, s_idx, length, nm, mi, ma, rev_c in zip(
        data["recording_ids"],
        data["start_frames"].tolist(),
        data["num_frames"].tolist(),
        data["num_mics"].tolist(),
        mic_indices_all,
        mic_arrays_all,
        reverb_conds,
    ):
        e_idx = s_idx + length
        item: dict[str, Any] = {
            "recording_id": rec_id,
            "logits": logits[s_idx:e_idx],
            "preds": preds[s_idx:e_idx],
            "targets": targets[s_idx:e_idx] if targets is not None else None,
            "num_mics": int(nm),
            "mic_indices": [int(x) for x in mi] if mi else [],
            "microphone_array": str(ma) if ma is not None else "",
            "reverb_condition": str(rev_c) if rev_c is not None else "",
            "num_frames": int(length),
        }
        if probs is not None:
            item["probs"] = probs[s_idx:e_idx]
        yield item
