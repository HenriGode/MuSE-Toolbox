"""Shared pair-selection and coordinate normalization helpers for pairwise feature extractors."""

import logging
from typing import Any

import torch

log = logging.getLogger(__name__)

VALID_PAIR_MODES: tuple[str, ...] = ("ref", "all", "furthest")
DISTANCE_QUANT_SCALE: float = 1e6


def validate_pairwise_args(mode: str, num_pairs: int) -> None:
    """Validates pair extraction mode and maximum pair count.

    Args:
        mode (str): Pair extraction mode (``"ref"``, ``"all"``, or ``"furthest"``).
        num_pairs (int): Number of pairs to keep when ``mode="furthest"``.

    Raises:
        ValueError: If ``mode`` is invalid or ``num_pairs < 1``.
    """
    if mode not in VALID_PAIR_MODES:
        raise ValueError(
            f"Invalid mode '{mode}'. Must be one of {VALID_PAIR_MODES}."
        )
    if int(num_pairs) < 1:
        raise ValueError(f"num_pairs must be >= 1, got {num_pairs}.")


def resolve_pairwise_output_channels(
    mode: str,
    num_pairs: int,
    num_mics: int | None,
    cls_name: str,
) -> int:
    """Resolves output pair channel count ``P`` for a pairwise feature extractor.

    Args:
        mode (str): Pair extraction mode (``"ref"``, ``"all"``, or ``"furthest"``).
        num_pairs (int): Target pair budget when ``mode="furthest"``.
        num_mics (int | None): Number of input microphones ``M``.
        cls_name (str): Extractor class name for error messages.

    Returns:
        int: Output pair channel count ``P``.

    Raises:
        ValueError: If ``num_mics`` is omitted for ``"ref"``/``"all"`` modes or if
            ``num_mics < 2``.
    """
    if mode == "furthest":
        if num_mics is None:
            return int(num_pairs)
        if int(num_mics) < 2:
            raise ValueError(
                f"{cls_name} requires at least 2 microphones, got num_mics={num_mics}."
            )
        total_pairs = int(num_mics) * (int(num_mics) - 1) // 2
        return min(int(num_pairs), total_pairs)

    if num_mics is None:
        raise ValueError(
            f"{cls_name} produces an M-dependent number of pairs (mode='{mode}'); "
            "set `num_mics` when pairing with a fixed-width flattening estimator."
        )
    if int(num_mics) < 2:
        raise ValueError(
            f"{cls_name} requires at least 2 microphones, got num_mics={num_mics}."
        )
    if mode == "ref":
        return int(num_mics) - 1
    return int(num_mics) * (int(num_mics) - 1) // 2


def normalize_mic_pos_batch(
    mic_pos: Any,
    batch_size: int,
    num_channels: int,
    device: torch.device,
) -> torch.Tensor:
    """Normalizes microphone coordinates into a ``(B, M, 3)`` ``torch.float64`` tensor.

    Args:
        mic_pos (Any): Coordinate tensor or array of shape ``(B, M, 3)``, ``(M, 3)``,
            or ``(B, 3, M)`` / ``(3, M)`` when ``M != 3``.
        batch_size (int): Target batch size ``B``.
        num_channels (int): Padded/input microphone channel count ``M``.
        device (torch.device): Target torch device.

    Returns:
        torch.Tensor: Contiguous coordinate tensor of shape ``(B, M, 3)`` in
            ``torch.float64``.

    Raises:
        ValueError: If ``mic_pos`` is ``None`` or cannot be reshaped to ``(B, M, 3)``.
    """
    if mic_pos is None:
        raise ValueError(
            "mode='furthest' requires `mic_pos` coordinates of shape (B, M, 3) or (M, 3), got None."
        )

    pos = torch.as_tensor(mic_pos, dtype=torch.float64, device=device)
    if pos.ndim == 2:
        if pos.shape == (num_channels, 3):
            pos = pos.unsqueeze(0).expand(batch_size, num_channels, 3)
        elif pos.shape == (3, num_channels) and num_channels != 3:
            pos = pos.transpose(0, 1).unsqueeze(0).expand(batch_size, num_channels, 3)
        else:
            raise ValueError(
                f"Expected 2D mic_pos of shape ({num_channels}, 3), got {tuple(pos.shape)}."
            )
    elif pos.ndim == 3:
        if pos.shape[1] == num_channels and pos.shape[2] == 3:
            pass
        elif pos.shape[1] == 3 and pos.shape[2] == num_channels and num_channels != 3:
            pos = pos.transpose(1, 2)
        else:
            raise ValueError(
                f"Expected 3D mic_pos of shape (B, {num_channels}, 3), got {tuple(pos.shape)}."
            )
        if pos.shape[0] == 1 and batch_size > 1:
            pos = pos.expand(batch_size, num_channels, 3)
        elif pos.shape[0] != batch_size:
            raise ValueError(
                f"Batch dimension mismatch in mic_pos: expected {batch_size}, got {pos.shape[0]}."
            )
    else:
        raise ValueError(
            f"Expected 2D or 3D mic_pos tensor, got shape {tuple(pos.shape)}."
        )

    return pos.contiguous()


def select_furthest_pairs(
    num_channels: int,
    num_pairs: int,
    mic_pos: Any,
    valid_mics: torch.Tensor | None,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Selects top-``num_pairs`` microphone pairs ranked by descending Euclidean spacing.

    Pairwise Euclidean distances are quantized to micrometers (``1e-6`` m) before
    sorting descending, with ties broken deterministically in ascending canonical
    index order ``(i, j)`` (``0 <= i < j < M_b``).

    Args:
        num_channels (int): Padded/input microphone count ``M``.
        num_pairs (int): Maximum number of furthest pairs to retain.
        mic_pos (Any): Microphone coordinates ``(B, M, 3)`` or ``(M, 3)`` in meters.
        valid_mics (torch.Tensor | None): Optional valid microphone counts ``(B,)``.
        batch_size (int): Batch size ``B``.
        device (torch.device): Computation device.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - ``sel_row``: Selected left microphone indices of shape ``(B, P_out)``.
            - ``sel_col``: Selected right microphone indices of shape ``(B, P_out)``.
            - ``sel_valid``: Boolean validity mask of shape ``(B, P_out)``.
    """
    if num_channels <= 1:
        empty_idx = torch.empty((batch_size, 0), dtype=torch.long, device=device)
        empty_mask = torch.empty((batch_size, 0), dtype=torch.bool, device=device)
        return empty_idx, empty_idx, empty_mask

    pos64 = normalize_mic_pos_batch(
        mic_pos, batch_size=batch_size, num_channels=num_channels, device=device
    )
    cand_row, cand_col = torch.triu_indices(
        num_channels, num_channels, offset=1, device=device
    )
    p_cand = int(cand_row.numel())

    if valid_mics is not None:
        vm = valid_mics.to(device=device, dtype=torch.long).unsqueeze(1)
        cand_valid = (cand_row.unsqueeze(0) < vm) & (cand_col.unsqueeze(0) < vm)
    else:
        cand_valid = torch.ones((batch_size, p_cand), dtype=torch.bool, device=device)

    diff = pos64[:, cand_row, :] - pos64[:, cand_col, :]
    dists = torch.linalg.vector_norm(diff, dim=-1)
    dist_key = torch.round(dists * DISTANCE_QUANT_SCALE).to(dtype=torch.int64)
    dist_key = torch.where(cand_valid, dist_key, torch.full_like(dist_key, -1))

    # Composite integer key ensures descending distance order and ascending (i, j) tie-breaking.
    stride = p_cand + 1
    canon_rank = torch.arange(p_cand, device=device, dtype=torch.int64).unsqueeze(0)
    sort_key = -dist_key * stride + canon_rank

    p_out = min(int(num_pairs), p_cand)
    top_idx = torch.argsort(sort_key, dim=-1)[:, :p_out]
    sel_row = cand_row[top_idx]
    sel_col = cand_col[top_idx]
    sel_valid = torch.gather(cand_valid, dim=1, index=top_idx)
    return sel_row, sel_col, sel_valid
