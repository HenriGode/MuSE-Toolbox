from typing import Any

import torch


def raw_audio_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collates raw audio items and metadata into a padded batch dictionary.

    Handles heterogeneous lengths across both time (``T``) and microphone channels
    (``M``), padding ``"input"`` to ``(B, max_M, max_T)`` and, when provided on all
    batch items, padding ``"mic_pos"`` to ``(B, max_M, 3)``.

    Args:
        batch (list[dict[str, Any]]): Batch items containing ``"input"`` of shape
            ``(M_i, T_i)``, optional ``"mic_pos"`` of shape ``(M_i, 3)``, and ``"meta"``.

    Returns:
        dict[str, Any]: Collated batch dictionary containing ``"input"``,
            ``"time_lengths"``, ``"mic_lengths"``, optional ``"mic_pos"``, and
            ``"meta"``.

    Raises:
        ValueError: If an item provides ``"mic_pos"`` with shape not equal to ``(M_i, 3)``.
    """
    batch_size = len(batch)

    max_m = 0
    max_t = 0
    time_lengths = torch.zeros(batch_size, dtype=torch.long)
    mic_lengths = torch.zeros(batch_size, dtype=torch.long)

    for i, item in enumerate(batch):
        audio = item["input"]
        m_i, t_i = audio.shape
        time_lengths[i] = t_i
        mic_lengths[i] = m_i
        if m_i > max_m:
            max_m = m_i
        if t_i > max_t:
            max_t = t_i

    padded_inputs = torch.zeros((batch_size, max_m, max_t), dtype=torch.float32)
    for i, item in enumerate(batch):
        audio = item["input"]
        m_i, t_i = audio.shape
        padded_inputs[i, :m_i, :t_i] = audio

    collated_meta: dict[str, Any] = {}
    if batch and "meta" in batch[0]:
        for key in batch[0]["meta"].keys():
            collated_meta[key] = [item["meta"][key] for item in batch]

    collated: dict[str, Any] = {
        "input": padded_inputs,
        "time_lengths": time_lengths,
        "mic_lengths": mic_lengths,
        "meta": collated_meta,
    }

    if batch and all(item.get("mic_pos") is not None for item in batch):
        padded_mic_pos = torch.zeros((batch_size, max_m, 3), dtype=torch.float32)
        for i, item in enumerate(batch):
            m_i = int(mic_lengths[i].item())
            pos_i = torch.as_tensor(item["mic_pos"], dtype=torch.float32)
            if pos_i.shape != (m_i, 3):
                raise ValueError(
                    f"Expected item['mic_pos'] shape ({m_i}, 3), got {tuple(pos_i.shape)}."
                )
            padded_mic_pos[i, :m_i, :] = pos_i
        collated["mic_pos"] = padded_mic_pos

    return collated
