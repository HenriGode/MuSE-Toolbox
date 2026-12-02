import logging
from typing import Any

import torch

from muse_toolbox.models.components.feature_extractors.base_feature import (
    BaseFeatureExtractor,
)
from muse_toolbox.models.components.feature_extractors.pairwise_utils import (
    resolve_pairwise_output_channels,
    select_furthest_pairs,
    validate_pairwise_args,
)
from muse_toolbox.utils import STFTtransform

log = logging.getLogger(__name__)


class IPD_Feature_Extractor(BaseFeatureExtractor):
    """Extracts Inter-channel Phase Difference (IPD) features from an STFT.

    Outputs a tensor of shape ``(B, P, F, T)`` where ``P`` is the number of
    microphone pairs (``M - 1`` in ``"ref"`` mode, ``M * (M - 1) // 2`` in
    ``"all"`` mode, or ``min(num_pairs, M * (M - 1) // 2)`` in ``"furthest"`` mode).
    """

    def __init__(
        self,
        transform: STFTtransform,
        mode: str = "ref",
        ref_channel: int = 0,
        num_pairs: int = 4,
    ) -> None:
        """Initializes the IPD Feature Extractor.

        Args:
            transform (STFTtransform): The STFT transformation config.
            mode (str, optional): Extraction mode, either ``"ref"`` (differences
                against ``ref_channel``), ``"all"`` (all upper-triangular
                pairwise differences), or ``"furthest"`` (top ``num_pairs`` pairs
                ranked by descending Euclidean spacing). Defaults to ``"ref"``.
            ref_channel (int, optional): Reference channel index if ``mode="ref"``.
                Defaults to ``0``.
            num_pairs (int, optional): Maximum number of furthest pairs to retain
                when ``mode="furthest"``. Defaults to ``4``.

        Raises:
            ValueError: If ``mode`` is invalid or ``num_pairs < 1``.
        """
        super().__init__(transform=transform)
        validate_pairwise_args(mode, num_pairs)
        self.transform = transform
        self.mode = mode
        self.ref_channel = ref_channel
        self.num_pairs = int(num_pairs)

    def get_config(self) -> dict[str, Any]:
        """Returns the feature extractor configuration dictionary.

        Returns:
            dict[str, Any]: Configuration dictionary.
        """
        cfg: dict[str, Any] = {
            "mode": self.mode,
            "ref_channel": self.ref_channel,
        }
        if self.mode == "furthest":
            cfg["num_pairs"] = self.num_pairs
        return cfg

    @property
    def is_trainable(self) -> bool:
        """Indicates that this feature extractor has no learnable parameters."""
        return False

    @property
    def signature(self) -> str:
        """Returns a unique identifier string for caching and logging."""
        sign = (
            f"IPD_Mdependent"
            f"_fl{self.transform.frame_length}_fs{self.transform.frame_shift}"
            f"_sf{self.transform.sampling_frequency}_win{self.transform.window_type}"
            f"_{self.mode}"
        )
        if self.mode == "ref":
            sign += f"_ref{self.ref_channel}"
        elif self.mode == "furthest":
            sign += f"_n{self.num_pairs}"
        return sign

    @property
    def feature_dim(self) -> int:
        """Returns the per-pair feature dimension ``F``."""
        return self.transform.num_freq_bins

    def output_channels(self, num_mics: int | None = None) -> int:
        """Returns the number of microphone pairs ``P`` for an ``M``-microphone array."""
        return resolve_pairwise_output_channels(
            self.mode, self.num_pairs, num_mics, self.__class__.__name__
        )

    def forward_stft(
        self,
        batch: torch.Tensor,
        valid_mics: torch.Tensor | None = None,
        mic_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Computes wrapped pairwise IPD values in ``[-pi, pi]``.

        Args:
            batch (torch.Tensor): Complex STFT tensor of shape ``(B, M, F, T)``.
            valid_mics (torch.Tensor | None, optional): Optional valid microphone
                counts ``(B,)`` used when ``mode="furthest"``. Defaults to ``None``.
            mic_pos (torch.Tensor | None, optional): Microphone coordinates of shape
                ``(B, M, 3)`` or ``(M, 3)`` in meters when ``mode="furthest"``.
                Defaults to ``None``.

        Returns:
            torch.Tensor: Pairwise IPD tensor of shape ``(B, P, F, T)``.
        """
        phase = torch.angle(batch)
        B, M, F, T = phase.shape

        if self.mode == "ref":
            ref_phase = phase[:, self.ref_channel : self.ref_channel + 1, :, :]
            diff = phase - ref_phase
            indices = [i for i in range(M) if i != self.ref_channel]
            if not indices:
                return torch.empty(B, 0, F, T, dtype=phase.dtype, device=phase.device)
            diff = diff[:, indices, :, :]

        elif self.mode == "all":
            row, col = torch.triu_indices(M, M, offset=1, device=phase.device)
            diff = phase[:, row, :, :] - phase[:, col, :, :]
            if diff.shape[1] == 0:
                return torch.empty(B, 0, F, T, dtype=phase.dtype, device=phase.device)

        elif self.mode == "furthest":
            sel_row, sel_col, sel_valid = select_furthest_pairs(
                num_channels=M,
                num_pairs=self.num_pairs,
                mic_pos=mic_pos,
                valid_mics=valid_mics,
                batch_size=B,
                device=phase.device,
            )
            p_out = int(sel_row.shape[1])
            if p_out == 0:
                return torch.empty(B, 0, F, T, dtype=phase.dtype, device=phase.device)
            idx_r = sel_row[:, :, None, None].expand(B, p_out, F, T)
            idx_c = sel_col[:, :, None, None].expand(B, p_out, F, T)
            diff = torch.gather(phase, 1, idx_r) - torch.gather(phase, 1, idx_c)
            wrapped = torch.remainder(diff + torch.pi, 2 * torch.pi) - torch.pi
            if not bool(sel_valid.all()):
                wrapped = wrapped.masked_fill(~sel_valid[:, :, None, None], 0.0)
            return wrapped

        else:
            raise ValueError(f"Invalid mode '{self.mode}'.")

        return torch.remainder(diff + torch.pi, 2 * torch.pi) - torch.pi

    def get_valid_feature_mask(
        self,
        valid_mics_count: torch.Tensor | None,
        max_M: int,
        mic_pos: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Returns a boolean mask of shape ``(B, P)`` marking valid microphone pairs."""
        if valid_mics_count is None:
            return None
        B = valid_mics_count.shape[0]
        device = valid_mics_count.device

        if self.mode == "furthest":
            if mic_pos is not None:
                _, _, sel_valid = select_furthest_pairs(
                    num_channels=max_M,
                    num_pairs=self.num_pairs,
                    mic_pos=mic_pos,
                    valid_mics=valid_mics_count,
                    batch_size=B,
                    device=device,
                )
                return sel_valid
            avail = valid_mics_count * (valid_mics_count - 1) // 2
            p_out = min(self.num_pairs, max(0, max_M * (max_M - 1) // 2))
            return (
                torch.arange(p_out, device=device).unsqueeze(0) < avail.unsqueeze(1)
            )

        mic_mask = torch.arange(max_M, device=device).expand(
            B, max_M
        ) < valid_mics_count.unsqueeze(1)

        if self.mode == "ref":
            indices = [i for i in range(max_M) if i != self.ref_channel]
            return mic_mask[:, indices]

        if self.mode == "all":
            row, col = torch.triu_indices(max_M, max_M, offset=1, device=device)
            return mic_mask[:, row] & mic_mask[:, col]

        return None


class CSIPD_Feature_Extractor(IPD_Feature_Extractor):
    """Extracts block-concatenated Cosine and Sine Inter-channel Phase Difference (CSIPD) features."""

    @property
    def signature(self) -> str:
        """Returns a unique identifier string for caching and logging."""
        sign = (
            f"CSIPD_Mdependent"
            f"_fl{self.transform.frame_length}_fs{self.transform.frame_shift}"
            f"_sf{self.transform.sampling_frequency}_win{self.transform.window_type}"
            f"_{self.mode}"
        )
        if self.mode == "ref":
            sign += f"_ref{self.ref_channel}"
        elif self.mode == "furthest":
            sign += f"_n{self.num_pairs}"
        return sign

    @property
    def feature_dim(self) -> int:
        """Returns the per-pair feature dimension ``2 * F``."""
        return 2 * self.transform.num_freq_bins

    def forward_stft(
        self,
        batch: torch.Tensor,
        valid_mics: torch.Tensor | None = None,
        mic_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Extracts block-concatenated cosine and sine IPD features.

        Args:
            batch (torch.Tensor): Complex STFT tensor of shape ``(B, M, F, T)``.
            valid_mics (torch.Tensor | None, optional): Optional valid microphone
                counts ``(B,)`` used when ``mode="furthest"``. Defaults to ``None``.
            mic_pos (torch.Tensor | None, optional): Microphone coordinates of shape
                ``(B, M, 3)`` or ``(M, 3)`` in meters when ``mode="furthest"``.
                Defaults to ``None``.

        Returns:
            torch.Tensor: Block-concatenated CSIPD tensor ``[cos(ipd), sin(ipd)]``
                of shape ``(B, P, 2*F, T)``.
        """
        ipd = super().forward_stft(batch, valid_mics=valid_mics, mic_pos=mic_pos)
        c = torch.cos(ipd)
        s = torch.sin(ipd)
        out = torch.cat((c, s), dim=2)
        if self.mode == "furthest" and valid_mics is not None and out.shape[1] > 0:
            _, _, sel_valid = select_furthest_pairs(
                num_channels=batch.shape[1],
                num_pairs=self.num_pairs,
                mic_pos=mic_pos,
                valid_mics=valid_mics,
                batch_size=batch.shape[0],
                device=out.device,
            )
            if not bool(sel_valid.all()):
                out = out.masked_fill(~sel_valid[:, :, None, None], 0.0)
        return out
