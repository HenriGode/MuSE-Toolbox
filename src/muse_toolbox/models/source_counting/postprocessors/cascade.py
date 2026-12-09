"""Composable multi-stage cascade wrapper for temporal post-processors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import functools
import inspect
import logging
from typing import Any

from hydra.utils import instantiate
import torch

from muse_toolbox.models.source_counting.postprocessors.base_postprocessor import (
    BasePostProcessor,
    IdentityPostProcessor,
    PostProcessOutput,
)
from muse_toolbox.utils.dsp import STFTtransform

log = logging.getLogger(__name__)


def instantiate_postprocessor_item(
    spec: Any,
    transform: STFTtransform | None = None,
    frame_shift_s: float = 0.01,
) -> BasePostProcessor:
    """Normalizes a single post-processor spec (instance, partial, dict, or None)."""
    if spec is None:
        return IdentityPostProcessor(enabled=False, frame_shift_s=frame_shift_s, transform=transform)
    if isinstance(spec, BasePostProcessor):
        return spec
    if isinstance(spec, functools.partial):
        sig = inspect.signature(spec.func.__init__)
        kwargs: dict[str, Any] = {}
        if "transform" in sig.parameters and transform is not None and "transform" not in spec.keywords:
            kwargs["transform"] = transform
        elif "frame_shift_s" in sig.parameters and "frame_shift_s" not in spec.keywords:
            kwargs["frame_shift_s"] = frame_shift_s
        obj = spec(**kwargs)
        if not isinstance(obj, BasePostProcessor):
            raise TypeError(f"Expected BasePostProcessor from partial, got {type(obj)}.")
        return obj
    if isinstance(spec, dict) or (hasattr(spec, "keys") and "_target_" in spec):
        inst = instantiate(spec)
        return instantiate_postprocessor_item(inst, transform=transform, frame_shift_s=frame_shift_s)
    raise TypeError(
        f"Unsupported post-processor config type: {type(spec)}. "
        "Expected BasePostProcessor, dict/DictConfig with '_target_', list, or None."
    )


class CascadePostProcessor(BasePostProcessor):
    """Sequential pipeline composing two or more :class:`BasePostProcessor` stages.

    For example, chaining a continuous smoother (``TemporalSmoothingPostProcessor``)
    into a path decoder (``MarkovPostProcessor``) updates ``soft_logits`` from the
    continuous stage while propagating decoded discrete ``counts`` and preserving
    smoothed probabilities for ``AveragePrecision``.
    """

    def __init__(
        self,
        steps: Sequence[Any],
        frame_shift_s: float = 0.01,
        transform: STFTtransform | None = None,
        tag: str | None = None,
    ) -> None:
        """Initializes a post-processor cascade.

        Args:
            steps (Sequence[Any]): Ordered list of ``BasePostProcessor`` instances or
                Hydra dicts/partials configuring each stage.
            frame_shift_s (float, optional): Fallback frame hop in seconds. Defaults to ``0.01``.
            transform (STFTtransform | None, optional): Optional STFT transform passed to
                child configs accepting ``transform``. Defaults to ``None``.
            tag (str | None, optional): Optional explicit folder tag overriding automatic
                ``"<step1>__<step2>"`` concatenation. Defaults to ``None``.
        """
        super().__init__(frame_shift_s=frame_shift_s, transform=transform, tag=tag)
        self.all_steps: list[BasePostProcessor] = [
            instantiate_postprocessor_item(s, transform=transform, frame_shift_s=self.frame_shift_s)
            for s in steps
        ]
        self.active_steps: list[BasePostProcessor] = [
            s for s in self.all_steps if s.is_enabled
        ]

    @property
    def is_enabled(self) -> bool:
        """True if at least one active stage exists in the cascade."""
        return len(self.active_steps) > 0

    @property
    def is_causal(self) -> bool:
        """True iff every active stage in the cascade is strictly frame-causal."""
        return all(step.is_causal for step in self.active_steps)

    @property
    def lookahead_frames(self) -> int:
        """Sum of bounded look-ahead frames across active stages, or ``-1`` if unbounded."""
        if not self.active_steps:
            return 0
        if any(step.lookahead_frames < 0 for step in self.active_steps):
            return -1
        return sum(step.lookahead_frames for step in self.active_steps)

    @property
    def produces_soft_scores(self) -> bool:
        """True if any active stage produces refined continuous soft scores."""
        return any(step.produces_soft_scores for step in self.active_steps)

    @property
    def requires_full_recording(self) -> bool:
        """True if any active stage requires non-causal/full-recording evaluation."""
        return any(step.requires_full_recording for step in self.active_steps)

    @property
    def needs_val_fit(self) -> bool:
        """True if any active stage requires validation parameter estimation."""
        return any(step.needs_val_fit for step in self.active_steps)

    def _build_default_tag(self) -> str:
        """Joins active stage tags with ``__`` (e.g. ``ema_t150ms_causal_probs__causal_hmm_stay0p995``)."""
        if not self.active_steps:
            return "none"
        return "__".join(step.resolved_tag for step in self.active_steps)

    def get_config(self) -> dict[str, Any]:
        """Returns complete JSON/YAML-serializable cascade configuration."""
        return {
            "class": self.__class__.__name__,
            "frame_shift_s": self.frame_shift_s,
            "is_enabled": self.is_enabled,
            "is_causal": self.is_causal,
            "lookahead_frames": self.lookahead_frames,
            "lookahead_s": self.lookahead_s,
            "produces_soft_scores": self.produces_soft_scores,
            "requires_full_recording": self.requires_full_recording,
            "tag": self.resolved_tag,
            "steps": [step.get_config() for step in self.active_steps],
        }

    def fit_from_validation(
        self, recordings: Iterable[dict[str, Any]]
    ) -> dict[str, Any]:
        """Fits stages sequentially on validation recordings transformed by upstream stages."""
        if not self.active_steps:
            return {}
        buffered = list(recordings)
        summaries: dict[str, Any] = {}
        current_recs = buffered

        for idx, stage in enumerate(self.active_steps):
            if stage.needs_val_fit:
                fit_res = stage.fit_from_validation(current_recs)
                summaries[f"stage_{idx}_{stage.resolved_tag}"] = fit_res
            if idx < len(self.active_steps) - 1:
                next_recs: list[dict[str, Any]] = []
                for rec in current_recs:
                    logits_t = torch.from_numpy(rec["logits"]).float()
                    out = stage.process_recording(logits_t)
                    next_logits = (
                        out.soft_logits if stage.produces_soft_scores else out.decision_logits
                    )
                    next_recs.append(
                        {
                            **rec,
                            "logits": next_logits.cpu().numpy(),
                        }
                    )
                current_recs = next_recs
        return summaries

    def init_state(
        self,
        num_classes: int,
        device: torch.device | None = None,
    ) -> list[Any]:
        """Initializes per-stage causal streaming states for incremental stepping."""
        if self.requires_full_recording:
            raise RuntimeError(
                f"CascadePostProcessor ({self.resolved_tag}) contains a non-causal or "
                "full-recording stage and cannot stream incrementally via step()."
            )
        return [
            stage.init_state(num_classes=num_classes, device=device)
            for stage in self.active_steps
        ]

    def step(
        self,
        logits_chunk: torch.Tensor,
        state: Any = None,
        prev_soft_chunk: torch.Tensor | None = None,
    ) -> tuple[PostProcessOutput, list[Any]]:
        """Executes strictly causal streaming across all stages on one chunk."""
        logits_f, soft_f = self._validate_logits_tensor(logits_chunk, prev_soft_chunk)
        if not self.active_steps:
            counts = torch.argmax(logits_f, dim=-1).to(dtype=torch.int64)
            return PostProcessOutput(soft_f, logits_f, counts), []

        num_classes = int(logits_f.shape[1])
        stage_states = (
            list(state)
            if state is not None
            else self.init_state(num_classes=num_classes, device=logits_f.device)
        )
        new_states: list[Any] = []
        last_soft = soft_f
        curr_in = logits_f
        last_out: PostProcessOutput | None = None

        for stage, st in zip(self.active_steps, stage_states):
            out_s, new_st = stage.step(curr_in, state=st, prev_soft_chunk=last_soft)
            new_states.append(new_st)
            if stage.produces_soft_scores:
                last_soft = out_s.soft_logits
                curr_in = out_s.soft_logits
            else:
                curr_in = out_s.decision_logits
            last_out = out_s

        assert last_out is not None
        return (
            PostProcessOutput(
                soft_logits=last_soft,
                decision_logits=last_out.decision_logits,
                counts=last_out.counts,
                metadata={"steps": [s.resolved_tag for s in self.active_steps]},
            ),
            new_states,
        )

    def process_recording(
        self,
        logits: torch.Tensor,
        prev_soft_logits: torch.Tensor | None = None,
    ) -> PostProcessOutput:
        """Executes the full post-processing cascade on one complete recording."""
        logits_f, soft_f = self._validate_logits_tensor(logits, prev_soft_logits)
        if not self.active_steps:
            counts = (
                torch.argmax(logits_f, dim=-1).to(dtype=torch.int64)
                if logits_f.shape[0] > 0
                else torch.zeros((0,), dtype=torch.int64, device=logits_f.device)
            )
            return PostProcessOutput(soft_logits=soft_f, decision_logits=logits_f, counts=counts)

        last_soft = soft_f
        curr_in = logits_f
        last_out: PostProcessOutput | None = None
        for stage in self.active_steps:
            out_s = stage.process_recording(curr_in, prev_soft_logits=last_soft)
            if stage.produces_soft_scores:
                last_soft = out_s.soft_logits
                curr_in = out_s.soft_logits
            else:
                curr_in = out_s.decision_logits
            last_out = out_s

        assert last_out is not None
        return PostProcessOutput(
            soft_logits=last_soft,
            decision_logits=last_out.decision_logits,
            counts=last_out.counts,
            metadata={"steps": [s.resolved_tag for s in self.active_steps]},
        )
