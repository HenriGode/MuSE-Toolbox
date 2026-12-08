"""Callback for verifying strict frame/sample causality and measuring algorithmic latency."""

import logging
from typing import Any

import torch
from lightning.pytorch import Callback, LightningModule, Trainer

from muse_toolbox.callbacks.profile_utils import (
    build_default_mic_pos,
    is_callback_enabled,
    log_summary_dict,
    resolve_profile_context,
    sync_combined_end_to_end_latency,
)

log = logging.getLogger(__name__)


class CausalityCheckCallback(Callback):
    """Measures exact input-output algorithmic latency and verifies causal constraints.

    Combines:
    1. **Autograd Input-Output Jacobian Probing** across initial and mid-window output
       frames (spanning all ``subsample`` phases) to measure exact look-ahead samples,
       ZOH update staleness, and worst-case sample-to-label waiting time.
    2. **Future-Perturbation Cross-Check** in ``torch.no_grad()`` to catch any hidden
       non-differentiable (e.g., ``.detach()``) future leakage.
    """

    def __init__(
        self,
        allowed_lookahead_s: float = 0.0,
        strict_on_causal_model: bool = True,
        eval_window_s: float | None = None,
        default_num_channels: int = 8,
        grad_rel_tol: float = 3e-7,
        grad_abs_tol: float = 5e-8,
        perturbation_abs_tol: float = 1e-4,
        allowed_latency_s: float | None = None,
    ) -> None:
        """Initializes the causality and algorithmic latency verification callback.

        Args:
            allowed_lookahead_s (float, optional): Maximum allowed future look-ahead
                beyond the current STFT frame's right edge in seconds. Defaults to ``0.0``
                (strictly causal).
            strict_on_causal_model (bool, optional): If ``True``, raises a
                ``RuntimeError`` when a model declared causal violates
                ``allowed_lookahead_s``. Non-causal models only log their measured
                latency. Defaults to ``True``.
            eval_window_s (float | None, optional): Probe signal duration in seconds.
                When ``None``, resolved from the DataModule's ``eval_chunk_length_s``
                (fallback ``3.0 s``). Defaults to ``None``.
            default_num_channels (int, optional): Fallback channel count if neither
                model nor DataModule exposes it. Defaults to ``8``.
            grad_rel_tol (float, optional): Relative gradient threshold against the
                per-frame peak input gradient. Defaults to ``3e-7``.
            grad_abs_tol (float, optional): Absolute gradient floor above float32 FFT
                roundoff noise. Defaults to ``5e-8``.
            perturbation_abs_tol (float, optional): Maximum allowed output delta on
                ``t <= t_cut`` when perturbing future samples ``>= l_cut``.
                Defaults to ``1e-4``.
            allowed_latency_s (float | None, optional): Deprecated legacy alias for
                total sample-to-label latency; mapped to ``allowed_lookahead_s`` if
                provided while ``allowed_lookahead_s == 0.0``. Defaults to ``None``.
        """
        super().__init__()
        self.allowed_lookahead_s = float(allowed_lookahead_s)
        self._legacy_allowed_latency_s = (
            float(allowed_latency_s) if allowed_latency_s is not None else None
        )
        self.strict_on_causal_model = bool(strict_on_causal_model)
        self.eval_window_s = eval_window_s
        self.default_num_channels = int(default_num_channels)
        self.grad_rel_tol = float(grad_rel_tol)
        self.grad_abs_tol = float(grad_abs_tol)
        self.perturbation_abs_tol = float(perturbation_abs_tol)
        self._has_run = False

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Runs causality verification once at the start of training."""
        self._run_causality_and_latency_check(trainer, pl_module)

    def on_validation_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Runs causality verification before standalone validation if not yet executed."""
        from lightning.pytorch.trainer.states import TrainerFn

        if (
            trainer.state.fn == TrainerFn.VALIDATING
            and not getattr(trainer, "sanity_checking", False)
        ):
            self._run_causality_and_latency_check(trainer, pl_module)

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Runs causality verification before testing if not yet executed."""
        self._run_causality_and_latency_check(trainer, pl_module)

    @staticmethod
    def _extract_output_tensor(
        out: Any,
        hop_length: int,
        frame_shift_s: float,
        fs: int,
    ) -> tuple[torch.Tensor | None, int, float]:
        """Normalizes model output to ``(B, T_out, C_out)`` and returns step resolution.

        Args:
            out (Any): Forward pass output dictionary or tensor.
            hop_length (int): STFT hop length in samples.
            frame_shift_s (float): STFT frame shift in seconds.
            fs (int): Audio sampling rate in Hz.

        Returns:
            tuple[torch.Tensor | None, int, float]: Normalized output tensor,
                output step hop in samples, and framing wait in seconds.
        """
        if not isinstance(out, dict):
            return None, hop_length, frame_shift_s
        if "estimates" in out and isinstance(out["estimates"], torch.Tensor):
            return out["estimates"], hop_length, frame_shift_s
        if "input_proc" in out and isinstance(out["input_proc"], torch.Tensor):
            return out["input_proc"].transpose(1, 2), 1, 1.0 / float(fs)
        return None, hop_length, frame_shift_s

    def _run_causality_and_latency_check(
        self, trainer: Trainer | None, pl_module: LightningModule
    ) -> None:
        """Executes Jacobian + future-perturbation causality check once per run."""
        if self._has_run:
            return
        if not is_callback_enabled(pl_module, "check_causality", default=True):
            log.info("Causality check disabled for this model (check_causality=False).")
            self._has_run = True
            return

        ctx = resolve_profile_context(
            trainer=trainer,
            pl_module=pl_module,
            eval_window_s=self.eval_window_s,
            default_num_channels=self.default_num_channels,
        )
        num_channels: int = ctx["num_channels"]
        fs: int = ctx["fs"]
        hop_length: int = ctx["hop_length"]
        frame_length_s: float = ctx["frame_length_s"]
        frame_shift_s: float = ctx["frame_shift_s"]
        eval_window_s: float = ctx["eval_window_s"]
        eval_hop_s: float = ctx["eval_hop_s"]
        num_samples: int = ctx["num_samples"]

        allowed_lookahead_s = self.allowed_lookahead_s
        if self._legacy_allowed_latency_s is not None and allowed_lookahead_s == 0.0:
            allowed_lookahead_s = max(
                0.0, self._legacy_allowed_latency_s - frame_shift_s
            )

        device = pl_module.device
        original_training = pl_module.training
        fork_devices = [device] if device.type == "cuda" else []

        est = getattr(pl_module, "source_count_estimator", None)
        subsample = int(getattr(est, "subsample", 1) or 1)
        declared_causal = bool(
            getattr(pl_module, "estimator_causal", False)
            or getattr(est, "causal", False)
        )
        stitch_mode = (
            pl_module.get_active_eval_stitch_mode()
            if hasattr(pl_module, "get_active_eval_stitch_mode")
            else "none"
        )

        pl_module.eval()
        pl_module.zero_grad(set_to_none=True)

        try:
            with torch.random.fork_rng(devices=fork_devices):
                torch.manual_seed(42)
                with torch.amp.autocast(device_type=device.type, enabled=False):
                    # 1. Exact Autograd Input-Output Jacobian Probe
                    x = (
                        torch.randn(
                            1,
                            num_channels,
                            num_samples,
                            device=device,
                            dtype=torch.float32,
                        )
                        * 0.2
                    ).requires_grad_(True)
                    batch = {
                        "input": x,
                        "mic_lengths": torch.tensor(
                            [num_channels], dtype=torch.long, device=device
                        ),
                        "time_lengths": torch.tensor(
                            [num_samples], dtype=torch.long, device=device
                        ),
                        "mic_pos": build_default_mic_pos(
                            num_channels, batch_size=1, device=device
                        ),
                        "meta": {},
                    }
                    out = pl_module(batch)
                    out_tensor, step_hop, stft_framing_wait_s = (
                        self._extract_output_tensor(out, hop_length, frame_shift_s, fs)
                    )
                    if out_tensor is None or out_tensor.shape[1] < 1:
                        log.warning(
                            "CausalityCheckCallback could not extract a valid output tensor."
                        )
                        self._has_run = True
                        return

                    t_out = int(out_tensor.shape[1])
                    init_end = min(t_out, max(2, subsample + 2))
                    mid_base = (
                        (t_out // 2) // max(1, subsample)
                    ) * max(1, subsample)
                    mid_end = min(t_out, mid_base + max(1, subsample))
                    probe_t = sorted(
                        set(range(0, init_end)) | set(range(mid_base, mid_end))
                    )

                    proj_w = torch.randn(
                        out_tensor.shape[-1], device=device, dtype=torch.float32
                    )
                    small_mask = proj_w.abs() < 0.1
                    if bool(small_mask.any()):
                        proj_w = torch.where(
                            small_mask,
                            torch.sign(proj_w + 1e-3) * 0.25,
                            proj_w,
                        )

                    lookahead_samples_list: list[int] = []
                    lookahead_frames_list: list[int] = []
                    staleness_samples_list: list[int] = []
                    sample_wait_samples_list: list[int] = []
                    l_max_map: dict[int, int] = {}

                    for idx, t in enumerate(probe_t):
                        scalar = (out_tensor[0, t].float() * proj_w).sum()
                        grad_x = torch.autograd.grad(
                            scalar,
                            x,
                            retain_graph=(idx < len(probe_t) - 1),
                            allow_unused=True,
                        )[0]

                        causal_right_edge = (t + 1) * step_hop - 1
                        hop_start_sample = t * step_hop

                        if grad_x is None:
                            l_max = causal_right_edge
                        else:
                            g_profile = grad_x[0].abs().amax(dim=0)
                            g_peak = float(g_profile.max().item())
                            if g_peak <= 0.0:
                                l_max = causal_right_edge
                            else:
                                thr = max(
                                    self.grad_abs_tol, self.grad_rel_tol * g_peak
                                )
                                nz = torch.nonzero(
                                    g_profile > thr, as_tuple=False
                                ).squeeze(-1)
                                l_max = (
                                    int(nz.max().item())
                                    if nz.numel() > 0
                                    else causal_right_edge
                                )

                        l_max_map[t] = l_max
                        lookahead_samps_t = max(0, l_max - causal_right_edge)
                        lookahead_frames_t = max(0, (l_max // step_hop) - t)
                        staleness_samps_t = max(0, causal_right_edge - l_max)
                        sample_wait_samps_t = max(0, l_max - hop_start_sample + 1)

                        lookahead_samples_list.append(lookahead_samps_t)
                        lookahead_frames_list.append(lookahead_frames_t)
                        staleness_samples_list.append(staleness_samps_t)
                        sample_wait_samples_list.append(sample_wait_samps_t)

                    del out, out_tensor, x

                    max_lookahead_samples = max(lookahead_samples_list)
                    max_lookahead_frames = max(lookahead_frames_list)
                    zoh_update_lag_ms = 1000.0 * max(staleness_samples_list) / float(fs)
                    max_sample_wait_samples = max(sample_wait_samples_list)

                    # 2. Future-Perturbation Cross-Check (catches detached future leaks)
                    t_cut = min(t_out - 2, max(0, t_out // 2))
                    l_cut = (t_cut + 1) * step_hop
                    perturbation_max_abs_diff = 0.0
                    perturbation_causal_pass = True
                    jacobian_perturbation_consistent = True

                    if t_out >= 2 and l_cut < num_samples:
                        with torch.no_grad():
                            x_base = (
                                torch.randn(
                                    1,
                                    num_channels,
                                    num_samples,
                                    device=device,
                                    dtype=torch.float32,
                                )
                                * 0.2
                            )
                            x_pert = x_base.clone()
                            x_pert[:, :, l_cut:] = (
                                torch.randn_like(x_pert[:, :, l_cut:]) * 0.2
                            )

                            default_pos = build_default_mic_pos(
                                num_channels, batch_size=1, device=device
                            )
                            y_base, _, _ = self._extract_output_tensor(
                                pl_module(
                                    {
                                        "input": x_base,
                                        "mic_lengths": torch.tensor(
                                            [num_channels],
                                            dtype=torch.long,
                                            device=device,
                                        ),
                                        "time_lengths": torch.tensor(
                                            [num_samples],
                                            dtype=torch.long,
                                            device=device,
                                        ),
                                        "mic_pos": default_pos,
                                        "meta": {},
                                    }
                                ),
                                hop_length,
                                frame_shift_s,
                                fs,
                            )
                            y_pert, _, _ = self._extract_output_tensor(
                                pl_module(
                                    {
                                        "input": x_pert,
                                        "mic_lengths": torch.tensor(
                                            [num_channels],
                                            dtype=torch.long,
                                            device=device,
                                        ),
                                        "time_lengths": torch.tensor(
                                            [num_samples],
                                            dtype=torch.long,
                                            device=device,
                                        ),
                                        "mic_pos": default_pos,
                                        "meta": {},
                                    }
                                ),
                                hop_length,
                                frame_shift_s,
                                fs,
                            )

                            if y_base is not None and y_pert is not None:
                                diff_prefix = (
                                    y_pert[:, : t_cut + 1] - y_base[:, : t_cut + 1]
                                ).abs()
                                perturbation_max_abs_diff = float(
                                    diff_prefix.max().item()
                                )
                                perturbation_causal_pass = (
                                    perturbation_max_abs_diff <= self.perturbation_abs_tol
                                )

                                jac_no_leak = all(
                                    l_max_map[t] < l_cut
                                    for t in probe_t
                                    if t <= t_cut
                                )
                                if jac_no_leak and not perturbation_causal_pass:
                                    jacobian_perturbation_consistent = False
                                    diff_per_t = diff_prefix[0].amax(dim=-1)
                                    leaked_ts = torch.nonzero(
                                        diff_per_t > self.perturbation_abs_tol,
                                        as_tuple=False,
                                    ).squeeze(-1)
                                    if leaked_ts.numel() > 0:
                                        t_earliest = int(leaked_ts.min().item())
                                        pert_lookahead = max(
                                            1,
                                            l_cut - ((t_earliest + 1) * step_hop - 1),
                                        )
                                        max_lookahead_samples = max(
                                            max_lookahead_samples, pert_lookahead
                                        )
                                        max_lookahead_frames = max(
                                            max_lookahead_frames,
                                            max(1, (l_cut // step_hop) - t_earliest),
                                        )
                                        max_sample_wait_samples = max(
                                            max_sample_wait_samples,
                                            l_cut - t_earliest * step_hop + 1,
                                        )
        finally:
            pl_module.zero_grad(set_to_none=True)
            pl_module.train(original_training)

        measured_lookahead_ms = 1000.0 * float(max_lookahead_samples) / float(fs)
        stft_framing_latency_ms = 1000.0 * float(stft_framing_wait_s)
        max_sample_to_label_alg_latency_ms = (
            1000.0 * float(max_sample_wait_samples) / float(fs)
        )

        allowed_lookahead_samples = int(round(allowed_lookahead_s * fs))
        is_strictly_causal = (max_lookahead_samples == 0) and perturbation_causal_pass
        satisfies_allowed_lookahead = (
            max_lookahead_samples <= allowed_lookahead_samples
        ) and (perturbation_causal_pass if allowed_lookahead_samples == 0 else True)

        if is_strictly_causal:
            streaming_sample_to_label_latency_ms = max_sample_to_label_alg_latency_ms
        else:
            streaming_sample_to_label_latency_ms = max(
                max_sample_to_label_alg_latency_ms, 1000.0 * eval_window_s
            )

        if stitch_mode == "overlap_avg" or not is_strictly_causal:
            chunked_eval_max_latency_ms = 1000.0 * eval_window_s
        else:
            chunked_eval_max_latency_ms = 1000.0 * eval_hop_s

        causality_metrics: dict[str, Any] = {
            "is_strictly_causal": bool(is_strictly_causal),
            "declared_causal": bool(declared_causal),
            "satisfies_allowed_lookahead": bool(satisfies_allowed_lookahead),
            "allowed_lookahead_ms": 1000.0 * allowed_lookahead_s,
            "stft_frame_length_ms": 1000.0 * frame_length_s,
            "stft_frame_shift_ms": 1000.0 * frame_shift_s,
            "stft_framing_latency_ms": stft_framing_latency_ms,
            "subsample_factor": subsample,
            "zoh_update_lag_ms": zoh_update_lag_ms if is_strictly_causal else 0.0,
            "measured_lookahead_samples": int(max_lookahead_samples),
            "measured_lookahead_frames": int(max_lookahead_frames),
            "measured_lookahead_ms": measured_lookahead_ms,
            "max_sample_to_label_alg_latency_ms": max_sample_to_label_alg_latency_ms,
            "streaming_sample_to_label_latency_ms": streaming_sample_to_label_latency_ms,
            "eval_window_s": eval_window_s,
            "eval_hop_s": eval_hop_s,
            "eval_stitch_mode": str(stitch_mode),
            "chunked_eval_max_latency_ms": chunked_eval_max_latency_ms,
            "perturbation_max_abs_diff": perturbation_max_abs_diff,
            "jacobian_perturbation_consistent": bool(jacobian_perturbation_consistent),
        }

        setattr(pl_module, "causality_metrics", causality_metrics)
        sync_combined_end_to_end_latency(pl_module)
        log_summary_dict(trainer, "causality", causality_metrics)

        table = f"""
        +-----------------------------------------+-------------------------+
        |     Causality & Algorithmic Latency     |          Value          |
        +-----------------------------------------+-------------------------+
        | Declared Causal                         | {str(declared_causal):<23} |
        | Strictly Causal (Verified)              | {str(is_strictly_causal):<23} |
        | Jacobian / Perturbation Consistent      | {str(jacobian_perturbation_consistent):<23} |
        | STFT Framing Wait (Hop)                 | {f"{stft_framing_latency_ms:.2f} ms":<23} |
        | Measured Look-Ahead                     | {f"{measured_lookahead_ms:.2f} ms ({max_lookahead_samples} samp)":<23} |
        | ZOH Update Lag (Subsample={subsample:<2})           | {f"{causality_metrics['zoh_update_lag_ms']:.2f} ms":<23} |
        | Max Sample-to-Label Alg. Latency        | {f"{max_sample_to_label_alg_latency_ms:.2f} ms":<23} |
        | Streaming Sample-to-Label Latency       | {f"{streaming_sample_to_label_latency_ms:.2f} ms":<23} |
        | Chunked Eval Max Latency ({stitch_mode})  | {f"{chunked_eval_max_latency_ms:.2f} ms":<23} |
        | Future Perturbation Max |Delta|         | {f"{perturbation_max_abs_diff:.3e}":<23} |
        +-----------------------------------------+-------------------------+
        """
        log.info("\n" + table)
        self._has_run = True

        if declared_causal and not satisfies_allowed_lookahead:
            msg = (
                f"Causality violation detected for causal model: "
                f"measured_lookahead={measured_lookahead_ms:.2f} ms "
                f"(allowed={1000.0 * allowed_lookahead_s:.2f} ms), "
                f"perturbation_max_abs_diff={perturbation_max_abs_diff:.3e}."
            )
            log.error(msg)
            if self.strict_on_causal_model:
                raise RuntimeError(msg)
