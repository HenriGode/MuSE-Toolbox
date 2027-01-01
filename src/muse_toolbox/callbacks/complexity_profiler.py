"""Callback for profiling model parameters, exact FLOPs/MACs, latency, RTF, and memory."""

import gc
import logging
import math
import time
import tracemalloc
from typing import Any

import numpy as np
import torch
from lightning.pytorch import Callback, LightningModule, Trainer
from torch.utils.flop_counter import FlopCounterMode

from muse_toolbox.callbacks.profile_utils import (
    build_default_mic_pos,
    is_callback_enabled,
    log_summary_dict,
    resolve_profile_context,
    sync_combined_end_to_end_latency,
)
from muse_toolbox.utils.format_utils import (
    format_flops,
    format_memory,
    format_parameters,
    format_time,
)

log = logging.getLogger(__name__)


def _count_params(module: Any) -> int:
    """Counts total parameters on an optional submodule."""
    if module is None or not isinstance(module, torch.nn.Module):
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def _reset_stitch_state(pl_module: LightningModule, step_type: str = "predict") -> None:
    """Resets sliding-window stitching state safely on the module if present."""
    overlap_state = getattr(pl_module, "_eval_overlap_state", None)
    if isinstance(overlap_state, dict) and step_type in overlap_state:
        overlap_state[step_type] = None


def _build_sequential_chunk_batches(
    num_chunks: int,
    num_channels: int,
    num_samples: int,
    hop_samples: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Builds consecutive sliding-window chunks (batch_size=1) from one recording."""
    total_len = num_samples + max(0, num_chunks - 1) * hop_samples
    recording = torch.randn(1, num_channels, total_len, device=device) * 0.2
    mic_lengths = torch.tensor([num_channels], dtype=torch.long, device=device)
    time_lengths = torch.tensor([num_samples], dtype=torch.long, device=device)
    mic_pos = build_default_mic_pos(num_channels, batch_size=1, device=device)

    batches: list[dict[str, Any]] = []
    for k in range(num_chunks):
        start_sample = k * hop_samples
        chunk_audio = recording[:, :, start_sample : start_sample + num_samples].contiguous()
        batches.append(
            {
                "input": chunk_audio,
                "mic_lengths": mic_lengths,
                "time_lengths": time_lengths,
                "mic_pos": mic_pos,
                "meta": {
                    "recording_id": ["__profile_rec__"],
                    "start_sample": [start_sample],
                    "hop_samples": [hop_samples],
                    "is_last_chunk": [k == num_chunks - 1],
                },
            }
        )
    return batches


def _run_stitched_inference_step(
    pl_module: LightningModule, batch: dict[str, Any]
) -> Any:
    """Executes one inference forward pass plus sliding-window stitching if supported."""
    out = pl_module(batch)
    prepare_fn = getattr(pl_module, "_prepare_eval_estimates_and_targets", None)
    if callable(prepare_fn) and isinstance(out, dict):
        return prepare_fn(out, "predict", dataloader_idx=0)
    return out


class ComplexityProfilerCallback(Callback):
    """Profiles parameters, exact DNN + STFT FLOPs/MACs, stitched RTF, and peak memory."""

    def __init__(
        self,
        warmup_steps: int = 2,
        active_steps: int = 10,
        cpu_warmup_steps: int = 1,
        cpu_active_steps: int = 10,
        eval_window_s: float | None = None,
        default_num_channels: int = 8,
        profile_cpu: bool = True,
    ) -> None:
        """Initializes the complexity profiler callback.

        Args:
            warmup_steps (int, optional): Warmup iterations before GPU stitched timing.
                Defaults to ``2``.
            active_steps (int, optional): Number of consecutive sliding-window chunks
                of a single scenario timed for GPU inference latency. Defaults to ``10``.
            cpu_warmup_steps (int, optional): Warmup iterations before CPU 1-thread
                stitched timing. Defaults to ``1``.
            cpu_active_steps (int, optional): Number of consecutive sliding-window
                chunks of a single scenario timed for CPU 1-thread inference latency.
                Defaults to ``10``.
            eval_window_s (float | None, optional): Evaluation window duration in
                seconds overriding the DataModule's ``eval_chunk_length_s``.
                Defaults to ``None``.
            default_num_channels (int, optional): Fallback microphone count if neither
                model nor DataModule exposes it. Defaults to ``8``.
            profile_cpu (bool, optional): Whether to benchmark single-thread CPU
                inference latency and RTF. Defaults to ``True``.
        """
        super().__init__()
        self.warmup_steps = max(0, int(warmup_steps))
        self.active_steps = max(1, int(active_steps))
        self.cpu_warmup_steps = max(0, int(cpu_warmup_steps))
        self.cpu_active_steps = max(1, int(cpu_active_steps))
        self.eval_window_s = eval_window_s
        self.default_num_channels = int(default_num_channels)
        self.profile_cpu = bool(profile_cpu)
        self._has_profiled = False
        self._has_reset_train_peak = False
        self._train_peak_gpu_alloc_bytes = 0
        self._train_peak_gpu_reserved_bytes = 0

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Profiles model complexity once at the start of training."""
        self._has_reset_train_peak = False
        self._compute_complexity_metrics(trainer, pl_module)

    def on_validation_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Profiles model complexity before standalone validation if not yet executed."""
        from lightning.pytorch.trainer.states import TrainerFn

        if (
            trainer.state.fn == TrainerFn.VALIDATING
            and not getattr(trainer, "sanity_checking", False)
        ):
            self._compute_complexity_metrics(trainer, pl_module)

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Profiles model complexity before testing if not yet executed."""
        self._compute_complexity_metrics(trainer, pl_module)

    def on_train_epoch_start(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Resets CUDA peak memory stats once on the first training epoch of a fit."""
        if (
            not self._has_reset_train_peak
            and torch.cuda.is_available()
            and pl_module.device.type == "cuda"
        ):
            torch.cuda.reset_peak_memory_stats(pl_module.device)
            self._has_reset_train_peak = True

    def on_train_epoch_end(
        self, trainer: Trainer, pl_module: LightningModule
    ) -> None:
        """Tracks true training peak GPU memory across epochs."""
        if not (torch.cuda.is_available() and pl_module.device.type == "cuda"):
            return
        alloc_peak = int(torch.cuda.max_memory_allocated(pl_module.device))
        res_peak = int(torch.cuda.max_memory_reserved(pl_module.device))
        self._train_peak_gpu_alloc_bytes = max(
            self._train_peak_gpu_alloc_bytes, alloc_peak
        )
        self._train_peak_gpu_reserved_bytes = max(
            self._train_peak_gpu_reserved_bytes, res_peak
        )

        comp = getattr(pl_module, "complexity_metrics", None)
        if isinstance(comp, dict):
            comp["gpu_train_peak_alloc_mb"] = self._train_peak_gpu_alloc_bytes / (
                1024.0**2
            )
            comp["gpu_train_peak_reserved_mb"] = self._train_peak_gpu_reserved_bytes / (
                1024.0**2
            )
            log_summary_dict(trainer, "complexity", comp)

    def _compute_complexity_metrics(
        self, trainer: Trainer | None, pl_module: LightningModule
    ) -> None:
        """Measures parameters, FLOPs/MACs, CPU/GPU latency, RTF, and memory."""
        if self._has_profiled:
            return
        if not is_callback_enabled(
            pl_module, "compute_complexity_metrics", default=True
        ):
            log.info(
                "Complexity profiling disabled for this model "
                "(compute_complexity_metrics=False)."
            )
            self._has_profiled = True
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
        nfft: int = ctx["nfft"]
        eval_window_s: float = ctx["eval_window_s"]
        eval_hop_s: float = ctx["eval_hop_s"]
        num_samples: int = ctx["num_samples"]

        log.info(
            "Profiling computational complexity (window=%.2fs, hop=%.2fs, M=%d, fs=%d Hz)...",
            eval_window_s,
            eval_hop_s,
            num_channels,
            fs,
        )

        # 1. Parameter counts and static weight memory
        total_params = int(sum(p.numel() for p in pl_module.parameters()))
        trainable_params = int(
            sum(p.numel() for p in pl_module.parameters() if p.requires_grad)
        )
        fe_params = _count_params(getattr(pl_module, "feature_extractor", None))
        cond_fe_params = _count_params(
            getattr(pl_module, "cond_feature_extractor", None)
        )
        est_obj = getattr(pl_module, "source_count_estimator", None) or getattr(
            pl_module, "rtf_estimator", None
        )
        est_params = _count_params(est_obj)
        model_weights_fp32_mb = total_params * 4.0 / (1024.0**2)
        model_weights_fp16_mb = total_params * 2.0 / (1024.0**2)

        original_device = pl_module.device
        original_mode = pl_module.training
        original_num_threads = torch.get_num_threads()
        pl_module.eval()

        dnn_flops_per_window = 0
        stft_flops_per_window = 0
        cpu_times_ms: list[float] = []
        cpu_infer_peak_alloc_mb = 0.0
        gpu_times_ms: list[float] = []
        gpu_infer_peak_alloc_mb = 0.0
        gpu_infer_peak_reserved_mb = 0.0
        gpu_infer_activation_mb = 0.0

        try:
            # 2. Exact DNN FLOPs (FlopCounterMode) + Analytical STFT FLOPs on CPU
            pl_module.to("cpu")
            eval_hop_samples = max(hop_length, int(round(eval_hop_s * fs)))
            cpu_chunks = _build_sequential_chunk_batches(
                num_chunks=max(self.cpu_active_steps, 1),
                num_channels=num_channels,
                num_samples=num_samples,
                hop_samples=eval_hop_samples,
                device=torch.device("cpu"),
            )
            cpu_batch = cpu_chunks[0]

            with torch.no_grad():
                _reset_stitch_state(pl_module, "predict")
                with FlopCounterMode(display=False) as fc:
                    _ = pl_module(cpu_batch)
                dnn_flops_per_window = int(fc.get_total_flops())
                _reset_stitch_state(pl_module, "predict")

            tf = getattr(pl_module, "transform", None)
            if tf is not None:
                m_stft = (
                    1
                    if bool(getattr(pl_module, "is_single_channel_system", False))
                    else num_channels
                )
                n_frames = num_samples // hop_length
                stft_flops_per_window = int(
                    round(
                        float(m_stft)
                        * float(n_frames)
                        * (
                            float(nfft)
                            + 2.5 * float(nfft) * math.log2(max(2, int(nfft)))
                        )
                    )
                )

            # 3. Single-thread CPU sequential stitched inference timing & peak alloc
            if self.profile_cpu:
                torch.set_num_threads(1)
                with torch.no_grad():
                    for _ in range(self.cpu_warmup_steps):
                        _reset_stitch_state(pl_module, "predict")
                        _ = _run_stitched_inference_step(pl_module, cpu_batch)

                    _reset_stitch_state(pl_module, "predict")
                    was_tracing = tracemalloc.is_tracing()
                    if not was_tracing:
                        tracemalloc.start()
                    else:
                        tracemalloc.reset_peak()

                    for chunk_batch in cpu_chunks:
                        t0 = time.perf_counter()
                        _ = _run_stitched_inference_step(pl_module, chunk_batch)
                        t1 = time.perf_counter()
                        cpu_times_ms.append((t1 - t0) * 1000.0)

                    _reset_stitch_state(pl_module, "predict")
                    _, peak_traced_bytes = tracemalloc.get_traced_memory()
                    if not was_tracing:
                        tracemalloc.stop()
                    cpu_infer_peak_alloc_mb = float(peak_traced_bytes) / (1024.0**2)

            # 4. GPU sequential stitched inference timing under trainer precision & peak VRAM
            if torch.cuda.is_available():
                cuda_device = (
                    original_device
                    if original_device.type == "cuda"
                    else torch.device("cuda", 0)
                )
                precision_str = str(getattr(trainer, "precision", "32")) if trainer else "32"
                use_amp = ("16" in precision_str) or ("bf16" in precision_str)
                amp_dtype = torch.bfloat16 if "bf16" in precision_str else torch.float16

                pl_module.to(cuda_device)
                gpu_chunks = _build_sequential_chunk_batches(
                    num_chunks=max(self.active_steps, 1),
                    num_channels=num_channels,
                    num_samples=num_samples,
                    hop_samples=eval_hop_samples,
                    device=cuda_device,
                )
                gpu_warmup_batch = gpu_chunks[0]

                with torch.no_grad():
                    with torch.amp.autocast(
                        device_type="cuda", dtype=amp_dtype, enabled=use_amp
                    ):
                        for _ in range(self.warmup_steps):
                            _reset_stitch_state(pl_module, "predict")
                            _ = _run_stitched_inference_step(pl_module, gpu_warmup_batch)

                        _reset_stitch_state(pl_module, "predict")
                        torch.cuda.synchronize(cuda_device)
                        static_alloc_bytes = int(
                            torch.cuda.memory_allocated(cuda_device)
                        )
                        torch.cuda.reset_peak_memory_stats(cuda_device)

                        for chunk_batch in gpu_chunks:
                            ev_start = torch.cuda.Event(enable_timing=True)
                            ev_end = torch.cuda.Event(enable_timing=True)
                            ev_start.record()
                            _ = _run_stitched_inference_step(pl_module, chunk_batch)
                            ev_end.record()
                            torch.cuda.synchronize(cuda_device)
                            gpu_times_ms.append(float(ev_start.elapsed_time(ev_end)))

                        _reset_stitch_state(pl_module, "predict")
                        peak_alloc_bytes = int(
                            torch.cuda.max_memory_allocated(cuda_device)
                        )
                        peak_res_bytes = int(
                            torch.cuda.max_memory_reserved(cuda_device)
                        )
                        gpu_infer_peak_alloc_mb = peak_alloc_bytes / (1024.0**2)
                        gpu_infer_peak_reserved_mb = peak_res_bytes / (1024.0**2)
                        gpu_infer_activation_mb = max(
                            0.0,
                            (peak_alloc_bytes - static_alloc_bytes) / (1024.0**2),
                        )
        finally:
            _reset_stitch_state(pl_module, "predict")
            torch.set_num_threads(original_num_threads)
            pl_module.to(original_device)
            pl_module.train(original_mode)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        total_flops_per_window = dnn_flops_per_window + stft_flops_per_window
        total_macs_per_window = float(total_flops_per_window) / 2.0
        overlap_factor = float(eval_window_s) / float(eval_hop_s)

        dnn_gflops_per_sec = (float(dnn_flops_per_window) / 1e9) / eval_window_s
        stft_gflops_per_sec = (float(stft_flops_per_window) / 1e9) / eval_window_s
        gflops_per_sec = (float(total_flops_per_window) / 1e9) / eval_window_s
        gmacs_per_sec = (total_macs_per_window / 1e9) / eval_window_s
        gflops_per_sec_effective = gflops_per_sec * overlap_factor
        gmacs_per_sec_effective = gmacs_per_sec * overlap_factor

        cpu_arr = np.asarray(cpu_times_ms, dtype=np.float64)
        cpu_1t_time_ms_mean = float(cpu_arr.mean()) if cpu_arr.size else 0.0
        cpu_1t_time_ms_p50 = float(np.percentile(cpu_arr, 50)) if cpu_arr.size else 0.0
        cpu_1t_time_ms_p95 = float(np.percentile(cpu_arr, 95)) if cpu_arr.size else 0.0
        cpu_stitched_audio_s = (
            eval_window_s + max(0, int(cpu_arr.size) - 1) * eval_hop_s
            if cpu_arr.size
            else 0.0
        )
        rtf_cpu_1t = (cpu_1t_time_ms_mean / 1000.0) / eval_window_s
        rtf_cpu_1t_effective = (cpu_1t_time_ms_mean / 1000.0) / eval_hop_s
        rtf_cpu_1t_stitched = (
            (float(cpu_arr.sum()) / 1000.0) / cpu_stitched_audio_s
            if cpu_stitched_audio_s > 0.0
            else 0.0
        )

        gpu_arr = np.asarray(gpu_times_ms, dtype=np.float64)
        gpu_time_ms_mean = float(gpu_arr.mean()) if gpu_arr.size else 0.0
        gpu_time_ms_p50 = float(np.percentile(gpu_arr, 50)) if gpu_arr.size else 0.0
        gpu_time_ms_p95 = float(np.percentile(gpu_arr, 95)) if gpu_arr.size else 0.0
        gpu_stitched_audio_s = (
            eval_window_s + max(0, int(gpu_arr.size) - 1) * eval_hop_s
            if gpu_arr.size
            else 0.0
        )
        rtf_gpu = (gpu_time_ms_mean / 1000.0) / eval_window_s
        rtf_gpu_effective = (gpu_time_ms_mean / 1000.0) / eval_hop_s
        rtf_gpu_stitched = (
            (float(gpu_arr.sum()) / 1000.0) / gpu_stitched_audio_s
            if gpu_stitched_audio_s > 0.0
            else 0.0
        )

        complexity_metrics: dict[str, Any] = {
            "num_channels": int(num_channels),
            "eval_window_s": float(eval_window_s),
            "eval_hop_s": float(eval_hop_s),
            "overlap_factor": float(overlap_factor),
            "cpu_stitched_chunks": int(cpu_arr.size),
            "gpu_stitched_chunks": int(gpu_arr.size),
            "total_params": total_params,
            "trainable_params": trainable_params,
            "feature_extractor_params": fe_params,
            "cond_feature_extractor_params": cond_fe_params,
            "estimator_params": est_params,
            "model_weights_fp32_mb": model_weights_fp32_mb,
            "model_weights_fp16_mb": model_weights_fp16_mb,
            "dnn_gflops_per_sec": dnn_gflops_per_sec,
            "stft_gflops_per_sec": stft_gflops_per_sec,
            "gflops_per_sec": gflops_per_sec,
            "gmacs_per_sec": gmacs_per_sec,
            "gflops_per_sec_effective": gflops_per_sec_effective,
            "gmacs_per_sec_effective": gmacs_per_sec_effective,
            "cpu_1t_time_ms_mean": cpu_1t_time_ms_mean,
            "cpu_1t_time_ms_p50": cpu_1t_time_ms_p50,
            "cpu_1t_time_ms_p95": cpu_1t_time_ms_p95,
            "rtf_cpu_1t": rtf_cpu_1t,
            "rtf_cpu_1t_effective": rtf_cpu_1t_effective,
            "rtf_cpu_1t_stitched": rtf_cpu_1t_stitched,
            "cpu_infer_peak_alloc_mb": cpu_infer_peak_alloc_mb,
            "gpu_time_ms_mean": gpu_time_ms_mean,
            "gpu_time_ms_p50": gpu_time_ms_p50,
            "gpu_time_ms_p95": gpu_time_ms_p95,
            "rtf_gpu": rtf_gpu,
            "rtf_gpu_effective": rtf_gpu_effective,
            "rtf_gpu_stitched": rtf_gpu_stitched,
            "gpu_infer_peak_alloc_mb": gpu_infer_peak_alloc_mb,
            "gpu_infer_peak_reserved_mb": gpu_infer_peak_reserved_mb,
            "gpu_infer_activation_mb": gpu_infer_activation_mb,
            "gpu_train_peak_alloc_mb": self._train_peak_gpu_alloc_bytes / (1024.0**2),
            "gpu_train_peak_reserved_mb": self._train_peak_gpu_reserved_bytes
            / (1024.0**2),
        }

        setattr(pl_module, "complexity_metrics", complexity_metrics)
        sync_combined_end_to_end_latency(pl_module)
        log_summary_dict(trainer, "complexity", complexity_metrics)

        param_str = format_parameters(trainable_params)
        wt_str = f"{model_weights_fp32_mb:.2f} MB (FP32)"
        gflops_str = format_flops(gflops_per_sec * 1e9) + "/s"
        gmacs_eff_str = format_flops(gmacs_per_sec_effective * 1e9) + "/s"
        cpu_time_str = format_time(cpu_1t_time_ms_mean / 1000.0, detailed=True)
        gpu_time_str = format_time(gpu_time_ms_mean / 1000.0, detailed=True)
        gpu_mem_str = format_memory(int(gpu_infer_peak_alloc_mb * (1024.0**2)))

        table = f"""
        +-----------------------------------------+-------------------------+
        |        Computational Complexity         |          Value          |
        +-----------------------------------------+-------------------------+
        | Trainable Parameters                    | {param_str:<23} |
        | Weight Footprint                        | {wt_str:<23} |
        | Window / Hop / Channels                 | {f"{eval_window_s:.1f}s / {eval_hop_s:.1f}s / M={num_channels}":<23} |
        | Compute Rate (Total)                    | {gflops_str:<23} |
        | Compute Rate (Effective MACs/s)         | {gmacs_eff_str:<23} |
        | CPU (1T) Mean Time / RTF / Eff. RTF     | {f"{cpu_time_str} / {rtf_cpu_1t:.4f} / {rtf_cpu_1t_effective:.4f}":<23} |
        | GPU Mean Time / RTF / Eff. RTF          | {f"{gpu_time_str} / {rtf_gpu:.4f} / {rtf_gpu_effective:.4f}":<23} |
        | GPU Infer Peak Alloc / Act. MB          | {f"{gpu_mem_str} / {gpu_infer_activation_mb:.2f} MB":<23} |
        +-----------------------------------------+-------------------------+
        """
        log.info("\n" + table)
        self._has_profiled = True
