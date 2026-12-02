"""Unit tests for CausalityCheckCallback, ComplexityProfilerCallback, and profile persistence."""

import json
import math
from pathlib import Path
from typing import Any

import lightning as pl
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from muse_toolbox.callbacks import (
    CausalityCheckCallback,
    ComplexityProfilerCallback,
    SaveTestResultsCallback,
)
from muse_toolbox.data.components.collate import raw_audio_collate_fn
from muse_toolbox.models.components.feature_extractors import (
    CSIPD_Feature_Extractor,
    LogMel_Feature_Extractor,
    WGMSC_Feature_Extractor,
)
from muse_toolbox.models.source_counting.estimators.transformer_estimator import (
    FusionTransformerEstimator,
    TransformerEstimator,
)
from muse_toolbox.models.source_counting.osc import OSCmodule
from muse_toolbox.utils import STFTtransform


def _make_transform(fs: int = 16000) -> STFTtransform:
    """Creates a canonical 25 ms / 10 ms causal STFT transform."""
    return STFTtransform(
        frame_length=0.025,
        frame_shift=0.010,
        sampling_frequency=fs,
        window_type="hann",
    )


class _TinyOscDataset(Dataset):
    """Minimal synthetic raw-audio dataset for Trainer integration tests."""

    def __init__(self, num_items: int, num_samples: int, fs: int = 16000) -> None:
        self.num_items = num_items
        self.num_samples = num_samples
        self.fs = fs

    def __len__(self) -> int:
        return self.num_items

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = torch.Generator().manual_seed(100 + idx)
        audio = torch.randn(1, self.num_samples, generator=rng) * 0.1
        sad_samples = torch.zeros(2, self.num_samples, dtype=torch.bool)
        sad_samples[0, self.num_samples // 4 :] = True
        num_frames = self.num_samples // 160
        source_count = torch.zeros(num_frames, dtype=torch.long)
        source_count[num_frames // 4 :] = 1
        return {
            "input": audio,
            "meta": {
                "scenario_id": idx,
                "recording_id": "rec_0",
                "num_mics": 1,
                "start_sample": 0,
                "hop_samples": self.num_samples // 2,
                "is_last_chunk": True,
                "sad_samples": sad_samples,
                "source_count": source_count,
            },
        }


class _TinyOscDataModule(pl.LightningDataModule):
    """Minimal LightningDataModule exposing eval_chunk_length_s and eval_min_context_s."""

    def __init__(self, eval_chunk_length_s: float = 3.0, eval_min_context_s: float = 1.5) -> None:
        super().__init__()
        self.eval_chunk_length_s = eval_chunk_length_s
        self.eval_min_context_s = eval_min_context_s
        self.chunk_length_s = eval_chunk_length_s
        self.min_context_s = eval_min_context_s

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            _TinyOscDataset(2, int(self.eval_chunk_length_s * 16000)),
            batch_size=1,
            collate_fn=raw_audio_collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            _TinyOscDataset(2, int(self.eval_chunk_length_s * 16000)),
            batch_size=1,
            collate_fn=raw_audio_collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            _TinyOscDataset(2, int(self.eval_chunk_length_s * 16000)),
            batch_size=1,
            collate_fn=raw_audio_collate_fn,
        )


def test_causal_osc_exact_latency_and_zoh_lag() -> None:
    """Verifies strict causality, 10 ms framing latency, and ZOH lag for S=1 and S=10."""
    tf = _make_transform()

    # 1. Single-channel LogMel with causal=True, subsample=1
    fe_mel = LogMel_Feature_Extractor(transform=tf, mode="ref", n_mels=40)
    est_s1 = TransformerEstimator(
        input_dim=40,
        transform=tf,
        max_sources=4,
        causal=True,
        chunk_size=7,
        subsample=1,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc_s1 = OSCmodule(
        transform=tf,
        feature_extractor=fe_mel,
        source_count_estimator=est_s1,
        check_causality=True,
        permute_channels=False,
    )
    cb_s1 = CausalityCheckCallback(eval_window_s=2.0)
    cb_s1.on_test_start(None, osc_s1)  # type: ignore[arg-type]
    m_s1 = osc_s1.causality_metrics
    assert m_s1["is_strictly_causal"] is True
    assert m_s1["measured_lookahead_samples"] == 0
    assert math.isclose(m_s1["measured_lookahead_ms"], 0.0, abs_tol=1e-6)
    assert math.isclose(m_s1["max_sample_to_label_alg_latency_ms"], 10.0, abs_tol=1e-6)
    assert math.isclose(m_s1["zoh_update_lag_ms"], 0.0, abs_tol=1e-6)
    assert m_s1["jacobian_perturbation_consistent"] is True

    # 2. Single-channel LogMel with causal=True, subsample=10 -> 90 ms ZOH lag
    est_s10 = TransformerEstimator(
        input_dim=40,
        transform=tf,
        max_sources=4,
        causal=True,
        chunk_size=7,
        subsample=10,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc_s10 = OSCmodule(
        transform=tf,
        feature_extractor=fe_mel,
        source_count_estimator=est_s10,
        check_causality=True,
        permute_channels=False,
    )
    cb_s10 = CausalityCheckCallback(eval_window_s=2.0)
    cb_s10.on_test_start(None, osc_s10)  # type: ignore[arg-type]
    m_s10 = osc_s10.causality_metrics
    assert m_s10["is_strictly_causal"] is True
    assert m_s10["measured_lookahead_samples"] == 0
    assert math.isclose(m_s10["max_sample_to_label_alg_latency_ms"], 10.0, abs_tol=1e-6)
    assert math.isclose(m_s10["zoh_update_lag_ms"], 90.0, abs_tol=1e-6)

    # 3. Multi-channel wGMSC with causal=True, subsample=10
    fe_wg = WGMSC_Feature_Extractor(
        transform=tf,
        smoothing_time_constant=0.1,
        whitening_time_constant=0.2,
        smoothing_time_constant_rev=0.1,
        whitening_time_constant_rev=0.2,
    )
    est_wg = TransformerEstimator(
        input_dim=fe_wg.feature_dim,
        transform=tf,
        max_sources=4,
        causal=True,
        chunk_size=7,
        subsample=10,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc_wg = OSCmodule(
        transform=tf,
        feature_extractor=fe_wg,
        source_count_estimator=est_wg,
        num_mics=4,
        check_causality=True,
        permute_channels=False,
    )
    cb_wg = CausalityCheckCallback(eval_window_s=2.0)
    cb_wg.on_test_start(None, osc_wg)  # type: ignore[arg-type]
    m_wg = osc_wg.causality_metrics
    assert m_wg["is_strictly_causal"] is True
    assert m_wg["measured_lookahead_samples"] == 0
    assert math.isclose(m_wg["max_sample_to_label_alg_latency_ms"], 10.0, abs_tol=1e-6)
    assert m_wg["jacobian_perturbation_consistent"] is True


def test_noncausal_cornell_baselines_latency_no_error() -> None:
    """Verifies non-causal single-stream and FiLM fusion models report ~3.0s latency cleanly."""
    tf = _make_transform()
    fe_mel = LogMel_Feature_Extractor(transform=tf, mode="ref", n_mels=40)

    est_nc = TransformerEstimator(
        input_dim=40,
        transform=tf,
        max_sources=4,
        causal=False,
        chunk_size=7,
        subsample=10,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc_nc = OSCmodule(
        transform=tf,
        feature_extractor=fe_mel,
        source_count_estimator=est_nc,
        check_causality=True,
        permute_channels=False,
    )
    cb_nc = CausalityCheckCallback(eval_window_s=3.0)
    cb_nc.on_test_start(None, osc_nc)  # type: ignore[arg-type]
    m_nc = osc_nc.causality_metrics
    assert m_nc["declared_causal"] is False
    assert m_nc["is_strictly_causal"] is False
    assert m_nc["measured_lookahead_ms"] > 2900.0
    assert math.isclose(m_nc["chunked_eval_max_latency_ms"], 3000.0, abs_tol=1e-6)

    fe_csipd = CSIPD_Feature_Extractor(transform=tf, mode="all")
    est_film = FusionTransformerEstimator(
        input_dim=40,
        cond_input_dim=fe_csipd.feature_dim,
        cond_num_channels=fe_csipd.output_channels(4),
        transform=tf,
        max_sources=4,
        fusion_mode="film",
        causal=False,
        chunk_size=7,
        subsample=10,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc_film = OSCmodule(
        transform=tf,
        feature_extractor=fe_mel,
        cond_feature_extractor=fe_csipd,
        source_count_estimator=est_film,
        num_mics=4,
        check_causality=True,
        permute_channels=False,
    )
    cb_film = CausalityCheckCallback(eval_window_s=3.0)
    cb_film.on_test_start(None, osc_film)  # type: ignore[arg-type]
    m_film = osc_film.causality_metrics
    assert m_film["declared_causal"] is False
    assert m_film["is_strictly_causal"] is False
    assert m_film["measured_lookahead_ms"] > 2900.0
    assert math.isclose(m_film["chunked_eval_max_latency_ms"], 3000.0, abs_tol=1e-6)


def test_strict_causal_violation_and_detached_leak_caught() -> None:
    """Verifies future-perturbation cross-check catches .detach() leaks and enforces strict mode."""
    tf = _make_transform()

    class _DetachedLeakyModel(pl.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.transform = tf
            self.estimator_causal = True
            self.check_causality = True
            self.is_single_channel_system = True
            self.proj = torch.nn.Linear(1, 5)

        def forward(self, batch: dict[str, Any]) -> dict[str, Any]:
            x = batch["input"]  # (B, 1, L)
            frames = x.unfold(-1, tf.hop_length, tf.hop_length).mean(dim=-1)  # (B, 1, T)
            frames = frames.squeeze(1).unsqueeze(-1)  # (B, T, 1)
            logits = self.proj(frames)
            # Inject detached future leakage: output[t] depends on detached frame[t + 5]
            if frames.shape[1] > 5:
                future_leak = torch.cat(
                    [frames[:, 5:, :].detach(), torch.zeros_like(frames[:, :5, :])],
                    dim=1,
                )
                logits = logits + 0.5 * future_leak
            return {"estimates": logits}

    leaky = _DetachedLeakyModel()

    cb_warn = CausalityCheckCallback(eval_window_s=1.0, strict_on_causal_model=False)
    cb_warn.on_test_start(None, leaky)  # type: ignore[arg-type]
    m = leaky.causality_metrics
    assert m["jacobian_perturbation_consistent"] is False
    assert m["is_strictly_causal"] is False
    assert m["perturbation_max_abs_diff"] > 1e-4
    assert m["measured_lookahead_ms"] > 0.0

    cb_strict = CausalityCheckCallback(eval_window_s=1.0, strict_on_causal_model=True)
    try:
        cb_strict.on_test_start(None, leaky)  # type: ignore[arg-type]
        raise AssertionError("Expected RuntimeError for causal model with detached future leak.")
    except RuntimeError:
        pass


def test_complexity_profiler_and_system_profile_persistence(tmp_path: Path) -> None:
    """Verifies FLOPs/MACs/RTF profiling and system_profile.{json,csv} persistence via Trainer."""
    tf = _make_transform()
    fe_mel = LogMel_Feature_Extractor(transform=tf, mode="ref", n_mels=40)
    est = TransformerEstimator(
        input_dim=40,
        transform=tf,
        max_sources=4,
        causal=True,
        chunk_size=7,
        subsample=10,
        embed_dim=32,
        n_heads=2,
        ff_inner=64,
        n_layers=2,
    )
    osc = OSCmodule(
        transform=tf,
        feature_extractor=fe_mel,
        source_count_estimator=est,
        optimizer_config={"AdamW": {"lr": 1e-3}},
        compute_complexity_metrics=True,
        check_causality=True,
        permute_channels=False,
        metrics_val={"MAE": {}},
        metrics_test={"MAE": {}, "META2DF": {}},
    )

    dm = _TinyOscDataModule(eval_chunk_length_s=3.0, eval_min_context_s=1.5)
    trainer = pl.Trainer(
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        limit_test_batches=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            ComplexityProfilerCallback(
                warmup_steps=1,
                active_steps=10,
                cpu_warmup_steps=1,
                cpu_active_steps=10,
                eval_window_s=3.0,
            ),
            CausalityCheckCallback(eval_window_s=3.0),
            SaveTestResultsCallback(save_dir=str(tmp_path)),
        ],
    )

    trainer.fit(osc, datamodule=dm)
    trainer.test(osc, datamodule=dm)

    comp = osc.complexity_metrics
    expected_params = sum(p.numel() for p in osc.parameters())
    assert comp["total_params"] == expected_params
    assert comp["cpu_stitched_chunks"] == 10
    assert comp["dnn_gflops_per_sec"] > 0.0
    assert comp["stft_gflops_per_sec"] > 0.0
    assert math.isclose(
        comp["gmacs_per_sec_effective"],
        2.0 * comp["gmacs_per_sec"],
        rel_tol=1e-6,
    )
    assert comp["rtf_cpu_1t"] > 0.0
    assert comp["rtf_cpu_1t_stitched"] > 0.0
    assert comp["end_to_end_latency_cpu_1t_ms"] > 10.0
    assert osc._eval_overlap_state["predict"] is None

    json_path = tmp_path / "system_profile.json"
    csv_path = tmp_path / "system_profile.csv"
    test_metrics_path = tmp_path / "test_metrics.csv"
    assert json_path.exists()
    assert csv_path.exists()
    assert test_metrics_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert "complexity" in payload and "causality_and_latency" in payload
    assert payload["causality_and_latency"]["is_strictly_causal"] is True
    assert math.isclose(
        payload["complexity"]["gmacs_per_sec"], comp["gmacs_per_sec"], rel_tol=1e-6
    )

    profile_df = pd.read_csv(csv_path)
    assert len(profile_df) == 1
    assert "gmacs_per_sec" in profile_df.columns
    assert "max_sample_to_label_alg_latency_ms" in profile_df.columns

    test_df = pd.read_csv(test_metrics_path)
    assert "gmacs_per_sec" not in test_df.columns
