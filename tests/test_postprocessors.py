"""Unit and integration tests for causal, non-causal, and cascaded post-processors."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from muse_toolbox.callbacks.save_results import SaveTestResultsCallback
from muse_toolbox.data.components.collate import raw_audio_collate_fn
from muse_toolbox.models.components.feature_extractors import LogMel_Feature_Extractor
from muse_toolbox.models.source_counting.estimators import TransformerEstimator
from muse_toolbox.models.source_counting.osc import OSCmodule
from muse_toolbox.models.source_counting.postprocessors import (
    BasePostProcessor,
    CascadePostProcessor,
    CausalHysteresisPostProcessor,
    IdentityPostProcessor,
    MarkovPostProcessor,
    TemporalSmoothingPostProcessor,
)
from muse_toolbox.utils import STFTtransform


class _TinyPPDataset(Dataset):
    """Deterministic multi-chunk synthetic audio dataset for post-processing parity tests."""

    def __init__(self, split: str, fs: int = 16000) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(91 if split != "test" else 92)
        self._items: list[dict[str, Any]] = []
        win_samples = int(1.5 * fs)
        hop_samples = int(1.0 * fs)
        hop_stft = 160

        for rec_idx in range(2):
            total_samples = int(2.5 * fs)
            audio = torch.randn(2, total_samples, generator=g) * 0.15
            total_frames = total_samples // hop_stft
            counts = torch.zeros(total_frames, dtype=torch.long)
            counts[total_frames // 3 : (2 * total_frames) // 3] = 1 + rec_idx
            counts[(2 * total_frames) // 3 :] = rec_idx

            for c_idx, s_samp in enumerate((0, hop_samples)):
                e_samp = total_samples if c_idx == 1 else s_samp + win_samples
                c_audio = audio[:, s_samp:e_samp]
                s_frame = s_samp // hop_stft
                n_frames = c_audio.shape[1] // hop_stft
                rec_id = f"{split}_rec{rec_idx}"
                self._items.append(
                    {
                        "input": c_audio,
                        "mic_pos": torch.tensor(
                            [[-0.05, 0.0, 0.0], [0.05, 0.0, 0.0]], dtype=torch.float32
                        ),
                        "meta": {
                            "recording_id": rec_id,
                            "scenario_id": f"{rec_id}_{s_samp}",
                            "start_sample": s_samp,
                            "hop_samples": hop_samples,
                            "is_last_chunk": c_idx == 1,
                            "num_mics": 2,
                            "source_count": counts[s_frame : s_frame + n_frames],
                        },
                    }
                )

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def _build_tiny_osc(
    causal: bool = True,
    post_processor: Any = None,
    strict_postprocessor_causality: bool = True,
) -> OSCmodule:
    tf = STFTtransform(
        frame_length=0.025,
        frame_shift=0.010,
        sampling_frequency=16000,
        window_type="hann",
    )
    fe = LogMel_Feature_Extractor(transform=tf, n_mels=16, mode="ref", ref_channel=0)
    est = TransformerEstimator(
        input_dim=16,
        max_sources=4,
        causal=causal,
        chunk_size=1,
        subsample=1 if causal else 5,
        embed_dim=16,
        n_heads=2,
        ff_inner=32,
        n_layers=1,
        dropout=0.0,
        transform=tf,
    )
    metrics_cfg = {
        "AveragePrecision": {"max_sources": 4},
        "TolerantEventF1": {
            "tolerance_time": 1.0,
            "past_tolerance_time": 0.0,
            "causal_mode": "auto",
            "compute_exact_step_metrics": True,
        },
        "MAE": {},
        "MSE": {},
        "Accuracy": {},
        "ConfusionMatrix": {"max_sources": 4, "stage": "test"},
    }
    return OSCmodule(
        transform=tf,
        feature_extractor=fe,
        source_count_estimator=est,
        batch_size=2,
        optimizer_config={"Adam": {"lr": 1e-3}},
        metrics_val=metrics_cfg,
        metrics_test=metrics_cfg,
        compute_complexity_metrics=False,
        check_causality=False,
        post_processor=post_processor,
        strict_postprocessor_causality=strict_postprocessor_causality,
    )


def test_strict_causality_future_perturbation_invariance() -> None:
    """Strictly causal post-processors must produce 0.0 delta on prefix under future noise."""
    with torch.random.fork_rng():
        torch.manual_seed(7)
        logits = torch.randn(160, 5) * 2.0
    logits_pert = logits.clone()
    t_cut = 79
    logits_pert[t_cut + 1 :] += torch.tensor([50.0, -40.0, 35.0, -25.0, 60.0])

    causal_pps: list[BasePostProcessor] = [
        TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=150.0),
        TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="logits", alpha=0.25),
        TemporalSmoothingPostProcessor(mode="boxcar", causal=True, domain="probs", window_frames=15),
        MarkovPostProcessor(decoding_mode="forward_filter", transition_mode="sticky", stay_prob=0.995),
        MarkovPostProcessor(decoding_mode="fixed_lag_viterbi", lookahead_frames=0, transition_penalty=6.0),
        CausalHysteresisPostProcessor(min_dwell_frames=5, min_prob_margin=0.05),
        CascadePostProcessor(
            steps=[
                TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=120.0),
                MarkovPostProcessor(decoding_mode="forward_filter", stay_prob=0.99),
            ]
        ),
    ]

    for pp in causal_pps:
        assert pp.is_causal is True
        assert pp.lookahead_frames == 0
        out_ref = pp.process_recording(logits)
        out_prt = pp.process_recording(logits_pert)
        max_soft_diff = float(
            (out_ref.soft_logits[: t_cut + 1] - out_prt.soft_logits[: t_cut + 1]).abs().max().item()
        )
        max_dec_diff = float(
            (out_ref.decision_logits[: t_cut + 1] - out_prt.decision_logits[: t_cut + 1])
            .abs()
            .max()
            .item()
        )
        assert max_soft_diff == 0.0, f"{pp.resolved_tag} leaked soft future: {max_soft_diff}"
        assert max_dec_diff == 0.0, f"{pp.resolved_tag} leaked decision future: {max_dec_diff}"
        assert torch.equal(out_ref.counts[: t_cut + 1], out_prt.counts[: t_cut + 1])


def test_bounded_lookahead_invariance() -> None:
    """Centered Boxcar (r) and FixedLagViterbi (delta) must ignore frames > t + lookahead."""
    with torch.random.fork_rng():
        torch.manual_seed(13)
        logits = torch.randn(140, 5) * 1.8
    t_cut = 55

    bounded_pps = [
        (TemporalSmoothingPostProcessor(mode="boxcar", causal=False, domain="probs", window_frames=11), 5),
        (MarkovPostProcessor(decoding_mode="fixed_lag_viterbi", transition_mode="step_penalized", transition_penalty=6.0, lookahead_frames=7), 7),
    ]
    for pp, expected_la in bounded_pps:
        assert pp.is_causal is False
        assert pp.lookahead_frames == expected_la
        assert abs((pp.lookahead_s or 0.0) - expected_la * 0.01) < 1e-9

        logits_pert = logits.clone()
        logits_pert[t_cut + expected_la + 1 :] += torch.tensor([-30.0, 45.0, -20.0, 25.0, 10.0])
        out_ref = pp.process_recording(logits)
        out_prt = pp.process_recording(logits_pert)
        assert torch.equal(out_ref.counts[: t_cut + 1], out_prt.counts[: t_cut + 1])
        diff = float(
            (out_ref.decision_logits[: t_cut + 1] - out_prt.decision_logits[: t_cut + 1])
            .abs()
            .max()
            .item()
        )
        assert diff < 1e-6


def test_causal_chunk_streaming_matches_full_recording() -> None:
    """Streaming step() over uneven chunks matches process_recording() identically."""
    with torch.random.fork_rng():
        torch.manual_seed(21)
        full_logits = torch.randn(137, 5) * 2.2
    chunks = torch.split(full_logits, [1, 13, 29, 4, 90], dim=0)

    streaming_pps: list[BasePostProcessor] = [
        TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=150.0),
        TemporalSmoothingPostProcessor(mode="boxcar", causal=True, domain="logits", window_frames=19),
        MarkovPostProcessor(decoding_mode="forward_filter", stay_prob=0.995),
        CausalHysteresisPostProcessor(min_dwell_frames=6, min_prob_margin=0.02),
        CascadePostProcessor(
            steps=[
                TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=100.0),
                MarkovPostProcessor(decoding_mode="forward_filter", stay_prob=0.992),
            ]
        ),
    ]

    for pp in streaming_pps:
        assert not pp.requires_full_recording
        ref_out = pp.process_recording(full_logits)
        st = pp.init_state(num_classes=5)
        soft_parts, dec_parts, cnt_parts = [], [], []
        for ch in chunks:
            out_c, st = pp.step(ch, state=st)
            soft_parts.append(out_c.soft_logits)
            dec_parts.append(out_c.decision_logits)
            cnt_parts.append(out_c.counts)

        assert float((torch.cat(soft_parts) - ref_out.soft_logits).abs().max().item()) < 1e-5
        assert float((torch.cat(dec_parts) - ref_out.decision_logits).abs().max().item()) < 1e-5
        assert torch.equal(torch.cat(cnt_parts), ref_out.counts)

        # Edge cases: very short T < window and empty T == 0
        short_out = pp.process_recording(full_logits[:3])
        assert short_out.counts.shape == (3,)
        empty_out = pp.process_recording(torch.zeros((0, 5)))
        assert empty_out.soft_logits.shape == (0, 5)
        assert empty_out.counts.shape == (0,)


def test_long_sequence_numerical_stability_and_empirical_fit() -> None:
    """Long 100k-frame Markov passes remain finite and empirical val-fit works cleanly."""
    rng = np.random.default_rng(777)
    t_len = 100_000
    true_seq = np.zeros(t_len, dtype=np.int64)
    for start in range(0, t_len, 2500):
        true_seq[start : start + 2500] = (start // 2500) % 5

    # Inject random per-frame flicker noise onto raw logits
    logits_np = np.full((t_len, 5), -2.5, dtype=np.float32)
    logits_np[np.arange(t_len), true_seq] = 2.5
    flicker_mask = rng.random(t_len) < 0.08
    flicker_cls = rng.integers(0, 5, size=int(flicker_mask.sum()))
    logits_np[flicker_mask, flicker_cls] = 4.0
    logits_t = torch.from_numpy(logits_np)

    for mode in ("forward_filter", "viterbi", "fixed_lag_viterbi"):
        kwargs: dict[str, Any] = (
            {"lookahead_frames": 15} if mode == "fixed_lag_viterbi" else {}
        )
        pp = MarkovPostProcessor(
            decoding_mode=mode,
            transition_mode="sticky",
            stay_prob=0.995,
            **kwargs,
        )
        out = pp.process_recording(logits_t)
        assert torch.isfinite(out.soft_logits).all()
        assert torch.isfinite(out.decision_logits).all()
        probs = torch.softmax(out.soft_logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(t_len), atol=1e-5)

        raw_trans = int(np.sum(np.argmax(logits_np, axis=-1)[1:] != np.argmax(logits_np, axis=-1)[:-1]))
        pp_trans = int(torch.sum(out.counts[1:] != out.counts[:-1]).item())
        assert pp_trans < raw_trans // 5
        assert float((out.counts.numpy() == true_seq).mean()) > 0.99

    # Empirical transition & prior calibration fit strictly from validation
    emp_pp = MarkovPostProcessor(
        decoding_mode="forward_filter",
        transition_mode="empirical",
        prior_exponent=0.25,
        empirical_stickiness_boost=1.0,
    )
    assert emp_pp.needs_val_fit
    fit_stats = emp_pp.fit_from_validation(
        [{"logits": logits_np[:5000], "targets": true_seq[:5000]}]
    )
    assert fit_stats["total_frames"] == 5000
    emp_out = emp_pp.process_recording(logits_t[:5000])
    assert torch.isfinite(emp_out.soft_logits).all()


def test_cascade_soft_scores_preservation_for_ap() -> None:
    """Viterbi preserves prior continuous soft_logits for calibrated AveragePrecision."""
    with torch.random.fork_rng():
        torch.manual_seed(99)
        raw = torch.randn(90, 5) * 2.0

    vit = MarkovPostProcessor(
        decoding_mode="viterbi",
        transition_mode="step_penalized",
        transition_penalty=6.0,
        preserve_soft_scores_for_ap=True,
    )
    vit_out = vit.process_recording(raw)
    assert torch.allclose(vit_out.soft_logits, raw.float(), atol=1e-6)
    assert torch.equal(torch.argmax(vit_out.decision_logits, dim=-1), vit_out.counts)

    box = TemporalSmoothingPostProcessor(mode="boxcar", causal=False, domain="probs", window_ms=310.0)
    casc = CascadePostProcessor(steps=[box, vit])
    assert casc.is_causal is False
    assert casc.lookahead_frames == -1
    assert casc.produces_soft_scores is True

    box_out = box.process_recording(raw)
    casc_out = casc.process_recording(raw)
    assert torch.allclose(casc_out.soft_logits, box_out.soft_logits, atol=1e-6)
    direct_vit_on_box = vit.process_recording(box_out.soft_logits)
    assert torch.equal(casc_out.counts, direct_vit_on_box.counts)


def test_osc_causality_guard_and_hydra_configs() -> None:
    """Validates all Hydra post_processor presets and strict causal/non-causal enforcement."""
    cfg_dir = str(PROJECT_ROOT / "configs")
    expected_cfgs = (
        "none",
        "causal_hmm",
        "causal_ema",
        "causal_rect",
        "boxcar_centered",
        "sticky_viterbi",
        "fixed_lag_viterbi",
        "causal_hysteresis",
        "cascade_ema_hmm",
        "cascade_boxcar_viterbi",
    )
    for preset in expected_cfgs:
        GlobalHydra.instance().clear()
        try:
            with initialize_config_dir(config_dir=cfg_dir, version_base=None):
                cfg = compose(
                    config_name="default",
                    overrides=[f"model/post_processor={preset}"],
                )
                pp = instantiate(cfg.model.post_processor)
                assert isinstance(pp, BasePostProcessor)
                if preset == "none":
                    assert not pp.is_enabled
                else:
                    assert pp.is_enabled
        finally:
            GlobalHydra.instance().clear()

    # Causal estimator rejects non-causal post-processor when guard=True
    raised = False
    try:
        _ = _build_tiny_osc(
            causal=True,
            post_processor=TemporalSmoothingPostProcessor(mode="boxcar", causal=False, window_ms=310.0),
            strict_postprocessor_causality=True,
        )
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when pairing causal estimator with non-causal post-processor"

    # Guard can be relaxed cleanly for diagnostic upper bounds
    diag_model = _build_tiny_osc(
        causal=True,
        post_processor=TemporalSmoothingPostProcessor(mode="boxcar", causal=False, window_ms=310.0),
        strict_postprocessor_causality=False,
    )
    assert diag_model.post_processor.is_enabled
    assert not diag_model.post_processor.is_causal


def test_live_callback_vs_offline_cli_exact_parity_and_val_tuning(tmp_path: Path) -> None:
    """Live Hydra cascade output in SaveTestResultsCallback matches offline CLI 1:1."""
    import run_postprocessing as rp

    with torch.random.fork_rng():
        torch.manual_seed(101)
        train_dl = DataLoader(_TinyPPDataset("train"), batch_size=2, shuffle=False, collate_fn=raw_audio_collate_fn)
        val_dl = DataLoader(_TinyPPDataset("val"), batch_size=2, shuffle=False, collate_fn=raw_audio_collate_fn)
        test_dl = DataLoader(_TinyPPDataset("test"), batch_size=1, shuffle=False, collate_fn=raw_audio_collate_fn)

        cascade_pp = CascadePostProcessor(
            steps=[
                TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=150.0),
                MarkovPostProcessor(decoding_mode="forward_filter", transition_mode="sticky", stay_prob=0.995),
            ]
        )
        run_dir = tmp_path / "exp_demo" / "tiny_causal_run" / "2026-12-09_12-00-00"
        (run_dir / "logging" / ".hydra").mkdir(parents=True)
        OmegaConf.save(
            OmegaConf.create(
                {
                    "dataset": {"id": "ami_syn", "generation_config": {"max_sources": 4}},
                    "transform": {"frame_length": 0.025, "frame_shift": 0.010, "sampling_frequency": 16000, "window_type": "hann"},
                    "model": {
                        "source_count_estimator": {"causal": True, "max_sources": 4},
                        "metrics_test": {
                            "TolerantEventF1": {
                                "tolerance_time": 1.0,
                                "past_tolerance_time": 0.0,
                                "causal_mode": "auto",
                                "compute_exact_step_metrics": True,
                            }
                        },
                    },
                }
            ),
            run_dir / "logging" / ".hydra" / "config.yaml",
        )

        model = _build_tiny_osc(causal=True, post_processor=cascade_pp)
        model.val_dataset_name = "ami_syn"
        model.configure_test_datasets(["ami_syn"], dataset_max_sources=[4])

        ckpt_cb = ModelCheckpoint(dirpath=str(run_dir / "checkpoints"), monitor="val/loss", mode="min", save_top_k=1)
        save_cb = SaveTestResultsCallback(run_dir=str(run_dir))
        trainer = Trainer(
            default_root_dir=str(run_dir),
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            num_sanity_val_steps=0,
            enable_progress_bar=False,
            enable_model_summary=False,
            callbacks=[ckpt_cb, save_cb],
        )
        trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
        trainer.validate(model, dataloaders=val_dl, ckpt_path="best")
        trainer.test(model, dataloaders=test_dl, ckpt_path="best")

    tag = cascade_pp.resolved_tag
    live_test_pp_dir = run_dir / "test" / "postprocessed" / tag
    assert (live_test_pp_dir / "postprocessor_config.yaml").is_file()
    assert (live_test_pp_dir / "postprocessor_summary.json").is_file()
    assert (live_test_pp_dir / "results" / "test_metrics_summary.csv").is_file()
    assert (live_test_pp_dir / "results" / "test_events_exact.csv").is_file()
    assert (live_test_pp_dir / "results" / "test_confusion_matrix.npy").is_file()

    # Record raw file contents to guarantee offline post-processing never touches them
    raw_test_csv_bytes = (run_dir / "test" / "results" / "test_metrics_summary.csv").read_bytes()
    raw_test_npz_bytes = (run_dir / "test" / "predictions" / "test_frame_outputs.npz").read_bytes()

    live_sum_df = pd.read_csv(live_test_pp_dir / "results" / "test_metrics_summary.csv")
    live_cm = np.load(live_test_pp_dir / "results" / "test_confusion_matrix.npy")

    # Run identical preset offline via CLI helper with an explicit comparison tag
    offline_pp = CascadePostProcessor(
        steps=[
            TemporalSmoothingPostProcessor(mode="ema", causal=True, domain="probs", tau_ms=150.0),
            MarkovPostProcessor(decoding_mode="forward_filter", transition_mode="sticky", stay_prob=0.995),
        ],
        tag=f"{tag}_offline",
    )
    rp.evaluate_preset_for_run(
        run_dir=run_dir,
        postprocessor=offline_pp,
        splits=["val", "test"],
        overwrite=True,
    )
    off_test_pp_dir = run_dir / "test" / "postprocessed" / f"{tag}_offline"
    off_sum_df = pd.read_csv(off_test_pp_dir / "results" / "test_metrics_summary.csv")
    off_cm = np.load(off_test_pp_dir / "results" / "test_confusion_matrix.npy")

    assert np.array_equal(live_cm, off_cm)
    for col in live_sum_df.columns:
        if col == "dataset":
            continue
        assert abs(float(live_sum_df[col].iloc[-1]) - float(off_sum_df[col].iloc[-1])) < 1e-6, (
            f"Mismatch on column '{col}': live={live_sum_df[col].iloc[-1]} vs offline={off_sum_df[col].iloc[-1]}"
        )

    # Also test --tune-on-val and cross-run comparison export cleanly
    tune_rep = rp.tune_family_on_val_for_run(
        run_dir=run_dir,
        family="causal_hmm",
        objective="F1score_exact_overall",
        splits=["val", "test"],
        overwrite=True,
    )
    assert Path(tune_rep["val"], "val_tuning_grid.csv").is_file()
    assert Path(tune_rep["test"], "results", "test_metrics_summary.csv").is_file()
    sum_json = json.loads((Path(tune_rep["test"]) / "postprocessor_summary.json").read_text(encoding="utf-8"))
    assert sum_json["causality"]["combined_is_causal"] is True

    comp_paths = rp.export_cross_run_summary(
        run_dirs=[run_dir],
        summary_dir=tmp_path / "summary",
        exp_label="demo_exp",
        split="test",
    )
    assert comp_paths is not None and comp_paths[0].is_file() and comp_paths[1].is_file()

    # Raw archived files remain bit-for-bit untouched
    assert (run_dir / "test" / "results" / "test_metrics_summary.csv").read_bytes() == raw_test_csv_bytes
    assert (run_dir / "test" / "predictions" / "test_frame_outputs.npz").read_bytes() == raw_test_npz_bytes

    # Exercise predict_step with both causal and full-recording post-processors
    pred_out = model.predict_step(next(iter(test_dl)), batch_idx=0, dataloader_idx=0)
    assert len(pred_out["estimates"]) >= 1


def test_fast_prepared_scorer_gpu_ap_and_multiworker_parity(tmp_path: Path) -> None:
    """Verifies bit-for-bit parity of fast prepared tuning scorer, GPU AP, and spawn workers."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import run_postprocessing as rp
    from muse_toolbox.models.source_counting.postprocessors.runner import (
        evaluate_postprocessor_on_dataset_streams,
        prepare_tuning_split,
        score_postprocessor_on_prepared_split,
    )

    rng = np.random.default_rng(2026)
    tf = STFTtransform(
        frame_length=0.025,
        frame_shift=0.010,
        sampling_frequency=16000,
        window_type="hann",
    )
    streams: dict[str, list[dict[str, Any]]] = {"ds_a": [], "ds_b": []}
    for ds_idx, ds_key in enumerate(("ds_a", "ds_b")):
        for r_idx in range(2):
            t_len = 600 + 80 * r_idx
            tgt = np.zeros(t_len, dtype=np.int64)
            tgt[120:260] = 1 + ds_idx
            tgt[260:420] = 2 + r_idx
            tgt[420:510] = 1
            logits = rng.normal(0.0, 1.5, size=(t_len, 5)).astype(np.float32)
            logits[np.arange(t_len), tgt] += 2.0
            streams[ds_key].append(
                {
                    "recording_id": f"{ds_key}_rec_{r_idx}",
                    "logits": logits,
                    "targets": tgt,
                    "num_mics": 4 + 4 * r_idx,
                }
            )

    prepared = prepare_tuning_split(
        dataset_streams=streams,
        transform=tf,
        dataset_max_sources={"ds_a": 4, "ds_b": 4},
        model_is_causal=False,
        event_f1_kwargs={
            "tolerance_time": 1.0,
            "past_tolerance_time": 0.0,
            "causal_mode": "auto",
        },
        event_eval_causal_mode="auto",
    )
    pps: list[BasePostProcessor] = [
        MarkovPostProcessor(decoding_mode="forward_filter", stay_prob=0.992),
        MarkovPostProcessor(
            decoding_mode="viterbi",
            transition_mode="step_penalized",
            transition_penalty=5.0,
        ),
        MarkovPostProcessor(
            decoding_mode="fixed_lag_viterbi",
            transition_mode="step_penalized",
            transition_penalty=5.0,
            lookahead_frames=12,
        ),
        TemporalSmoothingPostProcessor(mode="ema", causal=True, tau_ms=120.0),
        TemporalSmoothingPostProcessor(mode="ema", causal=False, tau_ms=120.0),
        TemporalSmoothingPostProcessor(mode="boxcar", causal=True, window_ms=200.0),
        TemporalSmoothingPostProcessor(mode="boxcar", causal=False, window_ms=310.0),
        CausalHysteresisPostProcessor(min_dwell_ms=80.0, min_prob_margin=0.05),
    ]
    for pp in pps:
        fast_sc = score_postprocessor_on_prepared_split(prepared, pp)
        full_ev = evaluate_postprocessor_on_dataset_streams(
            dataset_streams=streams,
            postprocessor=pp,
            transform=tf,
            dataset_max_sources={"ds_a": 4, "ds_b": 4},
            model_is_causal=False,
            event_f1_kwargs={
                "tolerance_time": 1.0,
                "past_tolerance_time": 0.0,
                "causal_mode": "auto",
            },
            event_eval_causal_mode="auto",
            compute_ap=False,
            include_details=True,
        )
        ref_sc = full_ev["summary_scalars"]
        for key, fast_val in fast_sc.items():
            assert key in ref_sc, f"Missing scalar key '{key}' in full evaluator"
            assert abs(float(fast_val) - float(ref_sc[key])) < 1e-6, (
                f"Parity mismatch for {pp.resolved_tag} on '{key}': "
                f"fast={fast_val} vs full={ref_sc[key]}"
            )

    if torch.cuda.is_available():
        cpu_ap = evaluate_postprocessor_on_dataset_streams(
            dataset_streams=streams,
            postprocessor=pps[0],
            transform=tf,
            compute_ap=True,
            ap_device="cpu",
        )["summary_scalars"]
        gpu_ap = evaluate_postprocessor_on_dataset_streams(
            dataset_streams=streams,
            postprocessor=pps[0],
            transform=tf,
            compute_ap=True,
            ap_device="cuda:0",
        )["summary_scalars"]
        for ap_key in ("mAP", "AP_VAD", "AP_OSD", "AP_0spk", "AP_1spk", "AP_2spk"):
            assert abs(float(cpu_ap[ap_key]) - float(gpu_ap[ap_key])) < 1e-6

    # Verify multi-worker ProcessPoolExecutor tuning matches single-worker tuning 1:1
    from muse_toolbox.utils.frame_outputs import FrameOutputBuffer

    buf = FrameOutputBuffer()
    for rec in streams["ds_a"]:
        buf.update(
            estimates=[torch.from_numpy(rec["logits"])],
            targets=[torch.from_numpy(rec["targets"])],
            meta={
                "recording_id": [rec["recording_id"]],
                "num_mics": [rec["num_mics"]],
                "is_last_chunk": [True],
            },
            dataloader_idx=0,
        )

    run_1 = tmp_path / "exp_mw" / "run_serial" / "2026-12-09_00-00-00"
    run_2 = tmp_path / "exp_mw" / "run_parallel" / "2026-12-09_00-00-00"
    cfg_obj = OmegaConf.create(
        {
            "dataset": {"id": "ds_a", "generation_config": {"max_sources": 4}},
            "transform": {
                "frame_length": 0.025,
                "frame_shift": 0.010,
                "sampling_frequency": 16000,
                "window_type": "hann",
            },
            "model": {
                "source_count_estimator": {"causal": True, "max_sources": 4},
                "metrics_test": {
                    "TolerantEventF1": {
                        "tolerance_time": 1.0,
                        "past_tolerance_time": 0.0,
                        "causal_mode": "auto",
                        "compute_exact_step_metrics": True,
                    }
                },
            },
        }
    )
    for rd in (run_1, run_2):
        (rd / "logging" / ".hydra").mkdir(parents=True)
        OmegaConf.save(cfg_obj, rd / "logging" / ".hydra" / "config.yaml")
        for sp in ("val", "test"):
            buf.save_npz(
                rd / sp / "predictions" / f"{sp}_frame_outputs.npz",
                dataset_name="ds_a",
                split=sp,
                frame_shift_s=0.01,
            )

    rep_serial = rp.tune_family_on_val_for_run(
        run_dir=run_1,
        family="causal_ema",
        splits=["val", "test"],
        overwrite=True,
        executor=None,
    )
    with ProcessPoolExecutor(
        max_workers=2,
        mp_context=mp.get_context("spawn"),
        initializer=rp._init_tuning_worker,
        initargs=(1,),
    ) as pool:
        rep_parallel = rp.tune_family_on_val_for_run(
            run_dir=run_2,
            family="causal_ema",
            splits=["val", "test"],
            overwrite=True,
            executor=pool,
            show_progress=True,
        )
    assert rep_serial["best_params"] == rep_parallel["best_params"]
    df_s = pd.read_csv(Path(rep_serial["val"]) / "val_tuning_grid.csv")
    df_p = pd.read_csv(Path(rep_parallel["val"]) / "val_tuning_grid.csv")
    pd.testing.assert_frame_equal(df_s, df_p, rtol=1e-6, atol=1e-6)

    # Second call with overwrite=False skips instantaneously
    rep_skip = rp.tune_family_on_val_for_run(
        run_dir=run_2,
        family="causal_ema",
        splits=["val", "test"],
        overwrite=False,
    )
    assert rep_skip.get("skipped_existing") is True


def test_classification_metrics_from_cm_and_macro_f1_tuning(tmp_path: Path) -> None:
    """Verifies CM P/R/F1 mathematical identities, ConfusionMatrix.compute(), and Macro_F1 tuning."""
    import scripts.run_postprocessing as rp
    from muse_toolbox.metrics.source_counting.confusionMatrix import (
        ConfusionMatrix,
        compute_classification_metrics_from_cm,
    )
    from muse_toolbox.utils.frame_outputs import FrameOutputBuffer

    # Hand-crafted 3x3 confusion matrix (rows=true, cols=pred)
    cm = np.array(
        [
            [50, 10, 0],   # row=60, rec=50/60, col=55, prec=50/55
            [5, 20, 5],    # row=30, rec=20/30, col=30, prec=20/30
            [0, 0, 10],    # row=10, rec=10/10, col=15, prec=10/15
        ],
        dtype=np.int64,
    )
    m = compute_classification_metrics_from_cm(cm)
    expected_acc = 80.0 / 100.0
    assert np.isclose(m["Micro_Precision"], expected_acc)
    assert np.isclose(m["Micro_Recall"], expected_acc)
    assert np.isclose(m["Micro_F1"], expected_acc)
    assert np.isclose(m["Weighted_Recall"], expected_acc)
    assert np.isclose(m["Macro_Recall"], m["Balanced_Accuracy"])

    p0, r0 = 50.0 / 55.0, 50.0 / 60.0
    p1, r1 = 20.0 / 30.0, 20.0 / 30.0
    p2, r2 = 10.0 / 15.0, 10.0 / 10.0
    f0 = 2 * p0 * r0 / (p0 + r0)
    f1 = 2 * p1 * r1 / (p1 + r1)
    f2 = 2 * p2 * r2 / (p2 + r2)
    assert np.isclose(m["Precision_class_0"], p0)
    assert np.isclose(m["Recall_class_0"], r0)
    assert np.isclose(m["F1_class_0"], f0)
    assert np.isclose(m["Macro_F1"], (f0 + f1 + f2) / 3.0)
    assert np.isclose(m["Weighted_F1"], 0.6 * f0 + 0.3 * f1 + 0.1 * f2)

    cm_metric = ConfusionMatrix(max_sources=2, stage="test")
    preds = torch.cat(
        [
            torch.zeros(50),
            torch.ones(10),
            torch.zeros(5),
            torch.ones(20),
            torch.full((5,), 2),
            torch.full((10,), 2),
        ]
    ).long()
    tgts = torch.cat(
        [torch.zeros(60), torch.ones(30), torch.full((10,), 2)]
    ).long()
    cm_metric.update([preds], [tgts], meta={}, dataloader_idx=0)
    out = cm_metric.compute()
    assert np.isclose(float(out["Macro_F1"].item()), m["Macro_F1"], atol=1e-6)
    assert np.isclose(float(out["Micro_F1"].item()), m["Micro_F1"], atol=1e-6)
    assert np.isclose(float(out["Weighted_F1"].item()), m["Weighted_F1"], atol=1e-6)

    # Verify run_postprocessing supports --tune-objective Macro_F1 end-to-end
    g = torch.Generator().manual_seed(123)
    buf = FrameOutputBuffer(dtype="float32")
    for idx in range(2):
        logits = torch.randn(80, 5, generator=g)
        tg = torch.randint(0, 5, (80,), generator=g)
        buf.update([logits], [tg], {"recording_id": [f"r{idx}"], "num_mics": [8]})
    run_dir = tmp_path / "exp" / "run_mf1" / "ts"
    (run_dir / "logging" / ".hydra").mkdir(parents=True)
    OmegaConf.save(
        {
            "transform": {
                "frame_length": 0.025,
                "frame_shift": 0.010,
                "sampling_frequency": 16000,
                "window_type": "hann",
            },
            "dataset": {"id": "ds_a", "generation_config": {"max_sources": 4}},
            "model": {
                "source_count_estimator": {"causal": True, "max_sources": 4},
                "metrics_test": {
                    "TolerantEventF1": {
                        "tolerance_time": 1.0,
                        "past_tolerance_time": 0.0,
                        "causal_mode": "auto",
                    }
                },
            },
        },
        run_dir / "logging" / ".hydra" / "config.yaml",
    )
    for sp in ("val", "test"):
        buf.save_npz(
            run_dir / sp / "predictions" / f"{sp}_frame_outputs.npz",
            dataset_name="ds_a",
            split=sp,
            frame_shift_s=0.01,
        )
    rep = rp.tune_family_on_val_for_run(
        run_dir=run_dir,
        family="causal_ema",
        objective="Macro_F1",
        splits=["val", "test"],
        overwrite=True,
    )
    grid_df = pd.read_csv(Path(rep["val"]) / "val_tuning_grid.csv")
    assert "Macro_F1" in grid_df.columns
    assert "Micro_F1" in grid_df.columns
    assert "Weighted_F1" in grid_df.columns
    assert (grid_df["objective"] == "Macro_F1").all()
    sum_json = json.loads(
        (Path(rep["test"]) / "postprocessor_summary.json").read_text(encoding="utf-8")
    )
    assert "Macro_F1" in sum_json["metrics_overall_pooled"]
    assert "Weighted_Precision" in sum_json["metrics_overall_pooled"]
