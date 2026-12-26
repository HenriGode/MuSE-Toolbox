import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ["PROJECT_ROOT"] = str(PROJECT_ROOT)

from muse_toolbox.models.components.feature_extractors import (
    CSIPD_Feature_Extractor,
    GMSC_Feature_Extractor,
    LogMel_Feature_Extractor,
    PSC_Feature_Extractor,
    PureSTFTFeatureExtractor,
    WGMSC_Feature_Extractor,
)
from muse_toolbox.models.source_counting.estimators import (
    FiLMLayer,
    FusionTransformerEstimator,
    TransformerEstimator,
)
from muse_toolbox.utils import STFTtransform


def _make_batch(batch_size: int = 2, num_mics: int = 8, num_samples: int = 48000) -> dict[str, Any]:
    """Builds a synthetic raw audio dictionary batch."""
    num_frames = num_samples // 160
    return {
        "input": torch.randn(batch_size, num_mics, num_samples),
        "mic_lengths": torch.full((batch_size,), num_mics, dtype=torch.long),
        "time_lengths": torch.full((batch_size,), num_samples, dtype=torch.long),
        "meta": {
            "source_count": [
                torch.randint(0, 5, (num_frames,), dtype=torch.long)
                for _ in range(batch_size)
            ],
            "scenario_id": [f"sc_{i}" for i in range(batch_size)],
            "scenario_params": [{"num_sources": 2} for _ in range(batch_size)],
        },
    }


def test_output_channels_and_no_channel_combinator() -> None:
    """Verifies output_channels(num_mics) across extractors and removal of channel_combinator."""
    tr = STFTtransform(
        sampling_frequency=16000,
        frame_length=0.025,
        frame_shift=0.010,
        remove_DC=True,
        remove_Nyquist=True,
    )
    assert LogMel_Feature_Extractor(tr, mode="ref").output_channels(None) == 1
    assert LogMel_Feature_Extractor(tr, mode="all").output_channels(8) == 8
    assert PureSTFTFeatureExtractor(tr, mode="ref").output_channels(None) == 1
    assert PureSTFTFeatureExtractor(tr, mode="all").output_channels(6) == 6
    assert GMSC_Feature_Extractor(tr, smoothing_time_constant=0.1).output_channels(None) == 1
    assert WGMSC_Feature_Extractor(
        tr,
        smoothing_time_constant=0.1,
        whitening_time_constant=0.1,
        smoothing_time_constant_rev=0.1,
        whitening_time_constant_rev=0.1,
    ).output_channels(None) == 1
    assert CSIPD_Feature_Extractor(tr, mode="all").output_channels(8) == 28
    assert CSIPD_Feature_Extractor(tr, mode="ref").output_channels(8) == 7
    assert PSC_Feature_Extractor(tr, mode="all").output_channels(8) == 28

    try:
        CSIPD_Feature_Extractor(tr, mode="all").output_channels(None)
        raise AssertionError("Expected ValueError when num_mics=None for CSIPD")
    except ValueError:
        pass


def test_film_layer_initialization_and_gradients() -> None:
    """Verifies FiLMLayer exact zero-bias identity initialization and non-zero gradients."""
    torch.manual_seed(0)
    cond_dim = 15 * 28 * 398
    embed_dim = 64
    film = FiLMLayer(cond_dim=cond_dim, embed_dim=embed_dim)

    assert torch.all(film.gamma_proj.bias == 0.0)
    assert torch.all(film.beta_proj.bias == 0.0)

    h = torch.randn(2, embed_dim, 12, requires_grad=True)
    cond = torch.randn(2, cond_dim, 12)
    scale = 1.0 + film.gamma_proj(cond)
    assert scale.min().item() > 0.9 and scale.max().item() < 1.1

    out = film(h, cond)
    assert out.shape == h.shape
    out.sum().backward()
    assert film.gamma_proj.weight.grad is not None and film.gamma_proj.weight.grad.abs().sum() > 0
    assert film.gamma_proj.bias.grad is not None and film.gamma_proj.bias.grad.abs().sum() > 0
    assert film.beta_proj.weight.grad is not None and film.beta_proj.weight.grad.abs().sum() > 0
    assert film.beta_proj.bias.grad is not None and film.beta_proj.bias.grad.abs().sum() > 0


def test_three_cornell_baselines_and_causality() -> None:
    """Verifies Baseline 1 (LogMel), Baseline 2 (Early Fusion), and Baseline 3 (Late FiLM)."""
    config_dir = str(PROJECT_ROOT / "configs")
    batch = _make_batch(batch_size=2, num_mics=8, num_samples=48000)

    # --- Baseline 1: Spectral-Only LogMel (default osc.yaml) ---
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_b1 = compose(config_name="default")
    assert "channel_combinator" not in cfg_b1.model
    model_b1 = instantiate(cfg_b1.model)
    assert isinstance(model_b1.source_count_estimator, TransformerEstimator)
    assert model_b1.source_count_estimator.flat_input_dim == 80
    out_b1 = model_b1(batch)["estimates"]
    assert out_b1.shape == (2, 300, 5)
    loss_b1 = model_b1.training_step(batch, idx=0)
    loss_b1.backward()
    assert torch.isfinite(loss_b1)

    # --- Spatial-Only Flattened CSIPD (Option B stem flattening) ---
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_spat = compose(
            config_name="default",
            overrides=[
                "model/feature_extractor=csipd",
                "model.num_mics=8",
            ],
        )
    model_spat = instantiate(cfg_spat.model)
    assert model_spat.source_count_estimator.num_input_channels == 28
    assert model_spat.source_count_estimator.flat_input_dim == 28 * 2 * 199
    out_spat = model_spat(batch)["estimates"]
    assert out_spat.shape == (2, 300, 5)

    # Mismatched mic count must fail clearly in fixed-width baseline estimator
    bad_batch = _make_batch(batch_size=1, num_mics=6, num_samples=16000)
    try:
        model_spat(bad_batch)
        raise AssertionError("Expected ValueError on mismatched num_mics")
    except ValueError:
        pass

    # --- Baseline 2 (Early Fusion) & Baseline 3 (Late FiLM Fusion) ---
    for fusion_mode in ("early", "film"):
        for causal in (False, True):
            GlobalHydra.instance().clear()
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                cfg_f = compose(
                    config_name="default",
                    overrides=[
                        "model=osc_fusion",
                        f"model.source_count_estimator.fusion_mode={fusion_mode}",
                        f"model.source_count_estimator.causal={str(causal).lower()}",
                        "model.source_count_estimator.embed_dim=64",
                        "model.source_count_estimator.ff_inner=128",
                        "model.source_count_estimator.n_layers=2",
                    ],
                )
            model_f = instantiate(cfg_f.model)
            est = model_f.source_count_estimator
            assert isinstance(est, FusionTransformerEstimator)
            assert est.fusion_mode == fusion_mode
            assert est.num_input_channels == 1
            assert est.cond_num_channels == 28
            assert est.flat_input_dim == 80
            assert est.cond_flat_dim == 28 * 2 * 199
            if fusion_mode == "early":
                assert est.film_layers is None
                assert est.bottleneck[0].in_channels == (
                    est.spec_stem.out_dim + est.cond_stem.out_dim
                )
            else:
                assert est.film_layers is not None and len(est.film_layers) == 2
                assert est.bottleneck[0].in_channels == est.spec_stem.out_dim

            # Verify shared single STFT encode call during forward
            with patch.object(
                model_f.transform, "encode", wraps=model_f.transform.encode
            ) as mock_encode:
                out_f = model_f(batch)["estimates"]
                assert mock_encode.call_count == 1
            assert out_f.shape == (2, 300, 5)
            assert torch.isfinite(out_f).all()

            # Verify loss and gradients flow through both stems and FiLM layers
            model_f.train()
            model_f.zero_grad()
            loss_f = model_f.training_step(batch, idx=0)
            assert torch.isfinite(loss_f)
            loss_f.backward()
            assert est.spec_stem.norm.weight.grad is not None
            assert est.cond_stem.norm.weight.grad is not None
            if fusion_mode == "film":
                assert est.film_layers is not None
                for fl in est.film_layers:
                    assert fl.gamma_proj.weight.grad is not None
                    assert fl.beta_proj.weight.grad is not None

            # Verify strict frame-level causality when causal=True
            if causal:
                model_f.eval()
                b_clean = _make_batch(batch_size=1, num_mics=8, num_samples=32000)
                b_pert = {
                    **b_clean,
                    "input": b_clean["input"].clone(),
                }
                # Perturb audio strictly after sample 16000 (frame 100)
                b_pert["input"][:, :, 16000:] += 50.0
                with torch.no_grad():
                    y_clean = model_f(b_clean)["estimates"]
                    y_pert = model_f(b_pert)["estimates"]
                # Frames 0..99 use samples strictly < 16000 under causal left-padded STFT
                assert torch.allclose(y_clean[:, :100, :], y_pert[:, :100, :], atol=1e-5)


def test_furthest_pairs_baselines_synchronized_permutation_and_callbacks(
    tmp_path: Path,
) -> None:
    """Verifies Hydra furthest-pair baselines, param reduction, sync permute, and callbacks."""
    import math
    import numpy as np
    from muse_toolbox.callbacks import (
        CausalityCheckCallback,
        ComplexityProfilerCallback,
    )
    from muse_toolbox.callbacks.profile_utils import build_default_mic_pos
    from muse_toolbox.data.components.collate import raw_audio_collate_fn
    from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset
    from muse_toolbox.models.source_counting.osc import OSCmodule

    config_dir = str(PROJECT_ROOT / "configs")
    circ_pos = build_default_mic_pos(8, batch_size=2)
    batch = _make_batch(batch_size=2, num_mics=8, num_samples=48000)
    batch["mic_pos"] = circ_pos

    # 1. Hydra instantiation (num_mics=8 and num_mics=null) + ~7x spatial dim reduction
    for fusion_mode in ("early", "film"):
        for num_mics_override in ("8", "null"):
            GlobalHydra.instance().clear()
            with initialize_config_dir(config_dir=config_dir, version_base=None):
                cfg_all = compose(
                    config_name="default",
                    overrides=[
                        "model=osc_fusion",
                        f"model.source_count_estimator.fusion_mode={fusion_mode}",
                        "model.cond_feature_extractor.mode=all",
                        "model.num_mics=8",
                    ],
                )
                cfg_fur = compose(
                    config_name="default",
                    overrides=[
                        "model=osc_fusion",
                        f"model.source_count_estimator.fusion_mode={fusion_mode}",
                        "model.cond_feature_extractor.mode=furthest",
                        "model.cond_feature_extractor.num_pairs=4",
                        f"model.num_mics={num_mics_override}",
                    ],
                )
            model_all = instantiate(cfg_all.model)
            model_fur = instantiate(cfg_fur.model)
            assert model_fur.source_count_estimator.cond_num_channels == 4
            assert model_fur.num_params < model_all.num_params
            assert model_all.num_params / model_fur.num_params > 4.0

            model_fur.train()
            model_fur.zero_grad()
            loss = model_fur.training_step(batch, idx=0)
            assert torch.isfinite(loss)
            loss.backward()

    # 2. CausalityCheckCallback + ComplexityProfilerCallback on CPU and CUDA
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg_cb = compose(
            config_name="default",
            overrides=[
                "model=osc_fusion",
                "model.source_count_estimator.fusion_mode=film",
                "model.cond_feature_extractor.mode=furthest",
                "model.cond_feature_extractor.num_pairs=4",
                "model.source_count_estimator.causal=true",
                "model.source_count_estimator.embed_dim=64",
                "model.source_count_estimator.n_layers=2",
                "model.source_count_estimator.ff_inner=128",
                "model.num_mics=null",
                "model.check_causality=true",
                "model.compute_complexity_metrics=true",
            ],
        )
    model_cb = instantiate(cfg_cb.model)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        model_cb = model_cb.to(torch.device(dev))
        cb_caus = CausalityCheckCallback(eval_window_s=2.0)
        cb_caus.on_test_start(None, model_cb)  # type: ignore[arg-type]
        assert model_cb.causality_metrics["is_strictly_causal"] is True
        cb_comp = ComplexityProfilerCallback(
            warmup_steps=1, active_steps=1, cpu_warmup_steps=1, cpu_active_steps=1
        )
        cb_comp.on_test_start(None, model_cb)  # type: ignore[arg-type]
        assert model_cb.complexity_metrics["gmacs_per_sec"] > 0
        assert model_cb.complexity_metrics["dnn_gflops_per_sec"] > 0

    # 3. Synchronized channel & coordinate permutation in OSCmodule.forward()
    tr = STFTtransform(
        frame_length=0.025,
        frame_shift=0.010,
        sampling_frequency=16000,
        window_type="hann",
        remove_DC=True,
        remove_Nyquist=True,
    )
    fe_csipd = CSIPD_Feature_Extractor(transform=tr, mode="furthest", num_pairs=4)
    est_spat = TransformerEstimator(
        input_dim=fe_csipd.feature_dim,
        transform=tr,
        max_sources=4,
        num_input_channels=4,
        causal=False,
        chunk_size=3,
        subsample=5,
        embed_dim=16,
        n_heads=2,
        ff_inner=32,
        n_layers=1,
        dropout=0.0,
    )
    osc_perm = OSCmodule(
        transform=tr,
        feature_extractor=fe_csipd,
        source_count_estimator=est_spat,
        permute_channels=True,
    )
    osc_perm.train()

    torch.manual_seed(2026)
    pos_unique = torch.tensor(
        [
            [0.00, 0.00, 0.0],
            [0.03, 0.01, 0.0],
            [0.07, 0.02, 0.0],
            [0.12, -0.03, 0.0],
            [0.19, 0.05, 0.0],
            [0.27, -0.06, 0.0],
            [0.37, 0.09, 0.0],
            [0.50, 0.14, 0.0],
        ],
        dtype=torch.float32,
    )
    # Encode channel physical slot into x's DC/sinusoid signature to verify 1:1 permutation alignment
    t_axis = torch.arange(16000, dtype=torch.float32) / 16000.0
    x_sig = torch.stack([torch.sin(2.0 * math.pi * (120.0 + 40.0 * k) * t_axis) for k in range(8)])
    perm_batch = {
        "input": x_sig.unsqueeze(0),
        "mic_lengths": torch.tensor([8], dtype=torch.long),
        "time_lengths": torch.tensor([16000], dtype=torch.long),
        "mic_pos": pos_unique.unsqueeze(0).clone(),
        "meta": {"source_count": [torch.zeros(100, dtype=torch.long)]},
    }
    captured_feats: list[torch.Tensor] = []
    with patch.object(
        osc_perm.feature_extractor,
        "forward_stft",
        wraps=osc_perm.feature_extractor.forward_stft,
    ) as wrap_fwd:
        _ = osc_perm(perm_batch)
        out_feats = wrap_fwd.call_args
        _ = out_feats
        captured_feats.append(perm_batch["mic_pos"][0].clone())
    permuted_pos = captured_feats[0]
    # Every coordinate in permuted_pos must be an exact permutation of pos_unique
    orig_dists = torch.sort(torch.pdist(pos_unique)).values
    perm_dists = torch.sort(torch.pdist(permuted_pos)).values
    assert torch.allclose(orig_dists, perm_dists, atol=1e-6)
    # Directly verify x and mic_pos received the SAME permutation inside forward()
    seen_x: list[torch.Tensor] = []
    orig_encode = osc_perm.transform.encode

    def _capture_encode(inp: torch.Tensor) -> torch.Tensor:
        seen_x.append(inp.detach().clone())
        return orig_encode(inp)

    with patch.object(osc_perm.transform, "encode", side_effect=_capture_encode):
        b_copy = {
            "input": x_sig.unsqueeze(0).clone(),
            "mic_lengths": torch.tensor([8], dtype=torch.long),
            "time_lengths": torch.tensor([16000], dtype=torch.long),
            "mic_pos": pos_unique.unsqueeze(0).clone(),
            "meta": {"source_count": [torch.zeros(100, dtype=torch.long)]},
        }
        _ = osc_perm(b_copy)
    permuted_x = seen_x[0][0]
    aligned_pos = b_copy["mic_pos"][0]
    recovered_perm = [
        int(torch.argmin(torch.norm(permuted_x[j] - x_sig, dim=-1)).item())
        for j in range(8)
    ]
    assert torch.allclose(aligned_pos, pos_unique[recovered_perm], atol=1e-6)

    # 4. DynamicChunkDataset lazy AMI backfill (without mic_pos saved on disk) + raw_audio_collate_fn
    split_dir = tmp_path / "train"
    split_dir.mkdir(parents=True)
    for key, n_mics, m_id, arr_id in (
        ("IS1008a_Array2", 4, "IS1008a", "Array2"),
        ("EN2001a_Array1", 8, "EN2001a", "Array1"),
    ):
        np.save(split_dir / f"{key}_audio.npy", np.random.randn(n_mics, 3200).astype(np.float32))
        np.save(split_dir / f"{key}_sad.npy", np.zeros((2, 3200), dtype=bool))
        torch.save({"meeting_id": m_id, "array_id": arr_id, "sampling_frequency": 16000}, split_dir / f"{key}_meta.pt")

    ds = DynamicChunkDataset(
        data_dir=split_dir,
        split="train",
        chunk_length_s=0.2,
        min_context_s=0.1,
        train_items_per_epoch=4,
        augmentation={"enabled": False},
        fs=16000,
        transform=tr,
    )
    items = [ds[i] for i in range(2)]
    assert all("mic_pos" in it for it in items)
    collated = raw_audio_collate_fn(items)
    assert collated["mic_pos"].shape == (2, int(collated["mic_lengths"].max().item()), 3)


def test_include_sad_tensors_toggle_preserves_loss_eval_and_metrics(tmp_path: Path) -> None:
    """Verifies ``include_sad_tensors=False`` omits heavy SAD tensors without altering source counting."""
    import random

    import numpy as np
    from torch.utils.data import DataLoader

    from muse_toolbox.data.components.collate import raw_audio_collate_fn
    from muse_toolbox.data.components.dynamic_chunk_dataset import DynamicChunkDataset
    from muse_toolbox.models.components.feature_extractors.log_mel import (
        LogMel_Feature_Extractor,
    )
    from muse_toolbox.models.source_counting.estimators.transformer_estimator import (
        TransformerEstimator,
    )
    from muse_toolbox.models.source_counting.osc import OSCmodule
    from muse_toolbox.utils.dsp.transforms import STFTtransform

    rng = np.random.default_rng(123)
    split_dir = tmp_path / "val"
    split_dir.mkdir(parents=True)
    num_samples = 48000  # 3.0 s -> 300 frames at 10 ms hop
    audio_arr = rng.standard_normal((8, num_samples)).astype(np.float32)
    sad_arr = np.zeros((3, num_samples), dtype=bool)
    sad_arr[0, 1600:32000] = True
    sad_arr[1, 16000:40000] = True
    sad_arr[2, 24000:46000] = True
    np.save(split_dir / "EN2001a_Array1_audio.npy", audio_arr)
    np.save(split_dir / "EN2001a_Array1_sad.npy", sad_arr)
    torch.save(
        {
            "meeting_id": "EN2001a",
            "array_id": "Array1",
            "sampling_frequency": 16000,
        },
        split_dir / "EN2001a_Array1_meta.pt",
    )

    tr = STFTtransform(frame_length=0.025, frame_shift=0.010, sampling_frequency=16000.0)

    random.seed(42)
    ds_with_sad = DynamicChunkDataset(
        data_dir=split_dir,
        split="val",
        chunk_length_s=3.0,
        min_context_s=1.5,
        train_items_per_epoch=None,
        augmentation={"enabled": False},
        fs=16000,
        transform=tr,
        include_sad_tensors=True,
    )
    random.seed(42)
    ds_no_sad = DynamicChunkDataset(
        data_dir=split_dir,
        split="val",
        chunk_length_s=3.0,
        min_context_s=1.5,
        train_items_per_epoch=None,
        augmentation={"enabled": False},
        fs=16000,
        transform=tr,
        include_sad_tensors=False,
    )

    assert len(ds_with_sad) == len(ds_no_sad) == 1
    item_with = ds_with_sad[0]
    item_without = ds_no_sad[0]

    assert "sad_samples" in item_with["meta"] and "sad_frames" in item_with["meta"]
    assert "sad_samples" not in item_without["meta"]
    assert "sad_frames" not in item_without["meta"]
    assert torch.equal(item_without["input"], item_with["input"])
    assert torch.equal(item_without["mic_pos"], item_with["mic_pos"])
    assert torch.equal(item_without["meta"]["source_count"], item_with["meta"]["source_count"])

    dl_no_sad = DataLoader(
        ds_no_sad,
        batch_size=1,
        num_workers=2,
        shuffle=False,
        collate_fn=raw_audio_collate_fn,
    )
    batch = next(iter(dl_no_sad))
    assert "sad_samples" not in batch["meta"]
    assert "sad_frames" not in batch["meta"]

    fe = LogMel_Feature_Extractor(transform=tr, mode="ref", ref_channel=0, n_mels=80)
    est = TransformerEstimator(
        input_dim=80,
        transform=tr,
        max_sources=4,
        causal=False,
        embed_dim=32,
        n_heads=4,
        ff_inner=64,
        n_layers=1,
    )
    osc = OSCmodule(
        transform=tr,
        feature_extractor=fe,
        source_count_estimator=est,
        permute_channels=False,
        metrics_val={"AveragePrecision": {"max_sources": 4}, "Accuracy": {}},
    )
    osc.eval()
    with torch.no_grad():
        loss_dict, processed = osc._common_step(batch, 0, "val")
        assert torch.isfinite(loss_dict["loss"])
        prepared = osc._prepare_eval_estimates_and_targets(processed, "val")
        osc._metric_step(processed, 0, "val", prepared=prepared)
        computed = osc.metric_collections["val"].compute()
        assert "mAP" in computed and "Accuracy" in computed


def test_context_window_parity_and_causal_burnin_guards(caplog: Any) -> None:
    """Verifies explicit past/future context parity, legacy fallback, and burn-in guards."""
    import logging

    from muse_toolbox.models.components.feature_extractors import (
        CSIPD_Feature_Extractor,
        LogMel_Feature_Extractor,
    )
    from muse_toolbox.models.source_counting.estimators.transformer_estimator import (
        CatPoolNorm,
        FusionTransformerEstimator,
        TransformerEstimator,
    )
    from muse_toolbox.models.source_counting.osc import OSCmodule

    tf = STFTtransform(
        sampling_frequency=16000, frame_length=0.025, frame_shift=0.010
    )

    # 1. Exact 1.000x parameter parity between NC (7p+1+7f=15) and C (14p+1+0f=15)
    est_nc = TransformerEstimator(
        input_dim=80,
        transform=tf,
        max_sources=4,
        causal=False,
        past_context_frames=7,
        future_context_frames=7,
        subsample=10,
    )
    est_c15 = TransformerEstimator(
        input_dim=80,
        transform=tf,
        max_sources=4,
        causal=True,
        past_context_frames=14,
        future_context_frames=0,
        subsample=5,
    )
    assert est_nc.context_frames == 15
    assert est_c15.context_frames == 15
    assert sum(p.numel() for p in est_nc.parameters()) == sum(
        p.numel() for p in est_c15.parameters()
    )
    cfg_c15 = est_c15.get_config()
    assert cfg_c15["past_context_frames"] == 14
    assert cfg_c15["future_context_frames"] == 0
    assert cfg_c15["context_frames"] == 15
    assert cfg_c15["chunk_size"] == 14

    cond_fe = CSIPD_Feature_Extractor(transform=tf, mode="furthest", num_pairs=4)
    fest_nc = FusionTransformerEstimator(
        input_dim=80,
        cond_input_dim=cond_fe.feature_dim,
        transform=tf,
        max_sources=4,
        cond_num_channels=4,
        fusion_mode="early",
        causal=False,
        past_context_frames=7,
        future_context_frames=7,
        subsample=10,
    )
    fest_c15 = FusionTransformerEstimator(
        input_dim=80,
        cond_input_dim=cond_fe.feature_dim,
        transform=tf,
        max_sources=4,
        cond_num_channels=4,
        fusion_mode="early",
        causal=True,
        past_context_frames=14,
        future_context_frames=0,
        subsample=5,
    )
    assert sum(p.numel() for p in fest_nc.parameters()) == sum(
        p.numel() for p in fest_c15.parameters()
    )

    # 2. Causal mode rejects future_context_frames > 0
    try:
        CatPoolNorm(
            input_dim=16,
            causal=True,
            past_context_frames=7,
            future_context_frames=2,
            subsample=1,
        )
        raise AssertionError("Expected ValueError for causal future_context_frames > 0")
    except ValueError:
        pass

    # 3. Legacy chunk_size fallback matches explicit arguments identically
    cpn_legacy = CatPoolNorm(input_dim=8, chunk_size=7, subsample=5, causal=True)
    cpn_explicit = CatPoolNorm(
        input_dim=8,
        past_context_frames=7,
        future_context_frames=0,
        subsample=5,
        causal=True,
    )
    assert cpn_legacy.context_frames == cpn_explicit.context_frames == 8
    assert cpn_legacy.past_context_frames == 7
    assert cpn_legacy.future_context_frames == 0

    # 3b. Bit-exact forward + backward parity of unfold stride=(sub, 1) vs stride=(1, 1) + [::sub]
    for sub in (1, 5, 10):
        torch.manual_seed(17 + sub)
        cpn = CatPoolNorm(
            input_dim=8,
            past_context_frames=14,
            future_context_frames=0,
            subsample=sub,
            causal=True,
        )
        x_base = torch.randn(2, 8, 70, dtype=torch.float32)
        x_fast = x_base.clone().requires_grad_(True)
        x_ref = x_base.clone().requires_grad_(True)

        y_fast = cpn(x_fast)
        x_pad = torch.nn.functional.pad(x_ref, (14, 0))
        u_ref = torch.nn.functional.unfold(
            x_pad.unsqueeze(-1), kernel_size=(15, 1), padding=0, stride=(1, 1)
        )
        if sub > 1:
            u_ref = u_ref[..., ::sub]
        y_ref = cpn.norm(u_ref.transpose(1, 2)).transpose(1, 2)

        assert torch.equal(y_fast, y_ref), f"Forward mismatch for sub={sub}"
        upstream = torch.randn_like(y_fast)
        (y_fast * upstream).sum().backward()
        (y_ref * upstream).sum().backward()
        assert x_fast.grad is not None and x_ref.grad is not None
        assert torch.allclose(x_fast.grad, x_ref.grad, atol=1e-6, rtol=1e-6), (
            f"Backward gradient mismatch for sub={sub}"
        )

    # 4. causal_burnin warnings: zero warnings on aligned 7s/2s (burnin=200, hop=500),
    #    one-time warnings on narrow margin or non-divisible burn-in/hop.
    def _build_dummy_processed(start_sample: int, hop_samples: int, n_frames: int) -> dict[str, Any]:
        return {
            "estimates": torch.zeros((1, n_frames, 5), dtype=torch.float32),
            "time_lengths": torch.tensor([n_frames * 160], dtype=torch.long),
            "meta": {
                "recording_id": ["rec_a"],
                "start_sample": [start_sample],
                "hop_samples": [hop_samples],
                "is_last_chunk": [False],
                "source_count": [torch.zeros((n_frames,), dtype=torch.long)],
            },
        }

    fe = LogMel_Feature_Extractor(transform=tf, mode="ref", ref_channel=0, n_mels=80)
    for sub in (1, 5, 10):
        osc_ok = OSCmodule(
            transform=tf,
            feature_extractor=fe,
            source_count_estimator=TransformerEstimator(
                input_dim=80,
                transform=tf,
                max_sources=4,
                causal=True,
                past_context_frames=14,
                future_context_frames=0,
                subsample=sub,
                embed_dim=32,
                n_heads=4,
                ff_inner=64,
                n_layers=1,
            ),
        )
        with caplog.at_level(logging.WARNING, logger="muse_toolbox.models.source_counting.osc"):
            caplog.clear()
            osc_ok._prepare_eval_estimates_and_targets(
                _build_dummy_processed(0, 500 * 160, 700), "val"
            )
            osc_ok._prepare_eval_estimates_and_targets(
                _build_dummy_processed(500 * 160, 500 * 160, 700), "val"
            )
        assert not [r for r in caplog.records if "causal_burnin" in r.message]

    osc_warn = OSCmodule(
        transform=tf,
        feature_extractor=fe,
        source_count_estimator=TransformerEstimator(
            input_dim=80,
            transform=tf,
            max_sources=4,
            causal=True,
            past_context_frames=14,
            future_context_frames=0,
            subsample=5,
            embed_dim=32,
            n_heads=4,
            ff_inner=64,
            n_layers=1,
        ),
    )
    with caplog.at_level(logging.WARNING, logger="muse_toolbox.models.source_counting.osc"):
        caplog.clear()
        osc_warn._prepare_eval_estimates_and_targets(
            _build_dummy_processed(0, 103 * 160, 130), "val"
        )
        osc_warn._prepare_eval_estimates_and_targets(
            _build_dummy_processed(103 * 160, 103 * 160, 130), "val"
        )
        osc_warn._prepare_eval_estimates_and_targets(
            _build_dummy_processed(206 * 160, 103 * 160, 130), "val"
        )
    msgs = [r.message for r in caplog.records if "causal_burnin" in r.message]
    assert len(msgs) == 2
    assert any("margin" in m for m in msgs)
    assert any("subsampling grid" in m for m in msgs)
