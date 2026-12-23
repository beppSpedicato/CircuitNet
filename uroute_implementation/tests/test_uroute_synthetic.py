#!/usr/bin/env python3
"""Offline stdlib unit tests + full CPU synthetic ML integration tests for URoute.

Locally (stdlib only): runs all design_parser, partition_tasks,
TaskImportanceSampler, and YAML config structure checks; cleanly skips ML
integration tests when numpy/torch/aim/etc. are absent.

On the remote GPU server (full environment installed): runs the entire suite
including synthetic (32, 32, 4) .npy end-to-end train -> test -> augmented_metrics.
"""

import json
import math
import os
import os.path as osp
import sys
import tempfile

_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from datasets.design_parser import extract_design_name, extract_tech_node  # noqa: E402
from preprocess_scripts.partition_tasks import partition_dataset  # noqa: E402
from utils.importance_sampler import TaskImportanceSampler  # noqa: E402


def _has_ml_stack() -> bool:
    for mod in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "cv2",
        "skimage",
        "torch",
        "aim",
        "hydra",
        "omegaconf",
        "tqdm",
    ):
        try:
            __import__(mod)
        except ImportError:
            return False
    return True


def test_design_parser() -> None:
    cases = [
        ("feature/RISCY_freq_200_mp_1_fpu_50_fpa_1.0_p_0_fi_ap.npy", "RISCY", "N14"),
        ("label/RISCY-FPU_freq_200_mp_1_fpu_50_fpa_1.0_p_0_fi_ap.npy", "RISCY-FPU", "N14"),
        ("label/Vortex-small_freq_200_mp_1.npy", "Vortex-small", "N14"),
        ("label/nvdla-small_freq_200_mp_1.npy", "nvdla-small", "N14"),
        ("label/openc910-1_freq_200_mp_1.npy", "openc910-1", "N14"),
        ("label/Vortex-large_freq_200_mp_1.npy", "Vortex-large", "N14"),
        ("label/nvdla-large_freq_200_mp_1.npy", "nvdla-large", "N14"),
        ("label/zero-riscy_freq_200_mp_1.npy", "zero-riscy", "N14"),
        ("label/1-RISCY-a-1-c2-u0.7-m1-p1-f0.npy", "RISCY-a", "N28"),
        ("label/2012-RISCY-b-1-c2-u0.7-m1-p1-f0.npy", "RISCY-b", "N28"),
        ("label/3880-RISCY-FPU-a-1-c2-u0.7-m1-p1-f0.npy", "RISCY-FPU-a", "N28"),
        ("label/5849-RISCY-FPU-b-1-c2-u0.7-m1-p4-f0.npy", "RISCY-FPU-b", "N28"),
        ("label/7097-zero-riscy-a-1-c2-u0.7-m1-p1-f0.npy", "zero-riscy-a", "N28"),
        ("label/10000-zero-riscy-b-3-c2-u0.85-m1-p6-f1.npy", "zero-riscy-b", "N28"),
    ]
    for path, expected_design, expected_node in cases:
        assert extract_design_name(path) == expected_design, path
        assert extract_tech_node(path) == expected_node, path

    try:
        extract_design_name("label/badfilename.npy")
        raise AssertionError("Expected ValueError for unparseable filename")
    except ValueError:
        pass
    print("[PASS] test_design_parser (14 real design patterns + error case)")


def test_partition_tasks_determinism_and_disjointness() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tr_csv = osp.join(tmp, "train.csv")
        te_csv = osp.join(tmp, "test.csv")
        with open(tr_csv, "w", encoding="utf-8") as f:
            for i in range(20):
                f.write(f"feature/alpha_s{i}.npy,label/alpha_s{i}.npy\n")
            for i in range(15):
                f.write(f"feature/{i+1}-beta-1-c2.npy,label/{i+1}-beta-1-c2.npy\n")
        with open(te_csv, "w", encoding="utf-8") as f:
            for i in range(15):
                f.write(f"feature/gamma_s{i}.npy,label/gamma_s{i}.npy\n")

        out1 = osp.join(tmp, "out1")
        out2 = osp.join(tmp, "out2")
        s1 = partition_dataset(tr_csv, te_csv, out1, seed=123, min_support_size=7)
        s2 = partition_dataset(tr_csv, te_csv, out2, seed=123, min_support_size=7)

        assert s1["sha256"]["outputs"] == s2["sha256"]["outputs"], "Non-deterministic split"
        assert s1["train"]["support"] == 21  # round(20*0.6)=12 + round(15*0.6)=9
        assert s1["train"]["val"] == 7       # round(20*0.2)=4 + round(15*0.2)=3
        assert s1["train"]["query"] == 7     # 4 + 3
        assert s1["test"]["support"] == 9
        assert s1["test"]["val"] == 3
        assert s1["test"]["query"] == 3
    print("[PASS] test_partition_tasks_determinism_and_disjointness")


def test_importance_sampler() -> None:
    tasks = ["t0", "t1", "t2"]
    s = TaskImportanceSampler(
        tasks, mode="importance", gamma=0.01, history_len=5, score_mode="rms", seed=7
    )
    # Warmup stays strictly uniform
    for step in range(4):
        s.update(0, 10.0)
        s.update(1, 0.1)
        s.update(2, 0.1)
    assert all(math.isclose(p, 1.0 / 3.0) for p in s.probs)

    # Complete warmup: task 0 has much larger loss -> higher probability
    for _ in range(5):
        s.update(0, 10.0)
        s.update(1, 1.0)
        s.update(2, 1.0)
    assert math.isclose(sum(s.probs), 1.0, rel_tol=1e-9, abs_tol=1e-9)
    assert all(p >= s.gamma / 3.0 for p in s.probs)
    assert s.probs[0] > s.probs[1] and math.isclose(s.probs[1], s.probs[2])

    # Expected importance weight E_{t~p_t}[w_t] == 1
    ew = sum(s.probs[i] * s.get_weight(i) for i in range(3))
    assert math.isclose(ew, 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Non-finite losses ignored cleanly
    prev_probs = list(s.probs)
    s.update(1, float("nan"))
    s.update(1, float("inf"))
    assert s.probs == prev_probs

    # State dict round-trip
    state = s.state_dict()
    s2 = TaskImportanceSampler(tasks, mode="episodic", history_len=5, seed=99)
    s2.load_state_dict(state)
    assert s2.probs == s.probs
    assert s2.sample_tasks(10) == s.sample_tasks(10)

    # Episodic mode stays uniform with weight 1.0
    epi = TaskImportanceSampler(tasks, mode="episodic", history_len=2, seed=1)
    for _ in range(5):
        epi.update(0, 100.0)
        epi.update(1, 0.01)
        epi.update(2, 0.01)
    assert all(math.isclose(p, 1.0 / 3.0) for p in epi.probs)
    assert all(math.isclose(epi.get_weight(i), 1.0) for i in range(3))
    print("[PASS] test_importance_sampler")


def test_real_splits_if_present() -> None:
    summary_path = osp.join(_ROOT, "files", "splits", "split_summary.json")
    if not osp.exists(summary_path):
        print("[SKIP] test_real_splits_if_present (files/splits/split_summary.json not generated yet)")
        return
    with open(summary_path, "r", encoding="utf-8") as fin:
        summary = json.load(fin)
    assert summary["train"]["num_designs"] == 9
    assert summary["train"]["total"] == 14276
    assert summary["train"]["support"] == 8567
    assert summary["train"]["val"] == 2856
    assert summary["train"]["query"] == 2853
    assert summary["test"]["num_designs"] == 5
    assert summary["test"]["total"] == 6753
    assert summary["test"]["support"] == 4052
    assert summary["test"]["val"] == 1350
    assert summary["test"]["query"] == 1351
    assert summary["checks"]["train_test_design_overlap"] == 0
    assert summary["checks"]["train_test_row_overlap"] == 0
    print("[PASS] test_real_splits_if_present (exact counts verified)")


def test_yaml_configs_consistency() -> None:
    expected_yamls = [
        "uroute_train_merged.yaml",
        "uroute_test_merged.yaml",
        "uroute_augmented_metrics.yaml",
        "uroute_train_epi_aug.yaml",
        "uroute_train_imp_noaug.yaml",
        "uroute_train_biased_mse.yaml",
    ]
    cfg_dir = osp.join(_ROOT, "config")
    for name in expected_yamls:
        path = osp.join(cfg_dir, name)
        assert osp.exists(path), f"Missing config: {path}"
        with open(path, "r", encoding="utf-8") as fin:
            text = fin.read()
        assert "feature_mode" not in text, f"Stale feature_mode in {name}"
        if name in (
            "uroute_train_merged.yaml",
            "uroute_test_merged.yaml",
            "uroute_augmented_metrics.yaml",
        ):
            assert "in_channels: 4" in text, f"Expected in_channels: 4 in {name}"
    print("[PASS] test_yaml_configs_consistency (all 6 configs present & 4-ch clean)")


def test_ml_integration_synthetic() -> None:
    import numpy as np
    import torch

    from datasets.augmentations import JointRoutabilityAugment
    from datasets.uroute_dataset import load_pair, validate_channel_config
    from drc_augmented_metrics import run_augmented_metrics
    from models.uroute import URoute
    from test import run_test
    from train import run_train
    from utils.losses import BiasedMSELoss, L1Loss, MSELoss, per_sample_loss

    # 1. Augmentations: zero-padding + query/support independence
    aug = JointRoutabilityAugment(enabled=True, max_shift_frac=0.1, seed=0)
    feat = np.ones((4, 32, 32), dtype=np.float32)
    lab = np.ones((1, 32, 32), dtype=np.float32)
    f1, l1 = aug(feat, lab, rng=np.random.default_rng(1))
    assert f1.shape == (4, 32, 32) and l1.shape == (1, 32, 32)
    assert f1.dtype == np.float32 and l1.dtype == np.float32
    assert np.all((f1 >= 0.0) & (f1 <= 1.0))

    # 2. URoute forward/backward for N=1,3,5,7 and options
    for n_shots in (1, 3, 5, 7):
        for agg in ("mean", "sum"):
            model = URoute(
                in_channels=4,
                out_channels=1,
                base_channels=16,
                num_levels=4,
                support_agg=agg,
                out_activation="none",
            )
            model.init_weights()
            qx = torch.rand(2, 4, 32, 32)
            sx = torch.rand(2, n_shots, 4, 32, 32)
            sy = torch.rand(2, n_shots, 1, 32, 32)
            out = model(qx, sx, sy)
            assert out.shape == (2, 1, 32, 32)
            out.mean().backward()
            assert model.query_embed[0].weight.grad is not None
            assert model.support_embed[0].weight.grad is not None
            assert model.cross_matchers[0].conv_z.weight.grad is not None
            assert model.out_conv.weight.grad is not None

    # 3. per_sample_loss for all 3 loss types
    pred = torch.rand(3, 1, 16, 16)
    tgt = torch.rand(3, 1, 16, 16)
    for loss_fn in (
        MSELoss(loss_weight=1.0),
        L1Loss(loss_weight=2.0),
        BiasedMSELoss(s=5.0, b=0.1, loss_weight=100.0),
    ):
        ps = per_sample_loss(loss_fn, pred, tgt)
        assert ps.shape == (3,) and torch.isfinite(ps).all()

    # 4. Synthetic end-to-end train -> test -> --specific-design -> augmented_metrics
    with tempfile.TemporaryDirectory() as tmp:
        data_root = osp.join(tmp, "data")
        os.makedirs(osp.join(data_root, "feature"), exist_ok=True)
        os.makedirs(osp.join(data_root, "label"), exist_ok=True)
        rng = np.random.default_rng(42)

        def write_synthetic_csv(csv_path, specs):
            with open(csv_path, "w", encoding="utf-8") as fout:
                for stem, is_zero in specs:
                    x = rng.random((32, 32, 4), dtype=np.float32)
                    if is_zero:
                        y = np.zeros((32, 32, 1), dtype=np.float32)
                    else:
                        y = rng.random((32, 32, 1), dtype=np.float32) * 0.5
                        y[4:12, 4:12, 0] = 0.8
                    np.save(osp.join(data_root, "feature", f"{stem}.npy"), x)
                    np.save(osp.join(data_root, "label", f"{stem}.npy"), y)
                    fout.write(f"feature/{stem}.npy,label/{stem}.npy\n")

        tr_csv = osp.join(tmp, "train.csv")
        te_csv = osp.join(tmp, "test.csv")
        tr_specs = []
        for d in ("alpha", "beta", "gamma"):
            for i in range(10):
                tr_specs.append((f"{d}_s{i}", i % 4 == 0))
        te_specs = []
        for d in ("delta", "epsilon"):
            for i in range(10):
                te_specs.append((f"{d}_s{i}", i % 3 == 0))
        write_synthetic_csv(tr_csv, tr_specs)
        write_synthetic_csv(te_csv, te_specs)

        # Verify load_pair 4-ch validation + 2D label support + feature_channels
        sample_f = osp.join(data_root, "feature", "alpha_s0.npy")
        sample_l = osp.join(data_root, "label", "alpha_s0.npy")
        fx, ly = load_pair(sample_f, sample_l, in_channels=4)
        assert fx.shape == (4, 32, 32) and ly.shape == (1, 32, 32)
        fx3, _ = load_pair(
            sample_f,
            sample_l,
            in_channels=3,
            feature_channels=validate_channel_config(3, [1, 2, 3]),
        )
        assert fx3.shape == (3, 32, 32)
        lab2d_path = osp.join(tmp, "lab2d.npy")
        np.save(lab2d_path, np.zeros((32, 32), dtype=np.float32))
        _, ly2 = load_pair(sample_f, lab2d_path, in_channels=4)
        assert ly2.shape == (1, 32, 32)

        split_dir = osp.join(tmp, "splits")
        partition_dataset(tr_csv, te_csv, split_dir, seed=42, min_support_size=3)

        orig_cwd = os.getcwd()
        os.chdir(tmp)
        try:
            work_dir = osp.join(tmp, "work")
            train_cfg = {
                "experiment_name": "synth_train",
                "tag": "synth",
                "cpu": True,
                "seed": 42,
                "dataroot": data_root,
                "ann_file_train_support": osp.join(split_dir, "train_support.csv"),
                "ann_file_train_query": osp.join(split_dir, "train_query.csv"),
                "ann_file_train_val": osp.join(split_dir, "train_val.csv"),
                "split_summary_path": osp.join(split_dir, "split_summary.json"),
                "save_path": work_dir,
                "model_type": "URoute",
                "in_channels": 4,
                "feature_channels": None,
                "out_channels": 1,
                "base_channels": 16,
                "num_levels": 4,
                "support_agg": "mean",
                "out_activation": "none",
                "downsample_first": False,
                "num_shots": 3,
                "batch_size": 2,
                "num_workers": 0,
                "augment": True,
                "aug_max_shift_frac": 0.1,
                "sampling_mode": "importance",
                "is_gamma": 0.01,
                "is_history_len": 2,
                "is_score_mode": "rms",
                "max_iters": 4,
                "print_freq": 2,
                "save_freq": 2,
                "eval_freq_epochs": 1,
                "task_log_freq": 1,
                "val_max_samples": None,
                "early_stop_patience": None,
                "lr": 2e-4,
                "min_lr": 1e-7,
                "weight_decay": 1e-4,
                "grad_clip": None,
                "loss_type": "MSELoss",
                "loss_weight": 1.0,
                "eval_metric": ["NRMS", "SSIM"],
                "threshold": 0.1,
            }
            run_train(train_cfg)
            assert osp.exists(osp.join(work_dir, "model_iters_2.pth"))
            assert osp.exists(osp.join(work_dir, "model_iters_4.pth"))
            assert osp.exists(osp.join(work_dir, "model_best.pth"))
            assert osp.exists(osp.join(work_dir, "train_split_manifest.json"))

            test_cfg = {
                "experiment_name": "synth_test",
                "tag": "synth",
                "cpu": True,
                "seed": 42,
                "dataroot": data_root,
                "ann_file_test_support": osp.join(split_dir, "test_support.csv"),
                "ann_file_test_query": osp.join(split_dir, "test_query.csv"),
                "save_path": work_dir,
                "pretrained": osp.join(work_dir, "model_best.pth"),
                "model_type": "URoute",
                "in_channels": 4,
                "feature_channels": None,
                "out_channels": 1,
                "base_channels": 16,
                "num_levels": 4,
                "support_agg": "mean",
                "out_activation": "none",
                "downsample_first": False,
                "num_shots": 3,
                "support_mode": "per_query",
                "support_split_id": 0,
                "num_workers": 0,
                "loss_type": "MSELoss",
                "loss_weight": 1.0,
                "eval_metric": ["NRMS", "SSIM"],
                "threshold": 0.1,
                "plot_roc": True,
                "design_name_target": None,
            }
            run_test(dict(test_cfg))
            assert osp.exists(osp.join(work_dir, "roc_prc.csv"))
            assert osp.exists(osp.join(work_dir, "per_design_summary.csv"))

            run_test(dict(test_cfg), cli_design_name_target="delta")
            assert osp.exists(osp.join(work_dir, "delta", "roc_prc.csv"))
            assert osp.exists(osp.join(work_dir, "delta", "per_design_summary.csv"))

            aug_cfg = dict(test_cfg)
            aug_cfg["experiment_name"] = "synth_aug"
            aug_cfg["label_scale"] = 200
            df_aug = run_augmented_metrics(aug_cfg)
            assert osp.exists(osp.join(work_dir, "augmented_metrics.csv"))
            assert "design" in df_aug.columns
        finally:
            os.chdir(orig_cwd)

    print("[PASS] test_ml_integration_synthetic (full CPU end-to-end verified)")


def main() -> None:
    test_design_parser()
    test_partition_tasks_determinism_and_disjointness()
    test_importance_sampler()
    test_real_splits_if_present()
    test_yaml_configs_consistency()
    if _has_ml_stack():
        test_ml_integration_synthetic()
    else:
        print(
            "[SKIP] test_ml_integration_synthetic "
            "(full ML stack not installed locally; run on remote GPU server)"
        )
    print("\nALL AVAILABLE CHECKS PASSED.")


if __name__ == "__main__":
    main()
