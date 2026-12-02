"""Tests for Fine39-Bio taxonomy, Partial-Label eval, Mutex-EJ decoding, and Stage 4 DualPathMFP."""

from pathlib import Path

import numpy as np
import torch

from mfp_nova.bio_taxonomy import (
    build_fine39_bio_targets,
    cluster_balanced_positive_multipliers,
    granularity_mutex_matrix,
    partial_label_bio_eval,
)
from mfp_nova.data import PeptideData
from mfp_nova.decisions import apply_decision
from mfp_nova.models.dualpath_mfp import DualPathMFP
from mfp_nova.multimodal import collate_multimodal, label_statistics
from mfp_nova.pharmafield_probe import ExactSubsetEnergyHead, fine39_bio_supervision_loss

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "therapeutic_2025"


def _make_sample(length, input_dim=32, pep_dim=16, num_labels=39, seed=0):
    g = torch.Generator().manual_seed(seed)
    aa = torch.randint(1, 21, (length,), generator=g)
    d = torch.randint(0, 2, (length,), generator=g)
    mask = torch.ones(length, dtype=torch.bool)
    esm = torch.randn(length, input_dim, generator=g)
    esm_pep = torch.randn(length, pep_dim, generator=g)
    y = torch.zeros(num_labels)
    y[seed % num_labels] = 1.0
    y_bio = y.clone()
    m_obs = torch.ones(num_labels)
    # Mask a couple of subtypes as unobserved under __unknown.
    m_obs[(seed + 1) % num_labels] = 0.0
    return {
        "aa": aa,
        "d": d,
        "mask": mask,
        "esm": esm,
        "esm_peptide": esm_pep,
        "chemical": torch.tensor([2, 3], dtype=torch.int64),
        "residue_chem": torch.zeros(length, dtype=torch.int64),
        "terminal_caps": torch.tensor([True, False], dtype=torch.bool),
        "y": y,
        "y_bio": y_bio,
        "m_obs": m_obs,
        "row_id": torch.tensor(seed),
        "coords": torch.zeros(length, 3),
        "geometry": torch.zeros(length, 16),
        "struct_mask": torch.zeros(length, dtype=torch.bool),
        "dssp": torch.full((length,), 9, dtype=torch.int64),
        "edge_type": torch.zeros((length, length), dtype=torch.int64),
        "confidence_known": torch.zeros(length, dtype=torch.bool),
        "phys": torch.zeros(515),
        "phys_mask": torch.zeros(515, dtype=torch.bool),
        "struct_global": torch.zeros(25),
        "struct_global_mask": torch.zeros(25, dtype=torch.bool),
        "quality": torch.zeros(3, 6),
    }


def test_fine39_bio_targets_and_mutex_real_data():
    data = PeptideData(DATA_ROOT, "fine39")
    labels = data.labels
    mutex = granularity_mutex_matrix(labels)
    assert mutex.shape == (39, 39)
    assert int(mutex.sum() // 2) == 33

    # Verify strict 0 co-occurrence in all 33 mutex pairs across all original rows.
    orig_y = data.y[~data.augmented].astype(bool)
    co = (orig_y[:, :, None] & orig_y[:, None, :]) & mutex[None, :, :]
    assert not co.any(), "Unexpected co-occurrence in strict mutex pairs"

    bio = build_fine39_bio_targets(DATA_ROOT, include_omitted_parent_positives=True)
    ab_u = labels.index("antibacterial__unknown")
    ag_p = labels.index("anti_gram+")
    ag_m = labels.index("anti_gram_")
    am_u = labels.index("antimicrobial__unknown")

    only_ab_u = (data.y[:, ab_u] == 1) & (data.y[:, ag_p] == 0) & (data.y[:, ag_m] == 0)
    assert (bio["m_obs"][only_ab_u, ag_p] == 0.0).all()
    assert (bio["m_obs"][only_ab_u, ag_m] == 0.0).all()
    assert (bio["m_obs"][only_ab_u, ab_u] == 1.0).all()

    has_gp = data.y[:, ag_p] == 1
    assert (bio["y_bio"][has_gp, ab_u] == 1.0).all()
    assert (bio["y_bio"][has_gp, am_u] == 1.0).all()


def test_partial_label_bio_eval_and_mutex_expected_jaccard():
    labels = PeptideData(DATA_ROOT, "fine39").labels
    ab_u = labels.index("antibacterial__unknown")
    ag_p = labels.index("anti_gram+")
    ag_m = labels.index("anti_gram_")
    ac_u = labels.index("anticancer__unknown")
    ac_b = labels.index("antibreastcancer")
    ac_l = labels.index("antilungcancer")

    y = np.zeros((4, 39), dtype=bool)
    p = np.zeros((4, 39), dtype=bool)
    # Row 0: true antibacterial__unknown, pred anti_gram+ & anti_gram_ -> 1.0 partial-label (anti-gaming capped at 1 slot)
    y[0, ab_u] = True
    p[0, [ag_p, ag_m]] = True
    # Row 1: true anti_gram+, pred antibacterial__unknown -> 0.5 coarse credit (granularity-only zero)
    y[1, ag_p] = True
    p[1, ab_u] = True
    # Row 2: true anticancer__unknown, pred BOTH anticancer__unknown & antibreastcancer -> penalized (< 1.0)
    y[2, ac_u] = True
    p[2, [ac_u, ac_b]] = True
    # Row 3: true antibreastcancer, pred antilungcancer -> 0.0 (within anticancer axis, wrong subtype)
    y[3, ac_b] = True
    p[3, ac_l] = True

    res = partial_label_bio_eval(y, p, labels)
    assert res["granularity_only_zero_rows"] == 3  # rows 0, 1, 3 share biological axis despite 0 literal Jaccard
    assert res["cross_axis_zero_rows"] == 0
    assert res["illegal_mutex_rows"] == 1
    assert np.isclose(res["partial_label_jaccard_pct"], (1.0 + 0.5 + 0.5 + 0.0) / 4.0 * 100.0)

    # Mutex-EJ must forbid {antibacterial__unknown, anti_gram+} even when both probabilities are high.
    probs = np.full((1, 39), 0.01, dtype=np.float64)
    probs[0, ab_u] = 0.72
    probs[0, ag_p] = 0.70
    decision = {
        "rule": "prior_calibrated_expected_jaccard",
        "task": "fine39",
        "labels": labels,
        "alpha": 1.0,
        "beta0": 0.0,
        "beta1": 0.0,
        "log_positive_weights": [0.0] * 39,
        "top_m": 8,
        "granularity_mutex": True,
    }
    pred = apply_decision(probs, labels, "fine39", decision)
    assert not (pred[0, ab_u] and pred[0, ag_p])


def test_cluster_balanced_multipliers_preserve_positive_mass():
    data = PeptideData(DATA_ROOT, "fine39")
    tr = data.indices("train")
    mult = cluster_balanced_positive_multipliers(data, alpha=0.35)
    for col in range(len(data.labels)):
        pos = tr[data.y[tr, col] > 0]
        assert np.isclose(mult[pos, col].sum(), float(len(pos)), rtol=1e-4)


def test_stage4_dualpath_bio_head_and_biophysics_v2_invariance_and_isolation():
    labels = PeptideData(DATA_ROOT, "fine39").labels
    rng = np.random.default_rng(7)
    y = (rng.random((64, 39)) < 0.15).astype(np.float32)
    y[:, 0] = 1.0
    stats = label_statistics(y, np.arange(64), labels)

    torch.manual_seed(11)
    model = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=2, b_prop_depth=1, b_latent_count=8, b_latent_depth=2,
        b_decoder_depth=2, full_branch_rdrop=True,
        biophysics_v2=True, use_bio_head=True, bio_statistics=stats,
    )
    model.eval()
    short_s = _make_sample(9, seed=1)
    long_s = _make_sample(46, seed=2)
    with torch.no_grad():
        out_solo = model(collate_multimodal([short_s]))
        out_mixed = model(collate_multimodal([short_s, long_s]))
    for key in ("path_a_logits", "path_b_logits", "path_a_bio_logits", "path_b_bio_logits", "logits"):
        diff = (out_solo[key][0] - out_mixed[key][0]).abs().max().item()
        assert diff < 1e-5, f"Padding invariance failed on {key}: {diff}"

    # Verify exact zero gradient on masked m_obs == 0 cells in bio loss.
    bio_logits = torch.zeros((2, 39), requires_grad=True)
    y_bio = torch.zeros((2, 39))
    y_bio[0, 0] = 1.0
    m_obs = torch.ones((2, 39))
    m_obs[0, 5] = 0.0
    loss_bio = fine39_bio_supervision_loss(bio_logits, y_bio, m_obs, stats, unknown_weight=0.35)
    loss_bio.backward()
    assert bio_logits.grad[0, 5].item() == 0.0
    assert bio_logits.grad[0, 6].item() != 0.0

    # Verify exact zero gradient crosstalk between Path A (+ path_a_gran) and Path B (+ bio_head).
    batch = collate_multimodal([_make_sample(12, seed=3), _make_sample(20, seed=4)])
    model.train()
    torch.manual_seed(99)
    l1, _ = model.compute_loss(batch, {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2,
                                       "evidence": 0.1, "b_latent": 0.15, "bio_weight": 0.5,
                                       "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.0})
    l1.backward()
    ga1 = [p.grad.detach().clone() for p in model.branch_parameter_groups()[0] if p.grad is not None]
    model.zero_grad(set_to_none=True)

    torch.manual_seed(99)
    l2, _ = model.compute_loss(batch, {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2,
                                       "evidence": 0.1, "b_latent": 0.15, "bio_weight": 0.5,
                                       "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 5.0})
    l2.backward()
    ga2 = [p.grad.detach().clone() for p in model.branch_parameter_groups()[0] if p.grad is not None]
    assert len(ga1) == len(ga2) and max((x - y_g).abs().max().item() for x, y_g in zip(ga1, ga2)) == 0.0

    # Smoke-check ExactSubsetEnergyHead forward/loss/decode shapes & mutex enforcement.
    ehead = ExactSubsetEnergyHead(labels, [0.0] * 39, top_m=8)
    eloss = ehead.expected_jaccard_loss(out_mixed["logits"], batch["y"])
    assert torch.isfinite(eloss)
    decoded = ehead.decode(out_mixed["logits"])
    assert decoded.shape == (2, 39)
    assert not ((decoded[:, :, None] & decoded[:, None, :]) & granularity_mutex_matrix(labels)[None, :, :]).any()


def test_stage35_clean_bottleneck_pure_orth_and_mask_token():
    labels = PeptideData(DATA_ROOT, "fine39").labels
    rng = np.random.default_rng(13)
    y = (rng.random((32, 39)) < 0.15).astype(np.float32)
    y[:, 0] = 1.0
    stats = label_statistics(y, np.arange(32), labels)

    model = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, orth_input_dim=24, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=2, b_prop_depth=1, b_latent_count=8, b_latent_depth=2,
        b_decoder_depth=0, full_branch_rdrop=True,
        clean_span_mask=True, b_use_peptide_esm=False,
    )
    assert model.path_b.mask_token is not None
    assert model.path_b.plm_proj.in_features == 24

    s1 = {**_make_sample(9, seed=5), "esm_orth": torch.randn(9, 24)}
    s2 = {**_make_sample(30, seed=6), "esm_orth": torch.randn(30, 24)}
    model.eval()
    with torch.no_grad():
        o1 = model(collate_multimodal([s1]))
        o2 = model(collate_multimodal([s1, s2]))
    assert (o1["path_b_logits"][0] - o2["path_b_logits"][0]).abs().max().item() < 1e-5

    model.train()
    loss, _ = model.compute_loss(
        collate_multimodal([s1, s2]),
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04},
    )
    loss.backward()
    assert model.path_b.mask_token.grad is not None


def test_step_b0_mutex_renorm_and_structured_pair_coupling():
    from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode

    # 4 labels: (0, 1) strictly co-occur; (2, 3) strictly mutex
    y_train = np.array([
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=np.float32)
    mutex = np.zeros((4, 4), dtype=bool)
    mutex[2, 3] = mutex[3, 2] = True

    pair = compute_train_pair_coupling(y_train, mutex_matrix=mutex, smoothing=1.0, clip=4.0)
    assert pair[0, 1] > 0.5 and pair[2, 3] == 0.0 and np.allclose(np.diag(pair), 0.0)

    # Borderline probabilities where independent EJ picks {0} or {2}, while strong pair coupling lifts {0, 1}.
    probs = np.array([[0.58, 0.42, 0.05, 0.05], [0.05, 0.05, 0.85, 0.84]])
    pred_plain = expected_jaccard_decode(probs, top_m=4, mutex_matrix=mutex)
    assert not (pred_plain[1, 2] and pred_plain[1, 3])  # mutex enforced

    pred_struct = expected_jaccard_decode(probs, top_m=4, mutex_matrix=mutex, pair_matrix=pair, pair_weight=1.5)
    assert pred_struct[0, 0] and pred_struct[0, 1]
    assert not (pred_struct[1, 2] and pred_struct[1, 3])

    decision = {
        "rule": "structured_expected_jaccard",
        "task": "fine39",
        "labels": ["a", "b", "c", "d"],
        "alpha": 1.0,
        "beta0": 0.0,
        "beta1": 0.0,
        "log_positive_weights": [0.0] * 4,
        "top_m": 4,
        "pair_matrix": pair.tolist(),
        "pair_weight": 1.5,
        "card_bias": 0.0,
    }
    pred_dec = apply_decision(probs, ["a", "b", "c", "d"], "fine39", decision)
    assert pred_dec[0, 0] and pred_dec[0, 1]


def test_step_b1_stereo_cap_gate_zero_init_and_branch_isolation():
    labels = PeptideData(DATA_ROOT, "fine39").labels
    rng = np.random.default_rng(21)
    y = (rng.random((16, 39)) < 0.15).astype(np.float32)
    y[:, 0] = 1.0
    stats = label_statistics(y, np.arange(16), labels)

    model = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=2, b_prop_depth=1, b_latent_count=8, b_latent_depth=2,
        b_decoder_depth=0, use_aa34_path=True, full_branch_rdrop=True,
        clean_span_mask=True, use_stereo_gate=True,
    )
    groups = model.branch_parameter_groups()
    assert len(groups) == 3

    batch = collate_multimodal([_make_sample(10, seed=1), _make_sample(14, seed=2)])
    model.eval()
    with torch.no_grad():
        from mfp_nova.models.dualpath_mfp import extract_stereo_cap_features
        s_feat = extract_stereo_cap_features(batch)
        assert s_feat.shape == (2, 6)
        assert model.stereo_gate_a(s_feat).abs().max().item() == 0.0
        assert model.stereo_gate_b(s_feat).abs().max().item() == 0.0

    model.train()
    loss, _ = model.compute_loss(
        batch,
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04},
    )
    loss.backward()
    assert model.stereo_gate_a.net[-1].weight.grad is not None
    assert model.stereo_gate_b.net[-1].weight.grad is not None


def test_step_b2_lupi_distillation_losses_and_isolation(tmp_path):
    from mfp_nova.models.dualpath_mfp import pu_safe_kd_loss
    from mfp_nova.multimodal import MultimodalPeptides

    # 1) PU-safe KD loss: positives y==1 must have zero gradient; y==0 gets clamped soft target.
    logits = torch.zeros((2, 4), requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    t_probs = torch.tensor([[0.99, 0.99, 0.10, 0.50], [0.20, 0.01, 0.80, 0.10]])
    kd = pu_safe_kd_loss(logits, targets, t_probs, max_unlabeled_soft=0.85)
    kd.backward()
    assert logits.grad[0, 0].item() == 0.0 and logits.grad[1, 1].item() == 0.0
    assert logits.grad[0, 1].item() != 0.0

    # 2) DualPathMFP with use_lupi_distill=True: branch isolation & eval zero-teacher-dependency.
    labels = PeptideData(DATA_ROOT, "fine39").labels
    rng = np.random.default_rng(31)
    y = (rng.random((16, 39)) < 0.15).astype(np.float32)
    y[:, 0] = 1.0
    stats = label_statistics(y, np.arange(16), labels)

    model = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=2, b_prop_depth=1, b_latent_count=8, b_latent_depth=2,
        b_decoder_depth=0, use_aa34_path=True, full_branch_rdrop=True,
        clean_span_mask=True, use_stereo_gate=True, use_lupi_distill=True,
        lupi_prost_dim=48, lupi_prot_dim=40,
    )
    groups = model.branch_parameter_groups()
    assert len(groups) == 3

    s1 = _make_sample(10, seed=1)
    s2 = _make_sample(14, seed=2)
    for s in (s1, s2):
        s["teacher_probs"] = torch.rand(39)
        s["teacher_latent_prost"] = torch.randn(48)
        s["teacher_latent_prot"] = torch.randn(40)
    batch = collate_multimodal([s1, s2])

    model.train()
    loss, terms, out = model.compute_loss(
        batch,
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04, "lupi_feat": 0.25, "lupi_kd": 0.20},
        return_output=True,
    )
    assert out["path_b_latent_vec"].shape == (2, 64)
    assert "lupi_feat" in terms and "lupi_kd_a" in terms and "lupi_kd_b" in terms
    loss.backward()
    assert model.kd_prost_proj.weight.grad is not None and model.kd_prost_proj.weight.grad.abs().sum() > 0
    assert model.kd_prot_proj.weight.grad is not None and model.kd_prot_proj.weight.grad.abs().sum() > 0

    # Verify lupi_feat only updates Path B, never Path A.
    model.zero_grad()
    out2 = model(batch)
    t2 = model._branch_terms(out2, batch["y"], {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "lupi_max_unlabeled_soft": 0.85}, batch=batch)
    t2["lupi_feat"].backward()
    assert all((p.grad is None or p.grad.abs().sum() == 0) for p in model.path_a.parameters())
    assert model.kd_prost_proj.weight.grad.abs().sum() > 0

    # Verify eval() inference works without any teacher keys in batch.
    model.eval()
    clean_batch = collate_multimodal([_make_sample(10, seed=1), _make_sample(14, seed=2)])
    with torch.no_grad():
        eval_out = model(clean_batch)
    assert eval_out["logits"].shape == (2, 39) and torch.isfinite(eval_out["logits"]).all()

    # 3) Test MultimodalPeptides.attach_lupi_teacher row_id alignment & missing-row check.
    dummy_ds = object.__new__(MultimodalPeptides)
    dummy_ds.indices = np.array([2, 0], dtype=np.int64)
    dummy_ds.source = type("Src", (), {"data": type("Dat", (), {"rows": np.array([101, 102, 103])})()})()
    t_path = tmp_path / "lupi_teacher.npz"
    np.savez(
        t_path,
        row_id=np.array([101, 102, 103], dtype=np.int64),
        teacher_probs=np.full((3, 39), 0.25, dtype=np.float16),
        latent_prost=np.arange(3 * 48, dtype=np.float32).reshape(3, 48).astype(np.float16),
        latent_prot=np.zeros((0, 0), dtype=np.float16),
    )
    dummy_ds.attach_lupi_teacher(t_path)
    assert dummy_ds.lupi_probs.shape == (2, 39)
    assert dummy_ds.lupi_latent_prost.shape == (2, 48)
    assert dummy_ds.lupi_latent_prot is None


def test_step_b3_dual_adapter_lora_isolation():
    from mfp_nova.esm_tail import DualAdapterLoRALinear

    base = torch.nn.Linear(16, 16)
    mod = DualAdapterLoRALinear(base, rank=4, alpha=8, dropout=0.0)
    x = torch.randn(2, 5, 16)

    # Zero-init B must match frozen base output on both branches.
    mod.active_branch = "a"
    ya = mod(x)
    mod.active_branch = "b"
    yb = mod(x)
    with torch.no_grad():
        y_base = base(x)
    assert (ya - y_base).abs().max().item() < 1e-6
    assert (yb - y_base).abs().max().item() < 1e-6

    # Branch-A backward must only update lora_a_*, never lora_b_* or frozen base.
    mod.zero_grad()
    mod.active_branch = "a"
    mod(x).sum().backward()
    assert mod.lora_a_B.weight.grad is not None and mod.lora_a_B.weight.grad.abs().sum() > 0
    assert mod.lora_b_B.weight.grad is None and mod.lora_b_A.weight.grad is None
    assert base.weight.grad is None


def test_fit_b0_decision_and_lupi_export_task_calibration(tmp_path):
    import json
    from fit_b0_decision import fit_decision_from_val
    from export_lupi_teacher import discover_default_teachers

    assert discover_default_teachers("major15") == []

    v2_root = Path("data/therapeutic_2025_v2")
    assert v2_root.exists()
    rng = np.random.default_rng(7)
    for task, expect_mutex in (("fine39", True), ("major15", False)):
        ds = PeptideData(v2_root, task)
        va = ds.indices("val")
        y_va = ds.y[va].astype(np.float32)
        probs = np.clip(0.15 + 0.65 * y_va + 0.05 * rng.standard_normal(y_va.shape), 1e-4, 1.0 - 1e-4)

        ckpt_path = tmp_path / f"{task}_best.pt"
        pred_path = tmp_path / f"{task}_best_validation.npz"
        dec_path = tmp_path / f"{task}_decision.json"
        torch.save({"config": {"data": {"root": str(v2_root), "track": task}}, "track": task, "threshold": 0.5}, ckpt_path)
        np.savez(
            pred_path,
            row_id=ds.rows[va],
            targets=ds.y[va],
            probabilities=probs,
            label_names=np.asarray(ds.labels),
            split="val",
            task=task,
        )

        out_path, decision, _, _ = fit_decision_from_val(ckpt_path, pred_path, output_path=dec_path)
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert loaded["granularity_mutex"] is expect_mutex
        pred = apply_decision(probs, ds.labels, task, loaded)
        assert pred.shape == y_va.shape and pred.dtype == bool
        assert (pred.sum(axis=1) >= 1).all()


def test_direction_2a_unknown_aware_pu_losses_and_v2_equivalence():
    import json
    from mfp_nova.bio_taxonomy import unknown_unmeasured_child_matrix
    from mfp_nova.models.dualpath_mfp import pu_safe_kd_loss
    from mfp_nova.research_layers import symmetric_pu_ranking_loss, unlabeled_weights, unknown_unmeasured_mask

    v1 = PeptideData(DATA_ROOT, "fine39")
    v2 = PeptideData("data/therapeutic_2025_v2", "fine39")
    m1 = unknown_unmeasured_child_matrix(v1.labels)
    m2 = unknown_unmeasured_child_matrix(v2.labels)
    assert np.array_equal(m1, m2)
    assert int(m1.sum()) == 34

    stats = label_statistics(v2.y[v2.indices("train")], v2.clusters[v2.indices("train")], v2.labels)
    idx_am_u = v2.labels.index("antimicrobial__unknown")
    idx_gp = v2.labels.index("antibacterial__anti_gram+")
    idx_af = v2.labels.index("antifungal")
    idx_ab_u = v2.labels.index("antibacterial__unknown")
    idx_cancer_u = v2.labels.index("anticancer__unknown")

    # Sample 0: antimicrobial__unknown=1 -> antibacterial__anti_gram+, antifungal, antibacterial__unknown unmeasured;
    # Sample 1: antibacterial__anti_gram+=1 -> antibacterial__unknown & antimicrobial__unknown stay strict literal 0 (1.0x).
    y = torch.zeros((2, 39), dtype=torch.float32)
    y[0, idx_am_u] = 1.0
    y[1, idx_gp] = 1.0

    w_legacy = unlabeled_weights(y, stats, unknown_weight=0.4, unknown_aware=False)
    w_aware = unlabeled_weights(y, stats, unknown_weight=0.4, unknown_aware=True, unknown_child_scale=0.25)
    assert torch.isclose(w_legacy[0, idx_gp], torch.tensor(0.4))  # legacy missed antimicrobial__unknown cross-axis
    assert torch.isclose(w_aware[0, idx_gp], torch.tensor(0.1))   # 0.4 * 0.25
    assert torch.isclose(w_aware[0, idx_af], torch.tensor(0.1))
    assert torch.isclose(w_aware[0, idx_ab_u], torch.tensor(0.1))
    assert torch.isclose(w_aware[0, idx_cancer_u], torch.tensor(0.4))
    assert torch.isclose(w_aware[1, idx_ab_u], torch.tensor(0.4))
    assert torch.isclose(w_aware[1, idx_am_u], torch.tensor(0.4))
    # Verify statistics dict remains pure JSON-serializable (no cached ndarray mutation).
    json.dumps(stats)

    # sym_rank with unknown_aware=True protects unmeasured children under antimicrobial__unknown / antibacterial__unknown.
    logits_base = torch.zeros((1, 39), dtype=torch.float32)
    logits_base[0, idx_am_u] = 1.2
    logits_base[0, idx_gp] = 0.8
    y_single = y[:1]

    l_off = logits_base.clone().requires_grad_(True)
    symmetric_pu_ranking_loss(l_off, y_single, stats, top_k=3, cooccur_beta=1.5, unknown_aware=False).backward()
    l_on = logits_base.clone().requires_grad_(True)
    symmetric_pu_ranking_loss(l_on, y_single, stats, top_k=3, cooccur_beta=1.5, unknown_aware=True).backward()
    assert l_on.grad[0, idx_gp].item() < l_off.grad[0, idx_gp].item()

    # pu_safe_kd_loss with cell_weights scales down unmeasured child KD penalty.
    t_probs = torch.full((1, 39), 0.05)
    kd_w = torch.where(unknown_unmeasured_mask(y_single, stats), 0.25, 1.0)
    k_off = logits_base.clone().requires_grad_(True)
    pu_safe_kd_loss(k_off, y_single, t_probs).backward()
    k_on = logits_base.clone().requires_grad_(True)
    pu_safe_kd_loss(k_on, y_single, t_probs, cell_weights=kd_w).backward()
    assert abs(k_on.grad[0, idx_gp].item()) < abs(k_off.grad[0, idx_gp].item())


def test_direction_2b_generic_hier_tree_discovery_fallback_and_isolation():
    from mfp_nova.bio_taxonomy import discover_label_hierarchy
    from mfp_nova.therapep import LABELS as THERAPEP49_LABELS

    # 1) v2 and v1 fine39 produce identical discovered tree & Train-driven competitive regimes.
    v1 = PeptideData(DATA_ROOT, "fine39")
    v2 = PeptideData("data/therapeutic_2025_v2", "fine39")
    stats_v1 = label_statistics(v1.y[v1.indices("train")], v1.clusters[v1.indices("train")], v1.labels)
    stats_v2 = label_statistics(v2.y[v2.indices("train")], v2.clusters[v2.indices("train")], v2.labels)
    h1 = discover_label_hierarchy(v1.labels, stats_v1)
    h2 = discover_label_hierarchy(v2.labels, stats_v2)
    assert h1["schema"] == "v1_alias" and h2["schema"] == "v2_prefix"
    assert len(h1["families"]) == 9 and len(h2["families"]) == 9
    assert h1["families"] == h2["families"]
    assert h1["am_root"] == h2["am_root"] and h2["am_root"] is not None
    comp_map = {f["parent"]: f["competitive"] for f in h2["families"]}
    assert comp_map["antiviral"] is True and comp_map["metabolic_regulatory"] is True
    assert comp_map["antibacterial"] is False

    # 2) Arbitrary non-fine39 v2-style dataset works with zero hardcoding.
    custom_labels = ["enzyme__unknown", "enzyme__protease", "enzyme__kinase", "pure_leaf", "binder__unknown", "binder__dna"]
    y_custom = np.array([
        [1, 0, 0, 0, 0, 0],
        [0, 1, 0, 1, 0, 0],
        [0, 0, 1, 0, 1, 0],
        [0, 0, 0, 1, 0, 1],
    ], dtype=np.float32)
    stats_c = label_statistics(y_custom, np.arange(4), custom_labels)
    hc = discover_label_hierarchy(custom_labels, stats_c)
    assert hc["schema"] == "v2_prefix" and hc["am_root"] is None
    assert [f["parent"] for f in hc["families"]] == ["enzyme", "binder"]
    assert hc["families"][0]["competitive"] is True

    # 3) Flat datasets (major15, therapep49, therapep48) cleanly bypass HybridTreeHead.
    m15 = PeptideData("data/therapeutic_2025_v2", "major15")
    assert discover_label_hierarchy(m15.labels)["families"] == []
    assert discover_label_hierarchy(THERAPEP49_LABELS)["families"] == []
    assert discover_label_hierarchy(THERAPEP49_LABELS[:-1])["families"] == []

    stats_m15 = label_statistics(m15.y[:16], np.arange(16), m15.labels)
    m_flat = DualPathMFP(32, 15, 16, stats_m15, peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
                         b_seq_depth=1, b_prop_depth=1, b_latent_count=4, b_latent_depth=1, b_decoder_depth=0, use_hier_tree=False)
    m_hier_m15 = DualPathMFP(32, 15, 16, stats_m15, peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
                             b_seq_depth=1, b_prop_depth=1, b_latent_count=4, b_latent_depth=1, b_decoder_depth=0, use_hier_tree=True)
    assert m_hier_m15.path_b.hier_tree is None
    assert sum(p.numel() for p in m_flat.parameters()) == sum(p.numel() for p in m_hier_m15.parameters())

    # 4) Fine39 v2 DualPathMFP with use_hier_tree=True: end-to-end forward/backward, empty-mask safety & Path A isolation.
    rng = np.random.default_rng(77)
    y_sub = (rng.random((16, 39)) < 0.12).astype(np.float32)
    y_sub[:, 0] = 1.0
    stats_sub = label_statistics(y_sub, np.arange(16), v2.labels)
    model = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats_sub,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=1, b_prop_depth=1, b_latent_count=6, b_latent_depth=1, b_decoder_depth=0,
        use_aa34_path=True, full_branch_rdrop=True, clean_span_mask=True,
        use_stereo_gate=True, use_lupi_distill=True, lupi_prost_dim=48, lupi_prot_dim=40,
        use_hier_tree=True,
    )
    assert model.path_b.hier_tree is not None and len(model.path_b.hier_tree.families) == 9
    s1 = _make_sample(10, seed=1)
    s2 = _make_sample(14, seed=2)
    for s in (s1, s2):
        s["y"] = torch.zeros(39)  # Test empty active/spec masks with zero NaN
        s["teacher_probs"] = torch.rand(39)
        s["teacher_latent_prost"] = torch.randn(48)
        s["teacher_latent_prot"] = torch.randn(40)
    s1["y"][v2.labels.index("antibacterial__anti_gram+")] = 1.0
    batch = collate_multimodal([s1, s2])

    model.train()
    loss, terms, out = model.compute_loss(
        batch,
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04, "hier_tree": 0.30,
         "lupi_feat": 0.25, "lupi_kd": 0.20, "unknown_aware_pu": True},
        return_output=True,
    )
    assert "hier_tree" in terms and torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.path_b.hier_tree.parameters())

    model.zero_grad()
    out_iso = model(batch)
    t_iso = model.path_b.hier_tree.compute_loss(out_iso["path_b_hier"], batch["y"])
    t_iso.backward()
    assert all((p.grad is None or p.grad.abs().sum() == 0) for p in model.path_a.parameters())

    model.eval()
    with torch.no_grad():
        ev = model(collate_multimodal([_make_sample(10, seed=3), _make_sample(14, seed=4)]))
    assert ev["logits"].shape == (2, 39) and torch.isfinite(ev["logits"]).all()


def test_step_b1_plus_optimizations():
    """Verify Step B1+ opt-in upgrades: compact zero-dead-param branches, real mod flags,
    sequence-conditioned StereoCapGate, Path C chirality, Path B rich readout + b_latent,
    padding invariance, and strict branch gradient isolation.
    """
    from mfp_nova.data import PeptideData
    from mfp_nova.models.dualpath_mfp import DualPathMFP, extract_stereo_cap_features
    from mfp_nova.models.theraset import TheraSet
    from mfp_nova.multimodal import collate_multimodal, extract_real_mod_flags, label_statistics
    from test_stage2_dualpath import _make_sample

    # 1) Real experimental modification flags ignore HELM [ac]/[am] placeholders.
    assert extract_real_mod_flags(["[ac]", "[am]"]) == [False, False, False, False]
    assert extract_real_mod_flags(["[ac]", "N-terminal modification:Acetylation", "[am]"]) == [True, False, False, False]
    assert extract_real_mod_flags(["C-terminal modification:Amidation"]) == [False, True, False, False]
    assert extract_real_mod_flags(["Post translation modifications:cyclic peptide", "connection:1:R1-8:R2"]) == [False, False, True, False]
    assert extract_real_mod_flags(["N-terminal modification:FITC"]) == [False, False, False, True]

    # 2) Compact Path A (prototype_count=1) matches legacy (prototype_count=4, prototype_readout=False) in eval.
    v1 = PeptideData("data/therapeutic_2025", "fine39")
    rng = np.random.default_rng(123)
    y_sub = (rng.random((16, 39)) < 0.15).astype(np.float32)
    y_sub[:, 0] = 1.0
    stats = label_statistics(y_sub, np.arange(16), v1.labels)

    torch.manual_seed(7)
    ts_old = TheraSet(32, 39, 16, stats, dim=64, heads=4, dropout=0.0, cnn_channels=16, pair_dim=16,
                      context_depth=1, property_depth=1, decoder_depth=2, peptide_input_dim=16,
                      label_context=False, prototype_readout=False, terminal_features=True, compact=False).eval()
    ts_new = TheraSet(32, 39, 16, stats, dim=64, heads=4, dropout=0.0, cnn_channels=16, pair_dim=16,
                      context_depth=1, property_depth=1, decoder_depth=2, peptide_input_dim=16,
                      label_context=False, prototype_readout=False, terminal_features=True, compact=True).eval()
    assert ts_new.active.shape == (39, 1)
    assert all(blk.factor_read is None for blk in ts_new.decoder)
    sd_old, sd_new = ts_old.state_dict(), ts_new.state_dict()
    for k in sd_new:
        if k == "prototype_coefficients":
            sd_new[k] = sd_old[k][:, :1, :].clone()
        elif k == "active":
            sd_new[k] = sd_old[k][:, :1].clone()
        else:
            sd_new[k] = sd_old[k].clone()
    ts_new.load_state_dict(sd_new)
    s_short = _make_sample(9, seed=10)
    s_long = _make_sample(16, seed=11)
    for s in (s_short, s_long):
        s["y"] = torch.zeros(39)
        s["y"][0] = 1.0
        s["real_mod_flags"] = torch.tensor([False, False, False, False], dtype=torch.bool)
    b_cmp = collate_multimodal([s_short, s_long])
    with torch.no_grad():
        assert torch.allclose(ts_old(b_cmp)["logits"], ts_new(b_cmp)["logits"], atol=1e-5)

    # 3) Full Step B1+ model: zero dead params, b_latent active, conditioned StereoCapGate, Path C chirality, padding invariance, branch isolation.
    m = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=1, b_prop_depth=1, b_latent_count=6, b_latent_depth=1, b_decoder_depth=0,
        use_aa34_path=True, full_branch_rdrop=True, clean_span_mask=True,
        use_stereo_gate=True, use_hier_tree=True,
        compact_branches=True, real_stereo_caps=True, b_rich_readout=True,
        placeholder_chem_ids=[2, 3],
    )
    assert m.path_b.latent_head is not None
    assert m.path_c.cnn.d is not None and m.path_c.cnn.chem is None
    assert m.stereo_gate_a.context_dim == 64

    s_unmod = _make_sample(9, seed=21)
    s_mod = _make_sample(15, seed=22)
    s_unmod["d"].zero_()
    s_unmod["real_mod_flags"] = torch.tensor([False, False, False, False], dtype=torch.bool)
    s_mod["real_mod_flags"] = torch.tensor([True, False, True, False], dtype=torch.bool)
    for s in (s_unmod, s_mod):
        s["y"] = torch.zeros(39)
        s["y"][1] = 1.0
    batch = collate_multimodal([s_unmod, s_mod])
    sf = extract_stereo_cap_features(batch, use_real_caps=True)
    assert sf.shape == (2, 8) and float(sf[0].abs().sum()) == 0.0 and float(sf[1, 4]) == 1.0 and float(sf[1, 6]) == 1.0

    # Zero dead params (grad is None) across full compute_loss backward
    m.train()
    loss, terms, out = m.compute_loss(
        batch,
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "b_latent": 0.15, "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04, "hier_tree": 0.30},
        return_output=True,
    )
    assert "b_latent" in terms and "hier_tree" in terms and "path_b_latent" in out
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
    assert dead == [], f"Unexpected dead parameters: {dead}"

    # Sequence-conditioned StereoCapGate: exact 0 for unmodified, sequence-sensitive for modified
    with torch.no_grad():
        m.stereo_gate_a.net[-1].weight.fill_(0.1)
        m.stereo_gate_b.net[-1].weight.fill_(0.1)
        ctx1 = torch.randn(2, 64)
        ctx2 = torch.randn(2, 64)
        g1 = m.stereo_gate_a(sf, ctx1)
        g2 = m.stereo_gate_a(sf, ctx2)
        assert float(g1[0].abs().max()) == 0.0
        assert float((g1[1] - g2[1]).abs().max()) > 1e-4

    # Path C responds to D-AA flips
    m.eval()
    with torch.no_grad():
        s_l = _make_sample(10, seed=30)
        s_l["d"].zero_()
        s_l["real_mod_flags"] = torch.tensor([False, False, False, False], dtype=torch.bool)
        s_d = dict(s_l, d=torch.ones_like(s_l["d"]))
        c_l = m.path_c(m._prepare_shared(collate_multimodal([s_l])))["logits"]
        c_d = m.path_c(m._prepare_shared(collate_multimodal([s_d])))["logits"]
        assert float((c_l - c_d).abs().max()) > 1e-4

        # Mixed-length padding invariance for full B1+ model
        p_solo = m(collate_multimodal([s_unmod]))["logits"]
        p_pad = m(collate_multimodal([s_unmod, s_mod]))["logits"][:1]
        assert torch.allclose(p_solo, p_pad, atol=1e-4)

    # Strict zero gradient crosstalk between Path A, Path B, Path C
    m.train()
    for target_key, active_mod, silent_mods in (
        ("path_a_logits", m.path_a, (m.path_b, m.path_c)),
        ("path_b_logits", m.path_b, (m.path_a, m.path_c)),
        ("path_c_logits", m.path_c, (m.path_a, m.path_b)),
    ):
        m.zero_grad()
        out_iso = m(batch)
        out_iso[target_key].sum().backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in active_mod.parameters())
        for sm in silent_mods:
            assert all(p.grad is None or p.grad.abs().sum() == 0 for p in sm.parameters())

    # 4) Selective Arm E (stereo_caps_scope='ac', keep placeholders) & Arm F (no 256D context, keep placeholders)
    m_e = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=1, b_prop_depth=1, b_latent_count=6, b_latent_depth=1, b_decoder_depth=0,
        use_aa34_path=True, full_branch_rdrop=True, clean_span_mask=True,
        use_stereo_gate=True, compact_branches=True, real_stereo_caps=True,
        placeholder_chem_ids=[2, 3], stereo_caps_scope="ac",
        stereo_gate_context=True, drop_chem_placeholders=False,
    )
    assert m_e.path_a.cnn.use_real_caps is True and m_e.path_c.cnn.use_real_caps is True and m_e.path_b.use_real_caps is False
    assert m_e.stereo_gate_a.net[0].in_features == 8 + 32 and m_e.stereo_gate_b.net[0].in_features == 6
    assert m_e.stereo_gate_b.context_dim == 0
    sh_e = m_e._prepare_shared(batch)
    assert torch.equal(sh_e["chemical"], batch["chemical"])  # placeholders retained
    loss_e, _, _ = m_e.compute_loss(
        batch,
        {"unlabeled_weight": 0.3, "b_unlabeled_weight": 0.45, "direct": 0.2, "evidence": 0.1,
         "modality_dropout": 0.0, "rdrop": 0.1, "sym_rank": 0.04},
        return_output=True,
    )
    assert torch.isfinite(loss_e)
    loss_e.backward()
    assert m_e.path_b.term_proj.weight.grad is not None and torch.isfinite(m_e.path_b.term_proj.weight.grad).all()

    m_f = DualPathMFP(
        input_dim=32, num_labels=39, vocab_size=16, statistics=stats,
        peptide_input_dim=16, dim=64, heads=4, cnn_channels=16, pair_dim=16,
        b_seq_depth=1, b_prop_depth=1, b_latent_count=6, b_latent_depth=1, b_decoder_depth=0,
        use_aa34_path=True, full_branch_rdrop=True, clean_span_mask=True,
        use_stereo_gate=True, compact_branches=True, real_stereo_caps=True,
        placeholder_chem_ids=[2, 3], stereo_caps_scope="all",
        stereo_gate_context=False, drop_chem_placeholders=False,
    )
    assert m_f.path_b.use_real_caps is True and m_f.stereo_gate_a.context_dim == 0 and m_f.stereo_gate_b.context_dim == 0
    assert m_f.stereo_gate_a.net[0].in_features == 8 and m_f.stereo_gate_b.net[0].in_features == 8
    assert torch.isfinite(m_f(batch)["logits"]).all()









