"""Scientific & statistical validation tests for the log-scale U/S contrast overhaul."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scatrans as scat
from scatrans._velocity import (
    _apply_empirical_bayes_gamma,
    _compute_log_us_contrast,
    _compute_velocity_delta,
    _estimate_eb_prior_from_reference,
)


def _make_adata(U, S, cond, sample=None, cell_type=None, genes=None):
    n_obs, n_vars = U.shape
    if genes is None:
        genes = [f"G{i}" for i in range(n_vars)]
    obs = pd.DataFrame({"condition": cond}, index=[f"c{i}" for i in range(n_obs)])
    if sample is not None:
        obs["sample"] = sample
    if cell_type is not None:
        obs["cell_type"] = cell_type
    a = ad.AnnData(
        X=sparse.csr_matrix(S.astype(np.float32)),
        obs=obs,
        var=pd.DataFrame(index=genes),
    )
    a.layers["spliced"] = sparse.csr_matrix(S.astype(np.float32))
    a.layers["unspliced"] = sparse.csr_matrix(U.astype(np.float32))
    return a


def test_eb_and_raw_gamma_no_explosion_when_S_zero():
    """S_r == 0 and U_r > 0 must not explode gamma_ref in empirical_bayes or raw."""
    rng = np.random.default_rng(0)
    n_r, n_g = 200, 100
    S_r = rng.uniform(0.1, 2.0, n_g)
    U_r = S_r * rng.uniform(0.05, 0.3, n_g)
    # Inject S_r == 0, U_r > 0 and U_r == 0, S_r > 0
    S_r[0] = 0.0
    U_r[0] = 0.05
    U_r[1:15] = 0.0
    S_r[1:15] = 1.0

    eb_prior, meta = _estimate_eb_prior_from_reference(U_r, S_r, n_ref=n_r)
    gamma_eb, _, _ = _apply_empirical_bayes_gamma(U_r, S_r, eb_prior, n_ref=n_r)
    assert np.all(np.isfinite(gamma_eb))
    assert gamma_eb[0] < 50.0, f"gamma_eb exploded for S_r=0: {gamma_eb[0]}"
    assert gamma_eb[1] > 1e-4, f"gamma_eb collapsed for U_r=0: {gamma_eb[1]}"
    assert meta["gamma_prior_scale"] < 2.0, f"tau inflated by U_r=0: {meta['gamma_prior_scale']}"

    # Raw method must also not explode when S_r == 0
    U_mat = np.tile(U_r, (20, 1))
    S_mat = np.tile(S_r, (20, 1))
    t_mask = np.array([True] * 10 + [False] * 10)
    r_mask = ~t_mask
    _, _, gamma_raw, _ = _compute_velocity_delta(U_mat, S_mat, t_mask, r_mask, gamma_method="raw")
    assert np.all(np.isfinite(gamma_raw))
    assert gamma_raw[0] < 50.0


def test_log_contrast_zero_bias_low_count_pure_transcription():
    """Ratio-matched pseudocount eliminates negative log2 R bias on low-count pure transcription."""
    rng = np.random.default_rng(42)
    n_t, n_r, n_g = 150, 150, 200
    # Background genes: no change
    base_s = rng.uniform(0.3, 2.0, n_g)
    base_u = base_s * 0.15
    S_r = rng.poisson(base_s, size=(n_r, n_g)).astype(float)
    U_r = rng.poisson(base_u, size=(n_r, n_g)).astype(float)
    S_t = rng.poisson(base_s, size=(n_t, n_g)).astype(float)
    U_t = rng.poisson(base_u, size=(n_t, n_g)).astype(float)

    # First 40 genes: low-count pure 5x transcription (U_r ~ 0.02/cell => ~3 total counts in R)
    low_s = 0.2
    low_u = 0.025
    S_r[:, :40] = rng.poisson(low_s, size=(n_r, 40))
    U_r[:, :40] = rng.poisson(low_u, size=(n_r, 40))
    S_t[:, :40] = rng.poisson(5.0 * low_s, size=(n_t, 40))
    U_t[:, :40] = rng.poisson(5.0 * low_u, size=(n_t, 40))

    U = np.vstack([U_t, U_r])
    S = np.vstack([S_t, S_r])
    t_mask = np.array([True] * n_t + [False] * n_r)
    res = _compute_log_us_contrast(U, S, t_mask, ~t_mask, layer_size_factors=True)

    mean_log2_R = float(np.mean(res["log_us_ratio"][:40]) / np.log(2.0))
    assert abs(mean_log2_R) < 0.15, (
        f"Expected ~0 log2 R for pure transcription, got {mean_log2_R:.3f}"
    )
    # Mechanism contrast (dU - 0.5*dS) must be strongly positive
    assert float(np.mean(res["mechanism_contrast"][:40])) > 0.5


def test_mechanism_class_steady_state_transcription_stabilization_and_down():
    """Log-contrast classifies steady-state transcription, stabilization, and downregulated genes."""
    rng = np.random.default_rng(7)
    n_t, n_r, n_g = 200, 200, 120
    S_r = rng.poisson(1.5, size=(n_r, n_g)).astype(float)
    U_r = rng.poisson(0.3, size=(n_r, n_g)).astype(float)
    S_t = rng.poisson(1.5, size=(n_t, n_g)).astype(float)
    U_t = rng.poisson(0.3, size=(n_t, n_g)).astype(float)

    # 0..19: steady-state 4x pure transcription (up)
    S_t[:, 0:20] = rng.poisson(6.0, size=(n_t, 20))
    U_t[:, 0:20] = rng.poisson(1.2, size=(n_t, 20))
    # 20..39: 4x pure stabilization (up)
    S_t[:, 20:40] = rng.poisson(6.0, size=(n_t, 20))
    U_t[:, 20:40] = rng.poisson(0.3, size=(n_t, 20))
    # 40..59: 4x pure transcriptional repression (down)
    S_r[:, 40:60] = rng.poisson(6.0, size=(n_r, 20))
    U_r[:, 40:60] = rng.poisson(1.2, size=(n_r, 20))
    S_t[:, 40:60] = rng.poisson(1.5, size=(n_t, 20))
    U_t[:, 40:60] = rng.poisson(0.3, size=(n_t, 20))
    # 60..79: 4x pure destabilization (down)
    S_r[:, 60:80] = rng.poisson(6.0, size=(n_r, 20))
    U_r[:, 60:80] = rng.poisson(0.3, size=(n_r, 20))
    S_t[:, 60:80] = rng.poisson(1.5, size=(n_t, 20))
    U_t[:, 60:80] = rng.poisson(0.3, size=(n_t, 20))

    U = np.vstack([U_t, U_r])
    S = np.vstack([S_t, S_r])
    cond = ["T"] * n_t + ["R"] * n_r
    adata = _make_adata(U, S, cond)
    lfc = np.zeros(n_g)
    lfc[0:40] = 2.0
    lfc[40:80] = -2.0
    de = pd.DataFrame({"logFC": lfc, "p_adj": 1e-6, "p_val": 1e-8}, index=adata.var_names)

    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        de=de,
        logfc_direction="both",
    )
    cls = res.gene_table["mechanism_class"].reindex(adata.var_names).to_numpy()
    assert np.mean(cls[0:20] == "transcription-driven") >= 0.85
    assert np.mean(cls[0:20] == "stabilization-driven") == 0.0
    assert np.mean(cls[20:40] == "stabilization-driven") >= 0.85
    assert np.mean(cls[40:60] == "transcription-driven") >= 0.85
    assert np.mean(cls[60:80] == "destabilization-driven") >= 0.85


def test_log_scale_abundance_invariance():
    """3x stabilization gives the same support for low- and high-abundance genes."""
    rng = np.random.default_rng(11)
    n_t, n_r = 200, 200
    # 20 low-abundance and 20 high-abundance genes, all 3x stabilized + 60 null background
    S_r = np.hstack(
        [
            rng.poisson(1.0, (n_r, 20)),
            rng.poisson(20.0, (n_r, 20)),
            rng.poisson(3.0, (n_r, 60)),
        ]
    ).astype(float)
    U_r = np.hstack(
        [
            rng.poisson(0.2, (n_r, 20)),
            rng.poisson(4.0, (n_r, 20)),
            rng.poisson(0.6, (n_r, 60)),
        ]
    ).astype(float)
    S_t = np.hstack(
        [
            rng.poisson(3.0, (n_t, 20)),
            rng.poisson(60.0, (n_t, 20)),
            rng.poisson(3.0, (n_t, 60)),
        ]
    ).astype(float)
    U_t = np.hstack(
        [
            rng.poisson(0.2, (n_t, 20)),
            rng.poisson(4.0, (n_t, 20)),
            rng.poisson(0.6, (n_t, 60)),
        ]
    ).astype(float)

    adata = _make_adata(np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * n_t + ["R"] * n_r)
    de = pd.DataFrame({"logFC": 1.5, "p_adj": 1e-6}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata, groupby="condition", target_group="T", reference_group="R", de=de
    )
    sup = res.gene_table["transcription_support"].reindex(adata.var_names).to_numpy()
    low_med = float(np.nanmedian(sup[0:20]))
    high_med = float(np.nanmedian(sup[20:40]))
    # Both should be around -0.5 * log2(3) ≈ -0.79, NOT scaling 20x with abundance
    assert abs(low_med - high_med) < 0.25, f"Abundance bias: low={low_med:.2f}, high={high_med:.2f}"


def test_layer_size_factors_and_regime_group_imbalance():
    """Global U-fraction shift between groups does not inflate false hard labels and triggers warning."""
    rng = np.random.default_rng(19)
    n_t, n_r, n_g = 200, 200, 150
    S_r = rng.poisson(2.0, (n_r, n_g)).astype(float)
    S_t = rng.poisson(2.0, (n_t, n_g)).astype(float)
    # Reference U fraction ~8%, Target U fraction ~14% (no gene-specific regulation)
    U_r = rng.poisson(0.18, (n_r, n_g)).astype(float)
    U_t = rng.poisson(0.32, (n_t, n_g)).astype(float)

    adata = _make_adata(np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * n_t + ["R"] * n_r)
    diag = scat.qc.regime_diagnosis(
        adata, groupby="condition", target_group="T", reference_group="R"
    )
    assert diag["group_imbalance_warning"] is True
    assert diag["target_unspliced_fraction"] > diag["reference_unspliced_fraction"]

    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata, groupby="condition", target_group="T", reference_group="R", de=de
    )
    cls = res.gene_table["mechanism_class"]
    hard_rate = float(cls.isin(["transcription-driven", "stabilization-driven"]).mean())
    assert hard_rate < 0.08, (
        f"False hard label rate inflated under U-fraction shift: {hard_rate:.3f}"
    )


def test_regime_diagnosis_excludes_unrelated_third_group():
    """Unrelated third group (e.g. snRNA) must not distort contrast unspliced_fraction."""
    rng = np.random.default_rng(3)
    S_tr = rng.poisson(5.0, (100, 30)).astype(float)
    U_tr = rng.poisson(0.7, (100, 30)).astype(float)  # ~12%
    S_other = rng.poisson(1.0, (100, 30)).astype(float)
    U_other = rng.poisson(5.0, (100, 30)).astype(float)  # ~83% snRNA-like!

    a2 = _make_adata(U_tr, S_tr, ["T"] * 50 + ["R"] * 50)
    a3 = _make_adata(
        np.vstack([U_tr, U_other]),
        np.vstack([S_tr, S_other]),
        ["T"] * 50 + ["R"] * 50 + ["Other"] * 100,
    )
    d2 = scat.qc.regime_diagnosis(a2, groupby="condition", target_group="T", reference_group="R")
    d3 = scat.qc.regime_diagnosis(a3, groupby="condition", target_group="T", reference_group="R")
    assert np.isclose(d2["unspliced_fraction"], d3["unspliced_fraction"])
    assert np.isclose(d2["reliability"], d3["reliability"])


def test_separate_U_and_S_minimum_counts():
    """Genes with S < 10 even if U + S >= 50 must be marked valid_expr=False / unknown."""
    rng = np.random.default_rng(5)
    n_t, n_r, n_g = 50, 50, 40
    S = rng.poisson(2.0, (n_t + n_r, n_g)).astype(float)
    U = rng.poisson(0.5, (n_t + n_r, n_g)).astype(float)
    # Gene 0: high U (100 total), tiny S (2 total) -> should fail min_spliced_counts
    U[:, 0] = 1.0
    S[:, 0] = 0.0
    S[0, 0] = 2.0
    # Gene 1: high S (100 total), tiny U (2 total) -> should fail min_unspliced_counts
    S[:, 1] = 1.0
    U[:, 1] = 0.0
    U[0, 1] = 2.0

    adata = _make_adata(U, S, ["T"] * n_t + ["R"] * n_r)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata, groupby="condition", target_group="T", reference_group="R", de=de
    )
    gt = res.gene_table
    assert bool(gt.loc["G0", "valid_expr"]) is False
    assert gt.loc["G0", "mechanism_class"] == "unknown"
    assert bool(gt.loc["G1", "valid_expr"]) is False
    assert gt.loc["G1", "mechanism_class"] == "unknown"


def test_pseudobulk_empirical_bayes_default_and_moderated_t():
    """Pseudobulk defaults to empirical_bayes and controls 3v3 null FPR via moderated t."""
    rng = np.random.default_rng(123)
    n_g = 200
    # 3 vs 3 samples, 25 cells per sample, pure null
    samples = []
    conds = []
    U_list, S_list = [], []
    for grp in ("T", "R"):
        for rep in range(3):
            sid = f"{grp}_rep{rep}"
            samples.extend([sid] * 25)
            conds.extend([grp] * 25)
            # Add sample-level biological dispersion
            disp = rng.lognormal(0.0, 0.2, size=(1, n_g))
            S_list.append(rng.poisson(3.0 * disp, size=(25, n_g)))
            U_list.append(rng.poisson(0.6 * disp, size=(25, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        de=de,
    )
    assert res.meta["gamma_method"] == "empirical_bayes"
    vel_diag = res.adata.uns["scatrans"]["diagnostics"]["velocity"]
    assert vel_diag["log_contrast"]["moderated_t"] is True
    cls = res.gene_table["mechanism_class"]
    fpr = float(cls.isin(["transcription-driven", "stabilization-driven"]).mean())
    assert fpr < 0.12, f"3v3 pseudobulk null FPR too high: {fpr:.3f}"


def test_camera_vif_and_sample_level_program_test():
    """CAMERA VIF inflates SE for correlated genes; sample-level test works across replicates."""
    rng = np.random.default_rng(77)
    n_g = 100
    # Create 4 vs 4 samples with a shared latent factor across G0..G15 (rho > 0.3)
    samples, conds, U_list, S_list = [], [], [], []
    for grp in ("T", "R"):
        for rep in range(4):
            sid = f"{grp}_{rep}"
            samples.extend([sid] * 20)
            conds.extend([grp] * 20)
            latent = rng.normal(0.0, 0.4)
            u_rate = np.full(n_g, 0.5)
            u_rate[:16] *= np.exp(latent)
            S_list.append(rng.poisson(3.0, size=(20, n_g)))
            U_list.append(rng.poisson(u_rate, size=(20, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    df = pd.DataFrame({"transcription_support": rng.normal(0.0, 1.0, n_g)}, index=adata.var_names)
    prog_genes = list(adata.var_names[:16])
    pm = scat.program_mechanism(
        df,
        {"CORR_SET": prog_genes},
        adata=adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
    )
    assert "vif" in pm.columns and "inter_gene_cor" in pm.columns
    assert pm.iloc[0]["vif"] > 1.5

    # Sample-level program test
    sl = scat.program_mechanism_sample_level(
        adata,
        {"CORR_SET": prog_genes},
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        min_cells=5,
        min_counts=10,
    )
    assert len(sl) == 1
    assert {"delta_score", "t_stat", "p_value", "fdr", "direction"} <= set(sl.columns)


def test_reused_sample_names_permutation_preserves_sample_count():
    """Reused rep1/rep2/rep3 across T and R must not collapse during unpaired permutation."""
    rng = np.random.default_rng(9)
    n_g = 60
    samples, conds, U_list, S_list = [], [], [], []
    for grp in ("T", "R"):
        for rep in ("rep1", "rep2", "rep3"):
            samples.extend([rep] * 15)
            conds.extend([grp] * 15)
            S_list.append(rng.poisson(4.0, size=(15, n_g)))
            U_list.append(rng.poisson(0.8, size=(15, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    out = scat.program_mechanism_permutation_calibrated(
        adata,
        {"P1": list(adata.var_names[:10])},
        de=de,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        paired_replicates=False,
        n_perm=8,
        random_state=0,
    )
    assert out.attrs["permute_unit"] == "sample"
    assert int(out.loc["P1", "n_perm_effective"]) == 8


def test_kb_python_mature_plus_ambiguous():
    """Auto-detected kb-python layers use mature + ambiguous as spliced by default."""
    rng = np.random.default_rng(21)
    n_obs, n_g = 60, 40
    mature = rng.poisson(2.0, (n_obs, n_g)).astype(float)
    ambig = rng.poisson(3.0, (n_obs, n_g)).astype(float)
    nascent = rng.poisson(0.6, (n_obs, n_g)).astype(float)
    a = ad.AnnData(
        X=sparse.csr_matrix((mature + ambig).astype(np.float32)),
        obs=pd.DataFrame(
            {"condition": ["T"] * 30 + ["R"] * 30}, index=[f"c{i}" for i in range(n_obs)]
        ),
        var=pd.DataFrame(index=[f"G{i}" for i in range(n_g)]),
    )
    a.layers["mature"] = sparse.csr_matrix(mature.astype(np.float32))
    a.layers["ambiguous"] = sparse.csr_matrix(ambig.astype(np.float32))
    a.layers["nascent"] = sparse.csr_matrix(nascent.astype(np.float32))

    ad_res, _, _ = scat.active_score(
        a, groupby="condition", target_group="T", reference_group="R", kb_include_ambiguous=True
    )
    # Spliced layer sum should equal mature + ambiguous
    s_sum = float(ad_res.layers["spliced"].sum())
    assert np.isclose(s_sum, float((mature + ambig).sum()), rtol=1e-4)


def test_stratify_by_removes_cell_composition_confound():
    """Shifting cell-type composition with zero within-type change is removed by stratify_by."""
    rng = np.random.default_rng(31)
    n_g = 80
    # Type A has U/S = 0.08, Type B has U/S = 0.35; zero condition effect within either type!
    # Target: 70% B, 30% A; Reference: 30% B, 70% A
    n_tA, n_tB = 60, 140
    n_rA, n_rB = 140, 60
    s_A = rng.uniform(1.0, 4.0, n_g)
    s_B = rng.uniform(1.0, 4.0, n_g)
    # Make first 20 genes strongly enriched in type B with higher U/S
    s_B[:20] *= 3.0
    u_A = s_A * 0.08
    u_B = s_B * 0.35

    U = np.vstack(
        [
            rng.poisson(u_A, (n_tA, n_g)),
            rng.poisson(u_B, (n_tB, n_g)),
            rng.poisson(u_A, (n_rA, n_g)),
            rng.poisson(u_B, (n_rB, n_g)),
        ]
    ).astype(float)
    S = np.vstack(
        [
            rng.poisson(s_A, (n_tA, n_g)),
            rng.poisson(s_B, (n_tB, n_g)),
            rng.poisson(s_A, (n_rA, n_g)),
            rng.poisson(s_B, (n_rB, n_g)),
        ]
    ).astype(float)
    cond = ["T"] * (n_tA + n_tB) + ["R"] * (n_rA + n_rB)
    ctype = ["A"] * n_tA + ["B"] * n_tB + ["A"] * n_rA + ["B"] * n_rB
    adata = _make_adata(U, S, cond, cell_type=ctype)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)

    res_strat = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        de=de,
        stratify_by="cell_type",
    )
    fpr_strat = float(
        res_strat.gene_table["mechanism_class"]
        .isin(["transcription-driven", "stabilization-driven"])
        .mean()
    )
    assert fpr_strat < 0.08, f"Stratified FPR too high: {fpr_strat:.3f}"


def test_count_split_and_post_stimulation_identifiability():
    """count_split=True runs cleanly and post_stimulation_hours reports pulse-attenuation risk."""
    rng = np.random.default_rng(55)
    S = rng.poisson(4.0, (120, 50)).astype(float)
    U = rng.poisson(0.8, (120, 50)).astype(float)
    adata = _make_adata(U, S, ["T"] * 60 + ["R"] * 60)

    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        count_split=True,
        count_split_seed=7,
        post_stimulation_hours=4.0,
    )
    ident = res.meta["mechanism"]["identifiability"]
    assert ident["pulse_attenuation_risk"] == "high"
    assert ident["sustained_induction_confounded"] is False
    assert ident["post_stimulation_hours"] == 4.0


def test_min_spliced_20_and_pb_uses_spliced_by_default():
    """S < 20 is marked unknown at default min_total_counts=50; pseudobulk X defaults to spliced."""
    rng = np.random.default_rng(61)
    n_g = 40
    S = rng.poisson(2.0, (100, n_g)).astype(float)
    U = rng.poisson(0.5, (100, n_g)).astype(float)
    # G0 has S=15 (< 20) and U=50 (total=65 >= 50) -> must fail min_spliced_counts=20
    S[:, 0] = 0.0
    S[:15, 0] = 1.0
    U[:, 0] = 0.5
    adata = _make_adata(U, S, ["T"] * 50 + ["R"] * 50)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata, groupby="condition", target_group="T", reference_group="R", de=de
    )
    assert bool(res.gene_table.loc["G0", "valid_expr"]) is False
    assert res.gene_table.loc["G0", "mechanism_class"] == "unknown"

    # Check pseudobulk X uses spliced (not spliced + unspliced) by default
    samples = [f"T{i % 3}" for i in range(50)] + [f"R{i % 3}" for i in range(50)]
    adata_pb = _make_adata(U, S, ["T"] * 50 + ["R"] * 50, sample=samples)
    ad_res, _, _ = scat.active_score(
        adata_pb,
        groupby="condition",
        target_group="T",
        reference_group="R",
        use_pseudobulk=True,
        sample_col="sample",
        pseudobulk_de_backend="scanpy",
        min_cells=5,
        min_counts=10,
    )
    pb_obs = ad_res.uns["scatrans"].get("pseudobulk_obs")
    if pb_obs is not None and "pb_x_source" in pb_obs.columns:
        assert (pb_obs["pb_x_source"] == "layer 'spliced'").all()


def test_count_depth_reliability_drops_at_low_depth():
    """Downsampling sequencing depth to 10% lowers reliability even at identical U fraction."""
    rng = np.random.default_rng(62)
    S_hi = rng.poisson(3.0, (200, 60)).astype(float)
    U_hi = rng.poisson(0.6, (200, 60)).astype(float)  # ~17% U, ~120 U/gene
    S_lo = rng.binomial(S_hi.astype(int), 0.03).astype(float)
    U_lo = rng.binomial(U_hi.astype(int), 0.03).astype(float)  # ~17% U, ~3.6 U/gene

    a_hi = _make_adata(U_hi, S_hi, ["T"] * 100 + ["R"] * 100)
    a_lo = _make_adata(U_lo, S_lo, ["T"] * 100 + ["R"] * 100)
    d_hi = scat.qc.regime_diagnosis(
        a_hi, groupby="condition", target_group="T", reference_group="R"
    )
    d_lo = scat.qc.regime_diagnosis(
        a_lo, groupby="condition", target_group="T", reference_group="R"
    )
    assert d_hi["reliability"] == 1.0
    assert d_lo["reliability"] < 0.4


def test_paired_replicates_reduces_se_under_donor_intron_variance():
    """Paired pseudobulk cancels donor-specific intron-capture shifts (SD=0.4)."""
    rng = np.random.default_rng(63)
    n_g = 80
    samples, conds, U_list, S_list = [], [], [], []
    # 4 paired donors with large donor-specific intron capture shifts (SD=0.45)
    donor_u_shift = np.exp(rng.normal(0.0, 0.45, size=(4, n_g)))
    for d in range(4):
        for grp in ("T", "R"):
            samples.extend([f"D{d}"] * 25)
            conds.extend([grp] * 25)
            s_rate = np.full(n_g, 4.0)
            u_rate = 0.8 * donor_u_shift[d]
            if grp == "T":
                s_rate[:20] *= 2.5  # 2.5x stabilization on G0..G19
            S_list.append(rng.poisson(s_rate, size=(25, n_g)))
            U_list.append(rng.poisson(u_rate, size=(25, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    de = pd.DataFrame({"logFC": 1.3, "p_adj": 1e-4}, index=adata.var_names)

    res_unpaired = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        paired_replicates=False,
        de=de,
    )
    res_paired = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        paired_replicates=True,
        de=de,
    )
    se_unp = float(
        res_unpaired.gene_table["mechanism_contrast_se"].reindex(adata.var_names[:20]).median()
    )
    se_p = float(
        res_paired.gene_table["mechanism_contrast_se"].reindex(adata.var_names[:20]).median()
    )
    assert se_p < se_unp * 0.7, (
        f"Paired SE ({se_p:.3f}) should be much smaller than unpaired ({se_unp:.3f})"
    )
    assert (
        res_paired.adata.uns["scatrans"]["diagnostics"]["velocity"]["log_contrast"]["paired"]
        is True
    )


def test_program_mechanism_bootstrap_ci_and_sample_size_invariance():
    """Bootstrap CI separates mechanisms under DE; support is invariant to cell count."""
    rng = np.random.default_rng(64)
    n_g = 80
    meds = []
    for n_per_grp in (60, 300):
        S_r = rng.poisson(3.0, (n_per_grp, n_g)).astype(float)
        U_r = rng.poisson(0.6, (n_per_grp, n_g)).astype(float)
        S_t = rng.poisson(3.0, (n_per_grp, n_g)).astype(float)
        U_t = rng.poisson(0.6, (n_per_grp, n_g)).astype(float)
        # G0..G19: 3x pure transcription; G20..G39: 3x pure stabilization
        S_t[:, :20] = rng.poisson(9.0, (n_per_grp, 20))
        U_t[:, :20] = rng.poisson(1.8, (n_per_grp, 20))
        S_t[:, 20:40] = rng.poisson(9.0, (n_per_grp, 20))
        adata = _make_adata(
            np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * n_per_grp + ["R"] * n_per_grp
        )
        de = pd.DataFrame({"logFC": 1.5, "p_adj": 1e-6}, index=adata.var_names)
        res = scat.partition_de_by_mechanism(
            adata, groupby="condition", target_group="T", reference_group="R", de=de
        )
        meds.append(
            float(res.gene_table["transcription_support"].reindex(adata.var_names[20:40]).median())
        )
    # Support at 60 vs 300 cells must stay at the same log2 effect size (~ -0.79), NOT scale with sqrt(n)
    assert abs(meds[0] - meds[1]) < 0.25, (
        f"Support scaled with cell count: 60={meds[0]:.2f}, 300={meds[1]:.2f}"
    )

    boot = scat.program_mechanism_bootstrap(
        adata,
        {"TXN": list(adata.var_names[:20]), "STAB": list(adata.var_names[20:40])},
        de=de,
        groupby="condition",
        target_group="T",
        reference_group="R",
        n_boot=20,
        random_state=0,
    )
    assert boot.loc["TXN", "ci_low"] > 0.0
    assert boot.loc["STAB", "ci_high"] < 0.0
    assert boot.loc["TXN", "p_boot"] < 0.05
    assert boot.loc["STAB", "p_boot"] < 0.05


def test_induction_matched_structural_covariates_and_concordance():
    """program_mechanism_induction_matched adjusts for U depth / intron covariates and flags discordance."""
    rng = np.random.default_rng(71)
    n = 120
    introns = np.concatenate([rng.integers(1, 5, 20), rng.integers(10, 30, n - 20)]).astype(float)
    u_tot = np.concatenate([rng.uniform(50, 300, 20), rng.uniform(2000, 10000, n - 20)])
    lfc = rng.uniform(1.0, 4.0, n)
    # Support purely driven by intron count (zero true program effect!)
    support = 0.8 * np.log1p(introns) + rng.normal(0.0, 0.3, n)
    df = pd.DataFrame(
        {
            "logFC": lfc,
            "p_adj": 1e-4,
            "transcription_support": support,
            "total_u_counts": u_tot,
            "intron_number": introns,
        },
        index=[f"G{i}" for i in range(n)],
    )
    prog = [f"G{i}" for i in range(20)]
    naive = scat.program_mechanism_induction_matched(df, {"SHORT": prog}, min_genes=5)
    adj = scat.program_mechanism_induction_matched(
        df,
        {"SHORT": prog},
        min_genes=5,
        covariates=("total_u_counts", "intron_number"),
    )
    assert naive.iloc[0]["regression_p"] < 0.01  # confounded by intron count
    assert adj.iloc[0]["regression_p"] > 0.10  # disappears after controlling structural covariates
    assert "methods_concordant" in adj.columns
    assert "intron_number" in adj.iloc[0]["regression_covariates"]


def test_limma_trend_uniform_across_abundance_bins():
    """Limma-trend eliminates low-U FPR inflation and high-U over-conservatism on 3v3 pseudobulk."""
    rng = np.random.default_rng(81)
    n_g = 400
    # Half low-U (~15 total U), half high-U (~400 total U), pure null
    base_u = np.concatenate([np.full(200, 0.12), np.full(200, 3.0)])
    base_s = base_u * 5.0
    samples, conds, U_list, S_list = [], [], [], []
    for grp in ("T", "R"):
        for rep in range(3):
            samples.extend([f"{grp}_{rep}"] * 20)
            conds.extend([grp] * 20)
            U_list.append(rng.poisson(base_u, size=(20, n_g)))
            S_list.append(rng.poisson(base_s, size=(20, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    de = pd.DataFrame({"logFC": 1.0, "p_adj": 1e-4}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        de=de,
    )
    gt = res.gene_table.reindex(adata.var_names)
    p = gt["mechanism_contrast_pval"].to_numpy(float)
    low_u_fpr = float(np.nanmean(p[:200] < 0.05))
    high_u_fpr = float(np.nanmean(p[200:] < 0.05))
    assert low_u_fpr < 0.12, f"Low-U bin FPR still inflated: {low_u_fpr:.3f}"
    assert high_u_fpr > 0.015, f"High-U bin too conservative: {high_u_fpr:.3f}"


def test_camera_vif_depth_normalized_under_null():
    """Sample sequencing depth variation (SD=0.3) must not inflate CAMERA VIF."""
    rng = np.random.default_rng(82)
    n_g = 80
    samples, conds, U_list, S_list = [], [], [], []
    for grp in ("T", "R"):
        for rep in range(6):
            samples.extend([f"{grp}_{rep}"] * 20)
            conds.extend([grp] * 20)
            depth = float(np.exp(rng.normal(0.0, 0.35)))
            S_list.append(rng.poisson(4.0 * depth, size=(20, n_g)))
            U_list.append(rng.poisson(0.8 * depth, size=(20, n_g)))
    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    df = pd.DataFrame({"transcription_support": rng.normal(0, 1, n_g)}, index=adata.var_names)
    pm = scat.program_mechanism(
        df,
        {"NULL_SET": list(adata.var_names[:16])},
        adata=adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
    )
    assert pm.iloc[0]["vif"] < 2.0, (
        f"Depth variation inflated CAMERA VIF to {pm.iloc[0]['vif']:.2f}"
    )


def test_program_mechanism_induction_invariant_and_reports_filtered():
    """Stronger pure-transcription program is NOT called more transcriptional; dropped members reported."""
    rng = np.random.default_rng(83)
    n_g = 120
    # All genes pure transcription: program (0..19) is 6x, background (20..119) is 2x
    S_r = rng.poisson(3.0, (150, n_g)).astype(float)
    U_r = rng.poisson(0.6, (150, n_g)).astype(float)
    S_t = rng.poisson(6.0, (150, n_g)).astype(float)
    U_t = rng.poisson(1.2, (150, n_g)).astype(float)
    S_t[:, :20] = rng.poisson(18.0, (150, 20))
    U_t[:, :20] = rng.poisson(3.6, (150, 20))
    # Force G0, G1 to have U=0 so they are filtered out and reported
    U_r[:, :2] = 0.0
    U_t[:, :2] = 0.0
    adata = _make_adata(np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * 150 + ["R"] * 150)
    de = pd.DataFrame({"logFC": 2.0, "p_adj": 1e-6}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        de=de,
        gene_sets={"STRONG_TXN": list(adata.var_names[:20])},
    )
    pm = res.programs
    assert int(pm.iloc[0]["n_genes_input"]) == 20
    assert int(pm.iloc[0]["n_genes_filtered"]) == 2
    assert "G0" in pm.iloc[0]["filtered_genes"]
    assert abs(float(pm.iloc[0]["program_phi"]) - 1.0) < 0.15
    assert bool(pm.iloc[0]["significant"]) is False


def test_stratify_by_confounded_and_pseudobulk_raise_and_palette_has_destab():
    """Confounded stratify_by raises ValueError; palette includes destabilization-driven."""
    from scatrans.pl._palettes import MECHANISM_CLASS_COLORS

    assert "destabilization-driven" in MECHANISM_CLASS_COLORS

    rng = np.random.default_rng(84)
    U = rng.poisson(1.0, (60, 20)).astype(float)
    S = rng.poisson(4.0, (60, 20)).astype(float)
    # cell_type completely confounded with condition!
    adata = _make_adata(U, S, ["T"] * 30 + ["R"] * 30, cell_type=["A"] * 30 + ["B"] * 30)
    with pytest.raises(ValueError, match="confounded"):
        scat.active_score(
            adata,
            groupby="condition",
            target_group="T",
            reference_group="R",
            stratify_by="cell_type",
        )


def test_downregulated_program_direction_and_mixed_induction_invariance():
    """Background-phi-centered program_mechanism gets down-regulated destabilization right
    and stays calibrated when program and background share 30% stabilization at different logFC."""
    rng = np.random.default_rng(91)
    n_g = 120
    # Case A: Down-regulated destabilization program (G0..G19: dS = -log(4), dU = 0)
    # against pure transcriptional repression background (G20..G119: dU = dS = -log(4)).
    S_r = rng.poisson(12.0, (150, n_g)).astype(float)
    U_r = rng.poisson(2.4, (150, n_g)).astype(float)
    S_t = rng.poisson(3.0, (150, n_g)).astype(float)
    U_t = rng.poisson(0.6, (150, n_g)).astype(float)
    U_t[:, :20] = rng.poisson(2.4, (150, 20))  # U unchanged -> pure destabilization!
    adata = _make_adata(np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * 150 + ["R"] * 150)
    de = pd.DataFrame({"logFC": -2.0, "p_adj": 1e-6}, index=adata.var_names)
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        de=de,
        logfc_direction="both",
        gene_sets={"DESTAB_DOWN": list(adata.var_names[:20])},
    )
    pm = res.programs
    assert pm.iloc[0]["direction"] == "destabilization-driven"
    assert bool(pm.iloc[0]["significant"]) is True

    # Case B: program_mechanism_sample_level without gene_signs/de omits direction label
    samples = [f"T{i % 3}" for i in range(150)] + [f"R{i % 3}" for i in range(150)]
    adata_pb = _make_adata(
        np.vstack([U_t, U_r]), np.vstack([S_t, S_r]), ["T"] * 150 + ["R"] * 150, sample=samples
    )
    sl_nosign = scat.program_mechanism_sample_level(
        adata_pb,
        {"DESTAB_DOWN": list(adata_pb.var_names[:20])},
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
    )
    assert sl_nosign.iloc[0]["direction"] == "unspecified_direction"

    sl_with_de = scat.program_mechanism_sample_level(
        adata_pb,
        {"DESTAB_DOWN": list(adata_pb.var_names[:20])},
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        de=de,
    )
    assert sl_with_de.iloc[0]["direction"] == "destabilization-driven"


def test_sample_level_filters_low_u_and_unperturbed_bg_keeps_power():
    """program_mechanism_sample_level filters U=0 genes (preventing false stabilization);
    program_mechanism with program_restrict_to_selected=False keeps power on stabilization."""
    rng = np.random.default_rng(99)
    n_g = 100
    samples, conds, U_list, S_list = [], [], [], []
    for grp in ("T", "R"):
        for rep in range(4):
            samples.extend([f"{grp}_{rep}"] * 20)
            conds.extend([grp] * 20)
            s_rate = np.full(n_g, 3.0)
            u_rate = np.full(n_g, 0.6)
            if grp == "T":
                # G0..G9: 5x pure transcription, EXCEPT G0..G4 have U=0 (undetectable intron)
                s_rate[:10] *= 5.0
                u_rate[5:10] *= 5.0
                # G10..G19: 5x pure stabilization
                s_rate[10:20] *= 5.0
            u_rate[:5] = 0.0
            S_list.append(rng.poisson(s_rate, size=(20, n_g)))
            U_list.append(rng.poisson(u_rate, size=(20, n_g)))

    adata = _make_adata(np.vstack(U_list), np.vstack(S_list), conds, sample=samples)
    de = pd.DataFrame(
        {
            "logFC": np.concatenate([np.full(20, 2.3), np.zeros(80)]),
            "p_adj": np.concatenate([np.full(20, 1e-6), np.full(80, 0.8)]),
        },
        index=adata.var_names,
    )
    sl = scat.program_mechanism_sample_level(
        adata,
        {"TXN_WITH_ZERO_U": list(adata.var_names[:10])},
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        de=de,
        min_genes=4,
    )
    assert int(sl.iloc[0]["n_genes_input"]) == 10
    assert int(sl.iloc[0]["n_genes_filtered"]) == 5
    assert sl.iloc[0]["delta_score"] > 0.0
    assert sl.iloc[0]["direction"] != "stabilization-driven"

    # Unperturbed genome-wide background (program_restrict_to_selected=False) still detects stabilization
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="T",
        reference_group="R",
        sample_col="sample",
        de=de,
        gene_sets={"STAB": list(adata.var_names[10:20])},
        program_restrict_to_selected=False,
    )
    assert res.programs.iloc[0]["direction"] == "stabilization-driven"
    assert bool(res.programs.iloc[0]["significant"]) is True
