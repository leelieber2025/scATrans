"""Regression tests for prioritized audit fixes (gamma_method, calibration, partition, ora, utils)."""

from __future__ import annotations

import tracemalloc
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scatrans as scat
from scatrans._utils import (
    _apply_de_preprocess,
    _normalize_group_label,
    _reconcile_log1p_marker,
    _restore_log_from_scaled_x,
    _x_looks_log_normalized,
)


def _make_us_adata(
    *,
    n_cells_per_group: int = 120,
    n_genes: int = 200,
    n_samples_per_group: int = 2,
    co_scale_factor: float = 3.0,
    mech_genes: int = 0,
    sample_u_log_sd: float = 0.0,
    seed: int = 42,
) -> ad.AnnData:
    """Synthetic AnnData with varying baseline U/S ratios and optional mechanism shifts."""
    rng = np.random.default_rng(seed)
    n_cells = 2 * n_cells_per_group
    # Baseline spliced rate and wide range of intrinsic U/S ratios (0.05 to 0.8)
    base_s = rng.uniform(0.5, 4.0, size=n_genes)
    base_ratio = np.exp(np.linspace(np.log(0.05), np.log(0.8), n_genes))
    base_u = base_s * base_ratio

    conds = np.array(["Control"] * n_cells_per_group + ["Disease"] * n_cells_per_group)
    samples = []
    for grp_prefix in ("C", "D"):
        for i in range(n_cells_per_group):
            samples.append(f"{grp_prefix}{i % n_samples_per_group}")
    samples = np.array(samples)

    S = np.zeros((n_cells, n_genes), dtype=float)
    U = np.zeros((n_cells, n_genes), dtype=float)

    sample_u_mult = {}
    for s_id in np.unique(samples):
        if sample_u_log_sd > 0:
            sample_u_mult[s_id] = float(np.exp(rng.normal(0.0, sample_u_log_sd)))
        else:
            sample_u_mult[s_id] = 1.0

    for i in range(n_cells):
        is_dis = conds[i] == "Disease"
        s_rate = base_s.copy()
        u_rate = base_u.copy()
        if is_dis:
            if mech_genes > 0:
                # First half: transcription-driven (extra U + S up)
                u_rate[: mech_genes // 2] *= 3.5
                s_rate[: mech_genes // 2] *= 1.8
                # Second half: stabilization-driven (extra S, U unchanged -> lower U/S)
                s_rate[mech_genes // 2 : mech_genes] *= 3.5
                u_rate[mech_genes // 2 : mech_genes] *= 1.1
            else:
                # Co-scale U and S equally on the first half of genes (true U/S change = 0,
                # but genuinely upregulated after library-size normalization)
                s_rate[::2] *= co_scale_factor
                u_rate[::2] *= co_scale_factor
        u_rate *= sample_u_mult[samples[i]]
        S[i] = rng.poisson(s_rate)
        U[i] = rng.poisson(u_rate)

    X = S + U
    obs = pd.DataFrame({"condition": conds, "sample": samples}, index=[f"c{i}" for i in range(n_cells)])
    var = pd.DataFrame(
        {
            "gene_length": rng.uniform(5000, 50000, size=n_genes),
            "intron_number": rng.integers(1, 20, size=n_genes).astype(float),
        },
        index=[f"G{j}" for j in range(n_genes)],
    )
    return ad.AnnData(
        X=sparse.csr_matrix(X),
        obs=obs,
        var=var,
        layers={"spliced": sparse.csr_matrix(S), "unspliced": sparse.csr_matrix(U)},
    )


def test_cell_level_default_empirical_bayes_no_intrinsic_ratio_bias():
    """Cell-level default uses empirical_bayes and does not call intrinsic U/S ratio as mechanism."""
    adata = _make_us_adata(n_cells_per_group=150, n_genes=200, co_scale_factor=3.0, seed=0)
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="Disease",
        reference_group="Control",
        logfc_cutoff=0.2,
    )
    assert res.meta["gamma_method"] == "empirical_bayes"
    gt = res.gene_table
    # Co-scaled (genuinely upregulated, true U/S change = 0) genes at even indices:
    # Low-U/S quartile vs high-U/S quartile
    low_q = gt.loc[[f"G{j}" for j in range(0, 50, 2)], "mechanism_class"]
    high_q = gt.loc[[f"G{j}" for j in range(150, 200, 2)], "mechanism_class"]
    # Previously ~85-95% of high_q were called transcription-driven and low_q stabilization-driven.
    assert (high_q == "transcription-driven").mean() < 0.25
    assert (low_q == "stabilization-driven").mean() < 0.25
    # With uncertainty gating, majority of null U/S-unchanged up-genes stay ambiguous (not ~78% hard).
    up_null = gt.loc[[f"G{j}" for j in range(0, 200, 2)], "mechanism_class"]
    hard_rate = up_null.isin(["transcription-driven", "stabilization-driven"]).mean()
    assert hard_rate < 0.25


def test_partition_exposes_gamma_method_and_detects_true_mechanisms():
    """partition_de_by_mechanism exposes gamma_method and separates true mechanisms accurately."""
    adata = _make_us_adata(
        n_cells_per_group=150, n_genes=160, co_scale_factor=2.0, mech_genes=40, seed=1
    )
    res_eb = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="Disease",
        reference_group="Control",
        gamma_method="empirical_bayes",
        logfc_cutoff=0.2,
    )
    assert res_eb.meta["gamma_method"] == "empirical_bayes"
    gt = res_eb.gene_table
    tx_genes = [f"G{j}" for j in range(20)]
    st_genes = [f"G{j}" for j in range(20, 40)]
    tx_acc = (gt.loc[tx_genes, "mechanism_class"] == "transcription-driven").mean()
    st_acc = (gt.loc[st_genes, "mechanism_class"] == "stabilization-driven").mean()
    assert tx_acc >= 0.85
    assert st_acc >= 0.85

    res_raw = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="Disease",
        reference_group="Control",
        gamma_method="raw",
        logfc_cutoff=0.2,
    )
    assert res_raw.meta["gamma_method"] == "raw"


def test_calibration_nested_block_col_raises_and_sample_col_permutes_samples():
    """Nested block_col raises ValueError; sample_col runs sample-level permutation without re-running DE."""
    adata = _make_us_adata(
        n_cells_per_group=90,
        n_genes=120,
        n_samples_per_group=3,
        co_scale_factor=2.0,
        sample_u_log_sd=0.2,
        seed=7,
    )
    de = pd.DataFrame(
        {"logFC": np.full(adata.n_vars, 1.5), "p_adj": np.full(adata.n_vars, 0.001)},
        index=adata.var_names,
    )
    gene_sets = {"progA": list(adata.var_names[:20])}

    # Nested block_col (samples are nested in condition) must raise ValueError
    with pytest.raises(ValueError, match="nested within groupby"):
        scat.program_mechanism_permutation_calibrated(
            adata,
            gene_sets,
            de=de,
            block_col="sample",
            n_perm=10,
        )

    # Sample-level permutation via sample_col must work, record metadata, and NOT re-run DE
    with patch("scatrans.tl.active._run_de_wrapper") as mock_de:
        out = scat.program_mechanism_permutation_calibrated(
            adata,
            gene_sets,
            de=de,
            sample_col="sample",
            n_perm=15,
            random_state=0,
        )
        assert mock_de.call_count == 0
    assert out.attrs["permute_unit"] == "sample"
    assert out.attrs["n_possible_permutations"] == 20  # C(6, 3)
    assert out.loc["progA", "n_perm_effective"] == 15
    assert np.isfinite(out.loc["progA", "p_perm"])


def test_pseudoreplication_warning_accurate_when_fallback_or_missing():
    """pseudoreplication_warning is True when sample_col has <3 samples/group or is misspelled."""
    adata = _make_us_adata(n_cells_per_group=60, n_genes=80, n_samples_per_group=2, seed=2)

    res_none = scat.partition_de_by_mechanism(adata, sample_col=None)
    assert res_none.meta["pseudoreplication_warning"] is True

    res_two = scat.partition_de_by_mechanism(adata, sample_col="sample")
    assert res_two.meta["pseudoreplication_warning"] is True

    res_typo = scat.partition_de_by_mechanism(adata, sample_col="sample_typo")
    assert res_typo.meta["pseudoreplication_warning"] is True


def test_partition_enrichment_uses_measured_genes_as_default_universe():
    """Without store_raw_counts, partition_de_by_mechanism uses adata.var_names as ORA universe."""
    adata = scat.datasets.load_toy()
    res = scat.partition_de_by_mechanism(
        adata,
        groupby="condition",
        target_group="Disease",
        reference_group="Control",
        logfc_cutoff=0.1,
        padj_cutoff=1.0,
        run_go_enrichment=True,
    )
    if res.enrichment is not None and "universe_info" in res.enrichment.attrs:
        uinfo = res.enrichment.attrs["universe_info"]
        assert uinfo["provided_size"] == adata.n_vars


def test_run_enrichment_rejects_misspelled_kwargs():
    """Misspelled kwargs like padj_cutof raise TypeError instead of being silently ignored."""
    with pytest.raises(TypeError, match="padj_cutof"):
        scat.run_enrichment(
            ["G1", "G2", "G3"],
            gene_sets={"SetA": ["G1", "G2", "G3", "G4", "G5"]},
            padj_cutof=1e-30,
        )


def test_normalize_group_label_preserves_none_string_and_zero_padded_ids():
    """'None' is a valid group label; '01' and '1' remain distinct; '1.0' still maps to '1'."""
    assert _normalize_group_label("None") == "None"
    assert _normalize_group_label("none") == "none"
    assert _normalize_group_label(None) is None
    assert _normalize_group_label(np.nan) is None
    assert _normalize_group_label("") is None
    assert _normalize_group_label("nan") is None
    assert _normalize_group_label("<NA>") is None

    assert _normalize_group_label("01") == "01"
    assert _normalize_group_label("001") == "001"
    assert _normalize_group_label("1") == "1"
    assert _normalize_group_label("01") != _normalize_group_label("1")
    assert _normalize_group_label("1.0") == "1"
    assert _normalize_group_label("2.00") == "2"
    assert _normalize_group_label(1.0) == "1"


def test_sparse_preprocess_does_not_densify():
    """DE preprocessing helpers keep sparse matrices sparse without huge memory spikes."""
    rng = np.random.default_rng(0)
    X_sp = sparse.random(1000, 4000, density=0.02, format="csr", random_state=rng)
    X_sp.data = np.log1p(X_sp.data * 100.0)
    adata = ad.AnnData(X=X_sp)

    # Guard against densification by tracking peak memory during checks
    tracemalloc.start()
    _ = _x_looks_log_normalized(adata.X)
    _ = _reconcile_log1p_marker(adata)
    _ = _restore_log_from_scaled_x(adata)
    _apply_de_preprocess(adata, "auto")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Dense 1000x4000 float64 would be 32 MB per copy; sparse path should stay well under 10 MB.
    assert sparse.issparse(adata.X)
    assert peak < 10 * 1024 * 1024
