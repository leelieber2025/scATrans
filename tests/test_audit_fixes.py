"""Regression tests for core analysis, enrichment, plotting, and v0.11.7 audit fixes."""

from __future__ import annotations

import tracemalloc
from unittest.mock import patch

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scatrans as scat
from scatrans._utils import (
    _apply_de_preprocess,
    _normalize_group_label,
    _pseudobulk_with_layers,
    _reconcile_log1p_marker,
    _restore_log_from_scaled_x,
    _x_looks_log_normalized,
)

# ---------------------------------------------------------------------------
# Original audit regression tests (preserved)
# ---------------------------------------------------------------------------


def test_aggregate_pseudobulk_handles_missing_labels():
    rng = np.random.default_rng(0)
    X = rng.poisson(5, size=(12, 6)).astype(float)
    obs = pd.DataFrame(
        {
            "sample": ["S1", "S1", "S2", "S2", None, "S1", "S2", "S2", "S1", "S1", "S2", None],
            "cond": ["A", "A", "A", "A", "A", "B", "B", "B", "B", "B", "B", "B"],
        },
        index=[f"c{i}" for i in range(12)],
    )
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(6)]))
    adata.layers["spliced"] = X.copy()
    adata.layers["unspliced"] = X * 0.3
    pb = _pseudobulk_with_layers(
        adata, sample_col="sample", groupby="cond", min_cells=1, min_counts=1
    )
    assert pb.n_obs > 0
    assert pb.n_vars == 6


def test_qc_handles_nan_counts_safely():
    X = np.array([[10.0, np.nan], [5.0, 2.0]])
    adata = ad.AnnData(X=X)
    adata.layers["spliced"] = X.copy()
    adata.layers["unspliced"] = np.array([[2.0, 1.0], [np.nan, 1.0]])
    frac = scat.qc.unspliced_global(adata)
    assert np.isfinite(frac) and 0.0 <= frac <= 1.0
    diag = scat.qc.regime_diagnosis(adata)
    assert np.isfinite(diag["reliability"]) and 0.0 <= diag["reliability"] <= 1.0


def test_bias_and_adaptive_empty_and_nan_safe():
    empty_df = pd.DataFrame(
        {
            "valid_expr": [False, False],
            "unspliced_excess_delta": [0.1, 0.2],
            "unspliced_excess_residual": [0.1, 0.2],
            "total_us_counts": [10.0, 20.0],
            "gene_length": [1000, 2000],
            "intron_number": [2, 3],
            "logFC": [1.0, -1.0],
            "p_adj": [0.01, 0.2],
            "active_score": [1.0, 2.0],
        },
        index=["g1", "g2"],
    )
    from scatrans.tl.bias import RESID_COL

    out_b, diag_b = scat.add_abundance_normalized_residual(empty_df)
    assert diag_b["n_expressed"] == 0
    assert out_b[RESID_COL].isna().all()

    out_a, diag_a = scat.add_adaptive_score(empty_df)
    assert diag_a["n_expressed"] == 0
    assert out_a["adaptive_score"].isna().all()

    # Single NaN must not poison all expressed genes
    nan_df = empty_df.copy()
    nan_df["valid_expr"] = True
    nan_df = pd.concat([nan_df, nan_df.rename(index={"g1": "g3", "g2": "g4"})])
    nan_df.loc["g1", "logFC"] = np.nan
    nan_df.loc["g1", "unspliced_excess_delta"] = np.nan
    out_b2, _ = scat.add_abundance_normalized_residual(nan_df)
    assert np.isfinite(out_b2.loc["g2", RESID_COL])
    out_a2, _ = scat.add_adaptive_score(nan_df)
    assert np.isfinite(out_a2.loc["g2", "adaptive_score"])


def test_mechanism_induction_confound_quantile_099_no_divzero():
    df = pd.DataFrame(
        {
            "logFC": np.linspace(0.5, 4.0, 30),
            "p_adj": np.full(30, 1e-4),
            "unspliced_excess_residual": np.linspace(-3.0, 3.0, 30),
        },
        index=[f"g{i}" for i in range(30)],
    )
    out, _ = scat.annotate_mechanism_class(df, induction_confound_quantile=0.99)
    assert out["mechanism_confidence"].dropna().apply(np.isfinite).all()


def test_nascent_activity_score_handles_nan_sample_col():
    rng = np.random.default_rng(1)
    X = rng.poisson(4, size=(20, 10)).astype(float)
    obs = pd.DataFrame(
        {
            "cond": ["A"] * 10 + ["B"] * 10,
            "donor": ["d1", "d2", None, "d1", "d2"] * 4,
        },
        index=[f"c{i}" for i in range(20)],
    )
    adata = ad.AnnData(X=X, obs=obs, var=pd.DataFrame(index=[f"g{i}" for i in range(10)]))
    adata.layers["spliced"] = X.copy()
    adata.layers["unspliced"] = X * 0.4
    res = scat.nascent_activity_score(
        adata, groupby="cond", target_group="A", reference_group="B", sample_col="donor"
    )
    assert len(res) == 10


@pytest.mark.plot
def test_set_science_style_preserves_ticks_and_editable_text(tmp_path):
    with scat.pl.style_context(palette_name="science"):
        assert mpl.rcParams["xtick.bottom"] is True
        assert mpl.rcParams["ytick.left"] is True
        assert mpl.rcParams["axes.edgecolor"] == "black"
        assert mpl.rcParams["pdf.fonttype"] == 42
        assert mpl.rcParams["ps.fonttype"] == 42
        assert mpl.rcParams["svg.fonttype"] == "none"
        assert "Nimbus Sans" in mpl.rcParams["font.sans-serif"]
        assert "Liberation Sans" in mpl.rcParams["font.sans-serif"]

        df = pd.DataFrame(
            {
                "logFC": [0.5, 1.2, -0.8, 2.1],
                "p_adj": [0.04, 1e-4, 0.01, 1e-6],
                "active_score": [1.0, 4.0, 0.2, 8.0],
                "unspliced_excess_residual": [0.2, 1.5, -0.4, 2.3],
            },
            index=["TP53", "ISG15", "ACTB", "STAT1"],
        )
        svg_path = tmp_path / "editable.svg"
        fig, _ = scat.pl.comet_plot(df, show=False, save_path=str(svg_path))
        plt.close(fig)
        svg_text = svg_path.read_text(encoding="utf-8")
        assert "<text " in svg_text, "SVG must contain editable <text> elements"


@pytest.mark.plot
def test_plot_p0_regressions(tmp_path):
    # 1. return_data=True on empty df returns 3-tuple
    empty = pd.DataFrame(columns=["logFC", "p_adj", "active_score", "unspliced_excess_residual"])
    fig, ax, data = scat.pl.comet_plot(empty, return_data=True, show=False)
    plt.close(fig)
    assert isinstance(data, pd.DataFrame)
    fig, ax, data = scat.pl.volcano_plot(empty, return_data=True, show=False)
    plt.close(fig)
    assert isinstance(data, pd.DataFrame)

    # 2. group_stat_plot with single-point & constant groups doesn't crash
    gdf = pd.DataFrame(
        {
            "grp": ["A", "B", "B", "C", "C", "C"],
            "val": [1.0, 2.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    fig, ax = scat.pl.group_stat_plot(
        gdf, "val", "grp", kind="violin", comparisons=[("B", "C")], test="ttest", show=False
    )
    plt.close(fig)

    # 3. gene_upsetplot with RGB tuple dot_color doesn't crash
    gene_sets = {"Set1": ["g1", "g2"], "Set2": ["g2", "g3"]}
    fig, ax = scat.pl.gene_upsetplot(gene_sets, dot_color=(0.2, 0.3, 0.6), show=False)
    plt.close(fig)

    # 4. velocity_phase_portraits accepts single string gene name
    rng = np.random.default_rng(2)
    ad_tiny = ad.AnnData(
        rng.poisson(3, size=(10, 3)).astype(float),
        obs=pd.DataFrame({"cond": ["A"] * 5 + ["B"] * 5}),
        var=pd.DataFrame(index=["Gapdh", "Actb", "Tp53"]),
    )
    ad_tiny.layers["spliced"] = rng.random((10, 3))
    ad_tiny.layers["unspliced"] = rng.random((10, 3))
    fig, axes = scat.pl.velocity_phase_portraits(ad_tiny, genes="Gapdh", groupby="cond", show=False)
    plt.close(fig)
    assert len(axes) == 1


# ---------------------------------------------------------------------------
# v0.11.7 audit fixes: gamma_method, calibration, uncertainty gate, ora, utils
# ---------------------------------------------------------------------------


def _make_us_adata(
    *,
    n_cells_per_group: int = 120,
    n_genes: int = 200,
    n_samples_per_group: int = 2,
    co_scale_factor: float = 3.0,
    mech_genes: int = 0,
    sample_u_log_sd: float = 0.0,
    reused_sample_names: bool = False,
    seed: int = 42,
) -> ad.AnnData:
    """Synthetic AnnData with varying baseline U/S ratios and optional mechanism shifts."""
    rng = np.random.default_rng(seed)
    n_cells = 2 * n_cells_per_group
    base_s = rng.uniform(0.5, 4.0, size=n_genes)
    base_ratio = np.exp(np.linspace(np.log(0.05), np.log(0.8), n_genes))
    base_u = base_s * base_ratio

    conds = np.array(["Control"] * n_cells_per_group + ["Disease"] * n_cells_per_group)
    samples = []
    for grp_prefix in ("C", "D"):
        for i in range(n_cells_per_group):
            if reused_sample_names:
                samples.append(f"rep{i % n_samples_per_group}")
            else:
                samples.append(f"{grp_prefix}{i % n_samples_per_group}")
    samples = np.array(samples)

    S = np.zeros((n_cells, n_genes), dtype=float)
    U = np.zeros((n_cells, n_genes), dtype=float)

    sample_u_mult = {}
    for c_val, s_id in {(conds[i], samples[i]) for i in range(n_cells)}:
        if sample_u_log_sd > 0:
            sample_u_mult[(c_val, s_id)] = float(np.exp(rng.normal(0.0, sample_u_log_sd)))
        else:
            sample_u_mult[(c_val, s_id)] = 1.0

    for i in range(n_cells):
        is_dis = conds[i] == "Disease"
        s_rate = base_s.copy()
        u_rate = base_u.copy()
        if is_dis:
            if mech_genes > 0:
                u_rate[: mech_genes // 2] *= 3.5
                s_rate[: mech_genes // 2] *= 1.8
                s_rate[mech_genes // 2 : mech_genes] *= 3.5
                u_rate[mech_genes // 2 : mech_genes] *= 1.1
            else:
                s_rate[::2] *= co_scale_factor
                u_rate[::2] *= co_scale_factor
        u_rate *= sample_u_mult[(conds[i], samples[i])]
        S[i] = rng.poisson(s_rate)
        U[i] = rng.poisson(u_rate)

    X = S + U
    obs = pd.DataFrame(
        {"condition": conds, "sample": samples}, index=[f"c{i}" for i in range(n_cells)]
    )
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
    """Cell-level default uses empirical_bayes and does not call intrinsic U/S ratio as stabilization."""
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
    low_q = gt.loc[[f"G{j}" for j in range(0, 50, 2)], "mechanism_class"]
    # Pure steady-state 3x transcription (even on low intrinsic-ratio genes) must NOT be called stabilization
    assert (low_q == "stabilization-driven").mean() < 0.05
    # Truly unchanged genes (odd indices): under 50% genome-wide 3x upregulation,
    # median-centering shifts them slightly; verify low false stabilization and < 0.25 hard rate.
    true_null = gt.loc[[f"G{j}" for j in range(1, 200, 2)], "mechanism_class"]
    hard_rate = true_null.isin(["transcription-driven", "stabilization-driven"]).mean()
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
        residual_scale="linear",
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

    with pytest.raises(ValueError, match="nested within groupby"):
        scat.program_mechanism_permutation_calibrated(
            adata,
            gene_sets,
            de=de,
            block_col="sample",
            n_perm=10,
        )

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


def test_calibration_cell_warning_paired_and_reused_sample_names():
    """Cell-level warns; paired_replicates=True flips whole donors; reused names stay unpaired."""
    adata = _make_us_adata(
        n_cells_per_group=100,
        n_genes=100,
        n_samples_per_group=5,
        co_scale_factor=2.0,
        sample_u_log_sd=0.2,
        reused_sample_names=True,
        seed=11,
    )
    de = pd.DataFrame(
        {"logFC": np.full(adata.n_vars, 1.5), "p_adj": np.full(adata.n_vars, 0.001)},
        index=adata.var_names,
    )
    gene_sets = {"progA": list(adata.var_names[:20])}

    # Omitting sample_col emits a UserWarning about cell-level permutation
    with pytest.warns(UserWarning, match="cell level"):
        out_cell = scat.program_mechanism_permutation_calibrated(
            adata, gene_sets, de=de, n_perm=5, random_state=0
        )
    assert out_cell.attrs["permute_unit"] == "cell"

    # Reused names (rep0..rep4 in both groups) with paired_replicates=False -> unpaired sample-level
    out_unpaired = scat.program_mechanism_permutation_calibrated(
        adata, gene_sets, de=de, sample_col="sample", paired_replicates=False, n_perm=8
    )
    assert out_unpaired.attrs["permute_unit"] == "sample"
    assert out_unpaired.attrs["n_possible_permutations"] == 252  # C(10, 5)

    # Explicit paired_replicates=True -> whole-donor condition sign-flips (2^5 = 32)
    out_paired = scat.program_mechanism_permutation_calibrated(
        adata, gene_sets, de=de, sample_col="sample", paired_replicates=True, n_perm=8
    )
    assert out_paired.attrs["permute_unit"] == "paired_sample"
    assert out_paired.attrs["n_possible_permutations"] == 32  # 2^5


def test_uncertainty_gate_with_abnorm_residual_and_nan_se():
    """Uncertainty gate matches raw units when abnorm residual is present and demotes NaN SE."""
    df = pd.DataFrame(
        {
            "logFC": [2.0] * 10,
            "p_adj": [1e-4] * 10,
            "unspliced_excess_residual": [0.01, -0.01, 5.0, 5.0, 0.0, 0.1, -0.1, 0.05, -0.05, 0.0],
            "unspliced_excess_residual_abnorm": [
                3.0,
                -3.0,
                3.0,
                3.0,
                0.0,
                0.2,
                -0.2,
                0.1,
                -0.1,
                0.0,
            ],
            "unspliced_excess_se": [0.5, 0.5, 0.5, np.nan, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        },
        index=[
            "noisy_pos",
            "noisy_neg",
            "true_pos",
            "nan_se",
            "bg1",
            "bg2",
            "bg3",
            "bg4",
            "bg5",
            "bg6",
        ],
    )
    out, diag = scat.annotate_mechanism_class(df, uncertainty_z_threshold=1.96)
    assert diag["residual_col"] == "unspliced_excess_residual_abnorm"
    # noisy_pos/noisy_neg have |raw_resid|/se = 0.02 < 1.96 -> demoted to ambiguous & discounted conf
    assert out.loc["noisy_pos", "mechanism_class"] == "ambiguous"
    assert out.loc["noisy_neg", "mechanism_class"] == "ambiguous"
    assert out.loc["noisy_pos", "mechanism_confidence"] < 0.05
    assert out.loc["noisy_neg", "mechanism_confidence"] < 0.05
    # nan_se must NOT bypass the uncertainty gate and gets confidence 0.0
    assert out.loc["nan_se", "mechanism_class"] == "ambiguous"
    assert out.loc["nan_se", "mechanism_confidence"] == 0.0
    # true_pos has |raw_resid|/se = 10 >= 1.96 -> remains transcription-driven with high conf
    assert out.loc["true_pos", "mechanism_class"] == "transcription-driven"
    assert out.loc["true_pos", "mechanism_confidence"] > 0.5


def test_partition_external_de_dataframe_sets_active_score_nan_and_comet_plot_falls_back():
    """External de=DataFrame sets active_score=NaN; comet_plot falls back instead of empty plot."""
    adata = _make_us_adata(n_cells_per_group=40, n_genes=60, seed=5)
    de = pd.DataFrame(
        {"logFC": np.full(adata.n_vars, 1.5), "p_adj": np.full(adata.n_vars, 0.001)},
        index=adata.var_names,
    )
    res = scat.partition_de_by_mechanism(adata, de=de)
    assert res.gene_table["active_score"].isna().all()
    fig, _ax, plot_df = scat.pl.comet_plot(res.gene_table, show=False, return_data=True)
    plt.close(fig)
    assert len(plot_df) == int(res.gene_table["valid_expr"].sum())
    assert len(plot_df) > 0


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

    tracemalloc.start()
    _ = _x_looks_log_normalized(adata.X)
    _ = _reconcile_log1p_marker(adata)
    _ = _restore_log_from_scaled_x(adata)
    _apply_de_preprocess(adata, "auto")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert sparse.issparse(adata.X)
    assert peak < 10 * 1024 * 1024
