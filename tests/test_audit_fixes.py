"""Regression tests for core analysis, enrichment, and Science-style plotting audit fixes."""

from __future__ import annotations

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scatrans as scat
from scatrans._utils import _pseudobulk_with_layers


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
