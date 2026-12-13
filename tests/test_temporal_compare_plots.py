"""Tests for compare_lollipop_plot, compare_enrichment_scatter, and temporal_enrichment_heatmap."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scatrans as scat
from scatrans.enrich.temporal import prepare_comparative_enrichment
from scatrans.pl import (
    compare_enrichment_scatter,
    compare_lollipop_plot,
    temporal_enrichment_heatmap,
)


def _gsea_results_2tp():
    t1 = pd.DataFrame(
        {
            "Term": [
                "Interferon Alpha Response",
                "TNF-alpha Signaling",
                "Oxidative Phosphorylation",
                "Cell Cycle",
                "Glycolysis",
                "Apoptosis",
            ],
            "NES": [2.1, 1.8, -1.9, -1.5, 0.8, 0.3],
            "p.adjust": [0.0005, 0.008, 0.002, 0.03, 0.12, 0.45],
            "Gene_set_size": [90, 120, 180, 150, 110, 80],
            "database": ["Hallmark"] * 6,
        }
    )
    t2 = pd.DataFrame(
        {
            "Term": [
                "Interferon Alpha Response",
                "TNF-alpha Signaling",
                "Oxidative Phosphorylation",
                "Cell Cycle",
                "Glycolysis",
                "Apoptosis",
            ],
            "NES": [2.4, -1.6, -2.1, 1.7, 2.0, 0.2],
            "p.adjust": [0.0001, 0.015, 0.0008, 0.009, 0.003, 0.60],
            "Gene_set_size": [90, 120, 180, 150, 110, 80],
            "database": ["Hallmark"] * 6,
        }
    )
    return {"0h": t1, "24h": t2}


def _gsea_results_3tp():
    base = _gsea_results_2tp()
    t_mid = pd.DataFrame(
        {
            "Term": [
                "Interferon Alpha Response",
                "TNF-alpha Signaling",
                "Oxidative Phosphorylation",
                "Cell Cycle",
                "Glycolysis",
            ],
            "NES": [2.25, 0.5, -2.0, 0.4, 1.4],
            "p.adjust": [0.0003, 0.25, 0.001, 0.30, 0.02],
            "Gene_set_size": [90, 120, 180, 150, 110],
            "database": ["Hallmark"] * 5,
        }
    )
    return {"0h": base["0h"], "6h": t_mid, "24h": base["24h"]}


def _ora_results_2tp():
    t1 = pd.DataFrame(
        {
            "Term": ["GO:0001 Immune Response", "GO:0002 Cell Adhesion", "GO:0003 Metabolism"],
            "p.adjust": [1e-5, 0.02, 0.20],
            "Gene_set_size": [80, 120, 60],
            "database": ["GO_BP"] * 3,
        }
    )
    t2 = pd.DataFrame(
        {
            "Term": ["GO:0001 Immune Response", "GO:0002 Cell Adhesion", "GO:0003 Metabolism"],
            "p.adjust": [1e-2, 1e-6, 0.005],
            "Gene_set_size": [80, 120, 60],
            "database": ["GO_BP"] * 3,
        }
    )
    return {"T1": t1, "T2": t2}


def test_exports_present_in_pl():
    for name in (
        "compare_lollipop_plot",
        "compare_enrichment_scatter",
        "temporal_enrichment_heatmap",
    ):
        assert name in scat.pl.__all__
        assert callable(getattr(scat.pl, name))


def test_compare_lollipop_dumbbell_and_delta_2tp():
    res = _gsea_results_2tp()
    fig, ax, data = compare_lollipop_plot(
        res,
        condition_order=["0h", "24h"],
        style="auto",
        show_delta=True,
        show=False,
        return_data=True,
    )
    assert isinstance(fig, plt.Figure)
    assert len(data) == 5  # Apoptosis is NS in both
    assert "delta" in data.columns
    # Sorted by abs_delta descending by default
    assert data["abs_delta"].is_monotonic_decreasing
    plt.close(fig)

    fig2, ax2, data2 = compare_lollipop_plot(
        res,
        condition_order=["0h", "24h"],
        style="delta",
        show_delta=True,
        show=False,
        return_data=True,
    )
    assert len(data2) == 5
    plt.close(fig2)

    fig3, _ = compare_lollipop_plot(
        res,
        condition_order=["0h", "24h"],
        style="dodged",
        show=False,
    )
    plt.close(fig3)


def test_compare_lollipop_terms_selection_preserves_order_and_ns():
    comp = prepare_comparative_enrichment(_gsea_results_2tp(), condition_order=["0h", "24h"])
    wanted = ["Apoptosis", "Glycolysis", "Interferon Alpha Response"]
    fig, ax, data = compare_lollipop_plot(
        comp,
        terms=wanted,
        show=False,
        return_data=True,
    )
    assert list(data["term_name"]) == wanted
    # y-tick labels top-to-bottom should match wanted order
    ytick_labels = [t.get_text() for t in ax.get_yticklabels()]
    assert ytick_labels == wanted
    plt.close(fig)


def test_compare_lollipop_3tp_auto_dodged_and_pair_slice():
    res3 = _gsea_results_3tp()
    fig, _, data = compare_lollipop_plot(
        res3,
        condition_order=["0h", "6h", "24h"],
        style="auto",
        show=False,
        return_data=True,
    )
    assert "metric::6h" in data.columns
    plt.close(fig)

    # Slicing 2 timepoints from 3-tp object works with dumbbell
    comp3 = prepare_comparative_enrichment(res3, condition_order=["0h", "6h", "24h"])
    fig2, _, data2 = compare_lollipop_plot(
        comp3,
        conditions=("0h", "24h"),
        style="dumbbell",
        show=False,
        return_data=True,
    )
    assert "metric::0h" in data2.columns and "metric::24h" in data2.columns
    assert "metric::6h" not in data2.columns
    plt.close(fig2)

    # Dumbbell with 3 conditions raises clear error
    with pytest.raises(ValueError, match="requires exactly 2 conditions"):
        compare_lollipop_plot(comp3, style="dumbbell", show=False)


def test_compare_lollipop_ora_support():
    res_ora = _ora_results_2tp()
    fig, ax, data = compare_lollipop_plot(
        res_ora,
        condition_order=["T1", "T2"],
        show=False,
        return_data=True,
    )
    assert "-log10" in ax.get_xlabel()
    assert len(data) == 3
    plt.close(fig)

    with pytest.raises(ValueError, match="requires GSEA"):
        compare_lollipop_plot(res_ora, condition_order=["T1", "T2"], metric="nes", show=False)


def test_compare_enrichment_scatter_modes_and_highlight():
    comp = prepare_comparative_enrichment(
        _gsea_results_2tp(), condition_order=["0h", "24h"], include_nonsignificant=True
    )
    for color_by in ("pattern", "delta", "database"):
        fig, ax, data = compare_enrichment_scatter(
            comp,
            color_by=color_by,
            terms=["TNF-alpha Signaling", "Glycolysis"],
            top_n_labels=3,
            repel_labels=False,
            show=False,
            return_data=True,
        )
        assert isinstance(fig, plt.Figure)
        assert int(data["is_highlighted"].sum()) == 2
        assert np.all(np.isfinite(data["x"])) and np.all(np.isfinite(data["y"]))
        plt.close(fig)


def test_compare_enrichment_scatter_3tp_slice_and_ora():
    comp3 = prepare_comparative_enrichment(_gsea_results_3tp(), condition_order=["0h", "6h", "24h"])
    with pytest.raises(ValueError, match="requires 2 conditions"):
        compare_enrichment_scatter(comp3, show=False)

    fig, _, data = compare_enrichment_scatter(
        comp3,
        conditions=("0h", "24h"),
        repel_labels=False,
        show=False,
        return_data=True,
    )
    assert len(data) >= 4
    plt.close(fig)

    fig_ora, ax_ora = compare_enrichment_scatter(
        _ora_results_2tp(),
        condition_order=["T1", "T2"],
        repel_labels=False,
        show=False,
    )
    assert "-log10" in ax_ora.get_xlabel()
    plt.close(fig_ora)


def test_temporal_enrichment_heatmap_2tp_and_3tp():
    comp3 = prepare_comparative_enrichment(_gsea_results_3tp(), condition_order=["0h", "6h", "24h"])
    fig, ax, out = temporal_enrichment_heatmap(
        comp3,
        group_by="pattern",
        show_significance=True,
        show_values=True,
        show=False,
        return_data=True,
    )
    assert isinstance(fig, plt.Figure)
    assert list(out["metric_matrix"].columns) == ["0h", "6h", "24h"]
    # Apoptosis is absent in 6h -> NaN handled gracefully
    plt.close(fig)

    # Explicit terms preserve input order with group_by="auto"
    wanted = ["Glycolysis", "Interferon Alpha Response", "Cell Cycle"]
    fig2, ax2, out2 = temporal_enrichment_heatmap(
        comp3,
        terms=wanted,
        show=False,
        return_data=True,
    )
    assert list(out2["row_metadata"]["term_name"]) == wanted
    assert [t.get_text() for t in ax2.get_yticklabels()] == wanted
    plt.close(fig2)

    # ORA heatmap
    fig3, _ = temporal_enrichment_heatmap(
        _ora_results_2tp(),
        condition_order=["T1", "T2"],
        group_by="database",
        show=False,
    )
    plt.close(fig3)
