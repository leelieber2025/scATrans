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
    compare_enrichment_map,
    compare_enrichment_scatter,
    compare_lollipop_plot,
    compare_module_plot,
    compare_module_scatter,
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


def _modular_gsea_2tp():
    """Synthetic 2-timepoint GSEA data with 3 clear functional modules."""
    terms = [
        ("GO:0001", "Interferon alpha response", 2.3, 0.0005, 1.4, 0.01),
        ("GO:0002", "Interferon gamma antiviral defense", 2.1, 0.001, 1.2, 0.02),
        ("GO:0003", "Cytokine antiviral signaling", 1.9, 0.003, 0.4, 0.30),
        ("GO:0004", "Mitotic cell cycle spindle", -1.8, 0.004, -2.4, 0.0002),
        ("GO:0005", "Mitotic sister chromatid segregation", -1.6, 0.008, -2.2, 0.0005),
        ("GO:0006", "DNA replication checkpoint", -0.5, 0.25, -2.0, 0.001),
        ("GO:0007", "Oxidative phosphorylation ATP synthesis", 0.3, 0.40, 2.1, 0.001),
        ("GO:0008", "Mitochondrial respiratory chain ATP", 0.2, 0.50, 1.9, 0.004),
        ("GO:0009", "Mitochondrial electron transport", -0.2, 0.60, 1.8, 0.007),
    ]
    gene_sets = {
        ("GO-BP", "GO:0001"): {f"IFN{i}" for i in range(1, 15)},
        ("GO-BP", "GO:0002"): {f"IFN{i}" for i in range(3, 18)},
        ("GO-BP", "GO:0003"): {f"IFN{i}" for i in range(5, 19)},
        ("GO-BP", "GO:0004"): {f"CDK{i}" for i in range(1, 15)},
        ("GO-BP", "GO:0005"): {f"CDK{i}" for i in range(3, 17)},
        ("GO-BP", "GO:0006"): {f"CDK{i}" for i in range(6, 20)},
        ("GO-BP", "GO:0007"): {f"ATP{i}" for i in range(1, 15)} | {"IFN1"},
        ("GO-BP", "GO:0008"): {f"ATP{i}" for i in range(3, 17)} | {"CDK1"},
        ("GO-BP", "GO:0009"): {f"ATP{i}" for i in range(5, 19)},
    }
    t1 = pd.DataFrame(
        {
            "Term": [x[0] for x in terms],
            "Description": [x[1] for x in terms],
            "NES": [x[2] for x in terms],
            "p.adjust": [x[3] for x in terms],
            "Gene_set_size": [len(gene_sets[("GO-BP", x[0])]) for x in terms],
            "database": ["GO-BP"] * len(terms),
        }
    )
    t2 = pd.DataFrame(
        {
            "Term": [x[0] for x in terms],
            "Description": [x[1] for x in terms],
            "NES": [x[4] for x in terms],
            "p.adjust": [x[5] for x in terms],
            "Gene_set_size": [len(gene_sets[("GO-BP", x[0])]) for x in terms],
            "database": ["GO-BP"] * len(terms),
        }
    )
    return {"Day 1": t1, "Week 1": t2}, gene_sets


def test_hybrid_kappa_combined_mcl_and_summarize_modules():
    results, gene_sets = _modular_gsea_2tp()
    comp = prepare_comparative_enrichment(
        results,
        condition_order=["Day 1", "Week 1"],
        gene_sets=gene_sets,
    )
    for sim_metric in ("combined", "kappa", "hybrid"):
        net = comp.with_network(
            similarity=sim_metric,
            min_similarity=0.2,
            cluster_method="mcl",
            module_label_by="keywords",
        )
        assert not net.module_table.empty
        assert {"module_id", "module_name", "keywords", "module_size"}.issubset(
            net.module_table.columns
        )
        assert net.module_table["module_id"].nunique() >= 2

    net_hybrid = comp.with_network(
        similarity="hybrid",
        min_similarity=0.2,
        cluster_method="mcl",
        module_label_by="keywords",
    )
    mod_df, details = net_hybrid.summarize_modules(min_module_size=2, return_details=True)
    assert len(mod_df) >= 2
    assert {"score_Day 1", "score_Week 1", "delta", "dominant_pattern", "n_terms"}.issubset(
        mod_df.columns
    )
    assert list(details["score_matrix"].columns) == ["Day 1", "Week 1"]
    assert "module_edges" in details


def test_compare_module_plots_and_collapsed_map_and_drilldown():
    results, gene_sets = _modular_gsea_2tp()
    comp = prepare_comparative_enrichment(
        results,
        condition_order=["Day 1", "Week 1"],
        gene_sets=gene_sets,
        build_network=True,
        similarity="hybrid",
        min_similarity=0.2,
        cluster_method="mcl",
        module_label_by="keywords",
    )

    # 1. Module paired dumbbell + composition panel (2 timepoints)
    fig1, axes1, d1 = compare_module_plot(
        comp,
        min_module_size=2,
        show_iqr=True,
        show_composition=True,
        show=False,
        return_data=True,
    )
    assert isinstance(fig1, plt.Figure)
    assert isinstance(axes1, tuple) and len(axes1) == 2
    assert len(d1["displayed_modules"]) >= 2
    plt.close(fig1)

    # 2. Module 2D quadrant scatter (pattern & delta)
    fig2, ax2, d2 = compare_module_scatter(
        comp,
        min_module_size=2,
        color_by="pattern",
        repel_labels=False,
        show=False,
        return_data=True,
    )
    assert isinstance(fig2, plt.Figure)
    assert len(d2["displayed_modules"]) >= 2
    plt.close(fig2)

    fig2b, _ = compare_module_scatter(
        comp,
        min_module_size=2,
        color_by="delta",
        repel_labels=False,
        show=False,
    )
    plt.close(fig2b)

    # 3. Module-balanced enrichment map (level="module", equal & proportional sector_size)
    fig3, ax3, d3 = compare_enrichment_map(
        comp,
        level="module",
        min_cluster_size=2,
        label_repel=False,
        show=False,
        return_data=True,
    )
    assert isinstance(fig3, plt.Figure)
    assert len(d3["modules"]) >= 2
    assert "sectors" in d3
    assert len(d3["displayed_terms"]) >= len(d3["modules"])
    eq_spans = d3["sectors"]["theta2"] - d3["sectors"]["theta1"]
    assert np.allclose(eq_spans, 180.0)
    # Default show_module_id=False hides M1:/M2: prefix
    assert all(not t.get_text().startswith("M") or ": " not in t.get_text() for t in ax3.texts)
    plt.close(fig3)

    # Custom max_terms_per_module caps oversized modules while preserving all modules
    fig3_cap, _, d3_cap = compare_enrichment_map(
        comp,
        level="module",
        max_terms_per_module=2,
        min_cluster_size=2,
        label_repel=False,
        show=False,
        return_data=True,
    )
    assert len(d3_cap["modules"]) == len(d3["modules"])
    assert (d3_cap["modules"]["n_terms_shown"] <= 2).all()
    plt.close(fig3_cap)

    fig3_id, ax3_id = compare_enrichment_map(
        comp,
        level="module",
        show_module_id=True,
        min_cluster_size=2,
        label_repel=False,
        show=False,
    )
    assert any(t.get_text().startswith("M") and ": " in t.get_text() for t in ax3_id.texts)
    plt.close(fig3_id)

    fig3p, ax3p, d3p = compare_enrichment_map(
        comp,
        level="module",
        sector_size="proportional",
        min_cluster_size=2,
        label_repel=False,
        show=False,
        return_data=True,
    )
    assert isinstance(fig3p, plt.Figure)
    sec_p = d3p["sectors"]
    for (_, _tid), grp in sec_p.groupby(["database", "term_id"]):
        spans = grp["theta2"] - grp["theta1"]
        assert float(spans.sum()) == pytest.approx(360.0)
    # At least one pathway in _modular_gsea_2tp has asymmetric Day 1 vs Week 1 NES
    assert not np.allclose(sec_p["theta2"] - sec_p["theta1"], 180.0)
    plt.close(fig3p)

    # 4. Drill-down & group_by="module"
    first_mod = comp.module_table["module_id"].iloc[0]
    fig4, _, d4 = compare_lollipop_plot(
        comp,
        module=first_mod,
        show=False,
        return_data=True,
    )
    assert len(d4) >= 1
    plt.close(fig4)

    fig5, _, d5 = temporal_enrichment_heatmap(
        comp,
        group_by="module",
        show=False,
        return_data=True,
    )
    assert "module" in d5["row_metadata"].columns
    plt.close(fig5)

    # 5. Public exports exist on scat.pl
    assert hasattr(scat.pl, "compare_module_plot")
    assert hasattr(scat.pl, "compare_module_scatter")


def test_merge_modules_custom_themes_and_plotting():
    results, gene_sets = _modular_gsea_2tp()
    comp = prepare_comparative_enrichment(
        results,
        condition_order=["Day 1", "Week 1"],
        gene_sets=gene_sets,
        build_network=True,
        similarity="hybrid",
        min_similarity=0.2,
        cluster_method="mcl",
        module_label_by="keywords",
    )
    orig_ids = list(dict.fromkeys(comp.module_table["module_id"]))
    assert len(orig_ids) >= 2

    merged = comp.merge_modules(
        {"Core Macro Theme": orig_ids[:2]},
        keep_unlisted=True,
    )
    # Original object is untouched
    assert len(set(comp.module_table["module_id"])) == len(orig_ids)
    assert len(set(merged.module_table["module_id"])) == len(orig_ids) - 1
    assert "Core Macro Theme" in set(merged.module_table["module_name"])

    # Summarize and plot merged macro modules directly
    summary = merged.summarize_modules(min_module_size=1)
    assert "Core Macro Theme" in set(summary["module_name"])

    fig, _, _ = compare_enrichment_map(
        merged,
        level="module",
        min_cluster_size=1,
        label_repel=False,
        show=False,
        return_data=True,
    )
    plt.close(fig)

    # Drill-down by custom theme name works seamlessly
    fig_d, _, d_df = compare_lollipop_plot(
        merged,
        module="Core Macro Theme",
        show=False,
        return_data=True,
    )
    assert len(d_df) >= 2
    plt.close(fig_d)

    # Error guards: duplicate assignment and unknown module
    with pytest.raises(ValueError, match="cannot be assigned to both"):
        comp.merge_modules({"A": [orig_ids[0]], "B": [orig_ids[0]]})
    with pytest.raises(ValueError, match="Unknown module"):
        comp.merge_modules({"A": ["M999"]})


def test_module_balanced_fdr_nes_selection_and_similarity_layout():
    # 3 disconnected modules:
    # - Big module A (12 terms, genes G0..G19)
    # - Small module B (2 terms, shares 3 genes with A so weak similarity < min_similarity)
    # - Small module C (2 terms, completely orthogonal genes Z0..Z19)
    gene_sets = {}
    rows_t1, rows_t2 = [], []
    base_a = [f"G{i}" for i in range(20)]
    for i in range(12):
        tid = f"A{i}"
        gene_sets[("GO", tid)] = set(base_a[:15] + [f"GA_{i}_{j}" for j in range(2)])
        # Make A10 have very strong combined |NES| * -log10(FDR), and A11 weak
        if i == 10:
            nes1, fdr1 = 3.2, 1e-8
        elif i == 11:
            nes1, fdr1 = 0.6, 0.04
        else:
            nes1, fdr1 = 1.4 + 0.05 * i, 1e-3
        rows_t1.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Alpha pathway {i}",
                "NES": nes1,
                "p.adjust": fdr1,
                "TermSize": 17,
            }
        )
        rows_t2.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Alpha pathway {i}",
                "NES": nes1 * 0.9,
                "p.adjust": fdr1,
                "TermSize": 17,
            }
        )

    # Module B shares 3 genes (G0, G1, G2) with A, but below min_similarity=0.45
    base_b = ["G0", "G1", "G2"] + [f"B{i}" for i in range(14)]
    for i in range(2):
        tid = f"B{i}"
        gene_sets[("GO", tid)] = set(base_b[:15] + [f"GB_{i}"])
        rows_t1.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Beta pathway {i}",
                "NES": 2.0,
                "p.adjust": 1e-4,
                "TermSize": 16,
            }
        )
        rows_t2.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Beta pathway {i}",
                "NES": 1.8,
                "p.adjust": 1e-4,
                "TermSize": 16,
            }
        )

    # Module C is completely orthogonal
    base_c = [f"Z{i}" for i in range(16)]
    for i in range(2):
        tid = f"C{i}"
        gene_sets[("GO", tid)] = set(base_c[:15] + [f"GC_{i}"])
        rows_t1.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Gamma pathway {i}",
                "NES": -2.1,
                "p.adjust": 1e-4,
                "TermSize": 16,
            }
        )
        rows_t2.append(
            {
                "database": "GO",
                "Term": tid,
                "Description": f"Gamma pathway {i}",
                "NES": -1.9,
                "p.adjust": 1e-4,
                "TermSize": 16,
            }
        )

    comp = prepare_comparative_enrichment(
        {"T1": pd.DataFrame(rows_t1), "T2": pd.DataFrame(rows_t2)},
        condition_order=["T1", "T2"],
        gene_sets=gene_sets,
        build_network=True,
        similarity="jaccard",
        min_similarity=0.45,
        cluster_method="mcl",
    )

    # 1. Similarity-driven layout: centroid(A) should be closer to centroid(B) than to centroid(C)
    pos = comp.node_positions
    cent_a = pos.loc[[("GO", f"A{i}") for i in range(12)]].mean(axis=0).to_numpy()
    cent_b = pos.loc[[("GO", f"B{i}") for i in range(2)]].mean(axis=0).to_numpy()
    cent_c = pos.loc[[("GO", f"C{i}") for i in range(2)]].mean(axis=0).to_numpy()
    assert float(np.linalg.norm(cent_a - cent_b)) < float(np.linalg.norm(cent_a - cent_c))

    # 2. level="module" with default max_terms_per_module=10 caps A to 10 while keeping all of B & C
    fig, _, data = compare_enrichment_map(
        comp,
        level="module",
        color_by="condition",
        condition_colors={"T1": "#3C5488", "T2": "#E64B35"},
        sector_size="proportional",
        label_repel=False,
        show=False,
        return_data=True,
    )
    displayed = set(data["displayed_terms"])
    # Small modules B and C are completely preserved
    assert ("GO", "B0") in displayed and ("GO", "B1") in displayed
    assert ("GO", "C0") in displayed and ("GO", "C1") in displayed
    # Oversized module A is capped at 10; strong A10 is kept, weakest A11 is dropped
    a_shown = [k for k in displayed if k[1].startswith("A")]
    assert len(a_shown) == 10
    assert ("GO", "A10") in displayed
    assert ("GO", "A11") not in displayed
    # Distinct condition colors produce different RGBs for T1 vs T2 sectors
    sec_a10 = data["sectors"].query("term_id == 'A10'").set_index("condition")
    assert sec_a10.loc["T1", "color"] != sec_a10.loc["T2", "color"]
    plt.close(fig)

    # 3. Tunable spacing, border width, and min_terms_per_module parameters
    fig_wide, _, data_wide = compare_enrichment_map(
        comp,
        level="module",
        max_terms_per_module=10,
        min_terms_per_module=2,
        module_spacing=2.0,
        node_spacing=1.7,
        node_border_width=0.4,
        label_repel=False,
        show=False,
        return_data=True,
    )
    span_default = float(
        np.ptp(data["nodes"].loc[data["displayed_terms"], ["x", "y"]].to_numpy(), axis=0).max()
    )
    span_wide = float(
        np.ptp(
            data_wide["nodes"].loc[data_wide["displayed_terms"], ["x", "y"]].to_numpy(), axis=0
        ).max()
    )
    assert span_wide >= span_default
    plt.close(fig_wide)


def test_go_consensus_lca_module_naming():
    from scatrans.enrich._go_dag import consensus_go_lca

    # Cytokine production child terms should resolve to a cytokine-related GO ancestor
    lca = consensus_go_lca(
        [
            "GO:0032755",  # positive regulation of interleukin-6 production
            "GO:0032731",  # positive regulation of interleukin-1 beta production
            "GO:0032760",  # positive regulation of tumor necrosis factor production
            "GO:0001819",  # positive regulation of cytokine production
        ]
    )
    assert lca is not None
    go_id, label, cov, depth = lca
    assert go_id.startswith("GO:")
    assert "cytokine" in label.lower()
    assert cov >= 0.70
    assert depth >= 2

    # Single term or unknown IDs return None gracefully
    assert consensus_go_lca(["GO:0032755"]) is None
    assert consensus_go_lca(["mmu04060", "mmu04668"]) is None


def test_compare_enrichment_map_top_n_on_prepared_comparison():
    results, gene_sets = _modular_gsea_2tp()
    comp = prepare_comparative_enrichment(
        results,
        condition_order=["Day 1", "Week 1"],
        gene_sets=gene_sets,
        build_network=True,
        similarity="hybrid",
        min_similarity=0.2,
        cluster_method="mcl",
    )
    total_terms = len(comp.nes_matrix)
    assert total_terms >= 6

    # Works on already-prepared EnrichmentComparison for both level="term" and level="module"
    fig_t, _, d_t = compare_enrichment_map(
        comp, level="term", top_n=4, label_repel=False, show=False, return_data=True
    )
    assert len(d_t["displayed_terms"]) == 4
    plt.close(fig_t)

    fig_m, _, d_m = compare_enrichment_map(
        comp, level="module", top_n=5, label_repel=False, show=False, return_data=True
    )
    assert len(d_m["displayed_terms"]) == 5
    plt.close(fig_m)

    with pytest.raises(ValueError, match="top_n"):
        compare_enrichment_map(comp, top_n=0, show=False)
