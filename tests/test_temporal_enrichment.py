"""Hand-checkable comparative enrichment and vector plotting regressions."""

from copy import deepcopy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scatrans as scat


@pytest.fixture
def temporal_data():
    # Every two-timepoint pattern, plus a missing observation and mixed IDs.
    nes1 = [2, -2, 2, -2, 0.2, -0.2, 2, -2, 0.2, 2]
    nes2 = [3, -3, 0.2, -0.2, 2, -2, -2, 2, -0.2, 1]
    fdr1 = [0.01, 0.01, 0.01, 0.01, 0.5, 0.5, 0.01, 0.01, 0.5, 0.01]
    fdr2 = [0.01, 0.01, 0.5, 0.5, 0.01, 0.01, 0.01, 0.01, 0.5, 0.01]
    results = {}
    for day, nes, fdr in [("Day 1", nes1, fdr1), ("Week 1", nes2, fdr2)]:
        df = pd.DataFrame(
            {
                "Term": [f"T{i}" for i in range(10)],
                "Description": [f"Pathway {i}" for i in range(10)],
                "database": ["GO-BP"] * 5 + ["KEGG"] * 5,
                "NES": nes,
                "p.adjust": fdr,
                "TermSize": [3] * 10,
                "leading_edge": ["a;b"] * 10,
            }
        )
        if day == "Week 1":
            df = df.iloc[:-1].copy()
        results[day] = df
    genes = {
        (row.database, row.Term): {"a", "b", str(i)}
        if i < 9
        else {"isolated1", "isolated2", "isolated3"}
        for i, row in enumerate(results["Day 1"].itertuples())
    }
    return results, genes


def test_classification_and_selection(temporal_data):
    results, genes = temporal_data
    original = deepcopy(results)
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes, include_nonsignificant=True)
    assert len(c.transition_table) == 10
    assert set(c.transition_table.pattern) == {
        "Persistent positive",
        "Persistent negative",
        "Early positive",
        "Early negative",
        "Late positive",
        "Late negative",
        "Positive-to-negative reversal",
        "Negative-to-positive reversal",
        "Non-significant",
        "Incomplete observation",
    }
    assert c.status_matrix.loc[("KEGG", "T9"), "Week 1"] == "Missing"
    assert c.status_matrix.loc[("GO-BP", "T2"), "Week 1"] == "Not significant"
    assert (
        c.term_table.query("term_id == 'T9' and condition == 'Week 1'").missing_reason.iloc[0]
        == "not_returned"
    )
    for key in results:
        pd.testing.assert_frame_equal(results[key], original[key])
    selected = scat.prepare_comparative_enrichment(results, top_n={"GO": 2})
    assert selected.nes_matrix.shape == (6, 2)  # 2 GO + 4 significant KEGG
    assert len(selected.full_table) == 20
    assert len(scat.prepare_comparative_enrichment(results, top_n=3).nes_matrix) == 3


def test_identity_not_description(temporal_data):
    results, _ = temporal_data
    for df in results.values():
        df["Description"] = "same name"
    assert len(scat.prepare_comparative_enrichment(results).nes_matrix) == 9
    results["Day 1"] = pd.concat([results["Day 1"], results["Day 1"].iloc[:1]])
    with pytest.raises(ValueError, match="Duplicate"):
        scat.prepare_comparative_enrichment(results)


def test_network_exact_similarity_reproducible(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes)
    a = c.with_network(cluster_method=None)
    b = c.with_network(cluster_method=None)
    assert a.similarity_matrix.loc[("GO-BP", "T0"), ("GO-BP", "T1")] == 0.5
    assert a.similarity_matrix.loc[("GO-BP", "T0"), ("KEGG", "T9")] == 0
    pd.testing.assert_frame_equal(a.node_positions, b.node_positions)
    pd.testing.assert_frame_equal(a.module_table, b.module_table)
    assert c.node_positions.empty
    overlap = c.with_network(similarity="overlap", cluster_method=None)
    assert overlap.similarity_matrix.iloc[0, 1] == pytest.approx(2 / 3)
    assert not (a.edge_table.source == ("KEGG", "T9")).any()


@pytest.mark.parametrize("method", ["louvain", "leiden"])
def test_community_reproducible(temporal_data, method):
    pytest.importorskip("igraph")
    if method == "leiden":
        pytest.importorskip("leidenalg")
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes)
    a = c.with_network(cluster_method=method, seed=11)
    b = c.with_network(cluster_method=method, seed=11)
    pd.testing.assert_frame_equal(a.module_table, b.module_table)
    assert len(a.module_table.module_id.unique()) == 2


def test_no_silent_gene_fallback(temporal_data):
    results, _ = temporal_data
    c = scat.prepare_comparative_enrichment(results)
    with pytest.raises(ValueError, match="Full annotated"):
        c.with_network(cluster_method=None)
    assert not c.with_network(gene_set_mode="leading_edge", cluster_method=None).edge_table.empty


@pytest.mark.parametrize(
    "kwargs",
    [{"top_n": -1}, {"condition_order": ["Day 1"]}, {"fdr_cutoff": 1.2}, {"rank_by": "NES"}],
)
def test_invalid_options(temporal_data, kwargs):
    with pytest.raises(ValueError):
        scat.prepare_comparative_enrichment(temporal_data[0], **kwargs)


@pytest.mark.parametrize("nes,fdr", [(np.inf, 0.01), (2, -1), (0, 0.01)])
def test_invalid_statistics(temporal_data, nes, fdr):
    results, _ = temporal_data
    results["Day 1"].loc[0, ["NES", "p.adjust"]] = [nes, fdr]
    with pytest.raises(ValueError):
        scat.prepare_comparative_enrichment(results)


@pytest.mark.plot
def test_sector_mapping_and_shared_scale(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes)
    before = deepcopy(c)
    fig, _, data = scat.pl.compare_enrichment_map(
        c, cluster_method="none", show=False, return_data=True, label_repel=False
    )
    sectors = data["sectors"]
    assert set(sectors.query("condition == 'Day 1'").theta1) == {90}
    assert set(sectors.query("condition == 'Week 1'").theta1) == {-90}
    assert data["color_limits"] == (-3.0, 3.0)
    assert sectors.query("status == 'Missing'").color.iloc[0] == (1.0, 1.0, 1.0, 1.0)
    assert sectors.query("status == 'Not significant'").color.iloc[0] != (1.0, 1.0, 1.0, 1.0)
    assert sectors.query("status == 'Not significant'").NES.notna().all()
    pd.testing.assert_frame_equal(c.term_table, before.term_table)
    assert c.node_positions.empty
    plt.close(fig)
    fig, axes, facets = scat.pl.compare_enrichment_map(
        data["comparison"], node_style="facet", show=False, return_data=True, label_repel=False
    )
    assert len(axes) == 2
    np.testing.assert_allclose(data["nodes"][["x", "y"]], facets["nodes"][["x", "y"]])
    plt.close(fig)


@pytest.mark.plot
@pytest.mark.parametrize("conditions", [2, 3, 4])
def test_flow_conservation_identity_and_modules(temporal_data, conditions):
    results, genes = temporal_data
    for i in range(2, conditions):
        results[f"Time {i}"] = results["Day 1"].copy()
    c = scat.prepare_comparative_enrichment(
        results, gene_sets=genes, include_nonsignificant=True
    ).with_network(cluster_method=None)
    fig, _, data = scat.pl.enrich_sankey_plot(c, show=False, return_data=True)
    assert data["n_pathways"] == 10
    assert all(data["nodes"].groupby("condition")["count"].sum() == 10)
    assert all(data["links"].groupby("source_condition")["count"].sum() == 10)
    assert sum(data["cohorts"]["count"]) == 10
    identities = [key for cohort in data["cohorts"].members for key in cohort]
    assert len(identities) == len(set(identities)) == 10
    for row in data["nodes"].itertuples():
        incoming = (
            data["links"]
            .query("target_condition == @row.condition and target_status == @row.status")["count"]
            .sum()
        )
        outgoing = (
            data["links"]
            .query("source_condition == @row.condition and source_status == @row.status")["count"]
            .sum()
        )
        if row.condition != c.condition_order[0]:
            assert incoming == row.count
        if row.condition != c.condition_order[-1]:
            assert outgoing == row.count
    pd.testing.assert_frame_equal(c.module_table, data["comparison"].module_table)
    plt.close(fig)
    fig, _, data = scat.pl.enrich_sankey_plot(c, show_missing=False, show=False, return_data=True)
    assert data["excluded_missing"] == 1 and data["n_pathways"] == 9
    plt.close(fig)


@pytest.mark.plot
@pytest.mark.parametrize("n", [0, 1])
def test_empty_singleton_and_exports(temporal_data, n, tmp_path):
    results, genes = temporal_data
    results = {key: df.iloc[:n] for key, df in results.items()}
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes)
    for plot in [scat.pl.compare_enrichment_map, scat.pl.enrich_sankey_plot]:
        fig, ax = plot(c, show=False)
        for ext in ["pdf", "svg", "png"]:
            destination = tmp_path / f"{plot.__name__}.{ext}"
            fig.savefig(destination)
            assert destination.stat().st_size > 100
        plt.close(fig)


@pytest.mark.plot
def test_conflicting_prepared_options(temporal_data):
    c = scat.prepare_comparative_enrichment(temporal_data[0])
    with pytest.raises(ValueError, match="conflicts"):
        scat.pl.enrich_sankey_plot(c, fdr_cutoff=0.1, show=False)
    with pytest.raises(ValueError, match="conflicts"):
        scat.pl.enrich_sankey_plot(c, include_nonsignificant=True, show=False)
    with pytest.raises(NotImplementedError):
        scat.pl.enrich_sankey_plot(c, mode="module", show=False)


@pytest.mark.parametrize("pseudo", [False, True])
def test_temporal_wrapper_reuses_existing_pipeline(monkeypatch, pseudo):
    import importlib
    from types import SimpleNamespace

    import anndata as ad
    from scipy import sparse

    temporal = importlib.import_module("scatrans.enrich.temporal")
    de_module = importlib.import_module("scatrans.tl.compare")
    gsea_module = importlib.import_module("scatrans.enrich.gsea")
    obs = pd.DataFrame(
        [
            {"time": time, "group": group, "donor": f"{time}_{group}_{rep}"}
            for time in ["d1", "w1"]
            for group in ["T", "C"]
            for rep in range(3)
            for _ in range(4)
        ]
    )
    obs.index = obs.index.astype(str)
    adata = ad.AnnData(sparse.csr_matrix(np.ones((len(obs), 3), dtype=int)), obs=obs)
    before = adata.obs.copy(deep=True)
    calls = []
    full = pd.DataFrame(
        {"logFC": [2.0, -2.0, 0.1], "p_adj": [0.01, 0.01, 0.9]}, index=["A", "B", "C"]
    )

    def fake_de(work, **kwargs):
        assert kwargs["de_kwargs"]["use_pseudobulk"]
        sample = kwargs["de_kwargs"]["sample_col"]
        calls.append(sample)
        if pseudo:
            assert work.obs.groupby(sample, observed=True).time.nunique().max() == 1
            assert work.obs.groupby(sample, observed=True).group.nunique().max() == 1
        else:
            assert sample == "donor"
        return SimpleNamespace(results={"d1": full, "w1": full})

    def fake_gsea(de, **kwargs):
        assert de is full and len(de) == 3  # not just significant genes
        assert kwargs["score_column"] == "logFC"
        result = pd.DataFrame({"Term": ["T1"], "NES": [2.0], "p.adjust": [0.01]})
        result.attrs["organism"] = "human"
        return result

    monkeypatch.setattr(de_module, "compare_de_across_groups", fake_de)
    monkeypatch.setattr(gsea_module, "run_gsea", fake_gsea)
    kwargs = {
        "time_col": "time",
        "groupby": "group",
        "target_group": "T",
        "reference_group": "C",
        "sample_col": None if pseudo else "donor",
        "organism": "human",
        "gene_sets": {"GO": {"T1": ["A", "B"]}},
    }
    if pseudo:
        with pytest.warns(UserWarning, match="pseudo-replicates"):
            result = temporal.run_temporal_enrichment(adata, **kwargs)
    else:
        result = temporal.run_temporal_enrichment(adata, **kwargs)
    assert calls
    assert result.metadata["replicate_type"] == ("pseudo" if pseudo else "biological")
    assert result.comparison.gene_sets[("GO", "T1")] == {"A", "B"}
    pd.testing.assert_frame_equal(adata.obs, before)
    if not pseudo:
        adata.obs["donor"] = adata.obs.time + adata.obs.group
        with pytest.raises(ValueError, match="Insufficient independent"):
            temporal.run_temporal_enrichment(adata, **kwargs)


@pytest.mark.plot
def test_three_sector_order_and_unmasked_nes(temporal_data):
    results, genes = temporal_data
    results["Week 2"] = results["Day 1"].copy()
    fig, _, data = scat.pl.compare_enrichment_map(
        results,
        gene_sets=genes,
        condition_order=["Week 2", "Day 1", "Week 1"],
        cluster_method="none",
        mask_nonsignificant=False,
        label_repel=False,
        show=False,
        return_data=True,
    )
    sectors = data["sectors"]
    assert set(sectors.query("condition == 'Week 2'").theta2) == {90}
    assert set(sectors.query("condition == 'Day 1'").theta2) == {-30}
    assert set(sectors.query("condition == 'Week 1'").theta2) == {-150}
    assert np.all(sectors.theta2 - sectors.theta1 == 120)
    from matplotlib.colors import Normalize

    norm = Normalize(*data["color_limits"])
    for row in sectors.query("status != 'Missing'").itertuples():
        np.testing.assert_allclose(row.color, plt.get_cmap("RdBu_r")(norm(row.NES)))
    plt.close(fig)


def test_top_n_keeps_late_terms_and_does_not_recompute_fdr(temporal_data):
    results, _ = temporal_data
    results["Week 1"].loc[4, "p.adjust"] = 1e-9
    c = scat.prepare_comparative_enrichment(results, top_n=1)
    assert list(c.nes_matrix.index) == [("GO-BP", "T4")]
    assert c.fdr_matrix.iloc[0].tolist() == [0.5, 1e-9]
    assert c.status_matrix.iloc[0].tolist() == ["Not significant", "Positive"]


def test_mixed_species_and_missing_provenance(temporal_data):
    results, _ = temporal_data
    results["Day 1"].attrs["organism"] = "human"
    results["Week 1"].attrs["organism"] = "mouse"
    with pytest.raises(ValueError, match="Mixed organisms"):
        scat.prepare_comparative_enrichment(results)
    for key, df in results.items():
        results[key] = df.drop(columns="database")
        results[key].attrs.clear()
    with pytest.raises(ValueError, match="provenance"):
        scat.prepare_comparative_enrichment(results)


def test_species_prefixed_go_caps_and_nullable_statistics(temporal_data):
    results, genes = temporal_data
    for df in results.values():
        df["database"] = df.database.replace({"GO-BP": "Hs_GO_Biological_Process_2026"})
    results["Day 1"]["NES"] = results["Day 1"].NES.astype("Float64")
    results["Day 1"].loc[0, "NES"] = pd.NA
    c = scat.prepare_comparative_enrichment(results, top_n={"GO": 1})
    assert (
        c.nes_matrix.index.get_level_values("database")
        .tolist()
        .count("Hs_GO_Biological_Process_2026")
        == 1
    )
    assert (
        c.full_table.query("term_id == 'T0' and condition == 'Day 1'").status.iloc[0] == "Missing"
    )


@pytest.mark.plot
def test_zero_selection_and_supplied_axes(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes, top_n=0)
    assert len(c.full_table) == 20 and c.term_table.empty
    for plot in [scat.pl.compare_enrichment_map, scat.pl.enrich_sankey_plot]:
        figure, axis = plt.subplots()
        fig, ax = plot(c, ax=axis, context="paper", show=False)
        assert fig is figure and ax is axis
        plt.close(fig)


@pytest.mark.plot
def test_leading_edge_node_size_when_first_observation_missing(temporal_data):
    results, _ = temporal_data
    results["Day 1"] = results["Day 1"].query("Term != 'T4'").copy()
    comparison = scat.prepare_comparative_enrichment(results)
    fig, _, data = scat.pl.compare_enrichment_map(
        comparison,
        gene_set_mode="leading_edge",
        cluster_method="none",
        label_mode="none",
        show=False,
        return_data=True,
    )
    assert data["nodes"].loc[("GO-BP", "T4"), "gene_set_size"] == 3
    assert comparison.status_matrix.loc[("GO-BP", "T4"), "Day 1"] == "Missing"
    plt.close(fig)


@pytest.mark.plot
def test_supplied_axes_do_not_show_or_pollute_figure(temporal_data, monkeypatch):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="none"
    )
    shown = []
    monkeypatch.setattr(plt, "show", lambda *a, **k: shown.append(True))
    fig, axes = plt.subplots(1, 2)
    scat.pl.compare_enrichment_map(c, ax=axes[0], show=True, label_repel=False)
    scat.pl.enrich_sankey_plot(c, ax=axes[1], show=True)
    assert not shown
    assert not fig.texts
    plt.close(fig)


@pytest.mark.plot
def test_collinear_module_ellipse_covers_all_nodes():
    from matplotlib.patches import Ellipse

    df = pd.DataFrame(
        {
            "Term": ["T0", "T1", "T2"],
            "Description": ["P0", "P1", "P2"],
            "database": ["GO-BP"] * 3,
            "NES": [2.0, 2.0, 2.0],
            "p.adjust": [0.01, 0.01, 0.01],
            "TermSize": [10, 10, 10],
        }
    )
    genes = {("GO-BP", f"T{i}"): {"a", "b", f"u{i}"} for i in range(3)}
    c = scat.prepare_comparative_enrichment({"D1": df, "W1": df}, gene_sets=genes).with_network(
        cluster_method="louvain"
    )
    c.node_positions.iloc[0] = [0.0, 0.0]
    c.node_positions.iloc[1] = [10.0, 0.0]
    c.node_positions.iloc[2] = [1.0, 0.0]
    c.metadata["node_geometry"] = {"node_scale": 1.0, "radii": [0.2, 0.2, 0.2], "span": 10.0}
    fig, ax = scat.pl.compare_enrichment_map(c, show=False, label_repel=False)
    ellipses = [p for p in ax.patches if type(p) is Ellipse]
    assert len(ellipses) == 1
    np.testing.assert_allclose(ellipses[0].center, [5.0, 0.0])
    assert ellipses[0].width > 10.0
    plt.close(fig)


@pytest.mark.plot
def test_show_isolates_false_excludes_hidden_isolates_from_limits(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="none"
    )
    c.node_positions.loc[("KEGG", "T9")] = [100.0, 100.0]
    c.metadata["node_geometry"] = {
        "node_scale": 1.0,
        "radii": [0.1] * len(c.node_positions),
        "span": 100.0,
    }
    fig, ax = scat.pl.compare_enrichment_map(c, show_isolates=False, show=False, label_repel=False)
    assert ax.get_xlim()[1] < 20.0
    assert ax.get_ylim()[1] < 20.0
    plt.close(fig)


@pytest.mark.plot
def test_default_map_does_not_duplicate_representative_labels(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="louvain"
    )
    fig, ax = scat.pl.compare_enrichment_map(c, show=False, label_repel=False)
    labels = [t.get_text() for t in ax.texts]
    assert len(labels) == len(set(labels))
    plt.close(fig)
    fig, ax = scat.pl.compare_enrichment_map(
        c, module_names={"M1": "Custom Module"}, show=False, label_repel=False
    )
    assert "Custom Module" in [t.get_text() for t in ax.texts]
    plt.close(fig)


def test_nan_fdr_representative_tiebreak_and_bool_validation():
    df = pd.DataFrame(
        {
            "Term": ["T0", "T1"],
            "Description": ["P0", "P1"],
            "database": ["GO-BP", "GO-BP"],
            "NES": [np.nan, np.nan],
            "p.adjust": [np.nan, np.nan],
            "TermSize": [10, 10],
        }
    )
    genes = {("GO-BP", "T0"): {"a", "b", "c"}, ("GO-BP", "T1"): {"a", "b", "d"}}
    c = scat.prepare_comparative_enrichment(
        {"D1": df, "W1": df}, gene_sets=genes, include_nonsignificant=True
    )
    net = c.with_network(cluster_method="louvain")
    assert net.module_table.query("representative").term_id.tolist() == ["T0"]
    with pytest.raises(ValueError, match="top_k"):
        c.with_network(top_k=True, cluster_method="none")
    with pytest.raises(ValueError, match="label_top_n"):
        scat.pl.compare_enrichment_map(net, label_top_n=True, show=False)


def test_temporal_wrapper_filters_to_condition_order_subset(monkeypatch):
    import importlib
    from types import SimpleNamespace

    import anndata as ad
    from scipy import sparse

    temporal = importlib.import_module("scatrans.enrich.temporal")
    de_module = importlib.import_module("scatrans.tl.compare")
    gsea_module = importlib.import_module("scatrans.enrich.gsea")
    obs = pd.DataFrame(
        [
            {"time": time, "group": group, "donor": f"{time}_{group}_{rep}"}
            for time in ["d1", "w1"]
            for group in ["T", "C"]
            for rep in range(2)
            for _ in range(3)
        ]
        + [
            {"time": "unused", "group": group, "donor": "shared_donor"}
            for group in ["T", "C"]
            for _ in range(3)
        ]
    )
    obs.index = obs.index.astype(str)
    adata = ad.AnnData(sparse.csr_matrix(np.ones((len(obs), 2), dtype=int)), obs=obs)
    full = pd.DataFrame({"logFC": [2.0, -2.0], "p_adj": [0.01, 0.01]}, index=["A", "B"])
    monkeypatch.setattr(
        de_module,
        "compare_de_across_groups",
        lambda work, **kw: SimpleNamespace(results={"d1": full, "w1": full}),
    )
    monkeypatch.setattr(
        gsea_module,
        "run_gsea",
        lambda de, **kw: pd.DataFrame({"Term": ["T1"], "NES": [2.0], "p.adjust": [0.01]}),
    )
    res = temporal.run_temporal_enrichment(
        adata,
        time_col="time",
        groupby="group",
        target_group="T",
        reference_group="C",
        sample_col="donor",
        condition_order=["d1", "w1"],
        organism="human",
        gene_sets={"GO": {"T1": ["A", "B"]}},
    )
    assert all(time != "unused" for time, _ in res.metadata["sample_counts"])


@pytest.mark.plot
def test_overlapping_nodes_repel_without_readonly_error(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="none"
    )
    # Force two nodes onto identical coordinates so collision repulsion mutates pos in-place.
    c.node_positions.iloc[0] = [0.0, 0.0]
    c.node_positions.iloc[1] = [0.0, 0.0]
    fig, _, data = scat.pl.compare_enrichment_map(
        c, show=False, label_repel=False, return_data=True
    )
    p0 = data["nodes"].iloc[0][["x", "y"]].to_numpy(dtype=float)
    p1 = data["nodes"].iloc[1][["x", "y"]].to_numpy(dtype=float)
    assert np.linalg.norm(p0 - p1) > 0
    plt.close(fig)


@pytest.mark.plot
def test_vector_exports_keep_editable_labels_across_plots(temporal_data, tmp_path):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="louvain"
    )
    fig, _ = scat.pl.compare_enrichment_map(c, show=False, label_repel=False)
    map_pdf = tmp_path / "map.pdf"
    map_svg = tmp_path / "map.svg"
    scat.pl.savefig(fig, map_pdf)
    scat.pl.savefig(fig, map_svg)
    plt.close(fig)
    assert b"/Type3" not in map_pdf.read_bytes()
    assert b"/TrueType" in map_pdf.read_bytes() or b"/CIDFontType2" in map_pdf.read_bytes()
    assert "Pathway " in map_svg.read_text(encoding="utf-8")

    # Volcano labels use path_effects on screen; savefig must still export editable text.
    df_volc = pd.DataFrame(
        {"logFC": [2.5, -2.2, 0.1], "p_adj": [1e-6, 1e-5, 0.8]},
        index=["EDITABLE_GENE_1", "EDITABLE_GENE_2", "BG1"],
    )
    fig, _ = scat.pl.volcano_plot(df_volc, label_genes=["EDITABLE_GENE_1"], show=False)
    volc_pdf = tmp_path / "volc.pdf"
    volc_svg = tmp_path / "volc.svg"
    scat.pl.savefig(fig, volc_pdf)
    scat.pl.savefig(fig, volc_svg)
    plt.close(fig)
    assert b"/Type3" not in volc_pdf.read_bytes()
    assert "EDITABLE_GENE_1" in volc_svg.read_text(encoding="utf-8")


@pytest.mark.plot
def test_sankey_pathway_mode_and_direction_filters(temporal_data, tmp_path):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes)

    fig, ax, data_up = scat.pl.enrich_sankey_plot(
        c,
        mode="pathway",
        direction="up",
        max_pathways=4,
        show_database=True,
        show=False,
        return_data=True,
    )
    assert data_up["mode"] == "pathway"
    assert data_up["direction"] == "up"
    assert data_up["n_pathways"] == 4
    assert data_up["truncated_pathways"] > 0
    assert all("Positive" in tr for tr in data_up["trajectories"].trajectory)
    texts = [t.get_text() for t in ax.texts]
    assert any("[GO-BP]" in t or "[KEGG]" in t for t in texts)
    svg_path = tmp_path / "pathway_up.svg"
    scat.pl.savefig(fig, svg_path)
    assert "Pathway " in svg_path.read_text(encoding="utf-8")
    plt.close(fig)

    fig, _, data_down = scat.pl.enrich_sankey_plot(
        c, mode="pathway", direction="down", show=False, return_data=True
    )
    assert all("Negative" in tr for tr in data_down["trajectories"].trajectory)
    plt.close(fig)

    fig, _, data_changed = scat.pl.enrich_sankey_plot(
        c, mode="status", direction="changed", show=False, return_data=True
    )
    assert all(len(set(tr)) > 1 for tr in data_changed["trajectories"].trajectory)
    plt.close(fig)

    with pytest.raises(ValueError, match="direction"):
        scat.pl.enrich_sankey_plot(c, direction="invalid", show=False)
    with pytest.raises(ValueError, match="max_pathways"):
        scat.pl.enrich_sankey_plot(c, mode="pathway", max_pathways=True, show=False)


@pytest.mark.plot
def test_explicit_terms_selection_and_ora_support(temporal_data):
    from matplotlib.colors import LinearSegmentedColormap

    results, genes = temporal_data
    # 1. Explicit terms= on GSEA comparison & plotters
    picked = ["T8", "T0", "Pathway 4"]  # T8 is non-significant, matched anyway
    c_sel = scat.prepare_comparative_enrichment(results, gene_sets=genes, terms=picked)
    assert c_sel.nes_matrix.index.get_level_values("term_id").tolist() == ["T8", "T0", "T4"]

    c_all = scat.prepare_comparative_enrichment(
        results, gene_sets=genes, include_nonsignificant=True
    ).with_network(cluster_method="none")
    fig, _, data_map = scat.pl.compare_enrichment_map(
        c_all, terms=["T0", "T1"], show=False, label_repel=False, return_data=True
    )
    assert [tid for _, tid in data_map["displayed_terms"]] == ["T0", "T1"]
    plt.close(fig)

    fig, _, data_sk = scat.pl.enrich_sankey_plot(
        c_all, mode="pathway", terms=["T8", "T0"], show=False, return_data=True
    )
    assert data_sk["n_pathways"] == 2
    assert set(data_sk["trajectories"].term_id) == {"T8", "T0"}
    plt.close(fig)

    with pytest.raises(TypeError, match="terms"):
        scat.prepare_comparative_enrichment(results, terms="T0")

    # 2. Multi-condition ORA tables (Count + p.adjust + Genes, no NES)
    ora_d1 = pd.DataFrame(
        {
            "Term": ["GO:1", "GO:2", "GO:3"],
            "Description": ["Immune response", "Cell cycle", "Metabolism"],
            "database": ["GO-BP"] * 3,
            "Count": [12, 8, 5],
            "p.adjust": [1e-5, 0.01, 0.4],
            "Genes": ["G1;G2;G3;G4", "G1;G2;G5", "G6;G7;G8"],
        }
    )
    ora_w1 = pd.DataFrame(
        {
            "Term": ["GO:1", "GO:2", "GO:3"],
            "Description": ["Immune response", "Cell cycle", "Metabolism"],
            "database": ["GO-BP"] * 3,
            "Count": [10, 6, 9],
            "p.adjust": [1e-4, 0.3, 0.002],
            "Genes": ["G1;G2;G3;G4", "G1;G2;G5", "G6;G7;G8"],
        }
    )
    ora_comp = scat.prepare_comparative_enrichment(
        {"Day 1": ora_d1, "Week 1": ora_w1},
        terms=["GO:1", "GO:2", "GO:3"],
    )
    assert ora_comp.metadata["analysis_type"] == "ora"
    assert set(ora_comp.transition_table.pattern) == {
        "Persistent enriched",
        "Early enriched",
        "Late enriched",
    }
    cmap = LinearSegmentedColormap.from_list("two_color", ["#4575b4", "#d73027"])
    fig, _, ora_map = scat.pl.compare_enrichment_map(
        ora_comp, cmap=cmap, cluster_method="none", show=False, label_repel=False, return_data=True
    )
    assert ora_map["color_limits"][0] == 0.0 and ora_map["color_limits"][1] >= 4.0
    plt.close(fig)

    fig, _, ora_sk = scat.pl.enrich_sankey_plot(
        ora_comp, mode="pathway", show=False, return_data=True
    )
    assert ora_sk["n_pathways"] == 3
    plt.close(fig)

    # 3. Mixing GSEA and ORA raises ValueError
    with pytest.raises(ValueError, match="Cannot mix"):
        scat.prepare_comparative_enrichment({"Day 1": results["Day 1"], "Week 1": ora_w1})


@pytest.mark.plot
def test_proportional_sectors_and_transparent_map_labels(temporal_data):
    results, genes = temporal_data
    c = scat.prepare_comparative_enrichment(results, gene_sets=genes).with_network(
        cluster_method="none"
    )
    fig, ax, data = scat.pl.compare_enrichment_map(
        c, sector_size="proportional", show=False, label_repel=False, return_data=True
    )
    # Pathway T2 is significant only at Day 1 (NES=2.0) and Not significant at Week 1 (NES=0.2)
    # With default mask_nonsignificant=True, Day 1 occupies 100% (360°) of the circle
    t2 = data["sectors"].query("term_id == 'T2'").set_index("condition")
    span_d1 = float(t2.loc["Day 1", "theta2"] - t2.loc["Day 1", "theta1"])
    span_w1 = float(t2.loc["Week 1", "theta2"] - t2.loc["Week 1", "theta1"])
    assert span_d1 == pytest.approx(360.0)
    assert span_w1 == pytest.approx(0.0)
    # Pathway labels should not draw opaque/tinted background boxes over nodes/edges
    for txt in ax.texts:
        assert txt.get_bbox_patch() is None
    plt.close(fig)

    # With mask_nonsignificant=False, both raw |NES| values contribute proportionally
    fig_unmasked, _, data_unmasked = scat.pl.compare_enrichment_map(
        c,
        sector_size="proportional",
        mask_nonsignificant=False,
        show=False,
        label_repel=False,
        return_data=True,
    )
    t2_u = data_unmasked["sectors"].query("term_id == 'T2'").set_index("condition")
    assert float(t2_u.loc["Day 1", "theta2"] - t2_u.loc["Day 1", "theta1"]) == pytest.approx(
        360.0 * 2.0 / 2.2
    )
    assert float(t2_u.loc["Week 1", "theta2"] - t2_u.loc["Week 1", "theta1"]) == pytest.approx(
        360.0 * 0.2 / 2.2
    )
    plt.close(fig_unmasked)

    # Explicit sector_size="fdr" and sector_size="genes" are supported
    for s_mode in ("fdr", "genes"):
        fig_m, _, d_m = scat.pl.compare_enrichment_map(
            c, sector_size=s_mode, show=False, label_repel=False, return_data=True
        )
        t2_m = d_m["sectors"].query("term_id == 'T2'").set_index("condition")
        assert float(t2_m.loc["Day 1", "theta2"] - t2_m.loc["Day 1", "theta1"]) == pytest.approx(
            360.0
        )
        plt.close(fig_m)

    with pytest.raises(ValueError, match="sector_size"):
        scat.pl.compare_enrichment_map(c, sector_size="invalid", show=False)


@pytest.mark.plot
def test_sankey_pathway_variable_widths():
    df1 = pd.DataFrame(
        {
            "Term": ["T0", "T1"],
            "Description": ["Strong pathway", "Mild pathway"],
            "database": ["GO-BP", "GO-BP"],
            "NES": [3.0, 1.2],
            "p.adjust": [1e-4, 0.02],
            "TermSize": [120, 30],
        }
    )
    df2 = df1.copy()
    c = scat.prepare_comparative_enrichment({"D1": df1, "W1": df2})

    # Default in mode="pathway" weights by peak |NES| (3.0 + 1.2 = 4.2, not uniform 2.0)
    fig, _, d_nes = scat.pl.enrich_sankey_plot(c, mode="pathway", show=False, return_data=True)
    pos_node = d_nes["nodes"].query("condition == 'D1' and status == 'Positive'").iloc[0]
    assert pos_node["ymax"] - pos_node["ymin"] == pytest.approx(4.2)
    plt.close(fig)

    # weight_by="gene_set_size" weights by TermSize (120 + 30 = 150)
    fig, _, d_sz = scat.pl.enrich_sankey_plot(
        c, mode="pathway", weight_by="gene_set_size", show=False, return_data=True
    )
    pos_node_sz = d_sz["nodes"].query("condition == 'D1' and status == 'Positive'").iloc[0]
    assert pos_node_sz["ymax"] - pos_node_sz["ymin"] == pytest.approx(150.0)
    plt.close(fig)

    # weight_by="count" restores equal-width ribbons (1 + 1 = 2)
    fig, _, d_cnt = scat.pl.enrich_sankey_plot(
        c, mode="pathway", weight_by="count", show=False, return_data=True
    )
    pos_node_cnt = d_cnt["nodes"].query("condition == 'D1' and status == 'Positive'").iloc[0]
    assert pos_node_cnt["ymax"] - pos_node_cnt["ymin"] == pytest.approx(2.0)
    plt.close(fig)


@pytest.mark.plot
def test_nominal_pvalue_support_map_sankey_and_temporal_result():
    from scatrans.enrich.temporal import TemporalEnrichmentResult

    df_d1 = pd.DataFrame(
        {
            "Term": ["T0", "T1"],
            "Description": ["Strong pathway", "Nominal-only pathway"],
            "database": ["GO-BP", "GO-BP"],
            "NES": [2.2, 1.6],
            "p.adjust": [0.005, 0.25],
            "pvalue": [0.0005, 0.01],
            "TermSize": [40, 30],
            "Lead_genes": ["G1;G2;G3", "G2;G3;G4"],
        }
    )
    df_w1 = pd.DataFrame(
        {
            "Term": ["T0", "T1"],
            "Description": ["Strong pathway", "Nominal-only pathway"],
            "database": ["GO-BP", "GO-BP"],
            "NES": [2.0, -1.5],
            "p.adjust": [0.01, 0.30],
            "pvalue": [0.001, 0.02],
            "TermSize": [40, 30],
            "Lead_genes": ["G1;G2;G3", "G2;G3;G4"],
        }
    )
    raw = {"D1": df_d1, "W1": df_w1}
    genes = {"GO-BP": {"T0": ["G1", "G2", "G3"], "T1": ["G2", "G3", "G4"]}}

    # Default p_type="adj" keeps only T0
    c_adj = scat.prepare_comparative_enrichment(raw, gene_sets=genes)
    assert c_adj.metadata["p_type"] == "adj"
    assert list(c_adj.nes_matrix.index.get_level_values("term_id")) == ["T0"]

    # p_type="nominal" keeps both T0 and T1
    c_nom = scat.prepare_comparative_enrichment(raw, gene_sets=genes, p_type="nominal")
    assert c_nom.metadata["p_type"] == "nominal"
    assert set(c_nom.nes_matrix.index.get_level_values("term_id")) == {"T0", "T1"}

    # Conflict check on prepared comparison
    with pytest.raises(ValueError, match="p_type conflicts"):
        scat.pl.compare_enrichment_map(c_adj, p_type="nominal", show=False)

    # Split-node map with nominal p-value and neg_log10_pval coloring
    fig_map, _, d_map = scat.pl.compare_enrichment_map(
        raw,
        gene_sets=genes,
        color_by="neg_log10_pval",
        cluster_method="none",
        show=False,
        label_repel=False,
        return_data=True,
    )
    fig_map.canvas.draw()
    assert d_map["comparison"].metadata["p_type"] == "nominal"
    assert set(d_map["nodes"].index.get_level_values("term_id")) == {"T0", "T1"}
    assert any("P-value" in a.get_ylabel() for a in fig_map.axes)
    plt.close(fig_map)

    # Named pathway transitions (enrich_sankey_plot mode="pathway") with nominal p-value
    fig_sk, _, d_sk = scat.pl.enrich_sankey_plot(
        raw,
        mode="pathway",
        p_type="nominal",
        weight_by="pval",
        show=False,
        return_data=True,
    )
    fig_sk.canvas.draw()
    assert set(d_sk["trajectories"]["term_id"]) == {"T0", "T1"}
    assert any("P-value" in t.get_text() for t in fig_sk.texts)
    plt.close(fig_sk)

    # Passing TemporalEnrichmentResult directly with p_type="nominal" re-prepares seamlessly
    run = TemporalEnrichmentResult(
        de_results=None,
        enrichment_results=raw,
        comparison=c_adj,
        metadata={"organism": "human"},
    )
    fig_run_map, _, d_run_map = scat.pl.compare_enrichment_map(
        run,
        p_type="nominal",
        cluster_method="none",
        show=False,
        label_repel=False,
        return_data=True,
    )
    assert set(d_run_map["nodes"].index.get_level_values("term_id")) == {"T0", "T1"}
    plt.close(fig_run_map)

    fig_run_sk, _, d_run_sk = scat.pl.enrich_sankey_plot(
        run,
        mode="pathway",
        p_type="nominal",
        show=False,
        return_data=True,
    )
    assert set(d_run_sk["trajectories"]["term_id"]) == {"T0", "T1"}
    plt.close(fig_run_sk)


@pytest.mark.plot
def test_apear_style_network_controls():
    # Two clear modules (M_A: A1, A2, A3; M_B: B1, B2) plus a singleton S1
    # Weak bridge between A3 and B1 (Jaccard ~ 1/9 = 0.11) pruned by outer_cutoff=0.4
    terms = ["A1", "A2", "A3", "B1", "B2", "S1"]
    genes = {
        "GO-BP": {
            "A1": ["g1", "g2", "g3", "g4", "g5"],
            "A2": ["g1", "g2", "g3", "g4", "g6"],
            "A3": ["g1", "g2", "g3", "g6", "g7"],
            "B1": ["g7", "g11", "g12", "g13", "g14"],
            "B2": ["g11", "g12", "g13", "g14", "g15"],
            "S1": ["g90", "g91", "g92", "g93", "g94"],
        }
    }
    df = pd.DataFrame(
        {
            "Term": terms,
            "Description": [f"Pathway {t}" for t in terms],
            "database": ["GO-BP"] * len(terms),
            "NES": [2.0, 2.5, 1.8, -2.1, -1.9, 1.5],
            "p.adjust": [0.001, 0.002, 0.01, 0.005, 0.02, 0.03],
            "TermSize": [5] * len(terms),
        }
    )
    comp = scat.prepare_comparative_enrichment({"D1": df, "W1": df.copy()}, gene_sets=genes)

    # Without outer_cutoff, weak bridge (A3, B1) is kept at min_similarity=0.1
    net_full = comp.with_network(
        min_similarity=0.1, cluster_method="louvain", module_label_by="pagerank", seed=42
    )
    assert net_full.metadata["network"]["module_label_by"] == "pagerank"
    edges_full = {frozenset((r.source[1], r.target[1])) for r in net_full.edge_table.itertuples()}
    assert frozenset(("A3", "B1")) in edges_full

    # With outer_cutoff=0.4, inter-module bridge (A3, B1) is pruned while intra-module edges stay
    net_pruned = comp.with_network(
        min_similarity=0.1,
        outer_cutoff=0.4,
        cluster_method="louvain",
        module_label_by="pagerank",
        seed=42,
    )
    edges_pruned = {
        frozenset((r.source[1], r.target[1])) for r in net_pruned.edge_table.itertuples()
    }
    assert frozenset(("A3", "B1")) not in edges_pruned
    assert frozenset(("A1", "A2")) in edges_pruned
    assert frozenset(("B1", "B2")) in edges_pruned

    # min_cluster_size=3 drops singleton S1 and 2-node module B, keeping only 3-node module A
    fig, _, data = scat.pl.compare_enrichment_map(
        net_pruned,
        min_cluster_size=3,
        show=False,
        label_repel=False,
        return_data=True,
    )
    assert set(data["sectors"]["term_id"]) == {"A1", "A2", "A3"}
    plt.close(fig)


@pytest.mark.plot
def test_single_sample_enrichment_map_and_subsetting():
    from scatrans.enrich.temporal import TemporalEnrichmentResult

    df_d1 = pd.DataFrame(
        {
            "Term": ["T0", "T1"],
            "Description": ["Pathway 0", "Pathway 1"],
            "database": ["GO-BP", "GO-BP"],
            "NES": [2.2, -1.8],
            "p.adjust": [0.005, 0.01],
            "TermSize": [40, 30],
            "Lead_genes": ["G1;G2;G3", "G2;G3;G4"],
        }
    )
    df_d7 = df_d1.assign(NES=[1.5, -2.1])
    genes = {"GO-BP": {"T0": ["G1", "G2", "G3"], "T1": ["G2", "G3", "G4"]}}

    # 1. Direct single DataFrame (full 360-degree circles)
    fig1, _, d1 = scat.pl.compare_enrichment_map(
        df_d1,
        gene_sets=genes,
        cluster_method="none",
        show=False,
        label_repel=False,
        return_data=True,
    )
    fig1.canvas.draw()
    assert len(d1["comparison"].condition_order) == 1
    assert (d1["sectors"]["theta2"] - d1["sectors"]["theta1"] == 360.0).all()
    plt.close(fig1)

    # 2. Single-condition dict
    fig2, _, d2 = scat.pl.compare_enrichment_map(
        {"D1": df_d1},
        gene_sets=genes,
        cluster_method="none",
        show=False,
        label_repel=False,
        return_data=True,
    )
    assert d2["comparison"].condition_order == ("D1",)
    plt.close(fig2)

    # 3. Subset a multi-timepoint TemporalEnrichmentResult to a single sample
    c_multi = scat.prepare_comparative_enrichment({"D1": df_d1, "D7": df_d7}, gene_sets=genes)
    run = TemporalEnrichmentResult(
        de_results=None,
        enrichment_results={"D1": df_d1, "D7": df_d7},
        comparison=c_multi,
        metadata={"organism": "human"},
    )
    fig3, _, d3 = scat.pl.compare_enrichment_map(
        run,
        condition_order=["D1"],
        cluster_method="none",
        show=False,
        label_repel=False,
        return_data=True,
    )
    assert d3["comparison"].condition_order == ("D1",)
    assert (d3["sectors"]["theta2"] - d3["sectors"]["theta1"] == 360.0).all()
    plt.close(fig3)

    # 4. Sankey still requires >= 2 conditions with clear error
    with pytest.raises(ValueError, match="at least two conditions"):
        scat.pl.enrich_sankey_plot({"D1": df_d1}, show=False)
