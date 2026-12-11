"""Grouped DE plotting: statistical semantics and reproducible coordinates."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scatrans as scat


@pytest.fixture
def results():
    d = pd.DataFrame(
        {"log2FoldChange": [2, -3, 0.5, 1, 4, 0], "padj": [0.001, 0, 0.001, 0.05, np.nan, 0.9]},
        index=["up", "down", "fc_boundary", "fdr_boundary", "missing", "zero"],
    )
    return {"Day 1": d, "Week 1": d.copy()}


def plot(results, **kwargs):
    return scat.pl.compare_volcano_plot(
        results, show=False, return_data=True, label_repel=False, **kwargs
    )


def test_classification_counts_and_no_mutation(results):
    original = {k: v.copy(deep=True) for k, v in results.items()}
    fig, ax, data = plot(results)
    assert data["summary"].loc["Day 1"].to_dict() == {
        "n_input": 6,
        "n_valid": 5,
        "n_missing": 1,
        "up": 1,
        "down": 1,
        "nonsignificant": 3,
    }
    assert set(data["excluded"].gene) == {"missing"}
    assert set(data["labels"].gene) == {"up", "down"}
    assert np.allclose(data["points"].y, data["points"].logFC)
    for k in results:
        pd.testing.assert_frame_equal(results[k], original[k])
    plt.close(fig)


def test_jitter_stable_when_filtering_or_reordering(results):
    f, _, a = plot(results)
    g, _, b = plot({k: v.iloc[::-1] for k, v in results.items()}, show_nonsignificant=False)
    aa = a["points"].set_index(["group", "gene"])
    bb = b["points"].set_index(["group", "gene"])
    np.testing.assert_allclose(aa.loc[bb.index, "x"], bb.x)
    pd.testing.assert_frame_equal(a["summary"], b["summary"])
    plt.close(f)
    plt.close(g)


def test_signed_significance_zero_and_cap(results):
    f, _, data = plot(results, y="signed_log10_padj", max_sign=20)
    down = data["points"].query("gene == 'down'")
    assert (down.y == -20).all() and down.clipped.all()
    assert np.isfinite(down.y_raw).all() and (down.y_raw < -20).all()
    assert (data["points"].query("gene == 'zero'").y == 0).all()
    plt.close(f)


def test_long_format_order_and_manual_labels(results):
    long = pd.concat(
        [v.rename_axis("gene").reset_index().assign(condition=k) for k, v in results.items()]
    )
    f, _, data = plot(
        long, group_order=["Week 1", "Day 1"], top_n=0, label_genes={"Day 1": ["zero"]}
    )
    assert data["summary"].index.tolist() == ["Week 1", "Day 1"]
    assert data["labels"][["group", "gene"]].values.tolist() == [["Day 1", "zero"]]
    plt.close(f)


@pytest.mark.parametrize("change", ["duplicate", "probability", "infinite", "raw_only"])
def test_invalid_inputs_fail(results, change):
    d = results["Day 1"].copy()
    if change == "duplicate":
        d = pd.concat([d, d.iloc[:1]])
    elif change == "probability":
        d.iloc[0, 1] = 1.1
    elif change == "infinite":
        d.iloc[0, 0] = np.inf
    else:
        d = d.rename(columns={"padj": "pvalue"})
    with pytest.raises(ValueError):
        plot({"A": d})


def test_empty_and_supplied_axis(tmp_path):
    fig, ax = plt.subplots()
    returned, same, data = plot({}, ax=ax, save_path=tmp_path / "empty.svg")
    assert returned is fig and same is ax and data["points"].empty
    assert (tmp_path / "empty.svg").exists()
    plt.close(fig)


def test_order_rejects_omitted_groups(results):
    with pytest.raises(ValueError):
        plot(results, group_order=["Day 1"])


def test_pipeline_objects_and_failed_contrasts(results):
    from scatrans.enrich.temporal import TemporalEnrichmentResult
    from scatrans.tl.compare import CompareDEResult

    de = CompareDEResult(results, {}, {}, pd.DataFrame(), meta={"backend": "test"})
    run = TemporalEnrichmentResult(de, {}, None, {"replicate_type": "real"})
    f, _, data = plot(run)
    assert data["metadata"]["design"]["replicate_type"] == "real"
    assert data["metadata"]["de"]["backend"] == "test"
    plt.close(f)
    de.failed["Week 2"] = "insufficient samples"
    with pytest.raises(ValueError, match="failed"):
        plot(de)


def test_exports_keep_text_editable(results, tmp_path):
    with scat.pl.vector_friendly_context(False):
        f, ax, data = plot(results, group_label_position="bottom")
        scat.pl.savefig(f, tmp_path / "groups.svg")
        scat.pl.savefig(f, tmp_path / "groups.pdf")
    text = (tmp_path / "groups.svg").read_text()
    assert "<text" in text
    assert (tmp_path / "groups.pdf").read_bytes().startswith(b"%PDF")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["Day 1", "Week 1"]
    plt.close(f)


def test_label_modes_and_percentage_annotations(results):
    # 1. Hide all gene labels
    f, _, data_off = plot(results, show_labels=False)
    assert data_off["labels"].empty
    plt.close(f)

    # 2. Label ONLY specified genes (without needing top_n=0)
    f, _, data_sel = plot(results, label_genes=["zero"])
    assert set(data_sel["labels"].gene) == {"zero"}
    plt.close(f)

    # 3. Combine automatic top_n + specified genes
    f, _, data_both = plot(results, top_n=1, label_genes=["zero"])
    assert set(data_both["labels"].gene) == {"up", "down", "zero"}
    plt.close(f)

    # 4. Counts + percentages, and percentages only
    f, ax, _ = plot(results, show_counts=True, show_percentages=True)
    txts = [t.get_text() for t in ax.texts]
    assert any("Up: 1 (20.0%)" in t for t in txts)
    assert any("Down: 1 (20.0%)" in t for t in txts)
    plt.close(f)

    f, ax, _ = plot(results, show_counts=False, show_percentages=True)
    txts = [t.get_text() for t in ax.texts]
    assert any(t == "Up: 20.0%" for t in txts)
    assert any(t == "Down: 20.0%" for t in txts)
    plt.close(f)


def test_nominal_pvalue_support():
    d = pd.DataFrame(
        {
            "logFC": [2.0, -2.5, 1.5, 0.2],
            "p_adj": [0.20, 0.01, 0.15, 0.80],
            "p_val": [0.005, 0.001, 0.02, 0.40],
        },
        index=["g_up_raw", "g_down_both", "g_up_raw2", "g_ns"],
    )
    res = {"Day 1": d, "Week 1": d.copy()}

    # Default p_type="adj": only g_down_both is significant
    f_adj, ax_adj, d_adj = plot(res, y="signed_log10_padj")
    assert d_adj["summary"].loc["Day 1", "up"] == 0
    assert d_adj["summary"].loc["Day 1", "down"] == 1
    assert "adjusted P" in ax_adj.get_ylabel()
    assert d_adj["metadata"]["p_type"] == "adj"
    plt.close(f_adj)

    # p_type="nominal": g_up_raw, g_up_raw2, g_down_both are significant
    f_nom, ax_nom, d_nom = plot(res, p_type="nominal", y="signed_log10_pval")
    f_nom.canvas.draw()
    assert d_nom["summary"].loc["Day 1", "up"] == 2
    assert d_nom["summary"].loc["Day 1", "down"] == 1
    assert "P-value" in ax_nom.get_ylabel()
    assert d_nom["metadata"]["p_type"] == "nominal"
    assert "p_val" in d_nom["points"].columns
    plt.close(f_nom)

    # Explicit pval_col auto-selects nominal mode
    d_custom = d.drop(columns=["p_adj", "p_val"]).assign(raw_p=[0.005, 0.001, 0.02, 0.40])
    f_cus, _, d_cus = plot({"Day 1": d_custom}, pval_col="raw_p", label_by="p_val")
    assert d_cus["summary"].loc["Day 1", "up"] == 2
    assert d_cus["metadata"]["p_type"] == "nominal"
    plt.close(f_cus)

    # Conflict between y='signed_log10_pval' and p_type='adj' raises ValueError
    with pytest.raises(ValueError, match="conflicts"):
        plot(res, y="signed_log10_pval", p_type="adj")
