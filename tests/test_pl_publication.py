"""Publication-output contracts: what a figure shows must match the data and the page."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import scatrans as scat
from scatrans.pl._labels import place_labels
from scatrans.pl._palettes import _make_diverging_norm
from scatrans.pl._style import _format_p
from scatrans.pl._utils import _strip_term_id, _wrap_term

MM = 25.4


@pytest.fixture(autouse=True)
def _clean_style():
    scat.pl.reset_style()
    yield
    plt.close("all")
    scat.pl.reset_style()


@pytest.fixture
def results() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 600
    return pd.DataFrame(
        {
            "logFC": rng.normal(0, 1.2, n),
            "p_adj": 10 ** -rng.uniform(0, 20, n),
            "unspliced_excess_residual": rng.normal(0, 1, n),
            "active_score": rng.gamma(1.5, 2, n),
        },
        index=[f"Gene{i}" for i in range(n)],
    )


@pytest.fixture
def enrich() -> pd.DataFrame:
    shared = "positive regulation of transcription by RNA polymerase II in response to "
    return pd.DataFrame(
        {
            "Term": [shared + "stress", shared + "hypoxia", "cell chemotaxis (GO:0060326)"],
            "Count": [9, 7, 5],
            "GeneRatio": [0.1, 0.08, 0.02],
            "p.adjust": [1e-5, 1e-4, 1e-3],
        }
    )


# --- the figure must show the data -----------------------------------------------------


def test_volcano_draws_genes_without_a_residual(results):
    results.loc[results.index[:100], "unspliced_excess_residual"] = np.nan
    fig, ax = scat.pl.volcano_plot(results, top_n=0, show=False)
    fig.canvas.draw()
    visible = sum(
        int((np.broadcast_to(c.get_facecolor()[:, 3], len(c.get_offsets())) > 0).sum())
        for c in ax.collections
    )
    assert visible == len(results)
    assert "No value (n=100)" in [t.get_text() for t in ax.get_legend().get_texts()]


def test_volcano_draws_strongest_residuals_of_both_signs_last(results):
    _, ax = scat.pl.volcano_plot(results, top_n=0, show=False)
    order = np.abs(np.asarray(ax.collections[0].get_array()))
    assert (np.diff(order) >= 0).all()


def test_categorical_volcano_uses_one_point_size(results):
    _, ax = scat.pl.volcano_plot(results, color_by="missing", top_n=0, show=False)
    assert len(np.unique(ax.collections[0].get_sizes())) == 1


def test_upset_set_sizes_are_not_truncated():
    shared = [f"t{i}" for i in range(80, 100)]
    a = [f"t{i}" for i in range(100)]
    b = shared + [f"z{i}" for i in range(10)]
    df = pd.concat(
        [
            pd.DataFrame({"Term": t, "Cluster": c, "p.adjust": 0.001, "Count": 9})
            for c, t in (("A", a), ("B", b))
        ]
    )
    fig, _ = scat.pl.enrich_upsetplot(df, show=False)
    assert [t.get_text() for t in fig.axes[0].texts] == ["100", "30"]


def test_dotplot_keeps_terms_that_share_a_prefix_on_separate_rows(enrich):
    _, ax = scat.pl.enrich_dotplot(enrich, show=False)
    assert len(ax.get_yticks()) == 3
    assert len(np.unique(ax.collections[0].get_offsets()[:, 1])) == 3


def test_diverging_limits_are_symmetric():
    norm = _make_diverging_norm([-1.0, 0.5, 4.0])
    assert (norm.vmin, norm.vmax) == (-4.0, 4.0)


def test_p_values_are_never_reported_as_zero():
    assert _format_p(0.0) == "P < 0.0001"
    assert _format_p(0.0, floor=1 / 1000) == "P < 0.001"
    assert _format_p(0.03) == "P = 0.03"


# --- the file must fit the page --------------------------------------------------------


@pytest.mark.parametrize(
    ("context", "width_mm"), [("cns", 89.0), ("cell", 85.0), ("science", 121.0)]
)
def test_journal_context_exports_exact_column_width(results, tmp_path, context, width_mm):
    path = tmp_path / "volcano.png"
    scat.pl.volcano_plot(results, context=context, save_path=path, show=False)
    pixels = plt.imread(path).shape[1]
    assert pixels / 300 * MM == pytest.approx(width_mm, abs=0.3)


def test_journal_context_text_sizes(results):
    fig, _ = scat.pl.volcano_plot(results, context="cns", show=False)
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_text()]
    assert min(sizes) >= 5.0
    assert max(sizes) <= 8.0


def test_explicit_figsize_wins_over_context(results):
    size = scat.pl.journal_figsize("cell", "double", height_mm=60)
    fig, _ = scat.pl.volcano_plot(results, context="cns", figsize=size, show=False)
    assert tuple(fig.get_size_inches() * MM) == pytest.approx((174.0, 60.0))


@pytest.mark.parametrize("kwargs", [{"use_style": True}, {"context": "cns"}])
def test_styled_fonts_survive_the_plotter_scope(results, kwargs):
    """Fonts used to fall back to the caller's rcParams when saved later."""
    installed = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    if not installed & {"Arial", "Helvetica", "Liberation Sans", "Nimbus Sans"}:
        pytest.skip("no Arial-compatible font installed")
    fig, ax = scat.pl.volcano_plot(results, show=False, **kwargs)
    for text in [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.texts]:
        assert text.get_fontfamily()[0] != "sans-serif"


def test_user_style_is_respected_by_context(results):
    scat.pl.set_style(linewidth=1.3)
    scat.pl.volcano_plot(results, context="cns", show=False)
    assert matplotlib.rcParams["axes.linewidth"] == 1.3


# --- labels ----------------------------------------------------------------------------


def _boxes(ax, texts):
    ax.figure.canvas.draw()
    return [t.get_window_extent() for t in texts]


def test_labels_do_not_overlap_and_stay_inside_and_are_deterministic():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=3000), rng.normal(size=3000)
    top = np.argsort(-(x + y))[:12]
    runs = []
    for _ in range(2):
        fig, ax = plt.subplots(figsize=(3.5, 3))
        ax.scatter(x, y, s=5)
        texts = [ax.text(x[i], y[i], f"Gene{i}", fontsize=6) for i in top]
        place_labels(texts, x, y, ax)
        boxes = _boxes(ax, texts)
        frame = ax.get_window_extent()
        for i, a in enumerate(boxes):
            assert a.x0 >= frame.x0 - 1 and a.x1 <= frame.x1 + 1
            for b in boxes[i + 1 :]:
                assert not a.overlaps(b)
        runs.append([t.get_position() for t in texts])
    np.testing.assert_allclose(runs[0], runs[1])


def test_label_is_closest_to_its_own_point_or_has_a_leader_line():
    """Otherwise the reader assigns the gene name to its neighbor."""
    pts = np.array([[5.18, 2.65], [5.73, 2.59], [4.58, 2.33], [5.17, 2.13], [4.02, 2.34]])
    fig, ax = plt.subplots(figsize=(3.5, 3))
    ax.scatter(*pts.T, s=44)
    ax.set(xlim=(0, 6.2), ylim=(-1.5, 3))
    texts = [ax.text(*p, f"LongName{i}", fontsize=6) for i, p in enumerate(pts)]
    place_labels(texts, *pts.T, ax, marker_areas=44)
    boxes, pix = _boxes(ax, texts), ax.transData.transform(pts)
    leaders = [
        ax.transData.transform(seg)
        for c in ax.collections
        if isinstance(c, matplotlib.collections.LineCollection)
        for seg in c.get_segments()
    ]
    for i, box in enumerate(boxes):
        d = [
            np.hypot(max(box.x0 - p[0], p[0] - box.x1, 0), max(box.y0 - p[1], p[1] - box.y1, 0))
            for p in pix
        ]
        linked = any(np.hypot(*(seg[0] - pix[i])) < 6 * fig.dpi / 72 for seg in leaders)
        assert int(np.argmin(d)) == i or linked


def test_drop_overlaps_hides_what_cannot_fit():
    fig, ax = plt.subplots(figsize=(1.2, 1.0))
    texts = [ax.text(0.5, 0.5, "a very long pathway name", fontsize=9) for _ in range(12)]
    dropped = place_labels(texts, [0.5], [0.5], ax, drop_overlaps=True)
    assert dropped and all(not t.get_visible() for t in dropped)


def test_term_names_drop_accession_and_wrap():
    assert _strip_term_id("cell chemotaxis (GO:0060326)") == "cell chemotaxis"
    assert _strip_term_id("signaling (canonical)") == "signaling (canonical)"
    wrapped = _wrap_term("a " * 60, width=20, max_lines=2)
    assert wrapped.count("\n") == 1 and wrapped.endswith("…")
