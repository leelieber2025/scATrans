"""Group comparison statistics, composition barplots, DE summaries, and rankplots."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from .._utils import _categorical_or_unique
from ._palettes import (
    _DEFAULT_CMAP_SEQUENTIAL,
    BLUE,
    GRAY,
    INK,
    MECHANISM_CLASS_COLORS,
    RED,
    _register_scat_colormaps,
    check_colornorm,
    palette,
)
from ._style import (
    _DEFAULT_DPI,
    _DEFAULT_FIGSIZE,
    _DEFAULT_FONTSIZE,
    _DEFAULT_TOP_N_RANK,
    _format_p,
    _gene_label_fontsize,
    _marker_scale,
    _prettify_column_label,
    _rasterize_kwargs,
    _resolve_display_params,
    _style_context_if,
    _sub_fs,
    setup_ax,
)
from ._utils import (
    _empty_placeholder_fig,
    _placeholder_for_unplottable,
    _require_columns,
    _save_and_maybe_show,
)

logger = logging.getLogger("scatrans.pl")


def _bar_label_nonzero(v: Any) -> str:
    """Bar count label: blank for zero (avoids cluttering empty segments)."""
    n = int(round(abs(float(v))))
    return "" if n == 0 else str(n)


def _hide_cramped_bar_labels(ax, labelled: list) -> None:
    """Hide centered segment labels that are taller than their bar segment."""
    fig = ax.figure
    if not labelled or not hasattr(fig, "draw_without_rendering"):
        return
    fig.draw_without_rendering()
    renderer = fig._get_renderer()
    for bars, texts in labelled:
        for bar, text in zip(bars, texts):
            if not text.get_text():
                continue
            if text.get_window_extent(renderer).height > bar.get_window_extent().height:
                text.set_visible(False)


_DE_SUMMARY_UP_ALIASES = ("up", "n_up", "nup", "num_up", "nUp")
_DE_SUMMARY_DOWN_ALIASES = ("down", "n_down", "ndown", "num_down", "nDown")


def _normalize_de_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Accept ``n_up`` / ``n_down`` aliases and an optional ``group`` column.

    Raises ``ValueError`` listing the actual columns when up/down cannot be
    resolved, instead of silently drawing an empty placeholder.
    """
    out = df.copy()
    lower_cols = {str(c).lower(): c for c in out.columns}

    def _rename_first(frame, aliases, dest):
        if dest in frame.columns:
            return frame
        for alias in aliases:
            key = alias.lower()
            if key in lower_cols:
                return frame.rename(columns={lower_cols[key]: dest})
        return frame

    has_count = any(
        a.lower() in lower_cols for a in _DE_SUMMARY_UP_ALIASES + _DE_SUMMARY_DOWN_ALIASES
    )
    for gcol_alias in ("group", "Group", "cell_type", "celltype", "cluster"):
        src = lower_cols.get(gcol_alias.lower())
        if src is None or not has_count:
            continue
        if isinstance(out.index, pd.RangeIndex) or list(out.index) == list(range(len(out))):
            out = out.set_index(src)
            lower_cols = {str(c).lower(): c for c in out.columns}
        break

    out = _rename_first(out, _DE_SUMMARY_UP_ALIASES, "up")
    out = _rename_first(out, _DE_SUMMARY_DOWN_ALIASES, "down")
    if "up" not in out.columns or "down" not in out.columns:
        raise ValueError(
            "de_summary_barplot requires 'up' and 'down' columns "
            "(aliases accepted: n_up / n_down, num_up / num_down). "
            f"Available columns: {list(df.columns)}"
        )
    return out


def de_summary_barplot(
    summary,
    mode: str = "stacked",
    *,
    title: str = "DE genes by group",
    up_color: str = RED,
    down_color: str = BLUE,
    bar_width: float = 0.62,
    bar_edgecolor: str = "white",
    bar_edgewidth: float = 0.4,
    show_values: bool = True,
    order: Iterable[str] | None = None,
    sort_by: str | None = None,
    ascending: bool = False,
    legend_loc: str = "outside",
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Bar chart comparing up/down-regulated DE gene counts across groups
    (cell types, clusters, or any other contrast run per-group), e.g. the
    output of :func:`scatrans.compare_de_across_groups`.

    Follows the same journal-ready conventions as the rest of :mod:`scatrans.pl`
    (cnsplots-inspired): fine despined axes via :func:`setup_ax`, thin white bar
    edges for crisp separation (matching :func:`enrich_barplot`), the same
    Up/Down accent colors used by :func:`volcano_plot`'s classic significance
    coloring (``RED``/``BLUE``), a frameless legend, and editable vector text on
    PDF/SVG export (see :func:`savefig`).

    Parameters
    ----------
    summary : DataFrame or CompareDEResult
        Either the ``.summary`` table from
        :class:`~scatrans.tl.CompareDEResult` (index = group name, columns
        ``"up"`` / ``"down"`` and optionally ``"total"``), or the
        ``CompareDEResult`` itself (``.summary`` is used automatically). Any
        DataFrame with ``"up"`` / ``"down"`` columns (or aliases
        ``n_up`` / ``n_down``) works. An optional ``group`` column is
        promoted to the index when the current index is a RangeIndex.
    mode : {"stacked", "diverging", "grouped", "up", "down"}
        - ``"stacked"`` (default): up and down counts stacked into one bar per
          group (up on the bottom) — the classic "total changed genes"
          summary bar (as in ``ax.bar(..., bottom=up)``).
        - ``"diverging"``: up bars rise from zero, down bars drop below zero
          (two-sided "tornado" bar) — clearest for comparing the up/down
          balance across groups at a glance. Y-axis ticks show magnitudes
          (the sign is only a plotting direction, not a real negative count).
        - ``"grouped"``: up and down as side-by-side bars per group.
        - ``"up"`` / ``"down"``: single-direction bar chart only.
    show_values
        Annotate each bar (or bar segment) with its gene count. Stacked bars
        also get a bold total above the full stack.
    order
        Explicit group order for the x-axis. Default: input order.
    sort_by : {"up", "down", "total", None}
        Sort groups by this column before plotting (takes precedence over
        ``order``). ``"total"`` is computed as ``up + down`` if not already a
        column.
    ascending
        Sort direction used with ``sort_by``.
    legend_loc
        Any matplotlib legend ``loc`` string, or ``"outside"`` (default) to
        place a frameless legend to the right of the axes — avoids covering
        bars or value labels regardless of data shape (matplotlib's
        ``"best"`` only scores bar patches, not the ``show_values`` text, so
        it can still collide with a label near the top of a bar).

    Examples
    --------
    >>> cmp = scat.compare_de_across_groups(adata, split_by="cell_type", ...)
    >>> scat.pl.de_summary_barplot(cmp, mode="stacked", sort_by="total")
    >>> scat.pl.de_summary_barplot(cmp.summary, mode="diverging")
    """
    with _style_context_if(use_style, context):
        if hasattr(summary, "summary") and isinstance(summary.summary, pd.DataFrame):
            summary = summary.summary
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
        )
        if isinstance(summary, pd.DataFrame) and not summary.empty:
            summary = _normalize_de_summary_table(summary)

        placeholder = _placeholder_for_unplottable(
            summary,
            ["up", "down"],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No DE summary to plot",
        )
        if placeholder is not None:
            fig, ax0, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, ax0

        mode_norm = str(mode).lower().strip()
        if mode_norm not in ("stacked", "diverging", "grouped", "up", "down"):
            raise ValueError(
                f"mode must be 'stacked', 'diverging', 'grouped', 'up', or 'down'; got {mode!r}"
            )

        df = summary.copy()
        if sort_by is not None:
            if sort_by not in df.columns:
                if sort_by == "total":
                    df = df.assign(total=df["up"] + df["down"])
                else:
                    raise ValueError(
                        f"sort_by={sort_by!r} not found in summary columns {list(df.columns)}"
                    )
            df = df.sort_values(sort_by, ascending=ascending)
        elif order is not None:
            df = df.loc[[g for g in order if g in df.index]]

        # Widen automatically for many groups so tilted labels don't collide
        # (same idea as enrich_barplot's height-scaling for many terms).
        auto_figsize = (
            max(figsize[0], (0.5 * len(df) + 1.8) * min(1.0, fontsize / 10)),
            figsize[1],
        )

        if ax is None:
            fig, ax = plt.subplots(figsize=auto_figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        segment_labels: list = []
        x = np.arange(len(df))
        labels = [str(i) for i in df.index]
        bar_kw = {"edgecolor": bar_edgecolor, "linewidth": bar_edgewidth, "zorder": 3}
        label_kw = {"fontsize": _sub_fs(fontsize, 2), "padding": 2, "color": INK}

        if mode_norm == "stacked":
            up_bars = ax.bar(x, df["up"], bar_width, label="Up-regulated", color=up_color, **bar_kw)
            down_bars = ax.bar(
                x,
                df["down"],
                bar_width,
                bottom=df["up"],
                label="Down-regulated",
                color=down_color,
                **bar_kw,
            )
            if show_values:
                up_txt_color = _contrast_text_color(up_color)
                down_txt_color = _contrast_text_color(down_color)
                up_texts = ax.bar_label(
                    up_bars,
                    labels=[_bar_label_nonzero(v) for v in df["up"]],
                    label_type="center",
                    fontsize=_sub_fs(fontsize, 2),
                    color=up_txt_color,
                )
                down_texts = ax.bar_label(
                    down_bars,
                    labels=[_bar_label_nonzero(v) for v in df["down"]],
                    label_type="center",
                    fontsize=_sub_fs(fontsize, 2),
                    color=down_txt_color,
                )
                segment_labels = [(up_bars, up_texts), (down_bars, down_texts)]
                totals = (df["up"] + df["down"]).to_numpy(dtype=float)
                max_tot = (
                    float(np.nanmax(totals)) if totals.size and np.isfinite(totals).any() else 1.0
                )
                for xi, total in zip(x, totals):
                    if not np.isfinite(total):
                        continue
                    ax.text(
                        xi,
                        total + max_tot * 0.015,
                        f"{int(round(total))}",
                        ha="center",
                        va="bottom",
                        fontsize=_sub_fs(fontsize, 1.5),
                        fontweight="normal",
                        color=INK,
                    )
        elif mode_norm == "diverging":
            up_bars = ax.bar(x, df["up"], bar_width, label="Up-regulated", color=up_color, **bar_kw)
            down_bars = ax.bar(
                x, -df["down"], bar_width, label="Down-regulated", color=down_color, **bar_kw
            )
            ax.axhline(0, color="black", linewidth=0.7, zorder=4)
            if show_values:
                ax.bar_label(up_bars, labels=[_bar_label_nonzero(v) for v in df["up"]], **label_kw)
                ax.bar_label(
                    down_bars, labels=[_bar_label_nonzero(v) for v in df["down"]], **label_kw
                )
            ax.yaxis.set_major_formatter(lambda v, _pos: f"{abs(v):g}")
        elif mode_norm == "grouped":
            w = bar_width / 2.0
            up_bars = ax.bar(x - w / 2, df["up"], w, label="Up-regulated", color=up_color, **bar_kw)
            down_bars = ax.bar(
                x + w / 2, df["down"], w, label="Down-regulated", color=down_color, **bar_kw
            )
            if show_values:
                ax.bar_label(up_bars, labels=[_bar_label_nonzero(v) for v in df["up"]], **label_kw)
                ax.bar_label(
                    down_bars, labels=[_bar_label_nonzero(v) for v in df["down"]], **label_kw
                )
        elif mode_norm == "up":
            up_bars = ax.bar(x, df["up"], bar_width, label="Up-regulated", color=up_color, **bar_kw)
            if show_values:
                ax.bar_label(up_bars, labels=[_bar_label_nonzero(v) for v in df["up"]], **label_kw)
        else:  # "down"
            down_bars = ax.bar(
                x, df["down"], bar_width, label="Down-regulated", color=down_color, **bar_kw
            )
            if show_values:
                ax.bar_label(
                    down_bars, labels=[_bar_label_nonzero(v) for v in df["down"]], **label_kw
                )

        ax.set_xticks(x)
        rotate_x = len(labels) > 4 or max((len(lbl) for lbl in labels), default=0) > 10
        ax.set_xticklabels(
            labels,
            rotation=35 if rotate_x else 0,
            ha="right" if rotate_x else "center",
            fontsize=_sub_fs(fontsize, 1.5),
        )
        ax.set_ylabel("Number of DE genes", fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )
        if mode_norm in ("stacked", "diverging", "grouped"):
            legend_kw = {
                "frameon": False,
                "fontsize": _sub_fs(fontsize, 1.5),
                "handlelength": 0.9,
                "handletextpad": 0.4,
            }
            if legend_loc == "outside":
                ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **legend_kw)
            else:
                ax.legend(loc=legend_loc, **legend_kw)
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5), grid=False)
        ax.margins(x=max(0.04, 0.6 / max(len(df), 1)))
        if show_values:
            ax.margins(y=0.14)
        if mode_norm != "diverging":
            ax.set_ylim(bottom=0)
        _hide_cramped_bar_labels(ax, segment_labels)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        return fig, ax


def _signif_stars(p: float) -> str:
    """ggpubr/Prism-style significance stars for a p-value."""
    if p is None or not np.isfinite(p):
        return "ns"
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "ns"


def group_stat_plot(
    data: pd.DataFrame,
    value_col: str,
    groupby: str,
    *,
    kind: str = "violin",
    order: Iterable[str] | None = None,
    comparisons: list[tuple[str, str]] | None = None,
    test: str = "mannwhitney",
    multiple_testing: str | None = "fdr_bh",
    sig_format: str = "stars",
    show_points: bool = False,
    point_size: float = 8.0,
    point_alpha: float = 0.35,
    show_n: bool = False,
    palette_name: str = "default",
    colors: Mapping[str, str] | None = None,
    title: str | None = None,
    ylabel: str | None = None,
    return_stats: bool = False,
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Compare a continuous column across groups with a violin/box/bar/strip plot
    and pairwise significance brackets (inspired by SCP's ``FeatureStatPlot``
    / ggpubr's ``stat_compare_means``, reimplemented here with scipy/statsmodels
    to avoid a new dependency).

    Typical use in scATrans: comparing a per-gene score (``active_score``,
    ``unspliced_excess_residual``, ``logFC``, ``mechanism_confidence``, ...)
    across a categorical column of the same results table — most naturally
    ``mechanism_class`` (pass ``palette_name="mechanism"`` for the package's
    standard transcription/stabilization/ambiguous colors), but any groupby
    column works (cell type, condition, program, ...).

    Parameters
    ----------
    data
        Long-format table containing both ``value_col`` and ``groupby``.
    value_col
        Numeric column to compare.
    groupby
        Categorical column defining the groups (x-axis).
    kind : {"violin", "box", "bar", "strip"}
        - ``"violin"`` (default): full distribution.
        - ``"box"``: quartiles + whiskers.
        - ``"bar"``: mean +/- SEM.
        - ``"strip"``: jittered individual points only.
    order
        Explicit group order for the x-axis. Default: categorical order if
        ``groupby`` is a pandas Categorical, else first-seen order.
    comparisons
        Explicit list of ``(group_a, group_b)`` pairs to test and annotate
        with a significance bracket. Default: the single pair when there are
        exactly 2 groups; no brackets are drawn for >2 groups unless you pass
        ``comparisons`` explicitly (avoids a cluttered default for many
        groups — mirrors SCP's opt-in ``comparisons=`` behavior).
    test : {"mannwhitney", "ttest"}
        Pairwise test. ``"mannwhitney"`` (default, Wilcoxon rank-sum) matches
        SCP/ggpubr's non-parametric default; ``"ttest"`` runs Welch's t-test.
    multiple_testing
        ``statsmodels`` correction method (e.g. ``"fdr_bh"``) applied across
        all requested ``comparisons`` when there is more than one. Pass
        ``None`` to annotate raw (uncorrected) p-values.
    sig_format : {"stars", "pvalue"}
        Show ``"ns"``/``"*"``/``"**"``/``"***"``/``"****"`` or the formatted
        p-value above each bracket.
    show_points
        Overlay jittered individual points on top of violin/box/bar.
    return_stats
        If True, return ``(fig, ax, stats_df)`` where ``stats_df`` has one row
        per tested comparison (``group_a``, ``group_b``, ``test``, ``statistic``,
        ``p_value``, ``p_adj``, ``stars``) — useful for reporting exact numbers.

    Examples
    --------
    >>> scat.pl.group_stat_plot(
    ...     gene_table, value_col="unspliced_excess_residual", groupby="mechanism_class",
    ...     kind="violin", palette_name="mechanism",
    ...     comparisons=[("transcription-driven", "stabilization-driven")],
    ... )
    """
    from scipy import stats as _spstats

    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
        )

        placeholder = _placeholder_for_unplottable(
            data,
            [value_col, groupby],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No data to plot",
        )
        if placeholder is not None:
            fig, ax0, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return (fig, ax0, pd.DataFrame()) if return_stats else (fig, ax0)

        kind_norm = str(kind).lower().strip()
        if kind_norm not in ("violin", "box", "bar", "strip"):
            raise ValueError(f"kind must be 'violin', 'box', 'bar', or 'strip'; got {kind!r}")
        test_norm = str(test).lower().strip()
        if test_norm not in ("mannwhitney", "ttest"):
            raise ValueError(f"test must be 'mannwhitney' or 'ttest'; got {test!r}")
        if sig_format not in ("stars", "pvalue"):
            raise ValueError(f"sig_format must be 'stars' or 'pvalue'; got {sig_format!r}")

        df = data[[value_col, groupby]].copy()
        df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
        df = df.dropna(subset=[value_col, groupby])

        if order is not None:
            groups = [g for g in order if g in set(df[groupby])]
        else:
            groups = _categorical_or_unique(df[groupby])
            # Apply canonical biological order when grouping by mechanism_class
            present_str = {str(g) for g in groups}
            if present_str and present_str <= set(MECHANISM_CLASS_COLORS):
                groups = [c for c in MECHANISM_CLASS_COLORS if c in present_str]

        if len(groups) < 1 or df.empty:
            fig, ax0 = _empty_placeholder_fig("No data to plot", figsize=figsize, dpi=dpi)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return (fig, ax0, pd.DataFrame()) if return_stats else (fig, ax0)

        values = [df.loc[df[groupby] == g, value_col].to_numpy(dtype=float) for g in groups]
        group_labels = [str(g) for g in groups]

        if colors is not None:
            face_colors = [colors.get(g, GRAY) for g in groups]
        elif palette_name == "default" and set(group_labels) <= set(MECHANISM_CLASS_COLORS):
            face_colors = [MECHANISM_CLASS_COLORS[g] for g in group_labels]
        else:
            face_colors = palette(palette_name, n=len(groups))

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        x = np.arange(len(groups))

        bar_tops: np.ndarray | None = None
        if kind_norm == "violin":
            # Guard groups with <2 points or zero variance (ax.violinplot crashes on KDE)
            valid_v_idx = [i for i, v in enumerate(values) if v.size >= 2 and np.nanstd(v) > 0]
            if valid_v_idx:
                parts = ax.violinplot(
                    [values[i] for i in valid_v_idx],
                    positions=x[valid_v_idx],
                    showmeans=False,
                    showmedians=False,
                    showextrema=False,
                    widths=0.72,
                )
                for body, idx in zip(parts["bodies"], valid_v_idx):
                    body.set_facecolor(face_colors[idx])
                    body.set_edgecolor("#222222")
                    body.set_linewidth(0.55)
                    body.set_alpha(0.80)
                    body.set_zorder(2)
                # Publication-grade inner mini-boxplot (whisker + IQR bar + white median dot)
                for idx in valid_v_idx:
                    vals_i = values[idx]
                    q25, med, q75 = np.nanpercentile(vals_i, [25, 50, 75])
                    iqr = q75 - q25
                    lo_w = (
                        float(np.nanmin(vals_i[vals_i >= q25 - 1.5 * iqr])) if vals_i.size else q25
                    )
                    hi_w = (
                        float(np.nanmax(vals_i[vals_i <= q75 + 1.5 * iqr])) if vals_i.size else q75
                    )
                    ax.plot([x[idx], x[idx]], [lo_w, hi_w], color="#222222", lw=0.75, zorder=3)
                    ax.plot(
                        [x[idx], x[idx]],
                        [q25, q75],
                        color="#222222",
                        lw=3.2 * _marker_scale(fontsize) ** 0.5,
                        solid_capstyle="round",
                        zorder=4,
                    )
                    ax.scatter(
                        [x[idx]],
                        [med],
                        s=18 * _marker_scale(fontsize),
                        facecolor="white",
                        edgecolor="#222222",
                        linewidth=0.75,
                        zorder=5,
                    )
            # Degenerate groups (<2 points or zero variance): draw median tick
            for idx in range(len(values)):
                if idx not in valid_v_idx and values[idx].size > 0:
                    med = float(np.nanmedian(values[idx]))
                    ax.plot(
                        [x[idx] - 0.18, x[idx] + 0.18], [med, med], color="black", lw=1.2, zorder=4
                    )
        elif kind_norm == "box":
            bp = ax.boxplot(
                values,
                positions=x,
                widths=0.52,
                patch_artist=True,
                medianprops={"color": "black", "linewidth": 1.0},
                flierprops={
                    "marker": "o",
                    "markersize": 2.2,
                    "markerfacecolor": GRAY,
                    "markeredgecolor": "none",
                    "alpha": 0.6,
                },
                boxprops={"linewidth": 0.55, "edgecolor": "black"},
                whiskerprops={"linewidth": 0.6, "color": "black"},
                capprops={"linewidth": 0.6, "color": "black"},
                zorder=2,
            )
            for patch, c in zip(bp["boxes"], face_colors):
                patch.set_facecolor(c)
                patch.set_alpha(0.82)
        elif kind_norm == "bar":
            means = np.array([np.mean(v) if v.size else np.nan for v in values])
            sems = np.array(
                [np.std(v, ddof=1) / np.sqrt(v.size) if v.size > 1 else 0.0 for v in values]
            )
            bar_tops = means + sems
            ax.bar(
                x,
                means,
                0.58,
                yerr=sems,
                color=face_colors,
                edgecolor="black",
                linewidth=0.55,
                capsize=2.5,
                error_kw={"elinewidth": 0.65, "ecolor": "black"},
                zorder=2,
            )
        else:  # strip
            pass  # points only, drawn below

        if show_points or kind_norm == "strip":
            rng = np.random.default_rng(0)
            for xi, v, c in zip(x, values, face_colors):
                if v.size == 0:
                    continue
                jitter = rng.uniform(-0.15, 0.15, size=v.size)
                ax.scatter(
                    xi + jitter,
                    v,
                    s=point_size * _marker_scale(fontsize),
                    color=c if kind_norm == "strip" else INK,
                    alpha=point_alpha,
                    edgecolors="none",
                    zorder=3,
                    **_rasterize_kwargs(),
                )

        # --- pairwise significance brackets ---
        stats_rows: list[dict[str, Any]] = []
        pairs = comparisons
        if pairs is None and len(groups) == 2:
            pairs = [(groups[0], groups[1])]
        pairs = pairs or []

        pvals = []
        valid_pairs = []
        for g1, g2 in pairs:
            if g1 not in groups or g2 not in groups:
                logger.warning(
                    "group_stat_plot: comparison (%r, %r) references a group not in %s; skipping.",
                    g1,
                    g2,
                    group_labels,
                )
                continue
            v1 = df.loc[df[groupby] == g1, value_col].to_numpy(dtype=float)
            v2 = df.loc[df[groupby] == g2, value_col].to_numpy(dtype=float)
            if v1.size < 2 or v2.size < 2:
                logger.warning(
                    "group_stat_plot: comparison (%r, %r) has too few observations; skipping.",
                    g1,
                    g2,
                )
                continue
            if test_norm == "mannwhitney":
                stat, p = _spstats.mannwhitneyu(v1, v2, alternative="two-sided")
            else:
                stat, p = _spstats.ttest_ind(v1, v2, equal_var=False, nan_policy="omit")
            pvals.append(float(p))
            valid_pairs.append((g1, g2, float(stat)))

        if pvals:
            pvals_arr = np.asarray(pvals, dtype=float)
            fin_p = np.isfinite(pvals_arr)
            p_adj = np.full_like(pvals_arr, np.nan)
            if multiple_testing and int(fin_p.sum()) > 1:
                from statsmodels.stats.multitest import multipletests

                _, p_adj_fin, _, _ = multipletests(pvals_arr[fin_p], method=multiple_testing)
                p_adj[fin_p] = p_adj_fin
            else:
                p_adj[fin_p] = pvals_arr[fin_p]

            if (
                kind_norm == "bar"
                and not show_points
                and bar_tops is not None
                and np.isfinite(bar_tops).any()
            ):
                data_max = float(np.nanmax(bar_tops))
                data_min = min(0.0, float(np.nanmin(bar_tops)))
            else:
                all_vals = (
                    np.concatenate([v for v in values if v.size])
                    if any(v.size for v in values)
                    else np.array([0.0])
                )
                data_max = float(np.nanmax(all_vals))
                data_min = float(np.nanmin(all_vals))
            span = max(data_max - data_min, 1e-9)
            step = span * 0.11
            y0 = data_max + span * 0.06

            # Sort comparisons by span (narrowest brackets lowest) to minimize crossings
            indexed_pairs = sorted(
                zip(valid_pairs, pvals_arr, p_adj),
                key=lambda item: abs(
                    group_labels.index(str(item[0][0])) - group_labels.index(str(item[0][1]))
                ),
            )
            for i, ((g1, g2, stat), p_raw, p_c) in enumerate(indexed_pairs):
                x1, x2 = group_labels.index(str(g1)), group_labels.index(str(g2))
                y = y0 + i * step
                h = step * 0.22
                ax.plot(
                    [x1, x1, x2, x2], [y, y + h, y + h, y], color="black", linewidth=0.65, zorder=5
                )
                label = _signif_stars(p_c) if sig_format == "stars" else _format_p(p_c)
                ax.text(
                    (x1 + x2) / 2,
                    y + h + span * 0.01,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=_sub_fs(fontsize, 2),
                    color="black",
                    zorder=5,
                )
                stats_rows.append(
                    {
                        "group_a": str(g1),
                        "group_b": str(g2),
                        "test": test_norm,
                        "statistic": stat,
                        "p_value": p_raw,
                        "p_adj": float(p_c),
                        "stars": _signif_stars(p_c),
                    }
                )
            ax.set_ylim(top=y0 + len(valid_pairs) * step + step)

        ax.set_xticks(x)
        group_labels = [
            lbl.replace("_", " ") if lbl in MECHANISM_CLASS_COLORS else lbl for lbl in group_labels
        ]
        tick_labels = (
            [f"{lbl}\n(n={len(v)})" for lbl, v in zip(group_labels, values)]
            if show_n
            else group_labels
        )
        rotate_x = len(group_labels) > 4 or max((len(lbl) for lbl in group_labels), default=0) > 10
        ax.set_xticklabels(
            tick_labels,
            rotation=35 if rotate_x else 0,
            ha="right" if rotate_x else "center",
            fontsize=_sub_fs(fontsize, 1.5),
        )
        ax.set_ylabel(
            ylabel if ylabel is not None else _prettify_column_label(value_col), fontsize=fontsize
        )
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5), grid=False)
        ax.margins(x=max(0.04, 0.6 / max(len(groups), 1)))

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_stats:
            return fig, ax, pd.DataFrame(stats_rows)
        return fig, ax


def _contrast_text_color(color: Any) -> str:
    """White text on dark bar fills, dark text on light fills (WCAG luminance)."""
    try:
        r, g, b = mpl.colors.to_rgb(color)
    except Exception:
        return INK
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return "white" if luminance < 0.55 else INK


def composition_barplot(
    data: pd.DataFrame,
    groupby: str,
    hue: str,
    *,
    normalize: bool = True,
    order: Iterable[str] | None = None,
    hue_order: Iterable[str] | None = None,
    palette_name: str = "default",
    colors: Mapping[str, str] | None = None,
    bar_width: float = 0.7,
    show_values: bool = False,
    min_label_pct: float = 5.0,
    title: str | None = None,
    ylabel: str | None = None,
    legend_loc: str = "outside",
    return_table: bool = False,
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Stacked composition bar chart: the share (default) or count of each
    ``hue`` category within every level of ``groupby``.

    Modeled on SCP's ``CellStatPlot`` compositional bars. The flagship use in
    scATrans is a ``mechanism_class`` breakdown (transcription-driven /
    stabilization-driven / ambiguous / ...) across cell types, programs, or
    any other grouping — when ``hue`` values are scATrans mechanism-class
    labels, bar colors default automatically to the package's fixed
    label -> color mapping (:data:`MECHANISM_CLASS_COLORS`), so the same
    label always has the same color across figures regardless of which
    subset is present or its order in the data (pass ``colors=`` or a
    different ``palette_name`` to override).

    Parameters
    ----------
    data
        Long-format table containing both ``groupby`` and ``hue`` columns
        (e.g. a per-gene results/gene_table with ``mechanism_class``, or a
        :func:`scatrans.compare_de_across_groups` per-group gene table
        concatenated with a group column).
    groupby
        Column defining the bars (x-axis), e.g. ``"cell_type"``.
    hue
        Categorical column whose composition is shown within each bar, e.g.
        ``"mechanism_class"``.
    normalize
        If True (default), stack to 100% per bar (share). If False, stack raw
        counts (like :func:`de_summary_barplot`'s ``"stacked"`` mode, but for
        an arbitrary number of categories instead of just up/down).
    order, hue_order
        Explicit ordering for groups / hue categories. Default: categorical
        order if the column is a pandas Categorical, else first-seen order.
    show_values
        Annotate each segment with its percentage (or count). Segments below
        ``min_label_pct`` (percent of the bar, only meaningful when
        ``normalize=True``) are left unlabeled to avoid clutter.
    legend_loc
        Any matplotlib legend ``loc`` string, or ``"outside"`` (default) to
        place a frameless legend to the right of the axes.
    return_table
        If True, return ``(fig, ax, table)`` where ``table`` is the
        group x hue matrix actually plotted (percentages or counts).

    Examples
    --------
    >>> scat.pl.composition_barplot(
    ...     gene_table, groupby="cell_type", hue="mechanism_class",
    ... )
    """
    with _style_context_if(use_style, context):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
        )

        placeholder = _placeholder_for_unplottable(
            data,
            [groupby, hue],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No data to plot",
        )
        if placeholder is not None:
            fig, ax0, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return (fig, ax0, pd.DataFrame()) if return_table else (fig, ax0)

        df = data[[groupby, hue]].dropna()
        if df.empty:
            fig, ax0 = _empty_placeholder_fig("No data to plot", figsize=figsize, dpi=dpi)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return (fig, ax0, pd.DataFrame()) if return_table else (fig, ax0)

        present_groups = set(df[groupby])
        if order is not None:
            groups = [g for g in order if g in present_groups]
        else:
            groups = _categorical_or_unique(df[groupby])

        present_hues = set(df[hue])
        if hue_order is not None:
            hues = [h for h in hue_order if h in present_hues]
        else:
            hues = _categorical_or_unique(df[hue])

        counts = pd.crosstab(df[groupby], df[hue]).reindex(index=groups, columns=hues, fill_value=0)
        if normalize:
            row_sums = counts.sum(axis=1).replace(0, np.nan)
            plot_df = counts.div(row_sums, axis=0) * 100.0
            ylab = ylabel or "Percentage (%)"
        else:
            plot_df = counts.astype(float)
            ylab = ylabel or "Count"
        plot_df = plot_df.fillna(0.0)

        hue_labels = [str(h) for h in hues]
        if colors is not None:
            face_colors = [colors.get(h, GRAY) for h in hues]
        elif palette_name == "default" and set(hue_labels) <= set(MECHANISM_CLASS_COLORS):
            face_colors = [MECHANISM_CLASS_COLORS[h] for h in hue_labels]
        else:
            face_colors = palette(palette_name, n=len(hues))

        auto_figsize = (
            max(figsize[0], (0.5 * len(groups) + 1.8) * min(1.0, fontsize / 10)),
            figsize[1],
        )
        if ax is None:
            fig, ax = plt.subplots(figsize=auto_figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        segment_labels: list = []
        shown_labels = [
            h.replace("_", " ") if h in MECHANISM_CLASS_COLORS else h for h in hue_labels
        ]
        for h_raw, h, c in zip(hues, shown_labels, face_colors):
            vals = plot_df[h_raw].to_numpy(dtype=float)
            bars = ax.bar(
                x,
                vals,
                bar_width,
                bottom=bottom,
                label=h,
                color=c,
                edgecolor="white",
                linewidth=0.4,
                zorder=3,
            )
            if show_values:
                if normalize:
                    seg_labels = [f"{v:.0f}%" if v >= min_label_pct else "" for v in vals]
                else:
                    seg_labels = [_bar_label_nonzero(v) for v in vals]
                seg_texts = ax.bar_label(
                    bars,
                    labels=seg_labels,
                    label_type="center",
                    fontsize=_sub_fs(fontsize, 3),
                    color=_contrast_text_color(c),
                )
                segment_labels.append((bars, seg_texts))
            bottom += vals

        ax.set_xticks(x)
        tilt = len(groups) > 4 or max(len(str(g)) for g in groups) > 10
        ax.set_xticklabels(
            [str(g) for g in groups],
            rotation=35 if tilt else 0,
            ha="right" if tilt else "center",
            fontsize=_sub_fs(fontsize, 1.5),
        )
        ax.set_ylabel(ylab, fontsize=fontsize)
        if normalize:
            ax.set_ylim(0, 100)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )

        if legend_loc == "outside":
            ax.legend(
                frameon=False,
                fontsize=_sub_fs(fontsize, 1),
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                handlelength=0.9,
                handletextpad=0.4,
                title=_prettify_column_label(hue),
                title_fontsize=_sub_fs(fontsize, 1),
            )
        else:
            ax.legend(
                frameon=False,
                fontsize=_sub_fs(fontsize, 1),
                loc=legend_loc,
                handlelength=0.9,
                handletextpad=0.4,
            )
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 2), grid=False)
        ax.margins(x=max(0.04, 0.6 / max(len(groups), 1)))
        _hide_cramped_bar_labels(ax, segment_labels)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_table:
            return fig, ax, plot_df
        return fig, ax


def active_score_rankplot(
    results_df,
    top_n=_DEFAULT_TOP_N_RANK,
    save_path=None,
    ax=None,
    dpi=_DEFAULT_DPI,
    show: bool = True,
    use_style: bool = False,
    fontsize: float | int = _DEFAULT_FONTSIZE,
    label_fontsize: float | None = None,
    figsize: tuple[float, float] | None = None,
    context: str | None = None,
    **kwargs,
):
    """
    Horizontal ranked barplot of top active scores (publication-friendly).

    Improvements inspired by omicverse bulk/perturbation ranked visualizations:
    - Gradient coloring by active_score magnitude.
    - Clean despine + optional outward spines via setup_ax(outward=...).
    - Value annotations on bars.
    - Good `ax=` embedding support and constrained layout.

    For richer single-gene context prefer `pl.comet_plot` or `pl.volcano_plot`.
    """
    logger.info("Generating active score rank plot...")
    with _style_context_if(use_style, context):
        _fs0 = float(fontsize)
        _fig0 = figsize if figsize is not None else (6.0, max(3.5, 0.32 * int(top_n)))
        _fig0, dpi, fontsize, label_fontsize = _resolve_display_params(
            context,
            figsize=_fig0,
            dpi=dpi,
            fontsize=_fs0,
            label_fontsize=label_fontsize,
            default_figsize=(6.0, max(3.5, 0.32 * int(top_n))),
            single_column=True,
        )
        figsize = _fig0

        if results_df is None or results_df.empty:
            logger.warning("No results to plot.")
            fig, ax = _empty_placeholder_fig("No results to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        _require_columns(results_df, ["active_score"], "active_score_rankplot")

        plot_df = results_df.copy()
        plot_df["active_score"] = pd.to_numeric(plot_df["active_score"], errors="coerce")
        plot_df = plot_df.dropna(subset=["active_score"])

        if plot_df.empty:
            logger.warning("No valid numeric active_score values to plot.")
            fig, ax = _empty_placeholder_fig("No valid active_score values")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # nlargest returns highest first. seaborn.barplot draws the first category
        # at the top of the y-axis, so keep this order: rank #1 appears at the top.
        plot_df = plot_df.nlargest(top_n, "active_score")

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created = True
        else:
            fig = ax.figure
            _created = False

        # Gradient coloring by score (journal sequential map, or diverging if signed)
        _register_scat_colormaps()
        scores = plot_df["active_score"].to_numpy(dtype=float)
        labels = [str(idx) for idx in plot_df.index]
        y_pos = np.arange(len(plot_df))
        cmap_name = kwargs.get("cmap", _DEFAULT_CMAP_SEQUENTIAL)
        norm = check_colornorm(
            vmin=kwargs.get("vmin"),
            vmax=kwargs.get("vmax"),
            vcenter=kwargs.get("vcenter"),
            values=scores,
        )
        if norm is None:
            norm = Normalize(vmin=0.0, vmax=1.0)
        _cmap = plt.get_cmap(cmap_name)
        colors = [_cmap(float(v)) for v in norm(scores)]

        patches = ax.barh(
            y_pos,
            scores,
            height=0.72,
            color=colors,
            edgecolor="none",
            zorder=3,
        )
        ax.xaxis.grid(True, linestyle=":", color="#E0E0E0", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontstyle="italic")
        ax.invert_yaxis()  # rank #1 at top

        # Add value labels on bars with right-margin padding so labels never clip.
        score_min = float(np.nanmin(scores))
        score_max = float(np.nanmax(scores))
        x_range = (score_max - score_min) if score_max > score_min else max(abs(score_max), 1.0)
        offset = 0.02 * x_range
        for bar, val in zip(patches, scores):
            if val >= 0:
                x = val + offset
                ha = "left"
            else:
                x = val - offset
                ha = "right"
            ax.text(
                x,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}",
                va="center",
                ha=ha,
                fontsize=_sub_fs(fontsize, 2),
                color=INK,
            )

        ax.margins(x=0.14)
        ax.set_xlabel("Active score", fontsize=fontsize)
        ax.set_ylabel("")
        ax.set_title(
            kwargs.get("title", "Top active drivers"),
            fontsize=fontsize + 0.5,
            pad=6,
            fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
        )
        setup_ax(ax, labelsize=fontsize, ticksize=_sub_fs(fontsize, 1.5))
        ax.xaxis.grid(True, linestyle=":", color="#E0E0E0", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)
        # Apply explicit y-tick label_fontsize AFTER setup_ax so it is never overwritten.
        ax.tick_params(axis="y", labelsize=_gene_label_fontsize(label_fontsize, fontsize))

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax
