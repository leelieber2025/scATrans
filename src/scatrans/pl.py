"""
scATrans plotting module.

Utilities for generating clear, publication-suitable figures for active
transcription analysis results (volcano/comet, enrichment dotplots, rank plots,
bias diagnostics, phase portraits, heatmaps, etc.). The default style aims for
clean vector output (PDF/SVG), minimal non-data ink, and readable labels
suitable for scientific journals.

Design and implementation details draw from high-quality patterns in:

- **cnsplots** (https://github.com/faridrashidi/cnsplots) — Cell/Nature/Science
  journal aesthetics: fine spines, compact ticks, curated qualitative palettes
  (Nature / Cell / Science / Okabe–Ito / Tol), diverging colormaps, panel labels
- OmicVerse (https://github.com/omicverse/omicverse) and gseapy — constrained
  layout, ``s=`` size control, dense-scatter diagnostics, ranked barplots
- ggVolcano — two-sided volcano color conventions
- Scanpy (``settings._vector_friendly`` / ``sc.set_figure_params(vector_friendly=...)``)
  — rasterizing dense scatter clouds on vector export while keeping text/axes vector
- SCP (https://zhanghao-njmu.github.io/SCP/) — ``FeatureStatPlot``-style grouped
  violin/box/bar comparisons with pairwise significance brackets (:func:`group_stat_plot`)

Internal `set_style()` is called by plotting functions **only when use_style=True**.
Default is now use_style=False to avoid surprising global rcParams changes in notebooks
and shared environments.

- To get the package publication style automatically, either:
  * pass use_style=True to a plotting call, or
  * call `scat.pl.set_style()` once yourself early in the script/notebook, or
  * use `with scat.pl.style_context(...): ...` (recommended for scoped, no side effects).
- All plotting functions still respect use_style= , ax=, figsize=, save_path=, show= for
  consistency.
- Display defaults are notebook-oriented (dpi=150, modest figsize/fonts). Pass
  ``context="paper"`` or ``context="cns"`` on major plotters for journal-sized
  defaults, or override kwargs. ``save_path`` always writes at least 300 dpi.
- PDF/PS/SVG export keeps **editable text** (TrueType fonttype 42 / SVG as
  ``<text>``), even when ``use_style=False``. Raster formats (PNG) still
  flatten glyphs. Prefer ``save_path="fig.pdf"`` or :func:`savefig`.
- **Vector-friendly mode is on by default** (``set_vector_friendly()``, scanpy-
  style): dense gene/cell scatter clouds (``volcano_plot``, ``comet_plot``,
  ``volcano_3d``, ``bias_diagnostic_plot``, ``velocity_phase_portraits``,
  ``gamma_shrinkage_plot``) are rasterized to a high-resolution bitmap layer
  when saved as PDF/SVG/EPS, while axes, legends, colorbars, and all text stay
  real editable vector content. Disable with
  ``scat.pl.set_vector_friendly(False)`` (or scope it with
  ``vector_friendly_context(False)``) to keep every point a real vector path.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Iterable, Mapping
from contextlib import contextmanager, nullcontext, suppress
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.rcsetup import cycler
from scipy import sparse

from ._utils import (
    LEGACY_VELOCITY_DELTA_COL,
    LEGACY_VELOCITY_RESIDUAL_COL,
    UNSPLICED_EXCESS_DELTA_COL,
    UNSPLICED_EXCESS_RESIDUAL_COL,
    _categorical_or_unique,
    _resolve_results_column,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ---------------------------------------------------------------------------
# Display defaults (notebook / RTD friendly). Journal export: context="paper"
# or context="cns" (Cell/Nature/Science multi-panel), or save_path= (always
# written at least at _DEFAULT_SAVE_DPI).
# ---------------------------------------------------------------------------
_DEFAULT_DPI = 150
_DEFAULT_SAVE_DPI = 300
_DEFAULT_FONTSIZE = 10
_DEFAULT_LABEL_FONTSIZE = 8
_DEFAULT_FIGSIZE = (6.0, 4.5)
_DEFAULT_FIGSIZE_WIDE = (9.0, 4.0)
_DEFAULT_FIGSIZE_TALL = (6.5, 6.0)
_DEFAULT_TOP_N_COMET = 8
_DEFAULT_TOP_N_VOLCANO = 6
_DEFAULT_TOP_N_RANK = 15
_DEFAULT_TOP_N_ENRICH = 12
# Continuous defaults (Science / cnsplots diverging & sequential maps)
_DEFAULT_CMAP_DIVERGING = "scat_BuRd"
_DEFAULT_CMAP_SEQUENTIAL = "scat_ScienceBlue"
_DEFAULT_POINT_EDGE = "none"  # soft dense clouds; set "#444444" for outlines
_DEFAULT_POINT_EDGEWIDTH = 0.0
_DEFAULT_REF_LINE = "#8C8C8C"

# Preferred common English sans-serif stack: Arial & Helvetica first (universal
# Science/Nature/Cell standard), followed by metric-identical Linux/HPC
# substitutes (Liberation Sans = Arial metrics, Nimbus Sans = Helvetica metrics).
_SANS_FONTS: list[str] = [
    "Arial",
    "Helvetica",
    "Helvetica Neue",
    "Liberation Sans",
    "Nimbus Sans",
    "DejaVu Sans",
]

# Matplotlib's default pdf/ps fonttype 3 converts glyphs to Type 3 bitmaps /
# paths that Illustrator, Inkscape, and Affinity cannot edit as text.
# Type 42 embeds TrueType; SVG "none" keeps <text> instead of outlines.
_VECTOR_TEXT_RC: dict[str, object] = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "mathtext.default": "regular",
}

# Vector-friendly export (scanpy ``settings._vector_friendly`` /
# ``sc.set_figure_params(vector_friendly=...)`` pattern): dense point clouds
# (volcano/comet/phase-portrait gene or cell scatters) are rasterized into a
# high-resolution bitmap layer at export time, while axes, ticks, legends,
# colorbars, and text stay real vector objects — matplotlib's ``rasterized=``
# scatter kwarg only flattens the marked ``PathCollection`` artist, so nothing
# else in the same PDF/SVG/EPS is affected. On by default.
_VECTOR_FRIENDLY: bool = True

_CONTEXT_PRESETS: dict[str, dict[str, object]] = {
    "notebook": {
        "figsize": _DEFAULT_FIGSIZE,
        "dpi": _DEFAULT_DPI,
        "fontsize": _DEFAULT_FONTSIZE,
        "label_fontsize": _DEFAULT_LABEL_FONTSIZE,
    },
    "paper": {
        "figsize": (7.2, 5.4),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 9,
        "label_fontsize": 7.5,
    },
    # AAAS / Science compact journal panel (1.5-column / 89 mm width)
    "science": {
        "figsize": (3.5, 2.8),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 8,
        "label_fontsize": 6.5,
    },
    # Compact Cell/Nature/Science multi-panel panels (inspired by cnsplots)
    "cns": {
        "figsize": (3.5, 3.0),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 8,
        "label_fontsize": 6.5,
    },
}


# ---------------------------------------------------------------------------
# Color system inspired by cnsplots (journal qualitative + custom continuous)
# https://github.com/faridrashidi/cnsplots — BSD-3-Clause; hex values reimplemented
# here without the palettable dependency so scatrans stays lightweight.
# ---------------------------------------------------------------------------
# Named accents (Ecotyper1-adjacent; good for categorical highlights)
RED = "#D6372E"
BLUE = "#5189BB"
GREEN = "#70B460"
PURPLE = "#985EA8"
ORANGE = "#F08F35"
YELLOW = "#FADD4B"
GRAY = "#A3A3A3"
TEAL = "#00A087"
INK = "#111111"

_QUALITATIVE_PALETTES: dict[str, list[str]] = {
    # Default categorical cycle (Ecotyper1-like, cnsplots default)
    "default": [
        RED,
        BLUE,
        GREEN,
        PURPLE,
        ORANGE,
        YELLOW,
        GRAY,
        "#B7D3E5",
        "#E6D8C2",
    ],
    "ecotyper1": [
        RED,
        BLUE,
        GREEN,
        PURPLE,
        ORANGE,
        YELLOW,
        GRAY,
        "#B7D3E5",
        "#E6D8C2",
    ],
    # ggsci / journal-inspired qualitative sets
    "nature": [
        "#E64B35",
        "#4DBBD5",
        "#00A087",
        "#3C5488",
        "#F39B7F",
        "#8491B4",
        "#91D1C2",
        "#DC0000",
        "#7E6148",
        "#B09C85",
    ],
    "cell": [
        "#C84C3A",
        "#2F7E8F",
        "#E1A22E",
        "#4E5A8A",
        "#5F9862",
        "#D07A6A",
        "#8B6FA8",
        "#7B8C9E",
        "#B85F7A",
        "#6B6B6B",
    ],
    "science": [
        "#3B4992",
        "#EE0000",
        "#008B45",
        "#631879",
        "#008280",
        "#BB0021",
        "#5F559B",
        "#A20056",
        "#808180",
        "#1B1919",
    ],
    "nejm": [
        "#BC3C29",
        "#0072B5",
        "#E18727",
        "#20854E",
        "#7876B1",
        "#6F99AD",
        "#FFDC91",
        "#EE4C97",
    ],
    "lancet": [
        "#00468B",
        "#ED0000",
        "#42B540",
        "#0099B4",
        "#925E9F",
        "#FDAF91",
        "#AD002A",
        "#ADB6B6",
        "#1B1919",
    ],
    "jama": [
        "#374E55",
        "#DF8F44",
        "#00A1D5",
        "#B24745",
        "#79AF97",
        "#6A6599",
        "#80796B",
    ],
    "jco": [
        "#0073C2",
        "#EFC000",
        "#868686",
        "#CD534C",
        "#7AA6DC",
        "#003C67",
        "#8F7700",
        "#3B3B3B",
        "#A73030",
        "#4A6990",
    ],
    "okabe_ito": [
        "#E69F00",
        "#56B4E9",
        "#009E73",
        "#F0E442",
        "#0072B2",
        "#D55E00",
        "#CC79A7",
        "#000000",
    ],
    "tol_bright": [
        "#4477AA",
        "#EE6677",
        "#228833",
        "#CCBB44",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    ],
    "tol_muted": [
        "#332288",
        "#88CCEE",
        "#44AA99",
        "#117733",
        "#999933",
        "#DDCC77",
        "#CC6677",
        "#882255",
        "#AA4499",
        "#DDDDDD",
    ],
    # scATrans domain: down / ns / up (volcano categories)
    "volcano": ["#5189BB", GRAY, RED],
    "mechanism": ["#3C5488", "#00A087", "#E64B35", "#F39B7F", GRAY],
}

# Fixed label -> color mapping for scATrans mechanism_class values (same hexes
# as the "mechanism" qualitative palette, in the canonical order emitted by
# tl.annotate_mechanism_class). Plots that group/color by mechanism_class
# (e.g. group_stat_plot, composition_barplot) use this automatically so the
# same label always gets the same color across figures, independent of which
# subset of labels is present or what order they appear in the data.
MECHANISM_CLASS_COLORS: dict[str, str] = {
    "transcription-driven": "#3C5488",
    "stabilization-driven": "#00A087",
    "ambiguous": "#E64B35",
    "unclassified_down": "#F39B7F",
    "unknown": GRAY,
}

_CONTINUOUS_CMAP_DATA: dict[str, list[list[float]]] = {
    # Blue–white–red diverging (cnsplots BuRd_custom style)
    "scat_BuRd": [
        [0.0588, 0.3412, 0.6157],
        [0.1843, 0.4471, 0.7059],
        [0.3451, 0.5529, 0.7843],
        [0.5412, 0.6902, 0.8667],
        [0.7294, 0.8275, 0.9333],
        [0.8863, 0.9255, 0.9765],
        [1.0000, 1.0000, 1.0000],
        [0.9882, 0.9020, 0.8863],
        [0.9412, 0.7412, 0.6980],
        [0.8745, 0.5255, 0.4706],
        [0.7961, 0.3137, 0.2784],
        [0.7137, 0.1216, 0.1686],
        [0.6196, 0.0588, 0.1373],
    ],
    # Warm cream–yellow–orange–crimson sequential (visible low-end floor on white)
    "scat_YlOrRd": [
        [0.97, 0.94, 0.86],
        [0.99, 0.87, 0.62],
        [0.99, 0.72, 0.36],
        [0.96, 0.50, 0.18],
        [0.88, 0.24, 0.12],
        [0.73, 0.06, 0.13],
        [0.48, 0.01, 0.11],
    ],
    # Yellow–green–blue sequential (enrichment-friendly, visible floor on white)
    "scat_YlGnBu": [
        [0.91, 0.95, 0.84],
        [0.74, 0.89, 0.72],
        [0.48, 0.80, 0.74],
        [0.25, 0.68, 0.77],
        [0.14, 0.52, 0.75],
        [0.14, 0.35, 0.65],
        [0.05, 0.17, 0.48],
    ],
    # AAAS / Science-style sequential navy (crisp, high-contrast on white)
    "scat_ScienceBlue": [
        [0.88, 0.91, 0.96],
        [0.70, 0.78, 0.90],
        [0.49, 0.61, 0.81],
        [0.32, 0.44, 0.69],
        [0.23, 0.29, 0.57],
        [0.14, 0.17, 0.40],
        [0.07, 0.09, 0.24],
    ],
    # AAAS / Science-style sequential crimson (for unipolar positive scores)
    "scat_ScienceRed": [
        [0.96, 0.91, 0.88],
        [0.95, 0.77, 0.69],
        [0.91, 0.57, 0.46],
        [0.84, 0.34, 0.27],
        [0.73, 0.11, 0.15],
        [0.55, 0.02, 0.11],
        [0.36, 0.00, 0.08],
    ],
}

_CMAPS_REGISTERED = False


def _register_scat_colormaps() -> None:
    """Register scatrans continuous colormaps once (safe to call repeatedly)."""
    global _CMAPS_REGISTERED
    if _CMAPS_REGISTERED:
        return
    for name, data in _CONTINUOUS_CMAP_DATA.items():
        if name not in mpl.colormaps:
            cmap = LinearSegmentedColormap.from_list(name, data, N=256)
            mpl.colormaps.register(cmap, name=name)
            # reverse alias
            rev = f"{name}_r"
            if rev not in mpl.colormaps:
                mpl.colormaps.register(cmap.reversed(), name=rev)
    _CMAPS_REGISTERED = True


def list_palettes() -> list[str]:
    """Return available qualitative palette names (plus continuous cmap names)."""
    _register_scat_colormaps()
    return sorted(_QUALITATIVE_PALETTES) + sorted(_CONTINUOUS_CMAP_DATA)


def palette(name: str = "default", n: int | None = None) -> list[str]:
    """
    Return a qualitative hex color list by name.

    Names include journal-inspired sets also used by cnsplots / ggsci:
    ``nature``, ``cell``, ``science``, ``nejm``, ``lancet``, ``jama``, ``jco``,
    ``okabe_ito``, ``tol_bright``, ``tol_muted``, ``ecotyper1`` / ``default``,
    ``volcano``, ``mechanism``.

    Parameters
    ----------
    name
        Palette key (case-insensitive; hyphens/spaces accepted).
    n
        If given, cycle or truncate to this many colors.
    """
    key = str(name).lower().strip().replace("-", "_").replace(" ", "_")
    aliases = {
        "npg": "nature",
        "ggsci_npg": "nature",
        "eco": "ecotyper1",
        "cns": "nature",
        "okabeito": "okabe_ito",
        "colorblind": "okabe_ito",
        "tol": "tol_bright",
    }
    key = aliases.get(key, key)
    if key not in _QUALITATIVE_PALETTES:
        raise ValueError(f"Unknown palette {name!r}. Available: {sorted(_QUALITATIVE_PALETTES)}")
    colors = list(_QUALITATIVE_PALETTES[key])
    if n is None:
        return colors
    if n <= 0:
        raise ValueError("n must be positive")
    if n <= len(colors):
        return colors[:n]
    warnings.warn(
        f"palette {name!r} has {len(colors)} colors but n={n} was requested; "
        "colors will cycle and some categories will share a color.",
        UserWarning,
        stacklevel=2,
    )
    return [colors[i % len(colors)] for i in range(n)]


_PVALUE_COLOR_ALIASES = {
    "p.adjust",
    "adjusted p-value",
    "padj",
    "p_adj",
    "pvalue",
    "p_value",
    "p.value",
    "pval",
    "p-value",
    "fdr",
    "fdr_qval",
    "fdr q-val",
    "qvalue",
    "q_value",
    "q.val",
}

_CBAR_NEGLOG10_PADJ = r"$-\log_{10}(\mathrm{adj.}\ P)$"


def _make_diverging_norm(values, vcenter: float = 0.0):
    """Return TwoSlopeNorm centered at *vcenter* when finite values span it."""
    arr = np.asarray(pd.to_numeric(values, errors="coerce"), dtype=float)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return None
    vmin, vmax = float(fin.min()), float(fin.max())
    if vmin < vcenter < vmax:
        return TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    if vmin == vmax:
        return Normalize(vmin=vmin - 1.0, vmax=vmax + 1.0)
    return Normalize(vmin=vmin, vmax=vmax)


def _as_text_series(s: pd.Series) -> pd.Series:
    """Stringify a label column, mapping NA to "" (pandas 3 leaves NA after astype(str))."""
    return s.map(lambda v: "" if pd.isna(v) else str(v)).astype(str).str.strip()


def _is_pvalue_color_column(name) -> bool:
    """True when *name* is a p / FDR / q-value column that should be plotted as -log10."""
    if name is None:
        return False
    return str(name).strip().lower() in _PVALUE_COLOR_ALIASES


def _enrichment_color_values(raw, source_name=None):
    """Return (array, colorbar_label) for enrichment coloring.

    p-value-like columns are converted to ``-log10(p)`` so larger values (darker
    on a sequential map such as ``scat_YlGnBu``) are more significant.
    """
    vals = pd.to_numeric(raw, errors="coerce")
    if _is_pvalue_color_column(source_name):
        plotted = np.asarray(_safe_neg_log10(vals), dtype=float)
        return plotted, _CBAR_NEGLOG10_PADJ
    return np.asarray(vals, dtype=float), (str(source_name) if source_name is not None else None)


def colors_from_uns(
    adata,
    groupby: str,
    *,
    categories=None,
    palette_name: str = "default",
) -> list[str]:
    """Return per-category colors, preferring ``adata.uns[f"{groupby}_colors"]``.

    Follows the scanpy convention so plots stay consistent with UMAP / violin /
    dotplot coloring. Missing or incomplete uns colors fall back to
    :func:`palette`.
    """
    if categories is not None:
        cats = [str(c) for c in list(categories)]
    elif groupby in getattr(adata, "obs", {}):
        ser = adata.obs[groupby]
        if isinstance(ser.dtype, pd.CategoricalDtype):
            cats = [str(c) for c in ser.cat.categories]
        else:
            cats = [str(c) for c in pd.Index(ser.dropna().unique())]
    else:
        cats = []

    uns = getattr(adata, "uns", None) or {}
    stored = uns.get(f"{groupby}_colors")
    if stored is not None and len(list(stored)) > 0:
        stored_list = [str(c) for c in list(stored)]
        if not cats:
            return stored_list
        if len(stored_list) >= len(cats):
            return stored_list[: len(cats)]
        extra = palette(palette_name, n=len(cats) - len(stored_list))
        return stored_list + list(extra)
    if not cats:
        return []
    return palette(palette_name, n=len(cats))


def get_cmap(name: str | None = None):
    """Resolve a continuous colormap (registers scatrans maps on first use)."""
    _register_scat_colormaps()
    if name is None:
        name = _DEFAULT_CMAP_DIVERGING
    return mpl.colormaps[name]


def _normalize_plot_context(context: str | None) -> str | None:
    if context is None:
        return None
    key = str(context).lower().strip()
    aliases = {
        "nb": "notebook",
        "screen": "notebook",
        "default": "notebook",
        "print": "paper",
        "publication": "paper",
        "pub": "paper",
        "journal": "paper",
        "aaas": "science",
        "nature": "cns",
        "cell": "cns",
        "multipanel": "cns",
    }
    key = aliases.get(key, key)
    if key not in _CONTEXT_PRESETS:
        raise ValueError(
            f"context must be one of {sorted(_CONTEXT_PRESETS)}, or None; got {context!r}"
        )
    return key


def _resolve_display_params(
    context: str | None,
    *,
    figsize: tuple[float, float] | None,
    dpi: int | None,
    fontsize: float | int | None,
    label_fontsize: float | None = None,
    default_figsize: tuple[float, float] = _DEFAULT_FIGSIZE,
) -> tuple[tuple[float, float], int, float, float]:
    """Apply optional context pack; preserve explicit caller overrides and rcParams."""
    ctx = _normalize_plot_context(context)
    if ctx is not None:
        pack = _CONTEXT_PRESETS[ctx]
        if figsize is None or figsize == default_figsize:
            figsize = pack["figsize"]  # type: ignore[assignment]
        if dpi is None or dpi == _DEFAULT_DPI:
            dpi = int(pack["dpi"])  # type: ignore[call-overload]
        if fontsize is None or fontsize == _DEFAULT_FONTSIZE:
            fontsize = float(pack["fontsize"])  # type: ignore[arg-type]
        if label_fontsize is None:
            label_fontsize = float(pack["label_fontsize"])  # type: ignore[arg-type]
    if figsize is None:
        figsize = default_figsize
    if dpi is None:
        dpi = int(mpl.rcParams.get("figure.dpi", _DEFAULT_DPI))
    if fontsize is None:
        rc_fs = mpl.rcParams.get("axes.labelsize", _DEFAULT_FONTSIZE)
        fontsize = float(rc_fs) if isinstance(rc_fs, (int, float)) else float(_DEFAULT_FONTSIZE)
    if label_fontsize is None:
        label_fontsize = max(6.0, float(fontsize) - 1.5)
    return figsize, int(dpi), float(fontsize), float(label_fontsize)


def _gene_label_fontsize(label_fontsize: float | None, fontsize: float) -> float:
    if label_fontsize is not None:
        return float(label_fontsize)
    return max(6.0, float(fontsize) - 1.5)


def set_style(
    fontfamily="sans-serif",
    fonts=None,
    linewidth=0.6,
    labelsize=8.5,
    titlesize=9.0,
    ticksize=7.5,
    legendsize=7.5,
    dpi_preview=150,
    dpi_save=300,
    palette_name: str = "science",
    color_map: str | None = None,
    title_fontweight: str | int = "normal",
    vector_friendly: bool | None = None,
    **kwargs,
):
    """
    Apply a clean, publication-ready journal style (Science / AAAS inspired).

    Visual defaults follow Science / Cell / Nature publication standards:

    - Crisp black spines (0.6 pt) with top/right hidden
    - Short outward ticks (length 2.5 pt, width 0.6 pt)
    - Helvetica / Arial with Nimbus Sans & Liberation Sans Linux fallbacks
    - Sans-serif mathtext matching body typography; PDF Type 42 + SVG ``<text>``
    - Regular-weight axis/tick/title typography (bold reserved for panel letters)
    - Curated AAAS / Science qualitative palette (``palette_name="science"``)
    - Frameless compact legends, no background grid, pure white canvas
    - Editable vector export for Illustrator / Affinity / Inkscape

    Call once near the beginning of a script/notebook, or use
    ``use_style=True`` / ``style_context()`` for scoped application.
    See also :func:`set_science_style` and :func:`set_nature_style`.
    """
    if vector_friendly is not None:
        set_vector_friendly(vector_friendly)
    _register_scat_colormaps()
    if fonts is None:
        fonts = list(_SANS_FONTS)
    if color_map is None:
        color_map = _DEFAULT_CMAP_SEQUENTIAL
    try:
        cycle_colors = palette(palette_name)
    except ValueError:
        logger.warning("Unknown palette_name=%r; falling back to 'science'.", palette_name)
        cycle_colors = palette("science")

    # Apply seaborn base theme FIRST so our explicit publication rcParams below
    # are never clobbered (sns.set_style("white") resets xtick.bottom/ytick.left
    # to False, edgecolor to '.15', and overwrites font.sans-serif).
    sns.set_style(
        "white",
        {
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": linewidth,
        },
    )
    with suppress(Exception):
        sns.set_palette(cycle_colors)

    rc_updates = {
        "font.family": fontfamily,
        "font.sans-serif": fonts,
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "mathtext.sf": "sans",
        "mathtext.cal": "sans",
        "mathtext.tt": "monospace",
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": "black",
        "axes.linewidth": linewidth,
        "axes.edgecolor": "black",
        "axes.labelcolor": "black",
        "axes.labelweight": "normal",
        "axes.labelpad": 3.0,
        "axes.titlepad": 5.0,
        "axes.titleweight": title_fontweight,
        "axes.xmargin": 0.05,
        "axes.ymargin": 0.05,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": linewidth,
        "ytick.major.width": linewidth,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.0,
        "ytick.major.pad": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.bottom": True,
        "ytick.left": True,
        "legend.frameon": False,
        "legend.markerscale": 0.8,
        "legend.handlelength": 1.0,
        "legend.handleheight": 0.7,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "figure.dpi": dpi_preview,
        "savefig.dpi": dpi_save,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "savefig.transparent": False,
        "axes.titlesize": titlesize,
        "axes.labelsize": labelsize,
        "xtick.labelsize": ticksize,
        "ytick.labelsize": ticksize,
        "legend.fontsize": legendsize,
        "legend.title_fontsize": labelsize,
        "figure.titlesize": titlesize + 1,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=cycle_colors),
        "image.cmap": color_map,
        "lines.linewidth": 1.0,
        "lines.markersize": 4.0,
        "patch.linewidth": 0.5,
    }
    rc_updates.update(kwargs)
    mpl.rcParams.update(rc_updates)  # type: ignore[arg-type]  # rcParams keys are a dynamic Literal union in mpl stubs


@contextmanager
def style_context(**kwargs):
    """
    Context manager for temporary style application (restores rcParams, seaborn, and vector_friendly).
    """
    global _VECTOR_FRIENDLY
    original_sns = sns.axes_style()
    original_palette = sns.color_palette()
    original_vector_friendly = _VECTOR_FRIENDLY
    with mpl.rc_context():
        try:
            set_style(**kwargs)
            yield
        finally:
            with suppress(Exception):
                sns.set_style(original_sns)
                sns.set_palette(original_palette)
            _VECTOR_FRIENDLY = original_vector_friendly


def _style_context_if(use_style: bool):
    """Safe context (nullcontext when not using style)."""
    return style_context() if use_style else nullcontext()


def get_vector_friendly() -> bool:
    """Return whether dense scatter clouds are rasterized on vector export."""
    return _VECTOR_FRIENDLY


def set_vector_friendly(enabled: bool = True) -> None:
    """
    Globally toggle vector-friendly export (default: **on**).

    When enabled, the dense gene/cell scatter clouds in plots such as
    :func:`volcano_plot`, :func:`comet_plot`, :func:`volcano_3d`,
    :func:`bias_diagnostic_plot`, and :func:`velocity_phase_portraits` are
    rasterized to a bitmap layer when saved as PDF/SVG/EPS, while axes,
    ticks, legends, colorbars, and gene labels remain real editable vector
    text/paths. This is the same trick as ``scanpy.settings._vector_friendly``
    / ``sc.set_figure_params(vector_friendly=...)``: matplotlib's
    ``rasterized=True`` scatter kwarg only flattens the marked
    ``PathCollection``, not the rest of the figure. It keeps files with tens
    of thousands of points small and fast to open in Illustrator/Inkscape
    without sacrificing editable labels/axes.

    The rasterization resolution follows the ``dpi`` used at save time
    (:func:`savefig` / ``save_path=`` write at least 300 dpi by default), so
    the flattened points stay high-resolution.

    Pass ``enabled=False`` to keep every point as a real vector path instead
    (exact, infinitely zoomable, but slower to render and much larger files
    for dense clouds). PNG/JPEG/TIFF raster exports are unaffected either
    way — the whole figure is already a bitmap.

    See also :func:`vector_friendly_context` for a scoped override, and
    ``set_style(vector_friendly=...)`` to set it alongside other style
    defaults.
    """
    global _VECTOR_FRIENDLY
    _VECTOR_FRIENDLY = bool(enabled)


@contextmanager
def vector_friendly_context(enabled: bool = True):
    """Temporarily override :func:`set_vector_friendly` within a ``with`` block."""
    global _VECTOR_FRIENDLY
    previous = _VECTOR_FRIENDLY
    _VECTOR_FRIENDLY = bool(enabled)
    try:
        yield
    finally:
        _VECTOR_FRIENDLY = previous


def _rasterize_kwargs() -> dict:
    """``rasterized=`` kwarg for dense scatter clouds; see :func:`set_vector_friendly`."""
    return {"rasterized": _VECTOR_FRIENDLY}


def setup_ax(
    ax,
    *,
    labelsize: float | None = None,
    ticksize: float | None = None,
    title_fontweight: str | int | None = None,
    axes_linewidth: float = 0.6,
    despine: bool = True,
    outward: float | None = None,
    grid: bool = False,
) -> None:
    """
    Polish an existing axes to match Science / Cell / Nature journal styling.

    Useful after seaborn, scanpy, or ad-hoc matplotlib draws so spines, ticks,
    and label colors stay consistent.

    Parameters
    ----------
    outward
        If set (e.g. ``4``), offset left/bottom spines outward in points for a
        "floating axis" look. Default ``None`` keeps spines flush with the
        data box (recommended). Pass ``outward=4`` only when you want the gap.
    """
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for spine_name in ("top", "right", "bottom", "left"):
        ax.spines[spine_name].set_linewidth(axes_linewidth)
        ax.spines[spine_name].set_color("black")
    if outward is not None:
        if ax.spines["left"].get_visible():
            ax.spines["left"].set_position(("outward", outward))
        if ax.spines["bottom"].get_visible():
            ax.spines["bottom"].set_position(("outward", outward))
    tick_kwargs = {
        "axis": "both",
        "which": "major",
        "length": 2.5,
        "width": axes_linewidth,
        "pad": 2.0,
        "colors": "black",
        "direction": "out",
        "bottom": True,
        "left": True,
    }
    if ticksize is not None:
        tick_kwargs["labelsize"] = ticksize
    ax.tick_params(**tick_kwargs)
    if labelsize is not None:
        ax.xaxis.label.set_size(labelsize)
        ax.yaxis.label.set_size(labelsize)
    ax.xaxis.label.set_color("black")
    ax.yaxis.label.set_color("black")
    if ax.get_title():
        fw = (
            mpl.rcParams.get("axes.titleweight", "normal")
            if title_fontweight is None
            else title_fontweight
        )
        ax.title.set_fontweight(fw)
        ax.title.set_color("black")
    ax.grid(grid)
    if grid:
        ax.set_axisbelow(True)


def add_panel_label(
    ax,
    label: str = "A",
    *,
    fontsize: float = 9,
    fontweight: str | int = "bold",
    x: float = -0.12,
    y: float = 1.05,
    color: str = "black",
    **text_kwargs,
):
    """
    Add a bold multipanel letter (A, B, C, …) in axes coordinates.

    Inspired by cnsplots ``add_panel_label`` for journal multi-panel figures.
    Returns the matplotlib Text artist.
    """
    kw = {
        "transform": ax.transAxes,
        "fontsize": fontsize,
        "fontweight": fontweight,
        "color": color,
        "ha": "right",
        "va": "bottom",
        "clip_on": False,
    }
    kw.update(text_kwargs)
    return ax.text(x, y, str(label), **kw)


def _style_colorbar(cbar, *, labelsize: float | None = None) -> None:
    """Minimal colorbar polish: hide outline, thin ticks, black labels."""
    if cbar is None:
        return
    with suppress(Exception):
        cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=2.0, width=0.5, colors="black", labelsize=labelsize)
    with suppress(Exception):
        cbar.ax.yaxis.label.set_color("black")


def _scatter_edge_kwargs(
    edgecolors: str | None = None,
    linewidth: float | None = None,
) -> dict:
    """Shared scatter edge defaults (soft clouds by default)."""
    ec = _DEFAULT_POINT_EDGE if edgecolors is None else edgecolors
    lw = _DEFAULT_POINT_EDGEWIDTH if linewidth is None else linewidth
    return {"edgecolors": ec, "linewidths": lw}


def _maybe_repel_labels(
    texts: list,
    x: np.ndarray,
    y: np.ndarray,
    ax,
    *,
    label_repel: bool = True,
    max_avoid_points: int = 5000,
) -> None:
    """Apply adjustText when available; optional fallback with overlap warning.

    ``x``/``y`` are the full set of scatter-point coordinates that adjustText
    should steer labels away from (not just the labeled points themselves).
    adjustText builds a KDTree over these and runs ``query_pairs`` on them, which
    scales very poorly (memory blows up into the GBs, eventually raising
    ``MemoryError``) once there are tens of thousands of points — e.g. a
    genome-wide volcano plot with ~25-30k genes. Since these points are only
    used to *avoid* placing labels on top of them (not for exact rendering), we
    randomly subsample down to ``max_avoid_points`` when there are more than
    that, which keeps repelling effective without the memory blowup.
    """
    if not texts:
        return
    if not label_repel:
        return
    try:
        from adjustText import adjust_text
    except ImportError:
        logger.warning(
            "adjustText is not installed; gene labels may overlap. "
            "Install with: pip install adjustText — or pass label_repel=False."
        )
        return
    x = np.asarray(x)
    y = np.asarray(y)
    if x.size > max_avoid_points:
        logger.info(
            "%d points to avoid for label repelling exceeds max_avoid_points=%d; "
            "randomly subsampling to keep adjustText's memory usage bounded.",
            x.size,
            max_avoid_points,
        )
        rng = np.random.default_rng(0)
        idx = rng.choice(x.size, size=max_avoid_points, replace=False)
        x = x[idx]
        y = y[idx]
    adjust_text(
        texts,
        x=x,
        y=y,
        expand=(1.2, 1.3),
        arrowprops={"arrowstyle": "-", "color": "#555555", "lw": 0.45, "alpha": 0.85},
        ax=ax,
    )


@contextmanager
def _vector_text_save_context():
    """Temporarily force editable vector text in PDF/PS/SVG backends."""
    with mpl.rc_context(_VECTOR_TEXT_RC):
        yield


def savefig(
    fig,
    path,
    *,
    dpi: int | None = None,
    bbox_inches: str | None = "tight",
    transparent: bool | None = None,
    **kwargs,
) -> str:
    """
    Save a figure with publication-friendly **editable vector text**.

    PDF and PostScript embed TrueType fonts (``pdf.fonttype`` / ``ps.fonttype``
    42) so axis labels, tick labels, legends, and gene names remain real text
    in Adobe Illustrator, Inkscape, Affinity Designer, and similar editors.
    SVG keeps glyphs as ``<text>`` rather than converting them to paths.
    Raster formats (PNG, JPEG, TIFF) are unchanged — pixels cannot be edited
    as type.

    Use this instead of ``fig.savefig(...)`` when you built a figure with
    ``show=False`` and want the same export contract as ``save_path=``.
    Plotters that receive ``save_path`` already go through this helper.

    Parameters
    ----------
    fig
        A matplotlib ``Figure`` (or any object with ``savefig``).
    path
        Output path. The suffix selects the format (``.pdf``, ``.svg``,
        ``.png``, …).
    dpi
        Rasterization resolution for bitmaps and for ``rasterized=True``
        artists inside a vector file. Text itself is not rasterized in
        PDF/SVG.
    bbox_inches, transparent
        Forwarded to ``Figure.savefig``. ``bbox_inches`` defaults to
        ``"tight"``. ``transparent=None`` (the default) picks a format-aware
        background: raster formats (PNG, JPEG, TIFF) are saved opaque on
        white; vector formats (PDF, SVG, EPS) stay transparent so they can
        be composited. Pass ``True`` / ``False`` to override.
    **kwargs
        Additional ``Figure.savefig`` keyword arguments.

    Returns
    -------
    str
        The output path as a string.

    Examples
    --------
    >>> fig, ax = scat.pl.volcano_plot(results, show=False)
    >>> scat.pl.savefig(fig, "volcano.pdf")
    """
    from pathlib import Path

    save_kw: dict[str, Any] = dict(kwargs)
    if bbox_inches is not None:
        save_kw.setdefault("bbox_inches", bbox_inches)
    if dpi is not None:
        save_kw["dpi"] = dpi
    suffix = Path(str(path)).suffix.lower().lstrip(".")
    _RASTER_SUFFIXES = {"png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"}
    if transparent is None:
        # Raster: opaque white (transparent PNGs composite as black in many
        # viewers). Vector: transparent so the file can sit on any background.
        transparent = suffix not in _RASTER_SUFFIXES
    save_kw["transparent"] = transparent
    if not transparent:
        save_kw.setdefault("facecolor", "white")
        save_kw.setdefault("edgecolor", "white")
    with _vector_text_save_context():
        fig.savefig(path, **save_kw)
    return str(path if isinstance(path, (str, Path)) else path)


@contextmanager
def figure_export_context(
    directory: str,
    *,
    dpi: int = 300,
    fmt: str = "pdf",
    bbox_inches: str = "tight",
):
    """
    Context manager for batch-saving figures in multi-panel workflows.

    Vector formats (default ``fmt="pdf"``) keep text as editable TrueType.
    See :func:`savefig`.

    Example::

        with scat.pl.figure_export_context("figures/out") as export:
            fig, ax = scat.pl.comet_plot(all_results, show=False)
            export.save(fig, "comet")
            fig2, ax2 = scat.pl.volcano_plot(all_results, show=False)
            export.save(fig2, "volcano")
    """
    from pathlib import Path

    out_dir = Path(directory)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    class _Exporter:
        def save(self, fig, name: str) -> str:
            path = out_dir / f"{name}.{fmt}"
            savefig(fig, path, dpi=dpi, bbox_inches=bbox_inches)
            saved.append(str(path))
            return str(path)

    exporter = _Exporter()
    try:
        yield exporter
    finally:
        if saved:
            logger.info("figure_export_context: saved %d file(s) to %s", len(saved), out_dir)


def save_all_figures(
    figures: dict,
    directory: str,
    *,
    dpi: int = 300,
    fmt: str = "pdf",
    bbox_inches: str = "tight",
    close: bool = True,
) -> list[str]:
    """
    Batch-save a mapping of ``name -> matplotlib Figure``.

    Convenience wrapper around :func:`figure_export_context` for notebooks that
    already hold figure objects. Default ``fmt="pdf"`` keeps editable text
    (see :func:`savefig`).

    Example::

        paths = scat.pl.save_all_figures(
            {"comet": fig1, "volcano": fig2},
            "figures/out",
        )
    """
    import matplotlib.pyplot as plt

    saved: list[str] = []
    with figure_export_context(directory, dpi=dpi, fmt=fmt, bbox_inches=bbox_inches) as export:
        for name, fig in figures.items():
            if fig is None:
                logger.warning("save_all_figures: skipping None figure for %r", name)
                continue
            saved.append(export.save(fig, name))
            if close:
                plt.close(fig)
    return saved


# -----------------------------------------------------------------------------
# Internal helpers for robust plotting (column validation, safe math, parsing)
# -----------------------------------------------------------------------------


def _excess_delta_col(df: pd.DataFrame) -> str:
    return _resolve_results_column(df, UNSPLICED_EXCESS_DELTA_COL, LEGACY_VELOCITY_DELTA_COL)


def _excess_residual_col(df: pd.DataFrame) -> str:
    return _resolve_results_column(df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL)


def _require_columns(df, columns, func_name="plot"):
    """Raise clear error if required columns are missing from df."""
    if df is None:
        raise ValueError(f"{func_name} requires a DataFrame but got None")
    missing = [c for c in columns if c not in getattr(df, "columns", [])]
    if missing:
        avail = list(df.columns) if hasattr(df, "columns") else []
        raise ValueError(
            f"{func_name} requires columns {columns}, missing: {missing}. "
            f"Available columns: {avail}"
        )


def _placeholder_for_unplottable(
    df,
    required_cols,
    *,
    ax=None,
    figsize=(6, 4),
    dpi=150,
    message="No valid data to plot",
):
    """Return (fig, ax, created_fig) placeholder when df cannot be plotted; else None."""
    if df is None:
        if ax is None:
            fig, ax = _empty_placeholder_fig(message, figsize=figsize, dpi=dpi)
            return fig, ax, True
        return ax.figure, ax, False
    missing = [c for c in required_cols if c not in getattr(df, "columns", [])]
    if missing or (hasattr(df, "empty") and df.empty):
        if ax is None:
            fig, ax = _empty_placeholder_fig(message, figsize=figsize, dpi=dpi)
            return fig, ax, True
        return ax.figure, ax, False
    return None


def _safe_neg_log10(x, minval=1e-300):
    """Safe -log10 with clipping for zero/near-zero p-values and non-numeric safety.

    Accepts scalar, list/Series/ndarray etc. NaN and negative inputs -> NaN outputs
    (callers dropna if wanted). For scalar/0-d input returns a python float;
    otherwise returns ndarray preserving the input shape.
    """
    was_scalar = (
        np.isscalar(x)
        or (isinstance(x, (int, float, np.number)) and not hasattr(x, "__len__"))
        or (hasattr(x, "ndim") and getattr(x, "ndim", 1) == 0)
        or (hasattr(x, "shape") and getattr(x, "shape", (1,)) == ())
    )
    raw_arr = np.asarray(x)
    orig_shape = raw_arr.shape
    arr = np.asarray(pd.to_numeric(raw_arr.ravel(), errors="coerce"), dtype=float)
    # Invalid negative p-values should become NaN rather than clipping to 1e-300 (+300).
    arr = np.where(arr < 0, np.nan, arr)
    clipped = np.clip(arr, a_min=minval, a_max=None)
    res = -np.log10(clipped)

    if was_scalar:
        return float(res[0]) if res.size > 0 else np.nan
    return res.reshape(orig_shape) if orig_shape else res


def _parse_gene_ratio(x):
    """Convert GeneRatio '3/120' strings (clusterProfiler etc.) or numeric to float."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, str) and "/" in x:
        try:
            a, b = x.split("/", 1)
            return float(a) / float(b)
        except Exception:
            return np.nan
    return pd.to_numeric(x, errors="coerce")


def _save_and_maybe_show(fig, save_path=None, dpi=None, show=True, created=True, transparent=None):
    """Internal: centralized save + conditional show to keep behavior identical across plotters.

    Display figures use modest ``dpi`` (default 150). When ``save_path`` is set, the file
    is written at least at ``_DEFAULT_SAVE_DPI`` (300) so exports stay publication-sharp
    even if the on-screen figure is lighter. Vector formats embed editable text
    (see :func:`savefig`). ``transparent=None`` uses the format-aware default
    in :func:`savefig` (opaque white PNGs, transparent PDF/SVG).
    """
    if save_path:
        fig_dpi = int(dpi) if dpi is not None else _DEFAULT_DPI
        save_dpi = max(fig_dpi, _DEFAULT_SAVE_DPI)
        savefig(
            fig,
            save_path,
            dpi=save_dpi,
            bbox_inches="tight",
            transparent=transparent,
        )
        logger.info("Figure saved to %s (dpi=%s)", save_path, save_dpi)
    if created and show:
        plt.show()


def _empty_placeholder_fig(message="No data to plot", figsize=(6, 4), dpi=150):
    """Create a minimal placeholder figure so callers always receive (fig, ax) even on empty data.
    This improves UX and return-type stability vs returning (None, None).
    """
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, fontsize=10)
    ax.axis("off")
    sns.despine(ax=ax, top=True, right=True, left=True, bottom=True)
    return fig, ax


def comet_plot(
    df,
    top_n=_DEFAULT_TOP_N_COMET,
    save_path=None,
    title="Active Transcription Drivers",
    point_scale=1.0,
    min_size=8,
    max_size=90,
    s: float
    | None = None,  # fixed point size (overrides variable sizing by active_score); common control in omicverse-style APIs
    alpha: float = 0.82,  # point transparency (soft clouds; Science-like density)
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize: float | int | None = None,
    cmap: str | None = None,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    positive_logfc_only: bool = True,
    return_data: bool = False,
    label_repel: bool = True,
    label_fontsize: float | None = None,
    min_label_score: float | None = None,
    context: str | None = None,
):
    """
    Comet plot of log fold change vs. bias-corrected unspliced residual.

    Point size and color are mapped to the active score. Designed to produce
    clear figures suitable for scientific publications with minimal further
    editing.

    Size control (referencing common patterns in omicverse.pl.* for direct control):
      - `s`: if provided, use a **fixed** point size for all points (in points^2).
        This is the simplest way to make everything small (e.g. s=3 or s=1).
      - `point_scale`: overall multiplier for the variable size calculation.
      - `min_size` / `max_size`: hard bounds. Use min_size=1 to allow the tiniest
        background points when using variable sizing by active_score.

    `positive_logfc_only=True` (default) keeps only logFC > 0 (classic "active drivers"
    comet view). Set False to see the full logFC vs residual scatter including
    negative logFC genes.

    Returns
    -------
    (fig, ax) : always a matplotlib figure and axes. If no valid genes remain
    after coercion / filtering, returns a placeholder figure with a message
    (instead of (None, None)) for better caller ergonomics.

    Parameters
    ----------
    ax : matplotlib.axes.Axes, optional
        If provided, plot into this axes instead of creating a new figure.
        Useful for embedding in multi-panel publication figures.
    """
    with _style_context_if(use_style):
        logger.info("Generating comet plot...")
        figsize, dpi, fontsize, label_fontsize = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=label_fontsize,
        )

        residual_col = _resolve_results_column(
            df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL, required=False
        )
        placeholder = _placeholder_for_unplottable(
            df,
            ["logFC", residual_col, "active_score"],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No genes to plot after filtering",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax

        if top_n <= 0:
            raise ValueError("top_n must be positive.")
        if min_size < 0 or max_size < min_size:
            raise ValueError("Require 0 <= min_size <= max_size.")
        if point_scale <= 0:
            raise ValueError("point_scale must be positive.")
        if s is not None and s <= 0:
            raise ValueError("s must be positive.")

        plot_df = df.copy()
        for c in ["logFC", residual_col, "active_score"]:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["logFC", residual_col, "active_score"]
        )

        if positive_logfc_only:
            plot_df = plot_df[plot_df["logFC"] > 0].copy()

        if plot_df.empty:
            logger.warning(
                "No genes to plot after filtering (positive_logfc_only=%s or missing data).",
                positive_logfc_only,
            )
            if ax is None:
                fig, ax = _empty_placeholder_fig(
                    "No genes to plot after filtering", figsize=figsize, dpi=dpi
                )
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        # Sort ascending by active_score so top active drivers are always drawn on top.
        plot_df = plot_df.sort_values("active_score", ascending=True)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        # Size scaling: fixed `s` or smooth quantile-rescaled area in [min_size, max_size]
        # (avoids saturating all active genes at max_size when active_score > 3).
        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            sizes = np.clip(sizes, min(float(s), float(min_size)), max_size)
        else:
            score_vals = np.clip(
                pd.to_numeric(plot_df["active_score"], errors="coerce").fillna(0).to_numpy(float),
                0.0,
                None,
            )
            hi = float(np.nanpercentile(score_vals, 98)) if score_vals.size > 1 else 1.0
            lo = float(np.nanmin(score_vals)) if score_vals.size > 0 else 0.0
            span = max(hi - lo, 1e-9)
            frac = np.clip((score_vals - lo) / span, 0.0, 1.0)
            sizes = (min_size + (max_size - min_size) * (frac**1.35)) * point_scale
            sizes = np.clip(sizes, min_size, max_size)

        _register_scat_colormaps()
        scores_arr = plot_df["active_score"].to_numpy(dtype=float)
        has_neg = bool(np.nanmin(scores_arr) < 0)
        resolved_cmap = (
            cmap
            if cmap is not None
            else (_DEFAULT_CMAP_DIVERGING if has_neg else "scat_ScienceRed")
        )
        norm = (
            _make_diverging_norm(scores_arr, vcenter=0.0)
            if (has_neg and resolved_cmap == _DEFAULT_CMAP_DIVERGING)
            else None
        )
        scatter = ax.scatter(
            x=plot_df["logFC"],
            y=plot_df[residual_col],
            c=scores_arr,
            s=sizes,
            cmap=resolved_cmap,
            norm=norm,
            alpha=alpha,
            zorder=3,
            edgecolors="#333333",
            linewidths=0.25,
            **_rasterize_kwargs(),
        )

        ax.axhline(0, color=_DEFAULT_REF_LINE, linestyle="--", linewidth=0.6, alpha=0.7, zorder=1)
        ax.axvline(0, color=_DEFAULT_REF_LINE, linestyle="--", linewidth=0.6, alpha=0.7, zorder=1)

        label_pool = plot_df
        if min_label_score is not None and "active_score" in label_pool.columns:
            label_pool = label_pool[label_pool["active_score"] >= float(min_label_score)]
        top_genes = label_pool.nlargest(top_n, "active_score")
        lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
        texts = []
        for idx, row in top_genes.iterrows():
            txt = ax.text(
                row["logFC"],
                row[residual_col],
                f"{idx}",
                fontsize=lbl_fs,
                fontweight="normal",
                fontstyle="italic",
                color=INK,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.75},
            )
            texts.append(txt)

        _maybe_repel_labels(
            texts,
            plot_df["logFC"].values,
            plot_df[residual_col].values,
            ax,
            label_repel=label_repel,
        )

        ax.set_xlabel(r"$\log_2$ fold change", fontsize=fontsize)
        ax.set_ylabel("Bias-corrected unspliced residual", fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=6,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.03, aspect=22)
        cbar.set_label(
            "Active score",
            fontsize=max(6.5, fontsize - 0.5),
            rotation=270,
            labelpad=11,
        )
        _style_colorbar(cbar, labelsize=max(6.0, fontsize - 1.5))
        setup_ax(ax, labelsize=fontsize, ticksize=max(6.0, fontsize - 1.5))

        # constrained_layout at creation + bbox_inches on save handles colorbar cleanly.
        # (avoid tight_layout after colorbar)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax


def volcano_3d(
    df,
    top_n=6,
    save_path=None,
    point_scale=1.0,
    min_size=2,
    max_size=160,
    s: float | None = None,  # fixed point size (direct control, omicverse reference)
    alpha: float = 0.8,
    title="3D Active Volcano Plot",
    figsize=(6.5, 5.0),
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    cmap=_DEFAULT_CMAP_DIVERGING,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    return_data: bool = False,
):
    """
    3D volcano-style view (logFC, -log10(p_adj), velocity residual).

    If `ax` (a 3D axes) is provided, plot into it.

    Size control (omicverse-style):

      - `s`: fixed point size for all points.
      - `point_scale`, `min_size`, `max_size` for variable sizing by active_score.

    Use s=2 or min_size=1 + small point_scale for tiny background points.
    """
    with _style_context_if(use_style):
        logger.info("Generating 3D volcano plot...")

        residual_col = _resolve_results_column(
            df, UNSPLICED_EXCESS_RESIDUAL_COL, LEGACY_VELOCITY_RESIDUAL_COL, required=False
        )
        placeholder = _placeholder_for_unplottable(
            df,
            ["logFC", "p_adj", residual_col, "active_score"],
            ax=ax,
            figsize=_DEFAULT_FIGSIZE,
            dpi=dpi,
            message="No valid genes to plot",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax

        plot_df = df.copy()
        for c in ["logFC", "p_adj", residual_col, "active_score"]:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")

        # Filter invalid p_adj (<0 or >1)
        if "p_adj" in plot_df.columns:
            invalid_p = (plot_df["p_adj"] < 0) | (plot_df["p_adj"] > 1)
            if invalid_p.any():
                logger.warning("Dropping %d rows with p_adj outside [0, 1].", int(invalid_p.sum()))
                plot_df = plot_df.loc[~invalid_p].copy()

        plot_df = plot_df.dropna(subset=["logFC", "p_adj", residual_col, "active_score"])
        plot_df["neg_log_pval"] = _safe_neg_log10(plot_df["p_adj"])
        plot_df = plot_df.dropna(subset=["neg_log_pval"])

        if plot_df.empty:
            logger.warning("No valid genes to plot after numeric coercion/dropna in volcano_3d.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No valid genes to plot", figsize=_DEFAULT_FIGSIZE)
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, ax

        if ax is None:
            fig = plt.figure(figsize=figsize, dpi=dpi)
            ax = fig.add_subplot(111, projection="3d")
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            effective_min = min(1.0, min_size)
            sizes = np.clip(sizes, effective_min, max_size)
        else:
            # clip active_score to >=0 before power to avoid NaN from negative ** exponent
            score_for_size = np.clip(
                pd.to_numeric(plot_df["active_score"], errors="coerce").fillna(0), 0, None
            )
            raw_sizes = score_for_size**1.4 * 18 * point_scale + 3 * point_scale
            sizes = np.clip(raw_sizes, min_size, max_size)

        if len(plot_df) > 500 and (s is None) and point_scale > 0.3:
            logger.info(
                "3D volcano: %d points. For performance and clarity try s=2 or small point_scale + min_size=1.",
                len(plot_df),
            )

        _register_scat_colormaps()
        scatter = ax.scatter(
            plot_df["logFC"],
            plot_df["neg_log_pval"],
            plot_df[residual_col],
            c=plot_df["active_score"],
            s=sizes,
            cmap=cmap,
            alpha=alpha,
            zorder=3,
            **_scatter_edge_kwargs(),
            **_rasterize_kwargs(),
        )

        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            axis.line.set_color((1.0, 1.0, 1.0, 0.0))

        for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
            with suppress(
                Exception
            ):  # private API; future matplotlib may change this, ignore gracefully
                axis._axinfo["grid"].update({"color": "#E5E5E5", "linestyle": "-"})

        top_genes = plot_df.nlargest(top_n, "active_score")
        # Use data range for offsets (robust to small/negative ranges)
        if len(plot_df) > 1:
            x_rng = plot_df["logFC"].max() - plot_df["logFC"].min()
            z_rng = plot_df[residual_col].max() - plot_df[residual_col].min()
            x_offset = (x_rng * 0.03) if x_rng > 0 else 0.1
            z_offset = (z_rng * 0.03) if z_rng > 0 else 0.15
        else:
            x_offset = 0.1
            z_offset = 0.15

        for idx, row in top_genes.iterrows():
            px, py, pz = row["logFC"], row["neg_log_pval"], row[residual_col]
            tx, ty, tz = px + x_offset, py, pz + z_offset
            ax.plot([px, tx], [py, ty], [pz, tz], color="#888888", ls=":", lw=1.2, alpha=0.8)
            ax.text(
                tx,
                ty,
                tz,
                f"{idx}",
                fontsize=max(8, fontsize - 1),
                fontweight="bold",
                color="#111111",
            )

        ax.set_xlabel("Log2 Fold Change", fontsize=fontsize, labelpad=8)
        ax.set_ylabel("-Log10(adj. P-value)", fontsize=fontsize, labelpad=8)
        ax.set_zlabel("Unspliced Residual", fontsize=fontsize, labelpad=8)

        if title:
            ax.set_title(title, fontsize=fontsize + 1, pad=10)

        ax.view_init(elev=20, azim=-55)

        cbar = fig.colorbar(scatter, ax=ax, shrink=0.5, pad=0.1, aspect=15)
        _style_colorbar(cbar, labelsize=max(7, fontsize - 2))
        cbar.set_label(
            "Active Score",
            fontsize=max(9, fontsize - 2),
            fontweight="bold",
            rotation=270,
            labelpad=15,
        )
        cbar.outline.set_visible(False)

        # 3D subplots have limited layout engine support; keep tight only for new fig
        # (colorbar is on the figure).

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax


def enrich_dotplot(
    enrich_df,
    top_n=_DEFAULT_TOP_N_ENRICH,
    show_terms: int | str | list[str] | tuple[str, ...] | None = None,
    title="Enrichment Dotplot",
    save_path=None,
    figsize=_DEFAULT_FIGSIZE_TALL,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    x="GeneRatio",
    color_by="Adjusted P-value",
    size_by="Count",
    cmap=_DEFAULT_CMAP_SEQUENTIAL,
    dot_max: float | None = None,
    dot_min: float | None = None,
    smallest_dot: float = 0.0,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    cluster_col: str | None = None,
    facet_by_cluster: bool = False,
    return_data: bool = False,
    context: str | None = None,
    color_vmin: float | None = None,
    color_vmax: float | None = None,
):
    """
    Dotplot for enrichment results (clusterProfiler style).

    Common display choices (all columns from run_enrichment / run_kegg / run_gsea are available):
      - `x`: what to plot on the x-axis. Supported / nice values:
          "GeneRatio" (default for ORA), "FoldEnrichment", "Count", "-log10(p.adj)", "NES" (auto default for GSEA).
          You can also pass any other numeric column present in the dataframe.
          Example: `x="NES"` for GSEA results.
      - `size_by`: controls dot size (default "Count"). Common: "Count", "GeneRatio".
      - `color_by`: controls dot color (default "Adjusted P-value" or "p.adjust" for ORA;
        for GSEA results with "NES" it will default to "NES" with a diverging colormap).
        Smaller p-values are usually more interesting.
      - `dot_max`, `dot_min`, `smallest_dot`: omicverse-style controls for dot size range
        (see omicverse.pl.dotplot for the excellent reference implementation).

    Legend handling (colorbar for p-value + size legend for Count/GeneRatio) uses
    constrained_layout + careful bbox_to_anchor upper-right placement for the size legend.
    This follows the patterns from gseapy (zqfang/gseapy plot.DotPlot) and omicverse.pl.dotplot
    to avoid the two legend elements overlapping on the right side of the figure.

    `show_terms` gives clusterProfiler-like flexibility:
      - int: show top N terms (overrides top_n)
      - "auto": intelligently select terms with p.adjust < 0.05 and Count >= 2 (then top_n of those,
        sorted by significance + size). Falls back gracefully.
      - list/tuple of str: show exactly the matching terms (match on Term or Description;
        order of the list is respected when possible). This is analogous to
        `dotplot(..., showCategory = c("term1", "term2"))`.

    Multi-group / compare support (new):
      - If the input df contains a "Cluster" column (or you pass `cluster_col="Cluster"`),
        terms are automatically prefixed with "[Cluster] " so groups are visually distinct.
      - `show_terms="auto"` (and int) collects top terms **per cluster**, then takes the
        union so every cluster keeps representation (no global positional truncation that
        could drop later clusters entirely).
      - `facet_by_cluster=True` will produce a grid of subplots (one per cluster) using
        the same rich dotplot logic. Excellent for publication multi-panel figures.
      - The returned df from `scat.compare_enrichment(...)` or `concat_compare_results(...)`
        works directly.

    `top_n` is still supported for the common "top N" case (when show_terms is None).
    Supports `ax` for embedding in publication multi-panel figures.
    """
    with _style_context_if(use_style):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No enrichment terms to plot")
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, ax

        # --- Multi-cluster detection (compareCluster style) ---
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in enrich_df.columns:
                    cluster_col = cand
                    break

        has_cluster = bool(
            cluster_col
            and cluster_col in enrich_df.columns
            and enrich_df[cluster_col].nunique() > 1
        )

        # Facet support: delegate to subplots (reuses full logic, avoids code duplication)
        do_facet = bool(facet_by_cluster and has_cluster)
        ax_list = None
        if do_facet:
            clusters = [
                str(x) for x in pd.Series(enrich_df[cluster_col]).dropna().unique().tolist()
            ]
            n = len(clusters)
            if n <= 1:
                do_facet = False
            elif ax is not None:
                if isinstance(ax, (list, tuple, np.ndarray)):
                    ax_list = list(np.asarray(ax, dtype=object).ravel())
                    if len(ax_list) < n:
                        raise ValueError(
                            f"enrich_dotplot(facet_by_cluster=True) needs {n} axes "
                            f"(one per cluster); received {len(ax_list)}."
                        )
                else:
                    logger.warning(
                        "enrich_dotplot(facet_by_cluster=True) needs a grid of axes; "
                        "a single ax= was provided, so faceting is disabled and all "
                        "clusters are drawn on that axes."
                    )
                    do_facet = False
        if do_facet:
            import math as _math

            ncols = min(3, n)
            nrows = _math.ceil(n / ncols)
            fig_w = figsize[0] * min(ncols, 2.5)
            fig_h = figsize[1] * max(0.7, nrows * 0.85)
            if ax_list is not None:
                axes = ax_list
                fig = axes[0].figure
                _created_fig = False
            else:
                fig, axes = plt.subplots(
                    nrows, ncols, figsize=(fig_w, fig_h), constrained_layout=True, dpi=dpi
                )
                axes = np.asarray(axes).ravel().tolist() if hasattr(axes, "ravel") else [axes]
                _created_fig = True

            # Shared color scale across facets so colorbars are comparable.
            cvmin, cvmax = color_vmin, color_vmax
            if cvmin is None or cvmax is None:
                cands = [color_by, "p.adjust", "Adjusted P-value", "padj", "p_adj"]
                color_src = next((c for c in cands if c and c in enrich_df.columns), None)
                if color_src is not None:
                    plotted, _ = _enrichment_color_values(enrich_df[color_src], color_src)
                    finite = plotted[np.isfinite(plotted)]
                    if finite.size:
                        if cvmin is None:
                            cvmin = float(finite.min())
                        if cvmax is None:
                            cvmax = float(finite.max())

            for i, cl in enumerate(clusters):
                ax_i = axes[i] if i < len(axes) else axes[-1]
                sub = enrich_df[enrich_df[cluster_col].astype(str) == cl].copy()
                enrich_dotplot(
                    sub,
                    top_n=top_n,
                    show_terms=show_terms,
                    title=f"{title} — {cl}" if title else str(cl),
                    save_path=None,
                    figsize=(fig_w / ncols * 0.95, fig_h / nrows * 0.9),
                    dpi=dpi,
                    fontsize=fontsize,
                    x=x,
                    color_by=color_by,
                    size_by=size_by,
                    cmap=cmap,
                    dot_max=dot_max,
                    dot_min=dot_min,
                    smallest_dot=smallest_dot,
                    ax=ax_i,
                    show=False,
                    use_style=use_style,
                    cluster_col=cluster_col,
                    facet_by_cluster=False,
                    color_vmin=cvmin,
                    color_vmax=cvmax,
                )
            for j in range(n, len(axes)):
                axes[j].axis("off")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            return fig, axes[0] if axes else fig

        if dot_min is not None and dot_max is not None and dot_min > dot_max:
            raise ValueError("dot_min must be <= dot_max.")
        if smallest_dot < 0 or smallest_dot > 1:
            raise ValueError("smallest_dot must be between 0 and 1 (inclusive).")
        if dot_min is not None and dot_min < 0:
            logger.warning(
                "dot_min < 0 may produce unexpected dot sizes for non-negative metrics like Count."
            )
        if dot_max is not None and dot_max < 0:
            logger.warning("dot_max < 0 may produce unexpected dot sizes.")

        logger.info("Generating enrichment dotplot...")

        # Auto defaults for GSEA results (NES present)
        is_gsea = ("NES" in enrich_df.columns) or ("ES" in enrich_df.columns)
        if x == "GeneRatio" and is_gsea and "NES" in enrich_df.columns:
            x = "NES"  # sensible default for GSEA
        if color_by in ("Adjusted P-value", "p.adjust") and is_gsea and "NES" in enrich_df.columns:
            color_by = "NES"

        # clusterProfiler-style term selection (show_terms takes precedence)
        if show_terms is not None:
            if isinstance(show_terms, int):
                if has_cluster:
                    # Per-cluster quota then union. Do not apply a global .head() that
                    # can drop entire later clusters (concat order is groupby iteration).
                    parts = []
                    for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                        parts.append(sub.head(show_terms))
                    plot_df = pd.concat(parts).drop_duplicates()
                else:
                    plot_df = enrich_df.head(show_terms).copy()
            elif isinstance(show_terms, str) and show_terms.lower() == "auto":
                # Auto: prefer statistically interesting terms (p.adjust + count)
                # When multi-cluster, collect interesting terms per cluster then union
                padj_col = None
                for cand in ("p.adjust", "Adjusted P-value", "p_adj", "padj"):
                    if cand in enrich_df.columns:
                        padj_col = cand
                        break
                if padj_col is None:
                    padj_col = "p.adjust"
                count_col = "Count" if "Count" in enrich_df.columns else None

                if has_cluster:
                    selected_idx = []
                    for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                        try:
                            padj = pd.to_numeric(sub.get(padj_col, 1.0), errors="coerce").fillna(
                                1.0
                            )
                        except Exception:
                            padj = pd.Series(1.0, index=sub.index)
                        cnt = (
                            pd.to_numeric(sub.get(count_col, 0), errors="coerce").fillna(0)
                            if count_col
                            else pd.Series(0, index=sub.index)
                        )
                        auto_mask = (padj < 0.05) & (cnt >= 2)
                        if auto_mask.any():
                            sub_cand = sub[auto_mask].copy()
                            if padj_col in sub_cand.columns:
                                sub_cand = sub_cand.sort_values(
                                    by=[padj_col, count_col or sub_cand.columns[0]],
                                    ascending=[True, False],
                                )
                            selected_idx.extend(sub_cand.head(top_n).index.tolist())
                        else:
                            selected_idx.extend(sub.head(top_n).index.tolist())
                    # Keep full per-cluster union (no global head that starves late clusters)
                    plot_df = enrich_df.loc[list(dict.fromkeys(selected_idx))].copy()
                else:
                    try:
                        padj = pd.to_numeric(enrich_df.get(padj_col, 1.0), errors="coerce").fillna(
                            1.0
                        )
                    except Exception:
                        padj = pd.Series(1.0, index=enrich_df.index)
                    cnt = (
                        pd.to_numeric(enrich_df.get(count_col, 0), errors="coerce").fillna(0)
                        if count_col
                        else pd.Series(0, index=enrich_df.index)
                    )
                    auto_mask = (padj < 0.05) & (cnt >= 2)
                    if auto_mask.sum() == 0:
                        if padj_col in enrich_df.columns:
                            tmp = enrich_df.copy()
                            tmp["_key"] = -np.log10(
                                pd.to_numeric(tmp[padj_col], errors="coerce").fillna(1) + 1e-300
                            )
                            plot_df = (
                                tmp.sort_values("_key", ascending=False)
                                .head(top_n)
                                .drop(columns=["_key"], errors="ignore")
                                .copy()
                            )
                        else:
                            plot_df = enrich_df.head(top_n).copy()
                    else:
                        cand = enrich_df[auto_mask].copy()
                        if padj_col in cand.columns:
                            cand = cand.sort_values(
                                by=[
                                    padj_col,
                                    "Count" if "Count" in cand.columns else cand.columns[0],
                                ],
                                ascending=[True, False],
                            )
                        plot_df = cand.head(top_n).copy()
            else:
                # list/tuple of explicit terms (guard single string against char iteration)
                show_terms_list = [show_terms] if isinstance(show_terms, str) else list(show_terms)
                wanted = {str(x).strip().lower() for x in show_terms_list}

                def _matches(row):
                    t = str(row.get("Term", "")).strip().lower()
                    d = str(row.get("Description", "")).strip().lower()
                    return any(w in t or w in d for w in wanted)

                mask = enrich_df.apply(_matches, axis=1)
                plot_df = enrich_df[mask].copy()
                # Try to preserve caller-specified order (exact or substring match)
                if not plot_df.empty and len(show_terms_list) > 0:
                    order_map = {str(x).strip().lower(): i for i, x in enumerate(show_terms_list)}

                    def _order_key(row):
                        t = str(row.get("Term", "")).strip().lower()
                        d = str(row.get("Description", "")).strip().lower()
                        exact = min(order_map.get(t, 10**9), order_map.get(d, 10**9))
                        if exact < 10**9:
                            return exact
                        for w, idx in order_map.items():
                            if w in t or w in d:
                                return idx
                        return 10**9

                    plot_df = plot_df.copy()
                    plot_df["_sel_order"] = plot_df.apply(_order_key, axis=1)
                    plot_df = plot_df.sort_values("_sel_order").drop(
                        columns=["_sel_order"], errors="ignore"
                    )
        else:
            if has_cluster:
                # Equal per-cluster quota so every group remains visible; no global
                # positional head that can erase later clusters entirely.
                n_cl = max(1, int(enrich_df[cluster_col].nunique()))
                per_cl = max(1, int(np.ceil(top_n / n_cl)))
                parts = []
                for _cl, sub in enrich_df.groupby(cluster_col, sort=False):
                    parts.append(sub.head(per_cl))
                plot_df = pd.concat(parts).drop_duplicates()
            else:
                plot_df = enrich_df.head(top_n).copy()

        plot_df = plot_df.iloc[::-1]  # visual: top at top of y axis for horizontal dotplot

        # Parse GeneRatio early (many sources emit "3/120" strings; max/min would fail otherwise)
        if "GeneRatio" in plot_df.columns:
            plot_df["GeneRatio"] = plot_df["GeneRatio"].apply(_parse_gene_ratio)

        def clean_term(text):
            text = str(text).split(" (GO:")[0].split(" (KEGG")[0]
            return text[:50] + "..." if len(text) > 50 else text

        # Robust term column selection (clusterProfiler/gseapy use Term or Description; some use ID)
        term_col = None
        for c in ["Term", "Description", "term", "description", "ID", "id"]:
            if c in plot_df.columns:
                term_col = c
                break
        if term_col is None:
            raise ValueError(
                "enrich_dotplot requires a term-like column. "
                "Expected one of: ['Term', 'Description', 'term', 'description', 'ID']. "
                f"Available: {list(plot_df.columns)}"
            )

        plot_df = plot_df.copy()  # ensure writable
        plot_df["Term_Clean"] = plot_df[term_col].astype(str).apply(clean_term)

        # Prefix with cluster for visual grouping (compareCluster style) when not faceting
        if has_cluster and cluster_col in plot_df.columns and not facet_by_cluster:
            cl_str = plot_df[cluster_col].astype(str)
            # avoid double prefix if user already has it
            if not plot_df["Term_Clean"].str.contains(r"^\[.*\]").any():
                plot_df["Term_Clean"] = "[" + cl_str + "] " + plot_df["Term_Clean"]

        pval_candidates = ["p.adjust", "Adjusted P-value", "p_adj", "padj", "FDR_qval", "pvalue"]
        pval_col = next((c for c in pval_candidates if c in plot_df.columns), None)

        # Only gate [0, 1] when the column is actually a p-value. Falling back to
        # columns[0] used to drop GSEA NES rows (|NES| > 1) as "invalid p".
        if pval_col is not None:
            plot_df[pval_col] = pd.to_numeric(plot_df[pval_col], errors="coerce")
            invalid_p = (plot_df[pval_col] < 0) | (plot_df[pval_col] > 1)
            if invalid_p.any():
                logger.warning(
                    "Dropping %d rows with %s outside [0, 1].", int(invalid_p.sum()), pval_col
                )
                plot_df = plot_df.loc[~invalid_p].copy()

        count_candidates = ["Count", "Size", "leadingEdge_count"]
        size_col = next((c for c in count_candidates if c in plot_df.columns), None)

        requested_x = x
        if x == "-log10(p.adj)" or x == "-log10(p.adjust)":
            if pval_col:
                plot_df["neg_log_padj"] = _safe_neg_log10(plot_df[pval_col])
                x_col = "neg_log_padj"
                x_label = f"-log10({pval_col})"
            else:
                x_col = x if x in plot_df.columns else "GeneRatio"
                x_label = x_col
        else:
            x_col = x if x in plot_df.columns else "GeneRatio"
            # Nice labels for the common x choices users care about (GeneRatio / FoldEnrichment / Count)
            if x_col == "GeneRatio":
                x_label = "Gene Ratio"
            elif x_col == "FoldEnrichment":
                x_label = "Fold Enrichment"
            elif x_col == "Count":
                x_label = "Count"
            else:
                x_label = x_col

        # Heuristic: if the *effective* x is GeneRatio ... (now safe after parse)
        if (
            x_col == "GeneRatio"
            and "FoldEnrichment" in plot_df.columns
            and requested_x in (None, "GeneRatio", "generatio", "gene_ratio")
        ):
            gene_ratio_range = plot_df["GeneRatio"].max() - plot_df["GeneRatio"].min()
            if pd.notna(gene_ratio_range) and gene_ratio_range < 0.08:
                logger.warning(
                    "⚠️ GeneRatio values have very low variation. Switching to 'FoldEnrichment'."
                )
                x_col = "FoldEnrichment"
                x_label = "Fold Enrichment"

        if size_by in plot_df.columns:
            size_col = size_by
        if size_col is None or size_col not in plot_df.columns:
            logger.warning(
                "No valid size column found (Count/Size/leadingEdge_count or size_by). Using constant dot size."
            )
            plot_df["_dot_size"] = 1.0
            size_col = "_dot_size"

        if color_by in plot_df.columns:
            color_col = color_by
        else:
            color_col = pval_col if pval_col else plot_df.columns[0]

        # Ensure color column is numeric for scatter c=
        if color_col in plot_df.columns and not pd.api.types.is_numeric_dtype(plot_df[color_col]):
            converted = pd.to_numeric(plot_df[color_col], errors="coerce")
            if converted.notna().any():
                plot_df[color_col] = converted
            else:
                logger.warning(
                    "Color column %s is not numeric. Using sequential values for coloring.",
                    color_col,
                )
                plot_df["_color_value"] = np.arange(len(plot_df), dtype=float)
                color_col = "_color_value"

        # For GSEA NES, prefer diverging colormap if user kept sequential default
        if color_col == "NES" and cmap in (
            "viridis_r",
            _DEFAULT_CMAP_SEQUENTIAL,
            "scat_YlGnBu",
        ):
            cmap = _DEFAULT_CMAP_DIVERGING

        # Ensure x_col is numeric (user may pass x="FoldEnrichment" that is string/NA in some outputs)
        if x_col in plot_df.columns:
            plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")

        # Force size_col to numeric + fillna + all-NaN fallback (defensive for "12" strings etc.)
        plot_df[size_col] = pd.to_numeric(plot_df[size_col], errors="coerce")
        if plot_df[size_col].isna().all():
            logger.warning(
                "Size column %s is non-numeric or all missing. Using constant dot size.", size_col
            )
            plot_df["_dot_size"] = 1.0
            size_col = "_dot_size"
        else:
            plot_df[size_col] = plot_df[size_col].fillna(plot_df[size_col].median())

        # Drop rows that would be unplottable (after all the safe conversions)
        essential = [c for c in [x_col, color_col, size_col] if c in plot_df.columns]
        if essential:
            before = len(plot_df)
            plot_df = plot_df.dropna(subset=essential)
            if len(plot_df) == 0 and before > 0:
                logger.warning(
                    "All rows dropped after requiring numeric x/size/color columns. Nothing to plot."
                )
                if ax is None:
                    fig, ax = _empty_placeholder_fig("No valid terms after filtering")
                    _created_fig = True
                else:
                    fig = ax.figure
                    _created_fig = False
                _save_and_maybe_show(
                    fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig
                )
                return fig, ax

        # Robust dot size scaling (the root cause of "all dots look the same size").
        # Previous formula `val * 18 + 30` produced almost no visual difference
        # when the chosen size variable (Count or GeneRatio) had modest range
        # in the selected terms. We now do a proper min-max normalization to a
        # fixed, clearly visible marker area range. This guarantees that as long
        # as the underlying size_by values are not all identical, the dots will
        # have obviously different sizes.
        def _scale_sizes(
            vals,
            min_s=50,
            max_s=280,
            dot_max=None,
            dot_min=None,
            smallest_dot=0.0,
            vmin=None,
            vmax=None,
        ):
            vals = pd.to_numeric(vals, errors="coerce").astype(float)
            # Apply omicverse-style dot size limits before scaling
            if dot_max is not None:
                vals = np.minimum(vals, dot_max)
            if dot_min is not None:
                vals = np.maximum(vals, dot_min)
            if vmin is None:
                vmin = vals.min()
            if vmax is None:
                vmax = vals.max()
            if pd.isna(vmin) or pd.isna(vmax) or vmax <= vmin or len(vals) == 0:
                return np.full(len(vals), (min_s + max_s) / 2.0)
            sizes = min_s + (max_s - min_s) * (vals - vmin) / (vmax - vmin)
            if smallest_dot > 0:
                # Cleaner semantics:
                # smallest_dot=0 -> min point size = min_s (original behavior)
                # smallest_dot=1 -> all points use nearly max_s (everything "large")
                # Values in (0,1] raise the floor for the smallest dots proportionally.
                frac = (vals - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                min_area = min_s + smallest_dot * (max_s - min_s)
                sizes = min_area + frac * (max_s - min_area)
            return np.clip(sizes, 20, 500)

        sizes = _scale_sizes(
            plot_df[size_col], dot_max=dot_max, dot_min=dot_min, smallest_dot=smallest_dot
        )

        if ax is None:
            # Use constrained_layout for robust automatic placement of colorbar + external size legend.
            # This is the approach used by high-quality implementations in gseapy and omicverse
            # and avoids the overlap issues that subplots_adjust + tight_layout combinations often cause.
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        _register_scat_colormaps()
        color_vals, cbar_from_scale = _enrichment_color_values(plot_df[color_col], color_col)
        scatter_kw = {}
        if color_vmin is not None:
            scatter_kw["vmin"] = color_vmin
        if color_vmax is not None:
            scatter_kw["vmax"] = color_vmax
        scatter = ax.scatter(
            x=plot_df[x_col],
            y=plot_df["Term_Clean"],
            s=sizes,
            c=color_vals,
            cmap=cmap,
            edgecolors="#333333",
            linewidths=0.3,
            alpha=0.92,
            zorder=3,
            **scatter_kw,
        )

        ax.set_xlabel(x_label, fontsize=fontsize, labelpad=5)
        ax.set_ylabel("", fontsize=fontsize)

        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=8,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        ax.xaxis.grid(True, linestyle=":", color="#E2E2E2", alpha=0.85, zorder=0)
        ax.yaxis.grid(True, linestyle=":", color="#F0F0F0", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)

        # Colorbar anchored bottom-right so it never collides with top-right size legend.
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.32, aspect=14, pad=0.025, anchor=(0.0, 0.0))
        cbar_label = cbar_from_scale if cbar_from_scale else color_col
        cbar.set_label(cbar_label, fontsize=max(6.5, fontsize - 1), rotation=270, labelpad=12)
        _style_colorbar(cbar, labelsize=max(6.0, fontsize - 2))

        # Size legend using proxy artists (keeps accurate representation of our custom _scale_sizes
        # including dot_max / smallest_dot controls, which is more reliable than raw legend_elements).
        #
        # Positioned in the upper-right (bbox_to_anchor + upper left) so it sits above / beside
        # the colorbar rather than fighting it horizontally. This + constrained_layout eliminates
        # the overlap between the two legend elements that was reported.
        #
        # References for this layout strategy:
        # - gseapy.plot.DotPlot.scatter + add_colorbar (bbox_to_anchor for size legend at ~ (1.02, 0.9))
        # - omicverse.pl.dotplot (clean right-side dual legend handling)
        try:
            size_vals_raw = pd.to_numeric(plot_df[size_col], errors="coerce").dropna().astype(float)
            if len(size_vals_raw) > 0:
                # Compute effective range after dot_max / dot_min (for correct scaling)
                effective = size_vals_raw.copy()
                if dot_max is not None:
                    effective = np.minimum(effective, dot_max)
                if dot_min is not None:
                    effective = np.maximum(effective, dot_min)
                eff_vmin = effective.min()
                eff_vmax = effective.max()

                # Choose representative values (always numeric for size legend)
                reps: list[float]
                if size_col == "Count":
                    # Prefer nice round numbers (multiples of 5/10) instead of raw min/median/max
                    vmin_c = float(size_vals_raw.min())
                    vmax_c = float(size_vals_raw.max())
                    span = vmax_c - vmin_c
                    if span <= 5:
                        step = 1
                    elif span <= 15:
                        step = 5
                    elif span <= 50:
                        step = 10
                    else:
                        step = 20
                    lo_f = vmin_c
                    hi_f = vmax_c
                    low_v = max(step, int(np.ceil(lo_f / step) * step))
                    high_v = int(np.floor(hi_f / step) * step)
                    mid_v = int(round((low_v + high_v) / 2 / step) * step)
                    candidates = (float(low_v), float(mid_v), float(high_v))
                    reps = [c for c in candidates if lo_f <= c <= hi_f]
                    if len(reps) < 3:
                        # fallback to a few nice values in range
                        reps = [c for c in sorted(set(candidates)) if lo_f <= c <= hi_f]
                    if not reps:
                        reps = [float(round(lo_f))]
                    reps = sorted(set(reps))[:3]  # at most 3
                else:
                    # For GeneRatio etc. keep behavior similar but use actual values
                    reps = [float(size_vals_raw.min())]
                    if len(size_vals_raw) > 2:
                        reps.append(float(size_vals_raw.median()))
                    reps.append(float(size_vals_raw.max()))
                    reps = sorted(set(reps))

                handles = []
                labels: list[str] = []
                for rv in reps:
                    # Scale using the global effective vmin/vmax of the plotted data
                    # so that legend circle size is proportional and matches main plot dots
                    s_for_rv = _scale_sizes(
                        pd.Series([rv]),
                        min_s=50,
                        max_s=280,
                        dot_max=dot_max,
                        dot_min=dot_min,
                        smallest_dot=smallest_dot,
                        vmin=eff_vmin,
                        vmax=eff_vmax,
                    )[0]
                    h = ax.scatter(
                        [],
                        [],
                        s=s_for_rv,
                        c=GRAY,
                        alpha=0.75,
                        edgecolors="white",
                        linewidths=0.4,
                    )
                    handles.append(h)
                    if size_col == "Count":
                        labels.append(str(int(rv)))
                    else:
                        labels.append(f"{rv:.2g}" if rv < 1 else f"{rv:.2f}")
                if handles:
                    if _created_fig:
                        # Standalone figure: park size legend outside to the right
                        # (above/beside colorbar; constrained_layout owns spacing).
                        ax.legend(
                            handles,
                            labels,
                            title=size_col,
                            loc="upper left",
                            bbox_to_anchor=(1.02, 0.9),
                            frameon=False,
                            title_fontsize=max(7, fontsize - 2),
                            labelspacing=1.0,
                            fontsize=max(7, fontsize - 2),
                        )
                    else:
                        # Embedded ax=: keep legend inside so multipanel layouts
                        # do not clip an exterior legend against neighboring axes.
                        ax.legend(
                            handles,
                            labels,
                            title=size_col,
                            loc="best",
                            frameon=True,
                            fancybox=False,
                            framealpha=0.85,
                            edgecolor="#CCCCCC",
                            title_fontsize=max(7, fontsize - 2),
                            labelspacing=0.8,
                            fontsize=max(7, fontsize - 2),
                            borderpad=0.35,
                        )
        except Exception:
            # Never let legend problems break the main plot
            pass

        # Keep light grid (dotplot convention) but match journal spine/tick polish
        setup_ax(
            ax,
            labelsize=fontsize,
            ticksize=max(7, fontsize - 2),
            outward=None,
            grid=False,
        )
        ax.xaxis.grid(True, linestyle="--", color="#E8E8E8", alpha=0.9, zorder=0)
        ax.yaxis.grid(True, linestyle=":", color="#F0F0F0", alpha=0.7, zorder=0)
        ax.set_axisbelow(True)

        # Do NOT call tight_layout() here. With constrained_layout + manual bbox_to_anchor legends
        # it frequently causes the colorbar and size legend to fight / overlap.
        # constrained_layout + bbox_inches="tight" on save (already done) + the upper-right placement
        # is the robust combination used by the referenced gseapy / omicverse implementations.

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)

        if return_data:
            return fig, ax, plot_df
        return fig, ax


def compare_dotplot(
    enrich_df,
    *,
    cluster_col: str | None = None,
    top_n: int = 5,
    show_terms=None,
    size_by: str = "GeneRatio",
    color_by: str = "p.adjust",
    cmap: str = "auto",
    cluster_order: list | None = None,
    show_cluster_size: bool = True,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
    dpi: int = _DEFAULT_DPI,
    fontsize: float = _DEFAULT_FONTSIZE,
    context: str | None = None,
    dot_size_range: tuple[float, float] = (40.0, 340.0),
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
    ax=None,
):
    """clusterProfiler ``compareCluster``-style grid dot plot.

    Groups (clusters/contrasts) are columns on the **x-axis**, enriched terms are
    rows on the **y-axis**, and a dot is drawn at each (group, term) cell where
    that term is enriched in that group — dot **size** encodes ``size_by``
    (``GeneRatio`` by default, or ``Count``) and dot **color** encodes ``color_by``
    (``p.adjust`` by default). This is the canonical multi-group comparison view
    produced by ``dotplot(compareCluster(...))`` in clusterProfiler.

    Works directly on the output of :func:`compare_enrichment` /
    :func:`concat_compare_results` (any table with a ``Cluster`` column plus
    ``Term``/``Description`` and ``p.adjust``). For a single-panel or per-facet
    dot plot use :func:`enrich_dotplot` instead.

    Parameters
    ----------
    cluster_col : str or None
        Column that defines the groups. Auto-detected (``Cluster``/``cluster``/
        ``Group``/``group``) if None.
    top_n : int
        Terms kept **per group** (by ascending ``color_by``) before taking the
        union across groups. Ignored when ``show_terms`` is provided.
    show_terms : int, list of str, or None
        ``int`` overrides ``top_n`` (per-group quota); a list selects exactly
        those terms (matched on ``Term``/``Description``); ``None`` uses ``top_n``.
    size_by : str
        Column mapped to dot size (``GeneRatio`` or ``Count``). ``GeneRatio``
        strings like ``"3/120"`` are parsed automatically.
    color_by : str
        Column mapped to dot color (default ``p.adjust``).
    cmap : str
        ``"auto"`` uses a clusterProfiler-style red→blue gradient for p-value-like
        color columns (red = most significant), else viridis. Any Matplotlib
        colormap name overrides this.
    cluster_order : list or None
        Explicit left-to-right order of the group columns.
    show_cluster_size : bool
        Append the number of shown terms to each x tick label, e.g. ``up\\n(5)``.
    """
    with _style_context_if(use_style):
        figsize0, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize or _DEFAULT_FIGSIZE, dpi=dpi, fontsize=fontsize
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax0 = _empty_placeholder_fig("No enrichment data to compare")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = enrich_df.copy()

        # -- resolve columns -------------------------------------------------
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in df.columns:
                    cluster_col = cand
                    break
        if not cluster_col or cluster_col not in df.columns:
            logger.warning(
                "compare_dotplot: no Cluster column found; falling back to enrich_dotplot."
            )
            return enrich_dotplot(
                df,
                top_n=top_n,
                title=title,
                figsize=figsize or _DEFAULT_FIGSIZE,
                dpi=dpi,
                fontsize=fontsize,
                save_path=save_path,
                show=show,
                use_style=use_style,
                ax=ax,
            )

        term_c = next(
            (c for c in ("Term", "Description", "term", "description", "ID") if c in df.columns),
            None,
        )
        if term_c is None:
            raise ValueError("compare_dotplot requires a term column (Term/Description/ID).")
        p_c = next(
            (
                c
                for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj", "pvalue")
                if c in df.columns
            ),
            None,
        )
        color_c = color_by if color_by in df.columns else (p_c or df.columns[0])
        df[color_c] = pd.to_numeric(df[color_c], errors="coerce")

        size_c = size_by if size_by in df.columns else None
        if size_c is None:
            size_c = (
                "GeneRatio"
                if "GeneRatio" in df.columns
                else ("Count" if "Count" in df.columns else None)
            )
        if size_c == "GeneRatio" and "GeneRatio" in df.columns:
            df["GeneRatio"] = df["GeneRatio"].apply(_parse_gene_ratio)
        if size_c is not None:
            df[size_c] = pd.to_numeric(df[size_c], errors="coerce")

        df[term_c] = df[term_c].astype(str)
        df[cluster_col] = df[cluster_col].astype(str)

        # -- pick clusters and terms ----------------------------------------
        clusters = cluster_order or list(dict.fromkeys(df[cluster_col].tolist()))
        clusters = [c for c in clusters if c in set(df[cluster_col])]

        sort_p = p_c or color_c
        per_group = show_terms if isinstance(show_terms, int) else top_n
        if isinstance(show_terms, (list, tuple, set)):
            wanted = {str(t).strip().lower() for t in show_terms}
            chosen = [t for t in df[term_c].unique() if str(t).strip().lower() in wanted]
        else:
            chosen = []
            for cl in clusters:
                sub = df[df[cluster_col] == cl]
                if sort_p in sub.columns:
                    sub = sub.sort_values(sort_p, ascending=True)
                chosen.extend(sub[term_c].head(per_group).tolist())
            chosen = list(dict.fromkeys(chosen))
        if not chosen:
            fig, ax0 = _empty_placeholder_fig("No terms to compare")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        # order terms most-significant-first (best across groups)
        sub_all = df[df[term_c].isin(chosen)]
        if sort_p in sub_all.columns:
            best = sub_all.groupby(term_c)[sort_p].min().sort_values(ascending=True)
            ordered = [t for t in best.index if t in chosen]
        else:
            ordered = chosen
        # keep union small enough to read
        ordered = ordered[: max(1, min(len(ordered), 60))]

        # -- assemble dot coordinates ---------------------------------------
        cell = {(r[cluster_col], r[term_c]): r for _, r in sub_all.iterrows()}
        xs: list[int] = []
        ys: list[int] = []
        svals_list: list[float] = []
        cvals_list: list[float] = []
        for ti, term in enumerate(ordered):
            y = len(ordered) - 1 - ti  # first term at top after we set limits
            for ci, cl in enumerate(clusters):
                row = cell.get((cl, term))
                if row is None:
                    continue
                xs.append(ci)
                ys.append(y)
                sv = row.get(size_c) if size_c else np.nan
                svals_list.append(float(sv) if pd.notna(sv) else np.nan)
                cvals_list.append(float(row.get(color_c)) if pd.notna(row.get(color_c)) else np.nan)
        if not xs:
            fig, ax0 = _empty_placeholder_fig("No enriched cells to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        svals = np.asarray(svals_list, dtype=float)
        cvals = np.asarray(cvals_list, dtype=float)

        # size scaling to a visible area range
        s_min, s_max = float(dot_size_range[0]), float(dot_size_range[1])
        finite_s = svals[np.isfinite(svals)]
        if finite_s.size == 0 or np.nanmax(finite_s) <= np.nanmin(finite_s):
            sizes = np.full(len(svals), (s_min + s_max) / 2.0)
        else:
            lo, hi = float(np.nanmin(finite_s)), float(np.nanmax(finite_s))
            sizes = s_min + (np.nan_to_num(svals, nan=lo) - lo) / (hi - lo) * (s_max - s_min)

        # -- colormap. p-value columns are shown as -log10(p) so high=sig ----
        is_pval_color = _is_pvalue_color_column(color_c)
        cbar_label = color_c
        if is_pval_color:
            cvals, cbar_label = _enrichment_color_values(cvals, color_c)
        _register_scat_colormaps()
        # One-sided -log10(p) must use a sequential perceptually uniform colormap
        # (never a white-centered diverging map where mid-significance dots vanish).
        eff_cmap = _DEFAULT_CMAP_SEQUENTIAL if cmap == "auto" else cmap
        finite_c = cvals[np.isfinite(cvals)]
        vmin = float(np.nanmin(finite_c)) if finite_c.size else 0.0
        vmax = float(np.nanmax(finite_c)) if finite_c.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1e-9
        norm = Normalize(vmin=vmin, vmax=vmax)

        # -- figure ---------------------------------------------------------
        if figsize is None:
            fig_w = max(3.6, 1.15 * len(clusters) + 2.6)
            fig_h = max(2.6, 0.34 * len(ordered) + 1.4)
            figsize0 = (fig_w, fig_h)
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize0, dpi=dpi, constrained_layout=True)
            _created = True
        else:
            fig = ax.figure
            _created = False

        ax.set_axisbelow(True)
        ax.grid(True, which="major", linestyle=":", color="#E2E2E2", alpha=0.85, zorder=0)
        scatter = ax.scatter(
            xs,
            ys,
            s=sizes,
            c=cvals,
            cmap=eff_cmap,
            norm=norm,
            edgecolors="#333333",
            linewidths=0.3,
            alpha=0.95,
            zorder=3,
        )

        ax.set_xlim(-0.5, len(clusters) - 0.5)
        ax.set_ylim(-0.5, len(ordered) - 0.5)
        ax.set_xticks(range(len(clusters)))
        if show_cluster_size:
            shown = {cl: sum(1 for t in ordered if (cl, t) in cell) for cl in clusters}
            ax.set_xticklabels([f"{cl}\n({shown[cl]})" for cl in clusters], fontsize=fontsize)
        else:
            ax.set_xticklabels(clusters, fontsize=fontsize)
        # Horizontal cluster labels collide once names are long or numerous (e.g.
        # "DE_pseudobulk", "pseudobulk_unique"). Auto-rotate so labels stay legible;
        # short, few labels are left horizontal. Compare estimated label width to
        # the width actually available per column (from the figure width used
        # above) rather than a flat character-count threshold: a fixed threshold
        # like ">6 chars" rotates ordinary short names (e.g. "Monocyte" vs "CD4T")
        # that fit fine unrotated with few clusters, and rotating a two-line
        # "name\n(count)" tick label at 30 degrees makes those cases collide worse,
        # not better.
        # Use the actual tick strings (including "name\n(count)") and subtract
        # space taken by y-tick labels and the right-side colorbar/legend from
        # the figure width; figsize0[0] / n_clusters overestimates column width
        # and left medium names like "Monocytes" unrotated.
        tick_labels = [lab.get_text() for lab in ax.get_xticklabels()]
        longest = max(
            (max((len(line) for line in str(s).splitlines()), default=0) for s in tick_labels),
            default=0,
        )
        y_label_lens = [len(str(t)) for t in ordered]
        ylabel_in = 0.5 * fontsize / 72.0 * (max(y_label_lens) if y_label_lens else 8)
        ylabel_in = min(max(ylabel_in, 1.0), figsize0[0] * 0.55)
        right_in = 1.3  # colorbar + size legend
        plot_w = max(figsize0[0] - ylabel_in - right_in, 0.8)
        avail_col_width_in = plot_w / max(len(clusters), 1)
        est_label_width_in = longest * fontsize * 0.7 / 72.0
        if len(clusters) > 4 or est_label_width_in > avail_col_width_in * 0.8:
            for lab in ax.get_xticklabels():
                lab.set_rotation(30)
                lab.set_ha("right")
                lab.set_rotation_mode("anchor")

        def _clean(t):
            t = str(t).split(" (GO:")[0].split(" (KEGG")[0]
            return t[:48] + "…" if len(t) > 48 else t

        ax.set_yticks(range(len(ordered)))
        # ordered[0] was placed at the highest y, so label rows top-to-bottom
        ax.set_yticklabels([_clean(t) for t in ordered][::-1], fontsize=max(7, fontsize - 1))
        ax.set_xlabel("")
        if title:
            ax.set_title(title, fontsize=fontsize + 1, pad=8, fontweight="bold")
        setup_ax(
            ax,
            labelsize=fontsize,
            ticksize=max(7, fontsize - 1),
            outward=None,
            grid=False,
        )
        ax.tick_params(length=0)
        ax.grid(True, which="major", linestyle="--", color="#E8E8E8", alpha=0.85, zorder=0)
        ax.set_axisbelow(True)

        # colorbar anchored bottom-right so it never collides with top-right size legend
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.36, aspect=14, pad=0.025, anchor=(0.0, 0.0))
        cbar.set_label(cbar_label, fontsize=max(6.5, fontsize - 1), rotation=270, labelpad=12)
        _style_colorbar(cbar, labelsize=max(6.0, fontsize - 2))

        # size legend anchored top-right (above colorbar)
        if size_c is not None and finite_s.size and np.nanmax(finite_s) > np.nanmin(finite_s):
            lo, hi = float(np.nanmin(finite_s)), float(np.nanmax(finite_s))
            reps = [lo, (lo + hi) / 2.0, hi]
            handles = []
            labels = []
            for rv in reps:
                s_rv = s_min + (rv - lo) / (hi - lo) * (s_max - s_min)
                handles.append(
                    ax.scatter([], [], s=s_rv, c=GRAY, edgecolors="#333333", linewidths=0.3)
                )
                labels.append(f"{int(round(rv))}" if size_c == "Count" else f"{rv:.2g}")
            ax.legend(
                handles,
                labels,
                title=size_c,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0) if _created else (1.01, 1.0),
                frameon=False,
                labelspacing=1.0,
                fontsize=max(6.5, fontsize - 2),
                title_fontsize=max(6.5, fontsize - 1.5),
            )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


def enrich_upsetplot(
    enrich_df,
    cluster_col: str | None = None,
    pval_cutoff: float = 0.05,
    min_count: int = 1,
    max_terms: int = 40,
    title: str = "Enriched Term Overlap (UpSet-style)",
    set_color: str = BLUE,
    intersection_color: str = TEAL,
    dot_color: str = RED,
    inactive_color: str = "#E6E6E6",
    line_color: str = "#666666",
    figsize: tuple[float, float] = (8.5, 4.8),
    dpi: int = _DEFAULT_DPI,
    fontsize: int = _DEFAULT_FONTSIZE,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
):
    """
    UpSet-style plot for term overlap across clusters/groups (compareCluster style).

    Works directly on the output of:
      - scat.compare_enrichment(...)
      - scat.concat_compare_results(...)
      - or any df that has a "Cluster" (or cluster_col) + "Term"/"p.adjust"

    It shows:
    - Which enriched terms (padj < cutoff) are shared between different clusters/contrasts.
    - Set sizes (number of significant terms per cluster).
    - Intersection sizes (classic UpSet matrix + bars).

    Useful when you used `extract_gene_lists(..., separate_directions=True)`
    so that "up" and "down" from different contrasts appear as separate sets.

    If no 'Cluster' column is present, the whole table is treated as a single set (degrades
    gracefully to a simple bar of top terms).

    Parameters
    ----------
    cluster_col : str or None
        Column that defines the groups. Auto-detected if None.
    pval_cutoff : float
        Only terms with p.adjust (or similar) < cutoff are considered "enriched" for this plot.
    min_count : int
        Minimum gene count in the enrichment row to include the term.
    max_terms : int
        Cap on total unique terms considered (keeps plot readable).
    """
    with _style_context_if(use_style):
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax = _empty_placeholder_fig("No enrichment data for upset")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        df = enrich_df.copy()

        # detect cluster
        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group", "group"):
                if cand in df.columns:
                    cluster_col = cand
                    break

        # p-value column
        p_col = None
        for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj", "pvalue"):
            if c in df.columns:
                p_col = c
                break
        if p_col is None:
            p_col = df.columns[0]
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce").fillna(1.0)

        # count filter
        cnt_col = "Count" if "Count" in df.columns else None
        if cnt_col:
            df = df[pd.to_numeric(df[cnt_col], errors="coerce").fillna(0) >= min_count]

        # significant terms per cluster
        sig = df[df[p_col] < pval_cutoff].copy()
        if sig.empty:
            fig, ax = _empty_placeholder_fig("No significant terms at current cutoff")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # term column
        term_c = None
        for c in ["Term", "Description", "term", "description", "ID"]:
            if c in sig.columns:
                term_c = c
                break
        if term_c is None:
            term_c = sig.columns[0]

        if cluster_col and cluster_col in sig.columns:
            groups = sig[cluster_col].astype(str).unique().tolist()
            term_sets = {}
            for g in groups:
                terms = (
                    sig.loc[sig[cluster_col].astype(str) == g, term_c].astype(str).unique().tolist()
                )
                term_sets[g] = set(terms)
        else:
            # single group fallback
            terms = sig[term_c].astype(str).unique().tolist()[:max_terms]
            term_sets = {"all": set(terms)}

        # limit total terms shown for clarity
        all_terms = set()
        for s in term_sets.values():
            all_terms.update(s)
        if len(all_terms) > max_terms:
            # keep the most frequent across sets
            from collections import Counter

            freq: Counter[str] = Counter()
            for s in term_sets.values():
                for t in s:
                    freq[t] += 1
            keep = {t for t, _ in freq.most_common(max_terms)}
            for g in list(term_sets.keys()):
                term_sets[g] = term_sets[g] & keep
            all_terms = keep

        if not all_terms:
            fig, ax = _empty_placeholder_fig("No terms after filtering")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Build membership matrix (for UpSet)
        term_list = sorted(all_terms)
        clusters_sorted = sorted(term_sets.keys())
        membership = pd.DataFrame(0, index=term_list, columns=clusters_sorted, dtype=int)
        for cl, terms in term_sets.items():
            for t in terms:
                if t in membership.index:
                    membership.loc[t, cl] = 1

        # Intersection sizes
        # We group by the exact combination pattern
        combo = membership.apply(lambda r: tuple(r.values), axis=1)
        inter_sizes = combo.value_counts().sort_values(ascending=False)
        # Only show intersections with size >=1 (all do) and limit
        inter_sizes = inter_sizes.head(20)

        # Create figure layout with shared axes so bars and dot matrix align identically
        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.6, 3.5],
            height_ratios=[1.3, 3.2],
            hspace=0.14,
            wspace=0.10,
        )
        ax_set = fig.add_subplot(gs[1, 0])  # set size horizontal bars (left)
        ax_inter = fig.add_subplot(gs[0, 1])  # intersection sizes (top)
        ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_inter, sharey=ax_set)  # matrix

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        tick_fs = max(6.0, fontsize - 1.5)
        val_fs = max(6.0, fontsize - 2.0)

        # 1. Set sizes (horizontal bars)
        set_sizes = {cl: len(term_sets[cl]) for cl in clusters_sorted}
        set_vals = [set_sizes[c] for c in clusters_sorted]
        y_pos = np.arange(len(clusters_sorted))
        ax_set.barh(
            y_pos,
            set_vals,
            color=set_color,
            edgecolor="none",
            height=0.62,
        )
        ax_set.set_yticks(y_pos)
        ax_set.set_yticklabels(clusters_sorted, fontsize=tick_fs)
        ax_set.set_xlabel("Terms per group", fontsize=fontsize)
        ax_set.set_title("Set size", fontsize=fontsize + 0.5, fontweight=title_fw, pad=4)
        max_set = max(set_vals) if set_vals else 1
        ax_set.set_xlim(0, max_set * 1.22)
        for i, v in enumerate(set_vals):
            ax_set.text(v + max_set * 0.03, i, str(v), va="center", ha="left", fontsize=val_fs)
        setup_ax(ax_set, labelsize=fontsize, ticksize=tick_fs)

        # 2. Intersection size bars (top)
        inter_vals = [int(size) for _, size in inter_sizes.items()]
        x = np.arange(len(inter_vals))
        ax_inter.bar(x, inter_vals, width=0.68, color=intersection_color, edgecolor="none")
        ax_inter.set_ylabel("Intersection size", fontsize=fontsize)
        ax_inter.set_title(title, fontsize=fontsize + 1, fontweight=title_fw, pad=6)
        max_inter = max(inter_vals) if inter_vals else 1
        ax_inter.set_ylim(0, max_inter * 1.18)
        for xi, v in zip(x, inter_vals):
            ax_inter.text(
                float(xi),
                float(v) + max_inter * 0.025,
                str(v),
                ha="center",
                va="bottom",
                fontsize=val_fs,
            )
        setup_ax(ax_inter, labelsize=fontsize, ticksize=tick_fs)
        ax_inter.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Matrix (lower right) with alternating zebra row shading
        ax_mat.set_xlim(-0.5, len(inter_sizes) - 0.5)
        ax_mat.set_ylim(len(clusters_sorted) - 0.5, -0.5)  # top-to-bottom row order
        ax_mat.set_yticks(y_pos)
        ax_mat.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax_mat.set_xticks([])
        for row_idx in range(0, len(clusters_sorted), 2):
            ax_mat.axhspan(row_idx - 0.45, row_idx + 0.45, color="#F4F4F4", zorder=0)

        dot_s = min(95.0, max(36.0, 900.0 / max(len(inter_sizes), 6)))
        for col_idx, (pattern, _) in enumerate(inter_sizes.items()):
            active = [i for i, v in enumerate(pattern) if v == 1]
            if len(active) > 1:
                ax_mat.plot(
                    [col_idx, col_idx],
                    [min(active), max(active)],
                    color=line_color,
                    lw=1.3,
                    zorder=2,
                )
            for row_idx in range(len(clusters_sorted)):
                if pattern[row_idx] == 1:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s,
                        color=dot_color,
                        zorder=3,
                        edgecolors="none",
                    )
                else:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s * 0.55,
                        color=inactive_color,
                        zorder=1,
                        edgecolors="none",
                    )

        ax_mat.set_xlabel("Intersections (sorted by size)", fontsize=fontsize)
        sns.despine(ax=ax_mat, top=True, right=True, bottom=True, left=True)
        ax_mat.tick_params(left=False, bottom=False)

        # GridSpec with manually coordinated axes triggers a Matplotlib
        # compatibility warning even though the layout is intentional.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="This figure includes Axes that are not compatible with tight_layout.*",
                category=UserWarning,
            )
            fig.tight_layout()

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax_mat


# ---------------------------------------------------------------------------
# Gene-level UpSet (multiple DE results / gene lists)
# ---------------------------------------------------------------------------

# Column-name aliases for external DE tables (DESeq2 / edgeR / Seurat / limma / ...).
# Matching is case-insensitive on the *stripped* column name.
_LOGFC_ALIASES: tuple[str, ...] = (
    "logfc",
    "log2foldchange",
    "log2fc",
    "log2_fc",
    "avg_log2fc",
    "avg_logfc",
    "avglog2fc",
    "lfc",
    "logfoldchanges",
    "logfoldchange",
    "log_fc",
    "log.fc",
)
_PADJ_ALIASES: tuple[str, ...] = (
    "p_adj",
    "padj",
    "p.adjust",
    "p_adjust",
    "fdr",
    "qval",
    "q_value",
    "qvalue",
    "pvals_adj",
    "p_val_adj",
    "p.adj",
    "adj.p.val",
    "adj_p_val",
    "adj.pvalue",
    "adj_pvalue",
    "adj_p_value",
    "fdr_qval",
)
_PVAL_ALIASES: tuple[str, ...] = (
    "p_val",
    "pval",
    "pvalue",
    "p_value",
    "p.value",
    "pvals",
    "p.val",
    "p",
)
_GENE_ALIASES: tuple[str, ...] = (
    "gene",
    "genes",
    "gene_name",
    "gene_symbol",
    "genesymbol",
    "symbol",
    "feature",
    "features",
    "names",
    "gene_id",
    "geneid",
)


def _match_column(columns: Iterable[Any], aliases: tuple[str, ...]) -> str | None:
    """Return the first column whose casefold name is in ``aliases``."""
    alias_set = {a.casefold() for a in aliases}
    for c in columns:
        key = str(c).strip().casefold().replace(" ", "_")
        # also try raw casefold without space->underscore for names like "P.Value"
        raw = str(c).strip().casefold()
        if key in alias_set or raw in alias_set:
            return str(c)
    return None


def normalize_external_de(
    de_df: pd.DataFrame,
    *,
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    copy: bool = True,
) -> pd.DataFrame:
    """Normalize an external DE table to scATrans conventions for UpSet / filtering.

    Accepts common DESeq2 / Seurat / limma / edgeR column names and returns a
    DataFrame with:

    - **index** = gene symbols (from ``gene_col`` or an existing gene-like index)
    - **logFC** column (required unless the table is already a pure gene list)
    - **p_adj** column when any adjusted-p column is found (or filled with 0 if
      ``already_filtered=True`` / no p-value columns, so magnitude-only filtering works)

    Parameters
    ----------
    de_df : pd.DataFrame
        External differential-expression table.
    gene_col, logfc_col, padj_col, pval_col : str or None
        Explicit column names. When ``None``, aliases are auto-detected.
    already_filtered : bool
        If True (or when no p-value column exists), missing ``p_adj`` is filled
        with 0 so every row passes the adjusted-p gate and only ``logFC`` /
        direction cutoffs apply. Useful for pre-thresholded DEG lists.
    copy : bool
        Return a copy (default). Set False only when you own the input frame.

    Returns
    -------
    pd.DataFrame
        Index = genes; columns at least ``logFC`` and usually ``p_adj``.

    Examples
    --------
    >>> # DESeq2 results.csv with gene in a column
    >>> de = normalize_external_de(raw, gene_col="gene", logfc_col="log2FoldChange")
    >>> mem = build_gene_membership({"A": de, "B": de2}, direction="separate")
    """
    if not isinstance(de_df, pd.DataFrame):
        raise TypeError(f"de_df must be a DataFrame, got {type(de_df).__name__}")
    if de_df.empty:
        out = de_df.copy() if copy else de_df
        if "logFC" not in out.columns:
            out = out.copy()
            out["logFC"] = pd.Series(dtype=float)
        if "p_adj" not in out.columns:
            out["p_adj"] = pd.Series(dtype=float)
        return out

    df = de_df.copy() if copy else de_df

    # --- gene index ---
    gcol = gene_col
    if gcol is None:
        gcol = _match_column(df.columns, _GENE_ALIASES)
    if gcol is not None:
        if gcol not in df.columns:
            raise KeyError(f"gene_col={gcol!r} not in columns {list(df.columns)}")
        genes = df[gcol].astype(str)
        # drop the gene column from values if it would collide, keep other cols
        df = df.drop(columns=[gcol], errors="ignore")
        df.index = genes
    else:
        # index already gene-like: keep it; warn if it looks like a RangeIndex of ints
        if isinstance(df.index, pd.RangeIndex) or (
            pd.api.types.is_integer_dtype(df.index) and "logFC" not in df.columns
        ):
            logger.warning(
                "normalize_external_de: no gene column detected and index looks numeric; "
                "pass gene_col=... (e.g. 'gene' / 'Gene') so membership uses symbols."
            )
        df.index = df.index.astype(str)

    # de-duplicate genes (keep first)
    if df.index.has_duplicates:
        n_dup = int(df.index.duplicated().sum())
        logger.warning(
            "normalize_external_de: dropping %d duplicate gene row(s) (keep first).", n_dup
        )
        df = df[~df.index.duplicated(keep="first")]

    # --- logFC ---
    lcol = logfc_col
    if lcol is None and "logFC" in df.columns:
        lcol = "logFC"
    if lcol is None:
        lcol = _match_column(df.columns, _LOGFC_ALIASES)
    if lcol is None:
        raise ValueError(
            "normalize_external_de: could not find a logFC column. "
            f"Columns={list(df.columns)}. Pass logfc_col= explicitly "
            "(e.g. 'log2FoldChange', 'avg_log2FC')."
        )
    if lcol != "logFC":
        if "logFC" in df.columns and lcol != "logFC":
            # prefer explicit / detected alias over a pre-existing empty logFC
            pass
        df["logFC"] = pd.to_numeric(df[lcol], errors="coerce")
    else:
        df["logFC"] = pd.to_numeric(df["logFC"], errors="coerce")

    # --- p_adj / p_val ---
    acol = padj_col
    if acol is None and "p_adj" in df.columns:
        acol = "p_adj"
    if acol is None:
        acol = _match_column(df.columns, _PADJ_ALIASES)
    vcol = pval_col
    if vcol is None and "p_val" in df.columns:
        vcol = "p_val"
    if vcol is None:
        vcol = _match_column(df.columns, _PVAL_ALIASES)

    if acol is not None:
        df["p_adj"] = pd.to_numeric(df[acol], errors="coerce")
    if vcol is not None:
        df["p_val"] = pd.to_numeric(df[vcol], errors="coerce")

    has_p = "p_adj" in df.columns or "p_val" in df.columns
    if not has_p or already_filtered:
        if "p_adj" not in df.columns:
            df["p_adj"] = 0.0
            logger.info(
                "normalize_external_de: no adjusted p-value column "
                "(or already_filtered=True); filled p_adj=0 so only logFC/direction filters apply."
            )
        elif already_filtered:
            # still ensure finite values
            df["p_adj"] = pd.to_numeric(df["p_adj"], errors="coerce").fillna(0.0)

    # fill non-finite with neutral DE values so filter_active_genes is robust
    df["logFC"] = df["logFC"].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if "p_adj" in df.columns:
        df["p_adj"] = df["p_adj"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
        if already_filtered:
            # already_filtered means user trusts the rows; keep them past p gate
            df["p_adj"] = 0.0
    if "p_val" in df.columns:
        df["p_val"] = df["p_val"].replace([np.inf, -np.inf], np.nan).fillna(1.0)

    return df


def _dir_gene_set(
    de_df: pd.DataFrame,
    direction: str,
    *,
    pval_cutoff: float,
    padj_cutoff: float | None,
    logfc_cutoff: float,
    p_type: str = "auto",
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
) -> set[str]:
    """Filter one DE table to a directional gene set via :func:`filter_active_genes`.

    Lazily imported to avoid any pl<->tl import cycle. ``direction`` is one of
    ``"up"`` / ``"down"`` / ``"both"`` (mapped to ``logfc_direction``).
    External tables are normalized first (column aliases + gene index).
    ``p_type`` selects adjusted vs nominal p (see :func:`filter_active_genes`).
    """
    from .tl.filter import filter_active_genes  # lazy: no circular import

    work = de_df
    if normalize:
        work = normalize_external_de(
            de_df,
            gene_col=gene_col,
            logfc_col=logfc_col,
            padj_col=padj_col,
            pval_col=pval_col,
            already_filtered=already_filtered,
        )

    kwargs: dict[str, Any] = {
        "logfc_direction": direction,
        "logfc_cutoff": logfc_cutoff,
        "p_type": p_type,
    }
    # Prefer explicit padj_cutoff; else fall back to the legacy pval_cutoff name.
    # Which column is gated is controlled by p_type (adj / nominal / auto).
    if padj_cutoff is not None:
        kwargs["padj_cutoff"] = padj_cutoff
    else:
        kwargs["pval_cutoff"] = pval_cutoff
    sub = filter_active_genes(work, **kwargs)
    return set(sub.index.astype(str))


def build_gene_membership(
    de_results: Mapping[str, Any],
    *,
    direction: str = "separate",
    pval_cutoff: float = 0.05,
    padj_cutoff: float | None = None,
    p_type: str = "auto",
    logfc_cutoff: float = 0.0,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
) -> pd.DataFrame:
    """Turn several DE results (or ready-made gene lists) into a gene x set membership matrix.

    This is the data-wrangling front end for :func:`gene_upsetplot`: multiple DE
    tables cannot be fed to an UpSet plot directly, they must first be reduced to
    directional gene *sets* and stacked into a 0/1 membership matrix.

    **External tables are welcome.** By default each DataFrame is passed through
    :func:`normalize_external_de`, which maps common aliases
    (``log2FoldChange`` / ``avg_log2FC`` → ``logFC``, ``padj`` / ``p.adjust`` →
    ``p_adj``, ``gene`` / ``Gene`` → index) so DESeq2 / Seurat / limma exports
    work without manual rename.

    Parameters
    ----------
    de_results : Mapping[str, DataFrame | Iterable[str]]
        ``{name: de_df}`` (primary use) or ``{name: [gene, ...]}``. DE tables may
        be scATrans output **or** external tools (gene as index or column).
        A plain gene list/set is taken as-is (already filtered; ``direction`` is
        ignored for that entry and it becomes a single set under ``name``).
    direction : {"separate", "up", "down", "both"}

        - ``"separate"`` (default): each DE table becomes **two** sets,
          ``name{up_suffix}`` and ``name{down_suffix}`` -- so common-up and
          common-down genes are both visible in one UpSet plot.

        - ``"up"`` / ``"down"``: one set per table (upregulated / downregulated only).
        - ``"both"``: one set per table, differentially expressed either way (``|logFC|``).

    pval_cutoff, padj_cutoff, logfc_cutoff : float
        Thresholds forwarded to :func:`filter_active_genes` (only applied to
        DataFrame inputs). ``padj_cutoff`` wins when both p-value cutoffs are given.
    p_type : {"auto", "adj", "nominal"}
        Which p-value column to gate on (forwarded to :func:`filter_active_genes`):

        - ``"auto"`` (default): ``p_adj`` if present, else ``p_val``
        - ``"adj"``: always adjusted p (``p_adj``) — FDR-controlled lists
        - ``"nominal"``: always raw p (``p_val``) — exploratory / underpowered designs

        Aliases: ``padj`` / ``p_adj`` → adj; ``pval`` / ``p_val`` → nominal.
    up_suffix, down_suffix : str
        Column-name suffixes used in ``"separate"`` mode (also what
        :func:`common_genes` looks for when ``direction=`` is passed there).
    gene_col, logfc_col, padj_col, pval_col : str or None
        Optional explicit column names for external tables (forwarded to
        :func:`normalize_external_de`). Leave as ``None`` for auto-detect.
    already_filtered : bool
        If True, treat rows as pre-thresholded DEGs (p-value gate always passes;
        only logFC direction/magnitude is applied). Also useful when the table
        has no p-value column.
    normalize : bool
        If True (default), run :func:`normalize_external_de` on every DataFrame
        input. Set False only for already-normalized scATrans tables when you
        want to skip the (cheap) alias scan.

    Returns
    -------
    pd.DataFrame
        Membership matrix, index = gene, columns = sets, values in {0, 1}. The
        per-set gene lists are also stored under ``membership.attrs["gene_sets"]``.

    See Also
    --------
    normalize_external_de : standalone external-table normalizer.
    gene_upsetplot : plot the matrix as an UpSet figure.
    common_genes : pull the common-up / common-down intersection genes for enrichment.

    Examples
    --------
    >>> mem = build_gene_membership(
    ...     {"modelA": deA, "modelB": deB},
    ...     direction="separate", pval_cutoff=0.05, logfc_cutoff=0.3,
    ... )
    >>> gene_upsetplot(membership=mem, save_path="gene_upset.png")
    >>> up = common_genes(mem, direction="up")     # genes up in *every* model
    >>> enr = run_enrichment(up, adata=adata)       # feed straight into enrichment

    >>> # DESeq2-style CSV (gene column + log2FoldChange + padj)
    >>> mem = build_gene_membership(
    ...     {"fracture": deseq_df, "osteo": seurat_df},
    ...     direction="separate", pval_cutoff=0.05, logfc_cutoff=0.25,
    ... )
    """
    if not isinstance(de_results, Mapping):
        raise ValueError(
            "de_results must be a dict mapping name -> DE DataFrame or gene list, "
            f"got {type(de_results).__name__}."
        )
    direction = str(direction).lower()
    if direction not in {"separate", "up", "down", "both"}:
        raise ValueError(
            f"direction must be one of 'separate'/'up'/'down'/'both', got {direction!r}."
        )

    norm_kw: dict[str, Any] = {
        "gene_col": gene_col,
        "logfc_col": logfc_col,
        "padj_col": padj_col,
        "pval_col": pval_col,
        "already_filtered": already_filtered,
        "normalize": normalize,
        "p_type": p_type,
    }

    gene_sets: dict[str, set[str]] = {}
    for raw_name, val in de_results.items():
        name = str(raw_name)
        if isinstance(val, pd.DataFrame):
            if direction == "separate":
                gene_sets[f"{name}{up_suffix}"] = _dir_gene_set(
                    val,
                    "up",
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
                gene_sets[f"{name}{down_suffix}"] = _dir_gene_set(
                    val,
                    "down",
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
            else:
                gene_sets[name] = _dir_gene_set(
                    val,
                    direction,
                    pval_cutoff=pval_cutoff,
                    padj_cutoff=padj_cutoff,
                    logfc_cutoff=logfc_cutoff,
                    **norm_kw,
                )
        elif isinstance(val, pd.Series):
            gene_sets[name] = set(val.astype(str).tolist())
        elif isinstance(val, Iterable) and not isinstance(val, (str, bytes)):
            gene_sets[name] = {str(g) for g in val}
        else:
            raise ValueError(
                f"de_results[{name!r}] must be a DataFrame or an iterable of gene "
                f"names, got {type(val).__name__}."
            )

    all_genes = sorted(set().union(*gene_sets.values())) if gene_sets else []
    cols = list(gene_sets.keys())
    membership = pd.DataFrame(0, index=all_genes, columns=cols, dtype=int)
    for col, genes in gene_sets.items():
        if genes:
            membership.loc[sorted(genes), col] = 1
    membership.attrs["gene_sets"] = {c: sorted(g) for c, g in gene_sets.items()}
    return membership


def common_genes(
    membership: pd.DataFrame,
    *,
    direction: str | None = None,
    sets: list[str] | None = None,
    min_sets: int | None = None,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
) -> list[str]:
    """Genes shared across the selected sets of a :func:`build_gene_membership` matrix.

    The bridge from the UpSet view to enrichment: pull the common-up (or
    common-down) genes and feed them straight into :func:`scatrans.run_enrichment`.

    Parameters
    ----------
    membership : pd.DataFrame
        Gene x set 0/1 matrix from :func:`build_gene_membership`.
    direction : {"up", "down", None}
        Convenience selector for ``"separate"`` matrices: ``"up"`` uses every
        column ending in ``up_suffix``, ``"down"`` every ``down_suffix`` column.
        Ignored when ``sets`` is given. ``None`` uses all columns.
    sets : list[str] or None
        Explicit list of columns to intersect (overrides ``direction``).
    min_sets : int or None
        If None (default) a gene must be present in **all** selected sets (strict
        intersection = "common"). Otherwise keep genes present in >= ``min_sets``
        of them (relaxed / core signature).

    Returns
    -------
    list[str]
        Gene names, in the matrix's index order.
    """
    if not isinstance(membership, pd.DataFrame):
        raise ValueError("membership must be the DataFrame from build_gene_membership().")
    cols = [str(c) for c in membership.columns]
    if sets is not None:
        chosen = [c for c in sets if c in membership.columns]
        missing = [c for c in sets if c not in membership.columns]
        if missing:
            logger.warning("common_genes: ignoring unknown set(s): %s", missing)
    elif direction in ("up", "down"):
        suffix = up_suffix if direction == "up" else down_suffix
        chosen = [c for c in cols if c.endswith(suffix)]
        if not chosen:
            logger.warning(
                "common_genes: no columns end with %r; is this a 'separate' matrix?",
                suffix,
            )
    elif direction is None:
        chosen = cols
    else:
        raise ValueError(f"direction must be 'up', 'down', or None, got {direction!r}.")

    if not chosen:
        return []
    block = membership[chosen]
    if min_sets is None:
        mask = block.astype(bool).all(axis=1)
    else:
        mask = block.astype(bool).sum(axis=1) >= int(min_sets)
    return membership.index[mask.values].astype(str).tolist()


def collect_gene_sets(
    membership: pd.DataFrame,
    *,
    include_common: bool = True,
    up_suffix: str = "::up",
    down_suffix: str = "::down",
    min_sets: int | None = None,
) -> dict[str, list[str]]:
    """Collect per-condition up/down gene lists (+ common) from a membership matrix.

    Designed for scATrans DE DataFrames after :func:`build_gene_membership`
    with ``direction="separate"``. Works for **2, 3, or any number** of conditions:
    each membership column ``name::up`` / ``name::down`` becomes a list under
    keys ``name_up`` / ``name_down``. When ``include_common=True``, also adds
    ``common_up`` and ``common_down`` (strict intersection across all conditions,
    or relaxed via ``min_sets``).

    Parameters
    ----------
    membership : pd.DataFrame
        Output of :func:`build_gene_membership` (0/1 gene x set).
    include_common : bool
        If True (default), append ``common_up`` / ``common_down``.
    up_suffix, down_suffix : str
        Must match the suffixes used in :func:`build_gene_membership`.
    min_sets : int or None
        Forwarded to :func:`common_genes` for the common_* lists only.
        ``None`` = gene must appear in every condition (strict common).

    Returns
    -------
    dict[str, list[str]]
        Ordered: each condition's up, each condition's down, then common_up /
        common_down (if requested).

    Examples
    --------
    >>> # two scATrans DE tables
    >>> mem = build_gene_membership(
    ...     {"fracture": de1, "osteomyelitis": de2}, direction="separate"
    ... )
    >>> gs = collect_gene_sets(mem)
    >>> gs.keys()
    dict_keys(['fracture_up', 'osteomyelitis_up', 'fracture_down',
               'osteomyelitis_down', 'common_up', 'common_down'])

    >>> # three tables — same API
    >>> mem3 = build_gene_membership(
    ...     {"D1": de_d1, "D7": de_d7, "D14": de_d14}, direction="separate"
    ... )
    >>> gs3 = collect_gene_sets(mem3)
    """
    if not isinstance(membership, pd.DataFrame):
        raise ValueError("membership must be the DataFrame from build_gene_membership().")

    cols = [str(c) for c in membership.columns]
    up_cols = [c for c in cols if c.endswith(up_suffix)]
    down_cols = [c for c in cols if c.endswith(down_suffix)]

    def _list_for(col: str) -> list[str]:
        if col not in membership.columns:
            return []
        return membership.index[membership[col].astype(bool)].astype(str).tolist()

    def _clean(col: str, suffix: str) -> str:
        base = col[: -len(suffix)] if col.endswith(suffix) else col
        tag = "up" if suffix == up_suffix else "down"
        return f"{base}_{tag}"

    out: dict[str, list[str]] = {}
    for c in up_cols:
        out[_clean(c, up_suffix)] = _list_for(c)
    for c in down_cols:
        out[_clean(c, down_suffix)] = _list_for(c)

    if include_common:
        out["common_up"] = common_genes(
            membership,
            direction="up",
            min_sets=min_sets,
            up_suffix=up_suffix,
            down_suffix=down_suffix,
        )
        out["common_down"] = common_genes(
            membership,
            direction="down",
            min_sets=min_sets,
            up_suffix=up_suffix,
            down_suffix=down_suffix,
        )
    return out


def gene_upsetplot(
    de_results: Mapping[str, Any] | None = None,
    *,
    membership: pd.DataFrame | None = None,
    direction: str = "separate",
    pval_cutoff: float = 0.05,
    padj_cutoff: float | None = None,
    p_type: str = "auto",
    logfc_cutoff: float = 0.0,
    gene_col: str | None = None,
    logfc_col: str | None = None,
    padj_col: str | None = None,
    pval_col: str | None = None,
    already_filtered: bool = False,
    normalize: bool = True,
    min_subset_size: int = 1,
    max_intersections: int = 20,
    sort_by: str = "size",
    title: str = "Gene Overlap (UpSet)",
    set_color: str = BLUE,
    intersection_color: str = TEAL,
    dot_color: str = RED,
    inactive_color: str = "#E6E6E6",
    line_color: str = "#666666",
    figsize: tuple[float, float] = (8.5, 4.8),
    dpi: int = _DEFAULT_DPI,
    fontsize: int = _DEFAULT_FONTSIZE,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
):
    """UpSet plot of gene overlap across multiple DE results / gene lists.

    Gene-level companion to :func:`enrich_upsetplot` (which is term-level). Pure
    matplotlib, no external ``upsetplot`` dependency.

    Provide **either** ``de_results`` (a ``{name: de_df}`` mapping, filtered and
    stacked internally via :func:`build_gene_membership`) **or** a pre-built
    ``membership`` matrix. In ``direction="separate"`` mode each DE result yields a
    ``name::up`` and ``name::down`` set, so common-up and common-down genes appear
    as their own intersection columns in one figure.

    External DE tables (DESeq2 / Seurat / limma, etc.) are auto-normalized unless
    ``normalize=False``. Pass ``gene_col`` / ``logfc_col`` / ``padj_col`` when
    auto-detect fails.

    Parameters
    ----------
    de_results, direction, pval_cutoff, padj_cutoff, p_type, logfc_cutoff
        Forwarded to :func:`build_gene_membership` when ``membership`` is None.
        ``p_type`` selects adjusted (``"adj"``) vs nominal (``"nominal"``) p,
        or ``"auto"`` (prefer ``p_adj``).
    gene_col, logfc_col, padj_col, pval_col, already_filtered, normalize
        Also forwarded to :func:`build_gene_membership` for external-table support.
    membership : pd.DataFrame or None
        Pre-built gene x set matrix; bypasses the internal build step.
    min_subset_size : int
        Hide intersections smaller than this (keeps the plot readable).
    max_intersections : int
        Cap on the number of intersection columns drawn.
    sort_by : {"size", "degree"}
        Order intersection columns by size (default) or by number of sets involved.
    set_color : str
        Color of the left-hand set-size bars. Any matplotlib color.
    intersection_color : str or list[str]
        Color of the top intersection bars. A single color applies to all; a list
        is used per column (cycled) so you can highlight specific intersections
        (e.g. the common-up / common-down columns).
    dot_color : str or list[str]
        Color of the *active* (filled) matrix dots. Single color or per-column list
        (cycled), matching ``intersection_color`` semantics.
    inactive_color : str
        Color of the empty matrix dots.
    line_color : str
        Color of the vertical connector lines in the dot matrix.

    Returns
    -------
    (fig, ax_mat)
        To also retrieve the gene lists, call :func:`build_gene_membership` /
        :func:`common_genes` (see their examples).

    Examples
    --------
    >>> # custom palette + highlight the first two intersection columns in orange
    >>> gene_upsetplot(
    ...     membership=mem, set_color="#8888CC", dot_color="#333333",
    ...     intersection_color=["#EE7733", "#EE7733"] + ["#999999"] * 18,
    ... )
    """

    def _color_at(spec, idx, n):
        """Resolve a single color from a str or per-column list (cycled).

        A string, or an RGB(A) tuple of numbers, is a *single* matplotlib color
        and is returned as-is; only a sequence of colors is indexed per column.
        """
        if isinstance(spec, (str, bytes)) or not isinstance(spec, Iterable):
            return spec
        seq = list(spec)
        if not seq:
            return dot_color if isinstance(dot_color, (str, bytes)) else "#CC3311"
        # An RGB/RGBA tuple (all numbers) is one color, not a per-column list.
        if all(isinstance(v, (int, float)) for v in seq):
            return spec
        return seq[idx % len(seq)]

    with _style_context_if(use_style):
        if membership is None:
            if de_results is None:
                raise ValueError("Pass either de_results or membership.")
            membership = build_gene_membership(
                de_results,
                direction=direction,
                pval_cutoff=pval_cutoff,
                padj_cutoff=padj_cutoff,
                p_type=p_type,
                logfc_cutoff=logfc_cutoff,
                gene_col=gene_col,
                logfc_col=logfc_col,
                padj_col=padj_col,
                pval_col=pval_col,
                already_filtered=already_filtered,
                normalize=normalize,
            )

        if membership is None or membership.empty or membership.shape[1] == 0:
            fig, ax = _empty_placeholder_fig("No genes for UpSet at current cutoffs")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        mem = membership.astype(bool)
        # Drop genes that belong to no set (can occur with an external membership).
        mem = mem[mem.any(axis=1)]
        if mem.empty:
            fig, ax = _empty_placeholder_fig("No genes fall into any set")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        sets_sorted = sorted(mem.columns.astype(str))
        mem = mem[sets_sorted]
        set_sizes = {c: int(mem[c].sum()) for c in sets_sorted}

        # Intersection sizes: group genes by their exact 0/1 membership pattern.
        combo = mem.apply(lambda r: tuple(int(v) for v in r.values), axis=1)
        inter_sizes = combo.value_counts()
        inter_sizes = inter_sizes[inter_sizes >= max(1, min_subset_size)]
        if inter_sizes.empty:
            fig, ax = _empty_placeholder_fig("No intersections >= min_subset_size")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax
        if str(sort_by).lower() == "degree":
            inter_sizes = inter_sizes.sort_index(key=lambda idx: [sum(p) for p in idx])
        else:
            inter_sizes = inter_sizes.sort_values(ascending=False)
        inter_sizes = inter_sizes.head(max_intersections)

        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.6, 3.5],
            height_ratios=[1.3, 3.2],
            hspace=0.14,
            wspace=0.10,
        )
        ax_set = fig.add_subplot(gs[1, 0])
        ax_inter = fig.add_subplot(gs[0, 1])
        ax_mat = fig.add_subplot(gs[1, 1], sharex=ax_inter, sharey=ax_set)

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        tick_fs = max(6.0, fontsize - 1.5)
        val_fs = max(6.0, fontsize - 2.0)

        # 1. Set sizes (left horizontal bars)
        y_pos = np.arange(len(sets_sorted))
        set_vals = [set_sizes[c] for c in sets_sorted]
        ax_set.barh(
            y_pos,
            set_vals,
            color=set_color,
            edgecolor="none",
            height=0.62,
        )
        ax_set.set_yticks(y_pos)
        ax_set.set_yticklabels(sets_sorted, fontsize=tick_fs)
        ax_set.set_xlabel("Genes per set", fontsize=fontsize)
        ax_set.set_title("Set size", fontsize=fontsize + 0.5, fontweight=title_fw, pad=4)
        max_set = max(set_vals) if set_vals else 1
        ax_set.set_xlim(0, max_set * 1.22)
        for i, v in enumerate(set_vals):
            ax_set.text(v + max_set * 0.03, i, str(v), va="center", ha="left", fontsize=val_fs)
        setup_ax(ax_set, labelsize=fontsize, ticksize=tick_fs)

        # 2. Intersection size bars (top)
        inter_vals = [int(v) for v in inter_sizes.values]
        x = np.arange(len(inter_vals))
        bar_colors = [_color_at(intersection_color, i, len(inter_vals)) for i in x]
        ax_inter.bar(x, inter_vals, width=0.68, color=bar_colors, edgecolor="none")
        ax_inter.set_ylabel("Intersection", fontsize=fontsize)
        ax_inter.set_title(title, fontsize=fontsize + 1, fontweight=title_fw, pad=6)
        max_inter = max(inter_vals) if inter_vals else 1
        ax_inter.set_ylim(0, max_inter * 1.18)
        for xi, v in zip(x, inter_vals):
            ax_inter.text(
                float(xi),
                float(v) + max_inter * 0.025,
                str(v),
                ha="center",
                va="bottom",
                fontsize=val_fs,
            )
        setup_ax(ax_inter, labelsize=fontsize, ticksize=tick_fs)
        ax_inter.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Matrix (lower right) with alternating zebra row shading
        ax_mat.set_xlim(-0.5, len(inter_sizes) - 0.5)
        ax_mat.set_ylim(len(sets_sorted) - 0.5, -0.5)
        ax_mat.set_yticks(y_pos)
        ax_mat.tick_params(axis="y", which="both", left=False, labelleft=False)
        ax_mat.set_xticks([])
        for row_idx in range(0, len(sets_sorted), 2):
            ax_mat.axhspan(row_idx - 0.45, row_idx + 0.45, color="#F4F4F4", zorder=0)

        dot_s = min(95.0, max(36.0, 900.0 / max(len(inter_sizes), 6)))
        for col_idx, pattern in enumerate(inter_sizes.index):
            active = [i for i, v in enumerate(pattern) if v == 1]
            if len(active) > 1:
                ax_mat.plot(
                    [col_idx, col_idx],
                    [min(active), max(active)],
                    color=line_color,
                    lw=1.3,
                    zorder=2,
                )
            active_c = _color_at(dot_color, col_idx, len(inter_sizes))
            for row_idx in range(len(sets_sorted)):
                if pattern[row_idx] == 1:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s,
                        color=active_c,
                        zorder=3,
                        edgecolors="none",
                    )
                else:
                    ax_mat.scatter(
                        col_idx,
                        row_idx,
                        s=dot_s * 0.55,
                        color=inactive_color,
                        zorder=1,
                        edgecolors="none",
                    )
        sort_label = "degree" if sort_by == "degree" else "size"
        ax_mat.set_xlabel(f"Intersections (sorted by {sort_label})", fontsize=fontsize)
        sns.despine(ax=ax_mat, top=True, right=True, bottom=True, left=True)
        ax_mat.tick_params(left=False, bottom=False)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fig.tight_layout()
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax_mat


def enrich_vennplot(
    enrich_df,
    cluster_col: str | None = None,
    pval_cutoff: float = 0.05,
    min_count: int = 1,
    max_terms: int = 200,
    title: str | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    fontsize: int = _DEFAULT_FONTSIZE,
    colors: list | None = None,
    save_path: str | None = None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Simple multi-group Venn diagram for significant enriched terms across clusters.

    Useful companion to enrich_upsetplot when you have 2-3 (max 4) groups and
    want a classic overlapping-circles view of shared vs unique terms.

    Works on the DataFrame returned by compare_enrichment / concat_compare_results
    (must have a Cluster column and p.adjust / Term).

    For >4 groups it gracefully degrades to a warning + the first 4.

    Pure matplotlib (no extra deps).
    """
    ctx = _style_context_if(use_style)
    with ctx:
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            fig, ax = _empty_placeholder_fig("No data for Venn")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        df = enrich_df.copy()

        if cluster_col is None:
            for cand in ("Cluster", "cluster", "Group"):
                if cand in df.columns:
                    cluster_col = cand
                    break
        if not cluster_col or cluster_col not in df.columns:
            # single set fallback
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
            ax.text(
                0.5, 0.5, "No Cluster column - nothing to Venn", ha="center", transform=ax.transAxes
            )
            ax.axis("off")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # p col
        p_col = next(
            (c for c in ("p.adjust", "Adjusted P-value", "p_adj", "padj") if c in df.columns), None
        )
        if p_col is None:
            p_col = df.columns[0]
        df[p_col] = pd.to_numeric(df[p_col], errors="coerce").fillna(1)

        if "Count" in df.columns:
            df = df[pd.to_numeric(df["Count"], errors="coerce").fillna(0) >= min_count]

        sig = df[df[p_col] < float(pval_cutoff)].copy()
        if sig.empty:
            fig, ax = _empty_placeholder_fig("No significant terms")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        term_col = next(
            (c for c in ["Term", "Description", "term", "ID"] if c in sig.columns), sig.columns[0]
        )

        clusters = [str(x) for x in sig[cluster_col].dropna().unique().tolist()]
        if len(clusters) > 4:
            logger.warning("enrich_vennplot supports up to 4 groups; using first 4.")
            clusters = clusters[:4]

        term_sets = {}
        for cl in clusters:
            terms = set(sig.loc[sig[cluster_col].astype(str) == cl, term_col].astype(str).tolist())
            term_sets[cl] = terms

        all_terms = set.union(*term_sets.values()) if term_sets else set()
        if len(all_terms) > max_terms:
            logger.info("Limiting Venn to %d most frequent terms", max_terms)
            # keep most recurrent
            from collections import Counter

            freq = Counter(t for s in term_sets.values() for t in s)
            keep = {t for t, _ in freq.most_common(max_terms)}
            for k in list(term_sets):
                term_sets[k] = term_sets[k] & keep

        # Draw
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.5, 1.5)
        ax.set_aspect("equal")
        ax.axis("off")
        if title:
            ax.set_title(title, fontsize=fontsize + 2, fontweight="bold")

        n = len(clusters)
        if n == 0:
            ax.text(0.5, 0.5, "No groups", ha="center", transform=ax.transAxes)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Simple circle positions for 2-3-4 sets
        default_colors = palette("nature", n=4)
        cols = colors or default_colors[:n]

        position_map: dict[int, list[tuple[float, float, float]]] = {
            1: [(0.0, 0.0, 0.9)],
            2: [(-0.35, 0.15, 0.75), (0.35, 0.15, 0.75)],
            3: [(-0.45, 0.25, 0.7), (0.45, 0.25, 0.7), (0.0, -0.45, 0.7)],
            4: [(-0.5, 0.4, 0.6), (0.5, 0.4, 0.6), (-0.5, -0.35, 0.6), (0.5, -0.35, 0.6)],
        }
        pos_list = position_map[n]

        from matplotlib.patches import Circle

        cluster_names = [str(c) for c in clusters]
        for (cx, cy, r), col, name in zip(pos_list, cols, cluster_names):
            circ = Circle((cx, cy), r, facecolor=col, alpha=0.25, edgecolor=col, linewidth=2)
            ax.add_patch(circ)
            # Place each circle's name on its *outer* side (above circles in the
            # upper half, below the bottom circle) so names never land in the
            # central intersection zone on top of the region counts.
            if cy >= 0:
                label_y, label_va = cy + r + 0.12, "bottom"
            else:
                label_y, label_va = cy - r - 0.14, "top"
            ax.text(
                cx,
                label_y,
                name,
                ha="center",
                va=label_va,
                fontsize=fontsize - 1,
                fontweight="bold",
            )

        # Region counts (exclusive set differences so unlabeled regions are not implied zero)
        if n >= 2:
            sets_list = [term_sets[c] for c in clusters]
            if n == 2:
                a, b = sets_list[0], sets_list[1]
                ax.text(
                    0,
                    0.15,
                    str(len(a & b)),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                )
                ax.text(
                    -0.7,
                    0.15,
                    str(len(a - b)),
                    ha="center",
                    fontsize=fontsize - 1,
                    color="#333",
                )
                ax.text(
                    0.7,
                    0.15,
                    str(len(b - a)),
                    ha="center",
                    fontsize=fontsize - 1,
                    color="#333",
                )
            elif n == 3:
                a, b, c = sets_list[0], sets_list[1], sets_list[2]
                only_a = a - b - c
                only_b = b - a - c
                only_c = c - a - b
                ab = (a & b) - c
                ac = (a & c) - b
                bc = (b & c) - a
                abc = a & b & c
                # Positions match the 3-circle layout above (approx.)
                ax.text(-0.75, 0.4, str(len(only_a)), ha="center", fontsize=fontsize - 2)
                ax.text(0.75, 0.4, str(len(only_b)), ha="center", fontsize=fontsize - 2)
                ax.text(0.0, -0.85, str(len(only_c)), ha="center", fontsize=fontsize - 2)
                ax.text(0.0, 0.45, str(len(ab)), ha="center", fontsize=fontsize - 2)
                ax.text(-0.35, -0.1, str(len(ac)), ha="center", fontsize=fontsize - 2)
                ax.text(0.35, -0.1, str(len(bc)), ha="center", fontsize=fontsize - 2)
                ax.text(
                    0.0,
                    0.05,
                    str(len(abc)),
                    ha="center",
                    va="center",
                    fontsize=fontsize,
                    fontweight="bold",
                )
            else:
                # 4-set: label exclusive counts on circles + side legend for all
                # non-empty regions (pairwise / triple / all-four) so shared
                # terms are not invisible. Prefer enrich_upsetplot for dense overlap.
                from itertools import combinations as _comb

                region_lines: list[str] = []
                names = [str(c) for c in clusters]
                for rsize in range(1, n + 1):
                    for idxs in _comb(range(n), rsize):
                        inter = sets_list[idxs[0]].copy()
                        for j in idxs[1:]:
                            inter &= sets_list[j]
                        for j in range(n):
                            if j not in idxs:
                                inter -= sets_list[j]
                        if not inter:
                            continue
                        label = "∩".join(names[i] for i in idxs)
                        if rsize == 1:
                            label = f"only {names[idxs[0]]}"
                        region_lines.append(f"{label}: {len(inter)}")

                for i, s in enumerate(sets_list):
                    others = set.union(*(sets_list[j] for j in range(n) if j != i))
                    only = s - others
                    cx, cy, r = pos_list[i]
                    ax.text(
                        cx,
                        cy,
                        str(len(only)),
                        ha="center",
                        va="center",
                        fontsize=fontsize - 2,
                        color="#333",
                    )
                if region_lines:
                    legend_txt = "Regions (exclusive):\n" + "\n".join(region_lines[:16])
                    if len(region_lines) > 16:
                        legend_txt += f"\n… +{len(region_lines) - 16} more"
                    ax.text(
                        1.02,
                        0.5,
                        legend_txt,
                        transform=ax.transAxes,
                        va="center",
                        ha="left",
                        fontsize=max(7, fontsize - 3),
                        family="monospace",
                        bbox={
                            "boxstyle": "round,pad=0.3",
                            "facecolor": "white",
                            "edgecolor": "#ccc",
                        },
                    )
                logger.info(
                    "enrich_vennplot: %d groups — exclusive counts on circles; "
                    "full region sizes in side legend (%d non-empty). "
                    "Prefer enrich_upsetplot for dense multi-group overlaps.",
                    n,
                    len(region_lines),
                )

        caption = f"Significant enriched terms (adj. P < {pval_cutoff:.2g})"
        ax.text(
            0.5,
            -0.06,
            caption,
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=max(6.5, fontsize - 2),
            color=INK,
        )

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, ax


def gseaplot(
    ranked_genes: pd.Series | Mapping | Iterable,
    gsea_result: pd.DataFrame | None = None,
    term: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (6.5, 5.5),
    dpi: int = _DEFAULT_DPI,
    color: str = TEAL,
    cmap: str = _DEFAULT_CMAP_DIVERGING,
    ax: Any | None = None,
    show: bool = True,
    use_style: bool = False,
    save_path: str | None = None,
    pheno_pos: str = "Pos",
    pheno_neg: str = "Neg",
    **kwargs: Any,
) -> tuple[Any | None, Any | None]:
    """
    Classic GSEA plot: running enrichment score (RES) curve + hits + ranked list.

    Accepts results from `scat.run_gsea`.

    Prefer ``gsea_result`` from :func:`scatrans.run_gsea` so
    ``.attrs['gsea_details']`` supplies the exact RES curve. Without that
    payload the plot falls back to a signed weighted running-sum approximation
    (can go negative for downregulated sets; **not** min-max scaled to [0, 1]).

    Parameters
    ----------
    ranked_genes : pd.Series or list-like
        Gene scores (index=genes, values=scores). Same as passed to run_gsea.
    gsea_result : pd.DataFrame, optional
        Result from run_gsea(). If provided with `term`, will try to use pre-computed
        RES curve and hits stored in .attrs['gsea_details'] for pixel-perfect match.
    term : str, optional
        Term name to plot (must match a row in gsea_result["Term"]).
    title, figsize, dpi, save_path, show, use_style, ax : standard scATrans plot args.
    color : color for the RES curve and hit ticks.
    cmap : colormap for the ranked list bar at bottom.
    pheno_pos, pheno_neg : labels for phenotype (shown in plot).
    """
    with _style_context_if(use_style):
        if isinstance(ranked_genes, pd.DataFrame):
            raise TypeError(
                "ranked_genes must be a one-dimensional pd.Series, dict, or gene list, "
                f"but received a DataFrame with shape {ranked_genes.shape}. "
                "Did you mean to pass the run_gsea() result as the second argument "
                "(gsea_result=...) instead of the first positional argument?"
            )
        # Normalize ranked input to Series
        if isinstance(ranked_genes, (list, tuple)):
            # assume order high->low, make scores
            ranked = pd.Series(
                range(len(ranked_genes), 0, -1), index=[str(x) for x in ranked_genes]
            )
        elif isinstance(ranked_genes, Mapping):
            ranked = pd.Series(ranked_genes)
        else:
            ranked = pd.Series(ranked_genes)

        ranked = ranked.dropna()
        ranked.index = ranked.index.astype(str)
        if len(ranked) == 0:
            logger.warning("No ranked genes for gseaplot")
            fig, ax = _empty_placeholder_fig("No ranked genes", figsize=figsize, dpi=dpi)
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        # Prefer gseapy's post-sort ranking so RES/hits and the bottom bar share one axis.
        if gsea_result is not None:
            ranking_attr = getattr(gsea_result, "attrs", {}).get("ranking")
            if ranking_attr is not None:
                ranked = pd.Series(ranking_attr, dtype=float)
                ranked.index = ranked.index.astype(str)
                ranked = ranked.dropna()

        # Try to get precomputed data from gsea_result.attrs
        RES = None
        hits = None
        nes = np.nan
        pval = np.nan
        fdr = np.nan
        used_term = term

        if gsea_result is not None and term is not None:
            df = gsea_result
            # find the row
            mask = (
                df["Term"].astype(str).str.strip().str.lower() == str(term).strip().lower()
                if "Term" in df.columns
                else pd.Series(False, index=df.index)
            )
            if mask.any():
                row = df.loc[mask].iloc[0]
                if "NES" in row:
                    nes = row.get("NES", np.nan)
                if "pvalue" in row or "NOM p-val" in row:
                    pval = row.get("pvalue", row.get("NOM p-val", np.nan))
                if "p.adjust" in row or "FDR q-val" in row:
                    fdr = row.get("p.adjust", row.get("FDR q-val", np.nan))
                used_term = row.get("Term", term)

            # precomputed from our run_gsea
            if "gsea_details" in getattr(df, "attrs", {}):
                details = df.attrs["gsea_details"]
                key = None
                for k in details:
                    if str(k).strip().lower() == str(term).strip().lower():
                        key = k
                        break
                if key and isinstance(details[key], dict):
                    d = details[key]
                    RES = d.get("RES")
                    hits = d.get("hits", [])
                    if "nes" in d:
                        nes = d["nes"]
                    if "pval" in d:
                        pval = d["pval"]
                    if "fdr" in d:
                        fdr = d["fdr"]

        # (optional future: recompute via gseapy if needed)

        # If still no RES, compute a basic RES (approximation; for exact use run_gsea + stored)
        if RES is None:
            # Try to recover genes for the term (leading_edge / gene lists if present).
            # Note: leading_edge is only a subset of the full set — the curve is approximate.
            gene_set = set()
            if gsea_result is not None and term is not None and "Term" in gsea_result.columns:
                try:
                    row = gsea_result.loc[
                        gsea_result["Term"].astype(str).str.lower() == str(term).lower()
                    ].iloc[0]
                    for col in ("leading_edge", "Lead_genes", "geneID", "Genes", "genes"):
                        if col not in gsea_result.columns:
                            continue
                        raw = row.get(col)
                        if isinstance(raw, str) and raw.strip():
                            gene_set = {
                                g.strip() for g in raw.replace(",", ";").split(";") if g.strip()
                            }
                            break
                        if isinstance(raw, (list, tuple, set)):
                            gene_set = {str(g) for g in raw}
                            break
                except Exception:
                    pass
            if not gene_set:
                # last resort: empty plot
                logger.warning(
                    "Could not recover gene set or RES for term %s. Plotting empty.", term
                )
                fig, ax = _empty_placeholder_fig(
                    f"No data for term {term}", figsize=figsize, dpi=dpi
                )
                _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
                return fig, ax

            # Weighted KS running enrichment score (classic GSEA-style).
            # Prefer precomputed RES from run_gsea (.attrs["gsea_details"]); this path is
            # only a fallback when that payload is missing. Keep the raw signed curve
            # (can go negative for downregulated sets) — never min-max to [0, 1], which
            # would destroy sign and contradict the NES annotation.
            logger.warning(
                "gseaplot: no precomputed RES for term %r; computing an approximate "
                "running enrichment score. Prefer results from scat.run_gsea() so "
                "gsea_details stores the exact curve.",
                term,
            )
            # Classic prerank walks the list high→low by score; unsorted Series
            # (e.g. all_results['logFC'] still ordered by active_score) yields a
            # wrong running ES.
            ranked = ranked.astype(float)
            ranked = ranked.sort_values(ascending=False, kind="mergesort")
            N = len(ranked)
            k = len(gene_set & set(ranked.index))
            if k == 0:
                RES = [0.0] * N
                hits = []
            else:
                weights = np.abs(ranked.values.astype(float, copy=False))
                hit_idx = [i for i, g in enumerate(ranked.index) if g in gene_set]
                sum_hit = float(weights[hit_idx].sum()) or 1.0
                miss = 1.0 / (N - k) if k < N else 0.0
                running = 0.0
                RES = []
                hits = []
                for i, g in enumerate(ranked.index):
                    if g in gene_set:
                        running += weights[i] / sum_hit
                        hits.append(i)
                    else:
                        running -= miss
                    RES.append(running)

        # Now plot
        if ax is not None:
            logger.warning(
                "gseaplot creates a 3-panel figure and does not support single `ax`. "
                "Returning a new figure."
            )
        fig, axes = plt.subplots(
            3,
            1,
            figsize=figsize,
            dpi=dpi,
            gridspec_kw={"height_ratios": [0.52, 0.12, 0.36], "hspace": 0.06},
            sharex=True,
            constrained_layout=True,
        )
        ax1, ax2, ax3 = axes  # RES, hits, ranked
        _created = True

        # Align RES and ranked metric lengths defensively
        res_arr = np.asarray(RES, dtype=float)
        rank_vals = np.asarray(ranked.values, dtype=float)
        n_pts = min(len(res_arr), len(rank_vals))
        res_arr = res_arr[:n_pts]
        rank_vals = rank_vals[:n_pts]
        x = np.arange(n_pts)

        # 1. RES curve
        _register_scat_colormaps()
        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        ax1.plot(x, res_arr, color=color, linewidth=1.35)
        ax1.axhline(0, color=_DEFAULT_REF_LINE, linewidth=0.6, linestyle="--", alpha=0.8)
        ax1.fill_between(x, res_arr, 0, alpha=0.14, color=color)
        ax1.set_ylabel("Enrichment score (ES)", fontsize=8.5)
        ax1.set_title(title or (used_term or "GSEA"), fontsize=9.5, fontweight=title_fw, pad=5)
        setup_ax(ax1, labelsize=8.5, ticksize=7.5, outward=None)
        ax1.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # Clean statistical annotation (skip NaN fields)
        stat_lines = []
        if np.isfinite(nes):
            stat_lines.append(f"NES = {nes:.2f}")
        if np.isfinite(pval):
            stat_lines.append(f"P = {pval:.2g}")
        if np.isfinite(fdr):
            stat_lines.append(f"FDR = {fdr:.2g}")
        if stat_lines:
            ax1.text(
                0.98,
                0.95,
                "\n".join(stat_lines),
                transform=ax1.transAxes,
                ha="right",
                va="top",
                fontsize=7.5,
                color=INK,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "facecolor": "white",
                    "edgecolor": "#D0D0D0",
                    "linewidth": 0.5,
                    "alpha": 0.9,
                },
            )

        # 2. Hits barcode + rasterized 1D color strip
        ax2.set_ylim(-0.5, 0.5)
        if n_pts > 0:
            norm = _make_diverging_norm(rank_vals, vcenter=0.0)
            strip = rank_vals[np.newaxis, :]
            ax2.imshow(
                strip,
                aspect="auto",
                cmap=cmap,
                norm=norm,
                extent=(-0.5, n_pts - 0.5, -0.5, -0.18),
                interpolation="nearest",
                rasterized=True,
                zorder=1,
            )
        if hits:
            valid_hits = [h for h in hits if 0 <= h < n_pts]
            if valid_hits:
                ax2.vlines(
                    valid_hits, -0.15, 0.42, colors=INK, linewidth=0.55, alpha=0.85, zorder=2
                )
        ax2.set_yticks([])
        ax2.set_ylabel("Hits", fontsize=8, rotation=0, ha="right", va="center")
        sns.despine(ax=ax2, top=True, right=True, left=True, bottom=True)
        ax2.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

        # 3. Ranked metric (bars for small sets; fast fill_between for genome-wide >500 genes)
        if n_pts > 0:
            if n_pts <= 500:
                norm_bar = _make_diverging_norm(rank_vals, vcenter=0.0)
                bar_colors = (
                    plt.get_cmap(cmap)(norm_bar(rank_vals)) if norm_bar is not None else color
                )
                ax3.bar(
                    x,
                    rank_vals,
                    color=bar_colors,
                    width=1.0,
                    edgecolor="none",
                    **_rasterize_kwargs(),
                )
            else:
                pos_mask = rank_vals >= 0
                ax3.fill_between(
                    x,
                    rank_vals,
                    0,
                    where=pos_mask,
                    color="#C84C3A",
                    alpha=0.55,
                    linewidth=0,
                    **_rasterize_kwargs(),
                )
                ax3.fill_between(
                    x,
                    rank_vals,
                    0,
                    where=~pos_mask,
                    color="#3B4992",
                    alpha=0.55,
                    linewidth=0,
                    **_rasterize_kwargs(),
                )
            # Mark zero-cross rank if metric changes sign
            sign_changes = np.where(np.diff(np.signbit(rank_vals)))[0]
            if sign_changes.size > 0:
                zc = int(sign_changes[0])
                ax3.axvline(zc, color=_DEFAULT_REF_LINE, linestyle=":", linewidth=0.7, alpha=0.9)
        ax3.axhline(0, color=INK, linewidth=0.5, alpha=0.75)
        ax3.set_ylabel("Ranked metric", fontsize=8.5)
        ax3.set_xlabel("Rank in ordered dataset", fontsize=8.5)
        ax3.set_xlim(-0.5, max(n_pts - 0.5, 0.5))

        ax3.text(
            0.02,
            0.94,
            pheno_pos,
            transform=ax3.transAxes,
            va="top",
            ha="left",
            fontsize=7.5,
            color="#BB0021",
        )
        ax3.text(
            0.98,
            0.06,
            pheno_neg,
            transform=ax3.transAxes,
            va="bottom",
            ha="right",
            fontsize=7.5,
            color="#3B4992",
        )

        setup_ax(ax3, labelsize=8.5, ticksize=7.5, outward=None)
        from matplotlib.ticker import MaxNLocator

        ax3.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        with suppress(Exception):
            fig.align_ylabels([ax1, ax2, ax3])

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax1


# ggVolcano palettes — https://github.com/BioSenior/ggVolcano (Down, Normal, Up)
GGVOLCANO_FILLS_DEFAULT: tuple[str, str, str] = ("#00AFBB", "#999999", "#FC4E07")
GGVOLCANO_GRADUAL_FILLS: tuple[str, ...] = (
    "#39489f",
    "#39bbec",
    "#f9ed36",
    "#f38466",
    "#b81f25",
)
GGVOLCANO_GRADUAL_COLORS: tuple[str, ...] = (
    "#17194e",
    "#68bfe7",
    "#f9ed36",
    "#a22f27",
    "#211f1f",
)
_GGVOLCANO_LEGEND_ANCHORS: dict[str, tuple[float, float, str, str]] = {
    "UL": (0.01, 0.99, "left", "top"),
    "UR": (0.99, 0.99, "right", "top"),
    "DL": (0.01, 0.01, "left", "bottom"),
    "DR": (0.99, 0.01, "right", "bottom"),
}


def _volcano_add_regulate(
    plot_df: pd.DataFrame, *, logfc_cutoff: float, pval_cutoff: float
) -> pd.Series:
    """Classify genes as Up / Down / Normal (ggVolcano ``add_regulate``)."""
    regulate = pd.Series("Normal", index=plot_df.index, dtype=object)
    up = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
    down = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
    regulate.loc[up] = "Up"
    regulate.loc[down] = "Down"
    return regulate


def _apply_ggvolcano_theme(ax, *, show_grid: bool = True) -> None:
    """Matplotlib equivalent of ggplot2 ``theme_bw()`` used by ggVolcano."""
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.55)
    ax.tick_params(length=2.0, width=0.55, colors="black", direction="out")
    if show_grid:
        ax.grid(True, linestyle="-", linewidth=0.45, color="#EAEAEA", alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def _volcano_ggvolcano_cutoff_lines(
    ax, *, logfc_cutoff: float, pval_cutoff: float, color: str = "#555555"
) -> None:
    y_cut = float(_safe_neg_log10(pval_cutoff))
    for x in (-logfc_cutoff, logfc_cutoff):
        ax.axvline(x, color=color, linestyle="--", linewidth=0.7, alpha=0.75, zorder=1)
    ax.axhline(y_cut, color=color, linestyle="--", linewidth=0.7, alpha=0.75, zorder=1)


def _volcano_collect_labels(
    plot_df: pd.DataFrame,
    *,
    top_n: int,
    label_genes: Iterable[str] | None,
    label_by: str,
    min_label_score: float | None,
) -> pd.DataFrame:
    genes_to_label: set[str] = set()
    if label_genes is not None:
        genes_to_label.update(str(g).strip() for g in label_genes if str(g).strip())
    label_pool = plot_df
    if min_label_score is not None and "active_score" in label_pool.columns:
        label_pool = label_pool[label_pool["active_score"] >= float(min_label_score)]
    if top_n > 0:
        if label_by == "active_score" and "active_score" in label_pool.columns:
            top_df = label_pool.nlargest(top_n, "active_score")
        else:
            top_df = label_pool.nsmallest(top_n, "p_adj")
        genes_to_label.update(str(g) for g in top_df.index)
    if not genes_to_label:
        return pd.DataFrame()
    return plot_df.loc[plot_df.index.astype(str).isin(genes_to_label)].copy()


def volcano_plot(
    df,
    top_n=_DEFAULT_TOP_N_VOLCANO,
    label_genes: Iterable[str] | None = None,
    save_path=None,
    title="Volcano Plot of Active Transcription",
    point_scale=1.0,
    min_size=2,
    max_size=160,
    s: float
    | None = None,  # fixed point size (overrides variable sizing by score or pval); direct control like in omicverse.pl
    alpha: float = 0.72,
    figsize=_DEFAULT_FIGSIZE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    cmap=_DEFAULT_CMAP_DIVERGING,
    logfc_cutoff=0.5,
    pval_cutoff=0.05,
    color_by="unspliced_excess_residual",
    style: str = "auto",
    legend_position: str = "auto",
    fills: tuple[str, str, str] | None = None,
    colors: tuple[str, str, str] | None = None,
    add_cutoff_lines: bool = True,
    label_by: str = "p_adj",
    ax=None,
    show: bool = True,
    use_style: bool = False,
    return_data: bool = False,
    label_repel: bool = True,
    label_fontsize: float | None = None,
    min_label_score: float | None = None,
    context: str | None = None,
):
    """
    2D volcano plot with ggVolcano-inspired flexibility and style options.

    - `top_n`: number of top genes (by active_score or p_adj) to label.
    - `label_genes`: iterable of gene names to *force* label (manual specification,
      even if not in top_n). This + top_n gives the common ggVolcano usage
      pattern (label_number + explicit genes). Duplicates are handled automatically.
    - `color_by`: default ``"unspliced_excess_residual"`` — colors by the nascent
      excess residual (legacy alias ``velocity_residual`` also accepted) with a
      continuous colormap when present. Set to any other column present in the data
      (e.g. the legacy ``"active_score"``) to color by that column instead (after
      numeric coercion). Otherwise falls back to classic up/down/ns significance
      categories (red/blue/gray) based on logfc_cutoff / pval_cutoff.
    - Cutoff lines are drawn with labels.
    - Supports `ax` for embedding.

    Size control (addresses "even smallest points are still too big"; modeled after flexible controls in omicverse.pl.volcano etc.):
      - `s`: if given, forces a **fixed** point size for all scatters (e.g. s=2 or s=1 for tiny points).
        This bypasses score-based variable sizing entirely — simplest for clean small-point volcanos.
      - `point_scale`: global multiplier.
      - `min_size` / `max_size`: bounds for the variable sizing case.
      - When no residual column is present (pure DE volcano), uses small p-value based base so points start small.

    style : {"auto", "ggvolcano", "gradual"}, default "auto"
        - ``"auto"``: legacy scATrans behavior (continuous colormap by the nascent
          excess residual when present).
        - ``"ggvolcano"``: classic three-color volcano from
          `ggVolcano <https://github.com/BioSenior/ggVolcano>`_ (teal Down /
          gray Normal / orange Up, ``theme_bw``, dashed cutoffs, labels by FDR).
        - ``"gradual"``: ``gradual_volcano`` gradient fill/size by ``-log10(FDR)``.
    legend_position : {"auto", "outside", "UL", "UR", "DL", "DR"}, default "auto"
        In-axes legend anchor (ggVolcano styles only). ``"auto"`` picks the
        emptiest quadrant, or ``"outside"`` when every corner is crowded.
        Explicit ``"UL"`` / ``"UR"`` / ``"DL"`` / ``"DR"`` / ``"outside"``
        still work as before.
    fills, colors : tuple of 3 hex colors, optional
        Override Down / Normal / Up fill and stroke (``style="ggvolcano"``).
    add_cutoff_lines : bool, default True
        Draw dashed logFC and FDR threshold lines.
    label_by : {"p_adj", "active_score"}, default "p_adj"
        Rank genes for automatic labels (``top_n``). ggVolcano uses smallest FDR.

    Style reference: https://github.com/BioSenior/ggVolcano

    Display defaults are notebook-oriented (``dpi=150``, modest figsize/fonts).
    Pass ``context="paper"`` for larger journal-style defaults, or set kwargs
    explicitly. ``save_path`` always writes at least 300 dpi. Default ``style``
    remains ``"auto"`` (nascent excess residual coloring when present); use
    ``"ggvolcano"`` for a classic two-sided teal/orange look.
    """
    style_norm = str(style).lower().strip()
    if style_norm not in ("auto", "ggvolcano", "gradual"):
        raise ValueError(f"style must be 'auto', 'ggvolcano', or 'gradual'; got {style!r}")

    with _style_context_if(use_style):
        logger.info("Generating 2D volcano plot...")
        figsize, dpi, fontsize, label_fontsize = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            label_fontsize=label_fontsize,
        )

        placeholder = _placeholder_for_unplottable(
            df,
            ["logFC", "p_adj"],
            ax=ax,
            figsize=figsize,
            dpi=dpi,
            message="No valid genes to plot",
        )
        if placeholder is not None:
            fig, ax, _created_fig = placeholder
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, pd.DataFrame()
            return fig, ax
        if pval_cutoff <= 0 or pval_cutoff >= 1:
            raise ValueError("pval_cutoff must be between 0 and 1 (exclusive).")
        if logfc_cutoff < 0:
            raise ValueError("logfc_cutoff must be non-negative.")

        plot_df = df.copy()
        for c in ["logFC", "p_adj", "velocity_residual", "active_score"]:
            if c in plot_df.columns:
                plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")

        # Filter invalid p_adj ( <0 or >1 are semantically invalid for adjusted p-values)
        if "p_adj" in plot_df.columns:
            invalid_p = (plot_df["p_adj"] < 0) | (plot_df["p_adj"] > 1)
            if invalid_p.any():
                logger.warning("Dropping %d rows with p_adj outside [0, 1].", int(invalid_p.sum()))
                plot_df = plot_df.loc[~invalid_p].copy()

        plot_df = plot_df.dropna(subset=["logFC", "p_adj"])
        plot_df["neg_log_pval"] = _safe_neg_log10(plot_df["p_adj"])
        plot_df = plot_df.dropna(
            subset=["neg_log_pval"]
        )  # in case p_adj produced NaN after coercion

        if plot_df.empty:
            logger.warning("No valid genes to plot after numeric coercion/dropna in volcano_plot.")
            if ax is None:
                fig, ax = _empty_placeholder_fig("No valid genes to plot")
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        if style_norm in ("ggvolcano", "gradual"):
            if ax is None:
                fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
                _created_fig = True
            else:
                fig = ax.figure
                _created_fig = False

            if style_norm == "ggvolcano":
                # Note: zip(..., strict=True) is 3.10+; keep plain zip for Python 3.9.
                fill_map = dict(
                    zip(
                        ("Down", "Normal", "Up"),
                        fills or GGVOLCANO_FILLS_DEFAULT,
                    )
                )
                stroke_map = dict(
                    zip(
                        ("Down", "Normal", "Up"),
                        colors or fills or GGVOLCANO_FILLS_DEFAULT,
                    )
                )
                regulate = _volcano_add_regulate(
                    plot_df, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                )
                pt_size = float(s) * point_scale if s is not None else max(8.0, 10.0 * point_scale)
                for cat in ("Normal", "Down", "Up"):
                    mask = regulate == cat
                    if not mask.any():
                        continue
                    sub = plot_df.loc[mask]
                    ax.scatter(
                        sub["logFC"],
                        sub["neg_log_pval"],
                        s=pt_size,
                        c=fill_map[cat],
                        edgecolors=stroke_map[cat],
                        linewidths=0.3,
                        alpha=alpha * (0.65 if cat == "Normal" else 1.0),
                        zorder=2 if cat == "Normal" else 3,
                        **_rasterize_kwargs(),
                    )
                if add_cutoff_lines:
                    _volcano_ggvolcano_cutoff_lines(
                        ax, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                    )
                legend_handles = [
                    mpl.lines.Line2D(
                        [0],
                        [0],
                        marker="o",
                        linestyle="",
                        markersize=6,
                        markerfacecolor=fill_map[c],
                        markeredgecolor=stroke_map[c],
                        markeredgewidth=0.4,
                        label=c,
                    )
                    for c in ("Down", "Normal", "Up")
                ]
                leg_key = str(legend_position).strip().lower()
                if leg_key in ("auto", ""):
                    xpts = plot_df["logFC"].to_numpy(dtype=float)
                    ypts = plot_df["neg_log_pval"].to_numpy(dtype=float)
                    finite = np.isfinite(xpts) & np.isfinite(ypts)
                    xmid = 0.0
                    ymid = float(np.nanmedian(ypts[finite])) if finite.any() else 0.0
                    counts = {
                        "UL": int(np.sum(finite & (xpts <= xmid) & (ypts >= ymid))),
                        "UR": int(np.sum(finite & (xpts > xmid) & (ypts >= ymid))),
                        "DL": int(np.sum(finite & (xpts <= xmid) & (ypts < ymid))),
                        "DR": int(np.sum(finite & (xpts > xmid) & (ypts < ymid))),
                    }
                    # Prefer an inside corner with the fewest points; if every
                    # quadrant is crowded, park the legend outside on the right.
                    emptiest = min(counts, key=lambda corner: counts[corner])
                    n_pts = int(finite.sum())
                    if n_pts and counts[emptiest] > 0.28 * n_pts:
                        leg_key = "outside"
                    else:
                        leg_key = emptiest.lower()
                if leg_key == "outside":
                    ax.legend(
                        handles=legend_handles,
                        title="Regulate",
                        frameon=True,
                        facecolor="white",
                        edgecolor="none",
                        fontsize=max(8, fontsize - 2),
                        title_fontsize=max(9, fontsize - 1),
                        loc="upper left",
                        bbox_to_anchor=(1.02, 1.0),
                        bbox_transform=ax.transAxes,
                    )
                else:
                    leg_pos = leg_key.upper()
                    anchor = _GGVOLCANO_LEGEND_ANCHORS.get(leg_pos, _GGVOLCANO_LEGEND_ANCHORS["UL"])
                    vloc = "upper" if anchor[3] == "top" else "lower"
                    hloc = "left" if anchor[2] == "left" else "right"
                    ax.legend(
                        handles=legend_handles,
                        title="Regulate",
                        frameon=True,
                        facecolor="white",
                        edgecolor="none",
                        fontsize=max(6.5, fontsize - 1.5),
                        title_fontsize=max(7.0, fontsize - 1.0),
                        loc=f"{vloc} {hloc}",
                        bbox_to_anchor=(anchor[0], anchor[1]),
                        bbox_transform=ax.transAxes,
                    )
            else:  # gradual
                from matplotlib.colors import LinearSegmentedColormap

                vals = plot_df["neg_log_pval"].to_numpy(dtype=float)
                vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
                if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
                    vmin, vmax = (
                        0.0,
                        max(1.0, float(np.nanmax(vals)) if np.isfinite(np.nanmax(vals)) else 1.0),
                    )
                fill_cmap = LinearSegmentedColormap.from_list(
                    "ggvolcano_gradual_fill", list(GGVOLCANO_GRADUAL_FILLS), N=256
                )
                edge_cmap = LinearSegmentedColormap.from_list(
                    "ggvolcano_gradual_edge", list(GGVOLCANO_GRADUAL_COLORS), N=256
                )
                norm = Normalize(vmin=vmin, vmax=vmax)
                if s is not None:
                    sizes = np.full(len(plot_df), float(s) * point_scale)
                else:
                    smin, smax = 5.0 * point_scale, 40.0 * point_scale
                    sizes = smin + (vals - vmin) / (vmax - vmin + 1e-12) * (smax - smin)
                scatter = ax.scatter(
                    plot_df["logFC"],
                    plot_df["neg_log_pval"],
                    s=np.clip(sizes, min_size, max_size),
                    c=vals,
                    cmap=fill_cmap,
                    norm=norm,
                    edgecolors=edge_cmap(norm(vals)),
                    linewidths=0.35,
                    alpha=alpha,
                    zorder=3,
                    **_rasterize_kwargs(),
                )
                if add_cutoff_lines:
                    _volcano_ggvolcano_cutoff_lines(
                        ax, logfc_cutoff=logfc_cutoff, pval_cutoff=pval_cutoff
                    )
                cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.02, aspect=20)
                cbar.set_label(
                    r"$-Log_{10}$ FDR",
                    fontsize=max(9, fontsize - 1),
                    rotation=270,
                    labelpad=12,
                )
                cbar.outline.set_visible(False)

            label_df = _volcano_collect_labels(
                plot_df,
                top_n=top_n,
                label_genes=label_genes,
                label_by=label_by if style_norm == "ggvolcano" else "p_adj",
                min_label_score=min_label_score,
            )
            lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
            texts = []
            for idx, row in label_df.iterrows():
                txt = ax.text(
                    row["logFC"],
                    row["neg_log_pval"],
                    str(idx),
                    fontsize=lbl_fs,
                    color="#111111",
                )
                texts.append(txt)
            _maybe_repel_labels(
                texts,
                plot_df["logFC"].values,
                plot_df["neg_log_pval"].values,
                ax,
                label_repel=label_repel,
            )

            ax.set_xlabel(r"$Log_2$ FC", fontsize=fontsize)
            ax.set_ylabel(r"$-Log_{10}$ FDR", fontsize=fontsize)
            if title:
                ax.set_title(title, fontsize=fontsize + 1, pad=12)
            _apply_ggvolcano_theme(ax, show_grid=True)

            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
            if return_data:
                return fig, ax, plot_df
            return fig, ax

        # auto style: legacy scATrans coloring. Default colors by the nascent
        # excess residual; explicit color_by="active_score" is still honored.
        _residual_col = next(
            (c for c in ("unspliced_excess_residual", "velocity_residual") if c in plot_df.columns),
            None,
        )
        if (
            color_by in ("unspliced_excess_residual", "velocity_residual")
            and _residual_col is not None
        ):
            plot_df[_residual_col] = pd.to_numeric(plot_df[_residual_col], errors="coerce")
            color_values = plot_df[_residual_col]
            cbar_label = "Nascent excess residual"
            colors_for_scatter = None
        elif color_by == "active_score" and "active_score" in plot_df.columns:
            color_values = plot_df["active_score"]
            cbar_label = "Active Score"
            colors_for_scatter = None
        elif color_by in plot_df.columns:
            # User requested a custom column for color (e.g. some other score)
            plot_df[color_by] = pd.to_numeric(plot_df[color_by], errors="coerce")
            if plot_df[color_by].notna().any():
                color_values = plot_df[color_by]
                cbar_label = color_by
                colors_for_scatter = None
            else:
                logger.warning(
                    "color_by=%s present but non-numeric after coercion. Falling back to significance categories.",
                    color_by,
                )
                # fall through to classic significance coloring
                up_mask = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
                down_mask = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
                color_values = np.where(up_mask, 2, np.where(down_mask, 1, 0))
                cbar_label = None
                colors_for_scatter = [GRAY, BLUE, RED]
        else:
            if color_by not in ("active_score", "unspliced_excess_residual", "velocity_residual"):
                logger.warning(
                    "color_by=%s not found in data. Falling back to up/down/ns significance categories.",
                    color_by,
                )
            up_mask = (plot_df["logFC"] > logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
            down_mask = (plot_df["logFC"] < -logfc_cutoff) & (plot_df["p_adj"] < pval_cutoff)
            color_values = np.where(up_mask, 2, np.where(down_mask, 1, 0))  # 2=up, 1=down, 0=ns
            cbar_label = None
            # Journal-inspired ns / down / up (cnsplots Ecotyper accents)
            colors_for_scatter = [GRAY, BLUE, RED]  # ns, down, up

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        # Size logic (omicverse-inspired direct `s` control + our variable + min/max).
        if s is not None:
            sizes = np.full(len(plot_df), float(s) * point_scale)
            effective_min = min(1.0, min_size)
            sizes = np.clip(sizes, effective_min, max_size)
        else:
            # variable
            # Defensively clip the size signal to >=0 before exponentiation.
            if _residual_col is not None:
                size_val = np.clip(
                    pd.to_numeric(plot_df[_residual_col], errors="coerce").fillna(0), 0, None
                )
            else:
                size_val = plot_df.get("neg_log_pval", pd.Series(4, index=plot_df.index))
            raw_sizes = size_val**1.3 * 8 * point_scale + 3 * point_scale
            sizes = np.clip(raw_sizes, min_size, max_size)

        # Dense-cloud guidance (notebook / real-data tables)
        if len(plot_df) > 400 and (s is None) and point_scale > 0.25:
            logger.warning(
                "volcano_plot: %d points with variable sizing (s is None). "
                "For a cleaner dense cloud try s=8–12, alpha=0.45–0.6; "
                "for classic two-sided colors use style='ggvolcano'.",
                len(plot_df),
            )

        _register_scat_colormaps()
        # Sort so high-signal / significant points draw on top of dense background points.
        _order = np.argsort(
            np.nan_to_num(np.asarray(color_values, dtype=float), nan=-np.inf)
            if colors_for_scatter is None
            else np.asarray(color_values, dtype=int),
            kind="mergesort",
        )
        plot_df_ord = plot_df.iloc[_order]
        sizes_ord = np.asarray(sizes)[_order]
        color_vals_ord = np.asarray(color_values)[_order]

        scatter_kwargs = {
            "x": plot_df_ord["logFC"],
            "y": plot_df_ord["neg_log_pval"],
            "s": sizes_ord,
            "alpha": alpha,
            "zorder": 3,
            "edgecolors": "#333333",
            "linewidths": 0.2,
            **_rasterize_kwargs(),
        }
        if colors_for_scatter is not None:
            # Classic up/down/ns: provide explicit color list (do not pass c= together with color=)
            scatter = ax.scatter(
                c=[colors_for_scatter[int(c)] for c in color_vals_ord], **scatter_kwargs
            )
        else:
            c_arr = np.asarray(color_vals_ord, dtype=float)
            has_neg = bool(np.isfinite(c_arr).any() and np.nanmin(c_arr) < 0)
            resolved_cmap = (
                cmap if (cmap != _DEFAULT_CMAP_DIVERGING or has_neg) else "scat_ScienceRed"
            )
            color_norm = (
                _make_diverging_norm(c_arr, vcenter=0.0)
                if (has_neg and resolved_cmap == _DEFAULT_CMAP_DIVERGING)
                else None
            )
            scatter = ax.scatter(c=c_arr, cmap=resolved_cmap, norm=color_norm, **scatter_kwargs)

        if add_cutoff_lines:
            ax.axhline(
                float(_safe_neg_log10(pval_cutoff)),
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )
            ax.axvline(
                logfc_cutoff,
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )
            ax.axvline(
                -logfc_cutoff,
                color=_DEFAULT_REF_LINE,
                linestyle="--",
                linewidth=0.65,
                alpha=0.85,
            )

        # --- gene labeling: top_n + manual genes; respects label_by ---
        label_df = _volcano_collect_labels(
            plot_df,
            top_n=top_n,
            label_genes=label_genes,
            label_by=label_by,
            min_label_score=min_label_score,
        )

        lbl_fs = _gene_label_fontsize(label_fontsize, fontsize)
        texts = []
        for idx, row in label_df.iterrows():
            txt = ax.text(
                row["logFC"],
                row["neg_log_pval"],
                str(idx),
                fontsize=lbl_fs,
                fontweight="normal",
                fontstyle="italic",
                color=INK,
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.78},
            )
            texts.append(txt)

        _maybe_repel_labels(
            texts,
            plot_df["logFC"].values,
            plot_df["neg_log_pval"].values,
            ax,
            label_repel=label_repel,
        )

        ax.set_xlabel(r"$\log_2$ fold change", fontsize=fontsize)
        ax.set_ylabel(r"$-\log_{10}(\mathrm{adj.}\ P)$", fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                pad=6,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )

        if colors_for_scatter is None and cbar_label is not None:
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.55, pad=0.025, aspect=22)
            cbar.set_label(
                cbar_label,
                fontsize=max(6.5, fontsize - 0.5),
                rotation=270,
                labelpad=11,
            )
            _style_colorbar(cbar, labelsize=max(6.0, fontsize - 1.5))
        elif colors_for_scatter is not None:
            cat_handles = [
                mpl.lines.Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markersize=4.5,
                    markerfacecolor=colors_for_scatter[i],
                    markeredgecolor="none",
                    label=lbl,
                )
                for i, lbl in enumerate(("Down", "NS", "Up"))
                if i < len(colors_for_scatter)
            ]
            ax.legend(
                handles=cat_handles,
                loc="upper left",
                frameon=False,
                fontsize=max(6.5, fontsize - 1.5),
            )

        setup_ax(ax, labelsize=fontsize, ticksize=max(6.0, fontsize - 1.5))

        # Note: constrained_layout=True at creation handles colorbar placement cleanly.
        # Avoid tight_layout after colorbar/legends.

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_data:
            return fig, ax, plot_df
        return fig, ax


def _bar_label_nonzero(v: Any) -> str:
    """Bar count label: blank for zero (avoids cluttering empty segments)."""
    n = int(round(abs(float(v))))
    return "" if n == 0 else str(n)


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
    with _style_context_if(use_style):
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
        auto_figsize = (max(figsize[0], 0.5 * len(df) + 1.8), figsize[1])

        if ax is None:
            fig, ax = plt.subplots(figsize=auto_figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        x = np.arange(len(df))
        labels = [str(i) for i in df.index]
        bar_kw = {"edgecolor": bar_edgecolor, "linewidth": bar_edgewidth, "zorder": 3}
        label_kw = {"fontsize": max(7, fontsize - 2), "padding": 2, "color": INK}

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
                ax.bar_label(
                    up_bars,
                    labels=[_bar_label_nonzero(v) for v in df["up"]],
                    label_type="center",
                    fontsize=max(6.5, fontsize - 2),
                    color=up_txt_color,
                )
                ax.bar_label(
                    down_bars,
                    labels=[_bar_label_nonzero(v) for v in df["down"]],
                    label_type="center",
                    fontsize=max(6.5, fontsize - 2),
                    color=down_txt_color,
                )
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
                        fontsize=max(6.5, fontsize - 1.5),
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
            fontsize=max(6.5, fontsize - 1.5),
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
                "fontsize": max(6.5, fontsize - 1.5),
                "handlelength": 0.9,
                "handletextpad": 0.4,
            }
            if legend_loc == "outside":
                ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **legend_kw)
            else:
                ax.legend(loc=legend_loc, **legend_kw)
        setup_ax(ax, labelsize=fontsize, ticksize=max(6.5, fontsize - 1.5), grid=False)
        ax.margins(x=max(0.04, 0.6 / max(len(df), 1)))
        if show_values:
            ax.margins(y=0.14)
        if mode_norm != "diverging":
            ax.set_ylim(bottom=0)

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

    with _style_context_if(use_style):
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
                    showmedians=True,
                    showextrema=False,
                    widths=0.7,
                )
                for body, idx in zip(parts["bodies"], valid_v_idx):
                    body.set_facecolor(face_colors[idx])
                    body.set_edgecolor("black")
                    body.set_linewidth(0.5)
                    body.set_alpha(0.78)
                    body.set_zorder(2)
                if "cmedians" in parts:
                    parts["cmedians"].set_color("black")
                    parts["cmedians"].set_linewidth(1.0)
                    parts["cmedians"].set_zorder(4)
                # Clean Science-style inner IQR bar inside each violin
                for idx in valid_v_idx:
                    q25, q75 = np.nanpercentile(values[idx], [25, 75])
                    ax.plot([x[idx], x[idx]], [q25, q75], color="black", lw=2.2, zorder=3)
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
                    s=point_size,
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
                label = _signif_stars(p_c) if sig_format == "stars" else f"P = {p_c:.2g}"
                ax.text(
                    (x1 + x2) / 2,
                    y + h + span * 0.01,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=max(6.5, fontsize - 2),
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
        rotate_x = len(group_labels) > 4 or max((len(lbl) for lbl in group_labels), default=0) > 10
        ax.set_xticklabels(
            group_labels,
            rotation=35 if rotate_x else 0,
            ha="right" if rotate_x else "center",
            fontsize=max(6.5, fontsize - 1.5),
        )
        ax.set_ylabel(ylabel or value_col, fontsize=fontsize)
        if title:
            ax.set_title(
                title,
                fontsize=fontsize + 0.5,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )
        setup_ax(ax, labelsize=fontsize, ticksize=max(6.5, fontsize - 1.5), grid=False)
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
    with _style_context_if(use_style):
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

        auto_figsize = (max(figsize[0], 0.5 * len(groups) + 1.8), figsize[1])
        if ax is None:
            fig, ax = plt.subplots(figsize=auto_figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        x = np.arange(len(groups))
        bottom = np.zeros(len(groups))
        for h_raw, h, c in zip(hues, hue_labels, face_colors):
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
                ax.bar_label(
                    bars,
                    labels=seg_labels,
                    label_type="center",
                    fontsize=max(6, fontsize - 3),
                    color=_contrast_text_color(c),
                )
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(
            [str(g) for g in groups], rotation=45, ha="right", fontsize=max(7, fontsize - 2)
        )
        ax.set_ylabel(ylab, fontsize=fontsize)
        if normalize:
            ax.set_ylim(0, 100)
        if title:
            ax.set_title(title, fontsize=fontsize + 1, fontweight="bold", pad=8)

        if legend_loc == "outside":
            ax.legend(
                frameon=False,
                fontsize=max(7, fontsize - 1),
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                handlelength=0.9,
                handletextpad=0.4,
                title=hue,
                title_fontsize=max(7, fontsize - 1),
            )
        else:
            ax.legend(
                frameon=False,
                fontsize=max(7, fontsize - 1),
                loc=legend_loc,
                handlelength=0.9,
                handletextpad=0.4,
            )
        setup_ax(ax, labelsize=fontsize, ticksize=max(7, fontsize - 2), grid=False)
        ax.margins(x=max(0.04, 0.6 / max(len(groups), 1)))

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        if return_table:
            return fig, ax, plot_df
        return fig, ax


def bias_diagnostic_plot(
    results_df,
    save_path=None,
    title="Bias Correction Diagnostic",
    figsize=_DEFAULT_FIGSIZE_WIDE,
    dpi=_DEFAULT_DPI,
    fontsize: float | int | None = None,
    show_regression=True,
    point_size=10,
    raw_color="#3B4992",
    corrected_color="#008280",
    trend_color="#BB0021",
    axes=None,
    show: bool = True,
    use_style: bool = False,
    context: str | None = None,
):
    """
    Diagnostic plot showing the effect of gene length / intron number bias
    correction on unspliced excess (before vs after), annotated with Spearman
    rank correlation statistics on both panels.

    Supports external `axes` (tuple of two Axes) for embedding in custom figures.
    """
    logger.info("Generating bias correction diagnostic plot...")
    with _style_context_if(use_style):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context,
            figsize=figsize,
            dpi=dpi,
            fontsize=fontsize,
            default_figsize=_DEFAULT_FIGSIZE_WIDE,
        )
        delta_col = _excess_delta_col(results_df)
        residual_col = _excess_residual_col(results_df)
        _require_columns(
            results_df,
            [delta_col, residual_col, "gene_length", "intron_number"],
            "bias_diagnostic_plot",
        )

        plot_df = results_df.copy()
        for c in (delta_col, residual_col, "gene_length", "intron_number"):
            plot_df[c] = pd.to_numeric(plot_df[c], errors="coerce")
        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=[delta_col, residual_col, "gene_length", "intron_number"]
        )
        plot_df = plot_df[plot_df["gene_length"] >= 0]

        if len(plot_df) < 10:
            logger.warning("Too few genes with valid features for diagnostic plot.")
            if axes is None:
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, dpi=dpi)
                _created_empty = True
            else:
                if len(axes) != 2 or not all(isinstance(a, mpl.axes.Axes) for a in axes):
                    raise ValueError("axes must be a sequence of exactly two matplotlib Axes")
                ax1, ax2 = axes[0], axes[1]
                fig = ax1.figure
                _created_empty = False
            for a in (ax1, ax2):
                a.text(
                    0.5,
                    0.5,
                    "Too few genes for bias diagnostic",
                    ha="center",
                    va="center",
                    transform=a.transAxes,
                    fontsize=max(7.0, fontsize - 1),
                )
                a.axis("off")
            _save_and_maybe_show(
                fig, save_path=save_path, dpi=dpi, show=show, created=_created_empty
            )
            return fig, (ax1, ax2)

        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
            ax1 = axes[0]
            ax2 = axes[1]
        else:
            if len(axes) != 2 or not all(isinstance(a, mpl.axes.Axes) for a in axes):
                raise ValueError("axes must be a sequence of exactly two matplotlib Axes")
            fig = axes[0].figure
            _created_fig = False
            ax1 = axes[0]
            ax2 = axes[1]

        from scipy.stats import linregress, spearmanr

        def _fmt_corr(xv, yv) -> str | None:
            try:
                rho, pval = spearmanr(xv, yv)
                if not np.isfinite(rho):
                    return None
                p_str = "P < 1e-4" if pval < 1e-4 else f"P = {pval:.3g}"
                return f"Spearman $\\rho$ = {rho:.2f}\n{p_str}"
            except Exception:
                return None

        title_fw = mpl.rcParams.get("axes.titleweight", "normal")
        x = np.log1p(plot_df["gene_length"].to_numpy(dtype=float))
        y_raw = plot_df[delta_col].to_numpy(dtype=float)
        y_res = plot_df[residual_col].to_numpy(dtype=float)
        x_line = np.linspace(float(x.min()), float(x.max()), 100)

        # Left: Before correction
        ax1.scatter(
            x,
            y_raw,
            s=point_size,
            alpha=0.45,
            c=raw_color,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        if show_regression:
            try:
                slope, intercept, _, _, _ = linregress(x, y_raw)
                ax1.plot(
                    x_line,
                    slope * x_line + intercept,
                    "-",
                    color=trend_color,
                    lw=1.2,
                    label="Linear trend (length)",
                )
            except Exception:
                pass
            ax1.legend(loc="upper right", frameon=False, fontsize=max(6.5, fontsize - 1.5))
        corr_raw = _fmt_corr(x, y_raw)
        if corr_raw:
            ax1.text(
                0.03,
                0.96,
                corr_raw,
                transform=ax1.transAxes,
                ha="left",
                va="top",
                fontsize=max(6.5, fontsize - 1.5),
                color=INK,
            )
        ax1.set_xlabel(r"$\ln(\mathrm{gene\ length} + 1)$", fontsize=fontsize)
        ax1.set_ylabel("Unspliced excess (raw)", fontsize=fontsize)
        ax1.set_title("Before bias correction", fontsize=fontsize + 0.5, fontweight=title_fw)
        setup_ax(ax1, labelsize=fontsize, ticksize=max(6.0, fontsize - 1.5))

        # Right: After correction
        ax2.scatter(
            x,
            y_res,
            s=point_size,
            alpha=0.45,
            c=corrected_color,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        ax2.axhline(0, color=_DEFAULT_REF_LINE, linestyle="--", lw=0.75, alpha=0.85, label="Zero")
        if show_regression:
            try:
                slope2, intercept2, _, _, _ = linregress(x, y_res)
                ax2.plot(
                    x_line,
                    slope2 * x_line + intercept2,
                    "-",
                    color=trend_color,
                    lw=1.2,
                    label="Linear trend (residual)",
                )
            except Exception:
                pass
            ax2.legend(loc="upper right", frameon=False, fontsize=max(6.5, fontsize - 1.5))
        corr_res = _fmt_corr(x, y_res)
        if corr_res:
            ax2.text(
                0.03,
                0.96,
                corr_res,
                transform=ax2.transAxes,
                ha="left",
                va="top",
                fontsize=max(6.5, fontsize - 1.5),
                color=INK,
            )
        ax2.set_xlabel(r"$\ln(\mathrm{gene\ length} + 1)$", fontsize=fontsize)
        ax2.set_ylabel("Unspliced residual (bias-corrected)", fontsize=fontsize)
        ax2.set_title("After bias correction", fontsize=fontsize + 0.5, fontweight=title_fw)
        setup_ax(ax2, labelsize=fontsize, ticksize=max(6.0, fontsize - 1.5))

        if title:
            fig.suptitle(title, fontsize=fontsize + 1.0, fontweight=title_fw)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
        return fig, axes

    # =============================================================================
    # Additional / legacy plotting helpers
    # =============================================================================


def enrich_barplot(
    enrich_df,
    top_n=_DEFAULT_TOP_N_ENRICH,
    title="Enrichment Barplot",
    save_path=None,
    *,
    x: str | None = None,
    color_by: str | None = None,
    figsize: tuple[float, float] = _DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    fontsize: int = _DEFAULT_FONTSIZE,
    ax=None,
    show: bool = True,
    use_style: bool = False,
    cmap: str = _DEFAULT_CMAP_SEQUENTIAL,
    **kwargs,
):
    """Horizontal barplot of top enrichment terms (true bars, not a dotplot alias).

    Bars are ordered by significance (ascending ``p.adjust`` when present).
    Bar length defaults to ``-log10(p.adjust)`` (or ``Count`` / ``GeneRatio`` /
    ``NES`` when those are the only sensible numeric columns). Color encodes
    the same padj scale by default.

    Parameters
    ----------
    enrich_df : DataFrame
        Output of :func:`run_enrichment` / :func:`run_gsea` / :func:`compare_enrichment`.
    top_n : int
        Number of top terms to show.
    x : str, optional
        Numeric column for bar length. Auto: ``-log10(p.adjust)`` if padj exists,
        else ``NES``, ``Count``, or ``GeneRatio``.
    color_by : str, optional
        Column for bar colors (default: same as length metric when padj-based).
    """
    _ = kwargs  # absorb legacy kwargs from older call sites
    with _style_context_if(use_style):
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            fig, ax0 = _empty_placeholder_fig("No enrichment terms to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = enrich_df.copy()
        # Term labels. Prefer Description per row, but only where it carries real
        # text. Bundled GO/KEGG libraries ship Description as an empty string OR as
        # NaN (the readable name and ID both live in Term). A bare ``.ne("")`` guard
        # is not enough: ``NaN`` becomes the literal string ``"nan"`` under
        # ``astype(str)`` and slips through, blanking every bar with "nan". Coalesce
        # to Term wherever Description is missing/empty (matching enrich_dotplot,
        # which prefers Term first).
        if "Description" not in df.columns and "Term" not in df.columns:
            raise ValueError("enrich_barplot requires a 'Term' or 'Description' column.")
        if "Description" in df.columns:
            # pandas 3: Series.astype(str) leaves NA as float nan (not "nan"),
            # so fill first or the coalescing mask never fires.
            desc = _as_text_series(df["Description"])
            desc_missing = desc.eq("") | desc.str.lower().isin(("nan", "none", "null"))
            if "Term" in df.columns:
                term = _as_text_series(df["Term"])
                df["_term_label"] = desc.where(~desc_missing, term)
            else:
                df["_term_label"] = desc.mask(desc_missing, "")
        else:
            df["_term_label"] = _as_text_series(df["Term"])
        term_col = "_term_label"

        padj_col = None
        for c in ("p.adjust", "padj", "Adjusted P-value", "FDR q-val"):
            if c in df.columns:
                padj_col = c
                break

        # Resolve bar length column / derived metric
        use_neglog = False
        if x is None:
            if padj_col is not None:
                use_neglog = True
                x_label = r"$-\log_{10}$(p.adjust)"
            elif "NES" in df.columns:
                x = "NES"
                x_label = "NES"
            elif "Count" in df.columns:
                x = "Count"
                x_label = "Count"
            elif "GeneRatio" in df.columns:
                x = "GeneRatio"
                x_label = "GeneRatio"
            else:
                raise ValueError(
                    "enrich_barplot could not infer a numeric length column. "
                    "Pass x= explicitly (e.g. 'Count', 'GeneRatio', 'NES')."
                )
        else:
            x_label = str(x)
            if str(x).replace(" ", "").lower() in {
                "-log10(p.adjust)",
                "-log10(padj)",
                "neg_log10_padj",
            }:
                use_neglog = True
                x_label = r"$-\log_{10}$(p.adjust)"

        sort_key: str
        ascending: bool
        if use_neglog:
            if padj_col is None:
                raise ValueError("Cannot compute -log10(p.adjust): no p.adjust column found.")
            df["_bar_x"] = -np.log10(
                pd.to_numeric(df[padj_col], errors="coerce").clip(lower=1e-300)
            )
            sort_key = padj_col
            ascending = True
        else:
            if x not in df.columns:
                raise ValueError(f"x={x!r} not found in enrichment columns: {list(df.columns)}")
            df["_bar_x"] = pd.to_numeric(df[x], errors="coerce")
            # x is validated above (in columns); keep str for mypy/sort_values.
            sort_key = x if isinstance(x, str) else "_bar_x"
            ascending = False if str(x).upper() == "NES" or str(x) == "Count" else False
            if padj_col is not None:
                sort_key = padj_col
                ascending = True

        df = df.dropna(subset=["_bar_x"])
        if df.empty:
            fig, ax0 = _empty_placeholder_fig("No numeric enrichment values to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        df = df.sort_values(sort_key, ascending=ascending).head(int(top_n))
        # Horizontal bar: most significant at top
        df = df.iloc[::-1]

        color_vals = None
        cbar_label = None
        color_src = None
        if color_by is None and padj_col is not None:
            color_src = padj_col
        elif color_by is not None and color_by in df.columns:
            color_src = color_by
        if color_src is not None:
            plotted, cbar_label = _enrichment_color_values(df[color_src], color_src)
            color_vals = pd.Series(plotted, index=df.index)
            if cbar_label is None:
                cbar_label = color_src

        _created = ax is None
        if ax is None:
            fig, ax = plt.subplots(
                figsize=(figsize[0], max(figsize[1], 0.35 * len(df) + 1.5)),
                dpi=dpi,
                constrained_layout=True,
            )
        else:
            fig = ax.figure

        y = np.arange(len(df))
        labels = df[term_col].astype(str).tolist()
        # Truncate very long labels
        labels = [lab if len(lab) <= 60 else lab[:57] + "…" for lab in labels]
        widths = df["_bar_x"].to_numpy(dtype=float)

        _register_scat_colormaps()
        if color_vals is not None and color_vals.notna().any():
            norm = plt.Normalize(
                vmin=float(np.nanmin(color_vals)), vmax=float(np.nanmax(color_vals))
            )
            cmap_obj = plt.get_cmap(cmap)
            colors = cmap_obj(norm(color_vals.to_numpy(dtype=float)))
            bars = ax.barh(y, widths, color=colors, edgecolor="white", linewidth=0.35, height=0.72)
            sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, fraction=0.035, pad=0.02)
            cbar.set_label(cbar_label, fontsize=max(7, fontsize - 1))
            _style_colorbar(cbar, labelsize=max(7, fontsize - 2))
        else:
            bars = ax.barh(y, widths, color=BLUE, edgecolor="white", linewidth=0.35, height=0.72)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=max(7, fontsize - 1))
        ax.set_xlabel(x_label, fontsize=fontsize)
        ax.set_title(title, fontsize=fontsize + 1, fontweight="bold", pad=8)
        ax.tick_params(axis="x", labelsize=max(7, fontsize - 1))
        setup_ax(ax, labelsize=fontsize, ticksize=max(7, fontsize - 2))
        _ = bars  # used for drawing; silence unused in some linters

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


def _split_gene_cell(v: Any) -> list[str]:
    """Parse one enrichment-table gene-list cell into a clean gene list.

    Accepts a Python list/tuple/set already, or a delimited string (tries
    ``;``, then ``/``, then ``,`` — covers this package's own ``Genes`` /
    ``Genes_list`` / ``leading_edge`` columns as well as clusterProfiler-style
    ``geneID`` (``/``-joined) tables from elsewhere).
    """
    if isinstance(v, (list, tuple, set, np.ndarray, pd.Series)):
        return [str(g).strip() for g in v if str(g).strip()]
    s = "" if v is None else str(v)
    if not s or s.lower() in ("nan", "none"):
        return []
    for sep in (";", "/", ","):
        if sep in s:
            return [g.strip() for g in s.split(sep) if g.strip()]
    return [s.strip()] if s.strip() else []


def _spring_layout(
    n: int, edges: list[tuple[int, int]], weights: list[float], *, seed: int = 0, n_iter: int = 200
) -> np.ndarray:
    """Minimal Fruchterman-Reingold force-directed layout (numpy only, no
    networkx dependency — see :func:`enrich_network_plot`)."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-1.0, 1.0, size=(n, 2))
    if n <= 1:
        return pos
    k = 1.0 / np.sqrt(n)
    edge_arr = np.asarray(edges, dtype=int) if edges else np.empty((0, 2), dtype=int)
    w_arr = np.asarray(weights, dtype=float) if weights else np.empty((0,), dtype=float)
    for it in range(n_iter):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(dist, 1e-3)
        rep = (k * k / dist**2)[..., None] * (delta / dist[..., None])
        disp = rep.sum(axis=1)
        if edge_arr.shape[0]:
            i_idx, j_idx = edge_arr[:, 0], edge_arr[:, 1]
            d = pos[i_idx] - pos[j_idx]
            dist_ij = np.linalg.norm(d, axis=1) + 1e-3
            f = (dist_ij**2 / k) * (0.4 + w_arr)
            step = (d / dist_ij[:, None]) * f[:, None]
            np.subtract.at(disp, i_idx, step)
            np.add.at(disp, j_idx, step)
        temp = 0.12 * (1.0 - it / max(n_iter, 1))
        disp_len = np.linalg.norm(disp, axis=1, keepdims=True)
        disp_len[disp_len < 1e-9] = 1.0
        pos = pos + disp / disp_len * np.minimum(disp_len, temp)
        pos = pos - pos.mean(axis=0)
    return pos


def enrich_network_plot(
    enrich_df,
    top_n: int = 30,
    *,
    gene_col: str | None = None,
    similarity: str = "jaccard",
    min_similarity: float = 0.2,
    size_by: str | None = None,
    color_by: str | None = None,
    cmap: str = _DEFAULT_CMAP_SEQUENTIAL,
    node_scale: float = 1.0,
    label_top_n: int | None = None,
    label_repel: bool = True,
    seed: int = 0,
    n_iter: int = 200,
    title: str = "Enrichment Map",
    figsize=_DEFAULT_FIGSIZE_WIDE,
    dpi=_DEFAULT_DPI,
    fontsize=_DEFAULT_FONTSIZE,
    context: str | None = None,
    ax=None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Enrichment map: a term-similarity network for one enrichment table
    (:func:`run_enrichment` / :func:`run_go` / :func:`run_kegg` /
    :func:`run_gsea` output), inspired by SCP's / clusterProfiler's
    ``emapplot``.

    Nodes are the top-``top_n`` most significant terms; an edge is drawn
    between two terms when the Jaccard (or overlap) similarity of their gene
    sets is >= ``min_similarity``, so clusters of overlapping terms visually
    group together — this is usually more informative than a flat bar/dot
    list when many redundant GO terms pass significance. Node position uses a
    small built-in force-directed layout (pure numpy; no networkx dependency
    is required).

    Parameters
    ----------
    enrich_df
        Enrichment result table. Needs a term-name column (``Term`` /
        ``Description``) and a gene-list column (auto-detected among
        ``"Genes_list"``, ``"Genes"``, ``"leading_edge"``, ``"geneID"``,
        ``"genes"``, ``"core_enrichment"`` — override with ``gene_col``).
    top_n
        Number of most-significant terms to include as nodes.
    similarity : {"jaccard", "overlap"}
        Gene-set similarity metric for edges. ``"jaccard"`` = |A∩B|/|A∪B|;
        ``"overlap"`` (overlap coefficient) = |A∩B|/min(|A|,|B|), which is
        more forgiving when term sizes differ a lot.
    min_similarity
        Minimum similarity to draw an edge between two terms.
    size_by, color_by
        Numeric columns for node size / color. Default: size by
        ``-log10(p.adjust)`` (else ``Count``), color by ``p.adjust`` (else
        ``NES``).
    label_top_n
        Only label the N most significant nodes (default: label all nodes
        shown — fine for the default ``top_n=30``; lower this for very
        crowded maps).

    Examples
    --------
    >>> go = scat.run_go(candidates.index.tolist(), organism="mouse", adata=adata)
    >>> scat.pl.enrich_network_plot(go, top_n=25, min_similarity=0.25)
    """
    with _style_context_if(use_style):
        figsize, dpi, fontsize, _ = _resolve_display_params(
            context, figsize=figsize, dpi=dpi, fontsize=fontsize, label_fontsize=None
        )
        if enrich_df is None or (hasattr(enrich_df, "empty") and enrich_df.empty):
            logger.warning("Enrichment dataframe is empty. Nothing to plot.")
            fig, ax0 = _empty_placeholder_fig(
                "No enrichment terms to plot", figsize=figsize, dpi=dpi
            )
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        sim_norm = str(similarity).lower().strip()
        if sim_norm not in ("jaccard", "overlap"):
            raise ValueError(f"similarity must be 'jaccard' or 'overlap'; got {similarity!r}")

        df = enrich_df.copy()

        # Term label: prefer Description, coalesce to Term (bundled GO/KEGG
        # ship Description as "" — same convention as enrich_barplot).
        if "Description" not in df.columns and "Term" not in df.columns:
            raise ValueError("enrich_network_plot requires a 'Term' or 'Description' column.")
        if "Description" in df.columns:
            desc = _as_text_series(df["Description"])
            desc_missing = desc.eq("") | desc.str.lower().isin(("nan", "none", "null"))
            df["_term_label"] = (
                desc.where(~desc_missing, _as_text_series(df["Term"]))
                if "Term" in df.columns
                else desc.mask(desc_missing, "")
            )
        else:
            df["_term_label"] = _as_text_series(df["Term"])

        gene_col_resolved = gene_col
        if gene_col_resolved is None:
            for cand in (
                "Genes_list",
                "Genes",
                "leading_edge",
                "geneID",
                "genes",
                "core_enrichment",
            ):
                if cand in df.columns:
                    gene_col_resolved = cand
                    break
        if gene_col_resolved is None or gene_col_resolved not in df.columns:
            raise ValueError(
                "enrich_network_plot could not find a gene-list column. Pass gene_col= "
                f"explicitly (available columns: {list(df.columns)})."
            )

        padj_col = None
        for c in ("p.adjust", "padj", "Adjusted P-value", "FDR q-val"):
            if c in df.columns:
                padj_col = c
                break

        if size_by is None:
            if padj_col is not None:
                df["_size_val"] = -np.log10(
                    pd.to_numeric(df[padj_col], errors="coerce").clip(lower=1e-300)
                )
                size_label = r"$-\log_{10}$(p.adjust)"
            elif "Count" in df.columns:
                df["_size_val"] = pd.to_numeric(df["Count"], errors="coerce")
                size_label = "Count"
            else:
                df["_size_val"] = 1.0
                size_label = None
        else:
            df["_size_val"] = pd.to_numeric(df[size_by], errors="coerce")
            size_label = size_by

        if color_by is None:
            color_by = (
                padj_col if padj_col is not None else ("NES" if "NES" in df.columns else None)
            )
        color_label = color_by

        sort_col = padj_col if padj_col is not None else "_size_val"
        sort_asc = padj_col is not None
        df = df.sort_values(sort_col, ascending=sort_asc).head(int(top_n)).reset_index(drop=True)
        df["_genes"] = df[gene_col_resolved].apply(_split_gene_cell)
        df = df[df["_genes"].map(len) > 0].reset_index(drop=True)

        if df.empty:
            fig, ax0 = _empty_placeholder_fig(
                "No terms with a usable gene list to plot", figsize=figsize, dpi=dpi
            )
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax0

        n = len(df)
        gene_sets = [set(g) for g in df["_genes"]]
        edges: list[tuple[int, int]] = []
        weights: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(gene_sets[i] & gene_sets[j])
                if inter == 0:
                    continue
                if sim_norm == "jaccard":
                    denom = len(gene_sets[i] | gene_sets[j])
                else:
                    denom = min(len(gene_sets[i]), len(gene_sets[j]))
                sim = inter / denom if denom else 0.0
                if sim >= min_similarity:
                    edges.append((i, j))
                    weights.append(sim)

        pos = _spring_layout(n, edges, weights, seed=seed, n_iter=n_iter)

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created_fig = True
        else:
            fig = ax.figure
            _created_fig = False

        if edges:
            from matplotlib.collections import LineCollection

            segs = [[pos[i], pos[j]] for i, j in edges]
            w_arr = np.asarray(weights, dtype=float)
            lc = LineCollection(
                segs,
                colors=GRAY,
                linewidths=0.4 + 2.2 * w_arr,
                alpha=0.35 + 0.35 * w_arr,
                zorder=1,
                **_rasterize_kwargs(),
            )
            ax.add_collection(lc)

        raw_size = df["_size_val"].to_numpy(dtype=float)
        raw_size = np.nan_to_num(
            raw_size, nan=np.nanmin(raw_size) if np.isfinite(raw_size).any() else 1.0
        )
        smin, smax = np.nanmin(raw_size), np.nanmax(raw_size)
        if smax > smin:
            node_sizes = 40.0 + (raw_size - smin) / (smax - smin) * 260.0
        else:
            node_sizes = np.full(n, 120.0)
        node_sizes = node_sizes * node_scale

        _register_scat_colormaps()
        if color_label is not None and color_label in df.columns:
            color_vals, cbar_lab = _enrichment_color_values(df[color_label], color_label)
            if cbar_lab is None:
                cbar_lab = color_label
            sc = ax.scatter(
                pos[:, 0],
                pos[:, 1],
                s=node_sizes,
                c=color_vals,
                cmap=cmap,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
                **_rasterize_kwargs(),
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02, aspect=20)
            cbar.set_label(cbar_lab, fontsize=max(7, fontsize - 1), rotation=270, labelpad=12)
            _style_colorbar(cbar, labelsize=max(7, fontsize - 2))
        else:
            ax.scatter(
                pos[:, 0],
                pos[:, 1],
                s=node_sizes,
                c=TEAL,
                edgecolors="white",
                linewidths=0.5,
                zorder=3,
                **_rasterize_kwargs(),
            )

        label_n = n if label_top_n is None else min(int(label_top_n), n)
        texts = []
        for i in range(label_n):
            txt = ax.text(
                pos[i, 0],
                pos[i, 1],
                str(df.loc[i, "_term_label"])[:60],
                fontsize=max(6, fontsize - 3),
                color=INK,
                ha="center",
                va="center",
            )
            texts.append(txt)
        _maybe_repel_labels(texts, pos[:, 0], pos[:, 1], ax, label_repel=label_repel)

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        pad = 0.15
        ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
        ax.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
        if title:
            ax.set_title(title, fontsize=fontsize + 1, fontweight="bold", pad=8)
        _ = size_label  # reserved for a future size legend

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created_fig)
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
    with _style_context_if(use_style):
        _fs0 = float(fontsize)
        _fig0 = figsize if figsize is not None else (6.0, max(3.5, 0.32 * int(top_n)))
        _fig0, dpi, fontsize, label_fontsize = _resolve_display_params(
            context, figsize=_fig0, dpi=dpi, fontsize=_fs0, label_fontsize=label_fontsize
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

        # Gradient coloring by score (journal sequential map)
        _register_scat_colormaps()
        scores = plot_df["active_score"].to_numpy(dtype=float)
        labels = [str(idx) for idx in plot_df.index]
        y_pos = np.arange(len(plot_df))
        vmin = float(np.nanmin(scores))
        vmax = float(np.nanmax(scores))
        if vmin == vmax:
            vmax = vmin + 1e-9  # avoid singular Normalize when all scores identical
        norm = Normalize(vmin=vmin, vmax=vmax)
        _cmap = plt.get_cmap(_DEFAULT_CMAP_SEQUENTIAL)
        colors = [_cmap(float(v)) for v in norm(scores)]

        patches = ax.barh(
            y_pos,
            scores,
            height=0.72,
            color=colors,
            edgecolor="none",
        )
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
                fontsize=max(6.0, fontsize - 2),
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
        setup_ax(ax, labelsize=fontsize, ticksize=max(6.0, fontsize - 1.5))
        # Apply explicit y-tick label_fontsize AFTER setup_ax so it is never overwritten.
        ax.tick_params(axis="y", labelsize=_gene_label_fontsize(label_fontsize, fontsize))

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


def active_genes_heatmap(
    adata,
    genes=None,
    groupby=None,
    *,
    gene_annotation: str | Mapping[str, Any] | pd.Series | None = None,
    annotation_order: Iterable[str] | None = None,
    save_path=None,
    show: bool = True,
    use_style: bool = False,
    **kwargs,
):
    """
    Convenience wrapper around scanpy heatmap for the active driver genes.

    Users are encouraged to call scanpy.pl.heatmap directly with the genes
    returned by active_score for full control.

    gene_annotation : str, Mapping, or pandas Series, optional
        Lightweight, SCP ``FeatureHeatmap``-inspired gene grouping: adds a
        labeled bracket above the heatmap grouping ``genes`` by a categorical
        annotation you already have (no bundled TF/pathway databases —
        just whatever categorical column or per-gene mapping you pass in).

        - str: an ``adata.var`` column name (e.g. a ``mechanism_class``
          column you stored there).
        - Mapping / pandas Series: an explicit ``{gene: category}`` lookup,
          e.g. built straight from a scored results table —
          ``dict(zip(gene_table["gene"], gene_table["mechanism_class"]))``.

        ``genes`` are reordered (grouped contiguously by category, stable
        order preserved within each category; genes with no annotation are
        grouped last under ``"NA"``) so the bracket renders as clean blocks,
        then passed to scanpy as ``var_group_positions``/``var_group_labels``
        (public, stable scanpy API — no custom heatmap engine, no per-block
        recoloring, since scanpy draws all brackets as a single black-line
        path that cannot be recolored per group). Pass ``annotation_order``
        to control the left-to-right category order.
    annotation_order
        Explicit left-to-right category order when ``gene_annotation`` is
        used. Default: first-seen order among the categories present
        (``"NA"`` always last).

    show/use_style are accepted for API consistency with other pl.* functions.
    """
    with _style_context_if(use_style):
        dpi = kwargs.pop("dpi", _DEFAULT_DPI)

        if genes is None:
            # try to guess from var
            if "active_score" in adata.var.columns:
                genes = adata.var.nlargest(20, "active_score").index.tolist()
            else:
                logger.warning("No genes provided and no active_score column found.")
                fig, ax = _empty_placeholder_fig("No active genes to heatmap")
                _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
                return fig, ax

        if gene_annotation is not None:
            if isinstance(gene_annotation, str):
                ann_series = adata.var[gene_annotation]
            elif isinstance(gene_annotation, pd.Series):
                ann_series = gene_annotation
            else:
                ann_series = pd.Series(dict(gene_annotation))

            cats = ann_series.reindex(genes)
            cats = cats.where(cats.notna(), "NA").astype(str)

            if annotation_order is not None:
                cat_order = [c for c in annotation_order if c in set(cats)]
                cat_order += [c for c in dict.fromkeys(cats) if c not in cat_order]
            else:
                cat_order = [c for c in dict.fromkeys(cats) if c != "NA"]
                if "NA" in set(cats):
                    cat_order.append("NA")

            gene_by_cat: dict[str, list[str]] = {c: [] for c in cat_order}
            for g, c in zip(genes, cats):
                gene_by_cat[c].append(g)

            ordered_genes: list[str] = []
            var_group_positions: list[tuple[int, int]] = []
            var_group_labels: list[str] = []
            for c in cat_order:
                block = gene_by_cat[c]
                if not block:
                    continue
                start = len(ordered_genes)
                ordered_genes.extend(block)
                var_group_positions.append((start, len(ordered_genes) - 1))
                var_group_labels.append(c)
            genes = ordered_genes

            kwargs.setdefault("var_group_positions", var_group_positions)
            kwargs.setdefault("var_group_labels", var_group_labels)

        logger.info(
            "active_genes_heatmap: delegating to scanpy.pl.heatmap (recommended for full control)"
        )
        try:
            sc = __import__("scanpy", fromlist=["pl"])
            ret = sc.pl.heatmap(
                adata,
                var_names=genes,
                groupby=groupby,
                show=False,  # we control final show below for consistency
                save=None,
                **kwargs,
            )
            fig = plt.gcf()
            ax_or_dict = ret
            if isinstance(ret, plt.Figure):
                fig = ret
                ax_or_dict = fig.axes[0] if fig.axes else None
            elif isinstance(ret, dict):
                ax_or_dict = ret
                for v in ret.values():
                    if hasattr(v, "figure"):
                        fig = v.figure
                        break
            elif hasattr(ret, "figure"):
                fig = ret.figure
                ax_or_dict = ret
            if not isinstance(fig, plt.Figure):
                fig = plt.gcf()
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax_or_dict
        except Exception as e:
            logger.warning("active_genes_heatmap could not render via scanpy: %s", e)
            fig, ax = _empty_placeholder_fig("active_genes_heatmap failed")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax


def set_science_style(**kwargs):
    """Apply Science / AAAS journal preset (Helvetica/Nimbus Sans, 7–8 pt, AAAS palette).

    Accepts the same kwargs as :func:`set_style`.
    """
    defaults = {
        "palette_name": "science",
        "linewidth": 0.6,
        "labelsize": 8.0,
        "titlesize": 8.5,
        "ticksize": 7.0,
        "legendsize": 7.0,
        "title_fontweight": "normal",
    }
    defaults.update(kwargs)
    return set_style(**defaults)


def set_nature_style(**kwargs):
    """Apply Nature single-column journal style (ggsci NPG palette, 6–8 pt, 0.5 pt spines).

    Backward-compatible alias that defaults ``palette_name="nature"``.
    Accepts the same kwargs as :func:`set_style`.
    """
    defaults = {
        "palette_name": "nature",
        "linewidth": 0.5,
        "labelsize": 7.0,
        "titlesize": 8.0,
        "ticksize": 6.0,
        "legendsize": 6.0,
        "title_fontweight": "normal",
    }
    defaults.update(kwargs)
    return set_style(**defaults)


def velocity_phase_portraits(
    adata,
    genes,
    groupby=None,
    spliced_layer="spliced",
    unspliced_layer="unspliced",
    max_genes=6,
    figsize_per_gene=(2.4, 2.1),
    save_path=None,
    dpi=_DEFAULT_DPI,
    show: bool = True,
    use_style: bool = False,
    **kwargs,
):
    """
    Quick diagnostic grid of unspliced vs spliced (phase-portrait style) for selected genes.

    Useful for visually inspecting whether top active genes show the expected excess
    nascent RNA in the target group. Points are colored by the groupby column when provided.

    This is a lightweight diagnostic. For full control, write a custom
    unspliced-versus-spliced scatter.

    Supports `dpi`, `show`, `use_style` for consistency with other pl.* functions.
    When groupby is provided, uses a categorical colormap (tab20) + figure-level legend.

    Parameters
    ----------
    genes : list-like
        Gene names (index of adata.var) to plot.
    groupby : str, optional
        obs column used for coloring (e.g. the same contrast column used in active_score).
    max_genes : int
        Maximum number of genes to plot (grid will be truncated).
    dpi : int
        DPI for figure creation and save (default 300 for publication quality).
    show : bool
        Whether to call plt.show() (only relevant when function created the figure).
    """
    import math

    if isinstance(genes, str):
        genes = [genes]
    genes = list(genes)[:max_genes]
    if not genes:
        logger.warning("No genes provided for phase portraits.")
        fig, ax = _empty_placeholder_fig("No genes for phase portraits", figsize=(2, 2))
        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, [ax]  # minimal list for axes compat; callers should check

    with _style_context_if(use_style):
        # Validate layers early (clear error instead of opaque KeyError later)
        missing = [lyr for lyr in (spliced_layer, unspliced_layer) if lyr not in adata.layers]
        if missing:
            raise KeyError(
                f"velocity_phase_portraits: missing layers in adata.layers: {missing}. "
                f"Available layers: {list(adata.layers.keys())}"
            )

        n = len(genes)
        ncols = min(3, n)
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(ncols * figsize_per_gene[0], nrows * figsize_per_gene[1]),
            dpi=dpi,
            squeeze=False,
            constrained_layout=True,
        )
        axes = axes.flatten()

        for i, g in enumerate(genes):
            ax = axes[i]
            if g not in adata.var_names:
                ax.text(
                    0.5, 0.5, f"{g}\n(not found)", ha="center", va="center", transform=ax.transAxes
                )
                ax.axis("off")
                continue

            gidx = adata.var_names.get_loc(g)
            u = adata.layers[unspliced_layer][:, gidx]
            s = adata.layers[spliced_layer][:, gidx]
            # Robust to sparse, numpy matrix, 2D ndarray etc: always ensure 1D float array
            if sparse.issparse(u):
                u = u.toarray()
            if sparse.issparse(s):
                s = s.toarray()
            u = np.asarray(u).ravel()
            s = np.asarray(s).ravel()

            color = None
            cat_obj = None
            if groupby:
                if groupby not in adata.obs:
                    logger.warning(
                        "groupby='%s' not found in adata.obs. Available obs columns: %s. "
                        "Falling back to uniform color.",
                        groupby,
                        list(adata.obs.columns),
                    )
                else:
                    # codes uses -1 for NaN; do not feed those into ListedColormap
                    # scaling (max(-1, 0, 1, 2)+1 would make NaN look like a
                    # real category and collide two groups onto one color).
                    try:
                        cat_obj = pd.Categorical(adata.obs[groupby])
                        color = np.asarray(cat_obj.codes, dtype=int)
                    except Exception:
                        color = None
                        cat_obj = None

            if color is not None and np.asarray(color).size == len(s) and cat_obj is not None:
                from matplotlib.colors import ListedColormap

                n_cats = len(cat_obj.categories)
                cat_colors = colors_from_uns(
                    adata,
                    groupby,
                    categories=[str(c) for c in cat_obj.categories],
                    palette_name="nature",
                )
                if len(cat_colors) < max(n_cats, 1):
                    cat_colors = list(cat_colors) + palette(
                        "nature", n=max(n_cats, 1) - len(cat_colors)
                    )
                valid = color >= 0
                nan_mask = ~valid
                if nan_mask.any():
                    ax.scatter(
                        s[nan_mask],
                        u[nan_mask],
                        c=GRAY,
                        s=7,
                        alpha=0.55,
                        edgecolors="none",
                        zorder=1,
                        **_rasterize_kwargs(),
                    )
                if valid.any() and n_cats > 0:
                    ax.scatter(
                        s[valid],
                        u[valid],
                        c=color[valid],
                        cmap=ListedColormap(cat_colors),
                        vmin=0,
                        vmax=max(n_cats - 1, 0),
                        s=7,
                        alpha=0.55,
                        edgecolors="none",
                        zorder=2,
                        **_rasterize_kwargs(),
                    )
                elif not valid.any():
                    pass
            else:
                ax.scatter(s, u, c=TEAL, s=7, alpha=0.55, edgecolors="none", **_rasterize_kwargs())
            ax.set_xlabel("Spliced", fontsize=8)
            ax.set_ylabel("Unspliced", fontsize=8)
            ax.set_title(
                str(g),
                fontsize=8.5,
                fontstyle="italic",
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
            )
            setup_ax(ax, labelsize=8, ticksize=7)

        # Hide unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis("off")

        # Add a figure-level legend cleanly outside the subplots grid (never overlaps panels)
        if groupby and groupby in adata.obs:
            try:
                from matplotlib.lines import Line2D

                cat = pd.Categorical(adata.obs[groupby])
                groups = [str(c) for c in cat.categories]
                if len(groups) > 20:
                    logger.warning(
                        "velocity_phase_portraits: %d groups for '%s'; legend will show only the first 20.",
                        len(groups),
                        groupby,
                    )
                legend_colors = colors_from_uns(
                    adata, groupby, categories=groups, palette_name="science"
                )
                handles = [
                    Line2D(
                        [0],
                        [0],
                        marker="o",
                        color="w",
                        markerfacecolor=legend_colors[idx % len(legend_colors)],
                        markersize=5,
                        linestyle="None",
                        label=str(grp),
                    )
                    for idx, grp in enumerate(groups[: min(20, len(groups))])
                ]
                if pd.isna(adata.obs[groupby]).any():
                    handles.append(
                        Line2D(
                            [0],
                            [0],
                            marker="o",
                            color="w",
                            markerfacecolor=GRAY,
                            markersize=5,
                            linestyle="None",
                            label="NA",
                        )
                    )
                if handles:
                    legend_labels: list[str] = [str(h.get_label()) for h in handles]
                    try:
                        fig.legend(
                            handles,
                            legend_labels,
                            loc="outside upper center",
                            ncol=min(len(handles), 5),
                            frameon=False,
                            fontsize=7.5,
                            title=str(groupby),
                            title_fontsize=8,
                        )
                    except ValueError:
                        # Matplotlib < 3.6 fallback
                        fig.legend(
                            handles,
                            legend_labels,
                            loc="upper left",
                            frameon=False,
                            fontsize=7.5,
                            title=str(groupby),
                            bbox_to_anchor=(1.01, 1.0),
                        )
            except Exception:
                # Legend is nice-to-have; never let it break the phase portraits
                pass

        # constrained_layout used at creation for the gene grid.

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
        return fig, axes


def gamma_shrinkage_plot(
    results_df,
    *,
    x_col: str = "total_us_counts",
    save_path=None,
    title: str = "Empirical Bayes gamma shrinkage",
    cmap: str = "viridis",
    color: str = "#4477AA",
    figsize=_DEFAULT_FIGSIZE,
    dpi: int = _DEFAULT_DPI,
    ax=None,
    show: bool = True,
    use_style: bool = False,
):
    """
    Visualize per-gene shrinkage strength vs expression depth (empirical Bayes gamma).

    Requires ``gamma_shrinkage_weight`` in the results table (produced when
    ``gamma_method='empirical_bayes'``). Optionally colors by ``effective_gamma``
    when present.

    Returns
    -------
    (fig, ax)
    """
    with _style_context_if(use_style):
        logger.info("Generating gamma shrinkage plot...")

        if results_df is None or results_df.empty:
            fig, ax = _empty_placeholder_fig("No results to plot")
            _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=True)
            return fig, ax

        _require_columns(results_df, ["gamma_shrinkage_weight"], "gamma_shrinkage_plot")

        plot_df = results_df.copy()
        plot_df["gamma_shrinkage_weight"] = pd.to_numeric(
            plot_df["gamma_shrinkage_weight"], errors="coerce"
        )
        plot_x_col: str | None
        if x_col in plot_df.columns:
            plot_df[x_col] = pd.to_numeric(plot_df[x_col], errors="coerce")
            plot_x_col = x_col
        else:
            plot_x_col = None

        plot_df = plot_df.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["gamma_shrinkage_weight"]
        )
        if plot_x_col is not None:
            plot_df = plot_df.dropna(subset=[plot_x_col])
            plot_df = plot_df[plot_df[plot_x_col] >= 0]
        if plot_df.empty:
            if ax is None:
                fig, ax = _empty_placeholder_fig(
                    "No valid gamma_shrinkage_weight values", figsize=figsize, dpi=dpi
                )
                _created_empty = True
            else:
                fig = ax.figure
                ax.text(
                    0.5,
                    0.5,
                    "No valid gamma_shrinkage_weight values",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    fontsize=8,
                )
                ax.axis("off")
                _created_empty = False
            _save_and_maybe_show(
                fig, save_path=save_path, dpi=dpi, show=show, created=_created_empty
            )
            return fig, ax

        if ax is None:
            fig, ax = plt.subplots(figsize=figsize, dpi=dpi, constrained_layout=True)
            _created = True
        else:
            fig = ax.figure
            _created = False

        x_vals = (
            np.log1p(plot_df[plot_x_col].to_numpy(dtype=float))
            if plot_x_col is not None
            else np.arange(len(plot_df))
        )
        y_vals = plot_df["gamma_shrinkage_weight"].to_numpy(dtype=float)

        c_vals = None
        if "effective_gamma" in plot_df.columns:
            cand = pd.to_numeric(plot_df["effective_gamma"], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(cand).any():
                c_vals = cand

        _register_scat_colormaps()
        scatter = ax.scatter(
            x_vals,
            y_vals,
            c=c_vals if c_vals is not None else color,
            cmap=cmap if c_vals is not None else None,
            s=10,
            alpha=0.7,
            edgecolors="none",
            **_rasterize_kwargs(),
        )
        if c_vals is not None:
            cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.025, aspect=22)
            cbar.set_label(r"Effective $\gamma$", fontsize=8, rotation=270, labelpad=11)
            _style_colorbar(cbar, labelsize=7)

        xlabel = (
            r"$\ln(\mathrm{total\ U+S\ counts} + 1)$"
            if plot_x_col == "total_us_counts"
            else (f"ln({plot_x_col} + 1)" if plot_x_col is not None else "Gene index")
        )
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(r"Shrinkage weight ($w$)", fontsize=8.5)
        ax.set_ylim(-0.02, 1.02)
        if title:
            ax.set_title(
                title,
                fontsize=9,
                fontweight=mpl.rcParams.get("axes.titleweight", "normal"),
                pad=6,
            )
        setup_ax(ax, labelsize=8.5, ticksize=7.5)

        _save_and_maybe_show(fig, save_path=save_path, dpi=dpi, show=show, created=_created)
        return fig, ax


# Public plotting surface (keeps typing / matplotlib helpers out of casual dir())
__all__ = [
    "set_style",
    "set_science_style",
    "set_nature_style",
    "style_context",
    "set_vector_friendly",
    "get_vector_friendly",
    "vector_friendly_context",
    "setup_ax",
    "add_panel_label",
    "palette",
    "colors_from_uns",
    "list_palettes",
    "get_cmap",
    "figure_export_context",
    "save_all_figures",
    "savefig",
    "comet_plot",
    "volcano_plot",
    "volcano_3d",
    "de_summary_barplot",
    "group_stat_plot",
    "composition_barplot",
    "enrich_network_plot",
    "MECHANISM_CLASS_COLORS",
    "bias_diagnostic_plot",
    "enrich_dotplot",
    "compare_dotplot",
    "enrich_barplot",
    "enrich_upsetplot",
    "gene_upsetplot",
    "build_gene_membership",
    "common_genes",
    "collect_gene_sets",
    "normalize_external_de",
    "enrich_vennplot",
    "gseaplot",
    "active_score_rankplot",
    "active_genes_heatmap",
    "velocity_phase_portraits",
    "gamma_shrinkage_plot",
    # named accent colors (cnsplots-inspired)
    "RED",
    "BLUE",
    "GREEN",
    "PURPLE",
    "ORANGE",
    "YELLOW",
    "GRAY",
    "TEAL",
    "INK",
    # column name constants used by callers / docs
    "UNSPLICED_EXCESS_DELTA_COL",
    "UNSPLICED_EXCESS_RESIDUAL_COL",
    "LEGACY_VELOCITY_DELTA_COL",
    "LEGACY_VELOCITY_RESIDUAL_COL",
]


def __dir__():
    return sorted(__all__)
