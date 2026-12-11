"""Journal publication style presets, rcParams, axis polishing, and export helpers."""

from __future__ import annotations

import logging
from contextlib import contextmanager, nullcontext, suppress
from typing import Any

import matplotlib as mpl
import numpy as np
import seaborn as sns
from matplotlib.rcsetup import cycler

from ._palettes import (
    _DEFAULT_CMAP_SEQUENTIAL,
    _register_scat_colormaps,
    palette,
)

logger = logging.getLogger("scatrans.pl")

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


@contextmanager
def _editable_vector_text_artists(fig):
    """Temporarily strip ``path_effects`` from Text artists during vector export.

    Matplotlib's ``PathEffectRenderer`` converts any text with ``path_effects``
    (e.g. white text halos) into outlined vector paths even when
    ``pdf.fonttype = 42`` / ``svg.fonttype = "none"``. Stripping them during
    PDF/SVG/EPS/PS save keeps every gene and pathway label truly editable as
    text in Illustrator / Inkscape / Affinity, then restores them afterward.
    """
    if not hasattr(fig, "findobj"):
        yield
        return
    saved: list[tuple[Any, Any]] = []
    for txt in fig.findobj(mpl.text.Text):
        pe_list = txt.get_path_effects()
        if pe_list:
            saved.append((txt, pe_list))
            txt.set_path_effects([])
    try:
        yield
    finally:
        for txt, pe_list in saved:
            txt.set_path_effects(pe_list)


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
    Any ``path_effects`` on text artists are temporarily suspended during
    vector export so labels are never flattened into glyph outlines.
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
    _VECTOR_SUFFIXES = {"pdf", "svg", "svgz", "eps", "ps"}
    if transparent is None:
        # Raster: opaque white (transparent PNGs composite as black in many
        # viewers). Vector: transparent so the file can sit on any background.
        transparent = suffix not in _RASTER_SUFFIXES
    save_kw["transparent"] = transparent
    if not transparent:
        save_kw.setdefault("facecolor", "white")
        save_kw.setdefault("edgecolor", "white")
    if suffix in _VECTOR_SUFFIXES:
        with _vector_text_save_context(), _editable_vector_text_artists(fig):
            fig.savefig(path, **save_kw)
    else:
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


def set_figure_params(
    *,
    dpi: int = _DEFAULT_DPI,
    dpi_save: int = _DEFAULT_SAVE_DPI,
    figsize: tuple[float, float] | None = None,
    fontsize: float = 8.5,
    color_map: str | None = None,
    vector_friendly: bool = True,
    palette_name: str = "science",
    frameon: bool = True,
    transparent: bool = False,
    **kwargs,
):
    """Configure global figure parameters (Scanpy / OmicVerse-style entry point).

    Thin, familiar wrapper around :func:`set_style` mirroring
    ``scanpy.set_figure_params`` and ``omicverse.plot_set``.

    Parameters
    ----------
    dpi : int
        On-screen preview resolution (default 150).
    dpi_save : int
        Export resolution (default 300).
    figsize : tuple of (float, float), optional
        Default ``figure.figsize`` in inches.
    fontsize : float
        Base axis label font size; titles and ticks scale proportionally.
    color_map : str, optional
        Default continuous colormap (defaults to ``scat_ScienceBlue``).
    vector_friendly : bool
        Rasterize dense scatter clouds on PDF/SVG export while keeping text vector.
    palette_name : str
        Qualitative color cycle name (see :func:`list_palettes`).
    frameon : bool
        If False, hide all spines by default.
    transparent : bool
        Default ``savefig.transparent``.
    """
    extra: dict[str, Any] = dict(kwargs)
    if figsize is not None:
        extra["figure.figsize"] = tuple(figsize)
    if not frameon:
        extra["axes.spines.left"] = False
        extra["axes.spines.bottom"] = False
    extra["savefig.transparent"] = bool(transparent)
    return set_style(
        dpi_preview=dpi,
        dpi_save=dpi_save,
        labelsize=fontsize,
        titlesize=fontsize + 0.5,
        ticksize=max(6.0, fontsize - 1.0),
        legendsize=max(6.0, fontsize - 1.0),
        palette_name=palette_name,
        color_map=color_map,
        vector_friendly=vector_friendly,
        **extra,
    )


def reset_style() -> None:
    """Reset ``matplotlib.rcParams`` to Matplotlib defaults (Scanpy ``set_rcParams_defaults``)."""
    mpl.rcParams.update(mpl.rcParamsDefault)


def _label_path_effects(linewidth: float = 2.2, foreground: str = "white") -> list:
    """Return crisp text-halo path effects (OmicVerse / Scanpy style).

    Replaces rectangular white ``bbox`` backgrounds that clip into scatter dots.
    """
    from matplotlib import patheffects

    return [
        patheffects.withStroke(linewidth=linewidth, foreground=foreground),
        patheffects.Normal(),
    ]


_PRETTY_COLUMN_LABELS: dict[str, str] = {
    "unspliced_excess_residual": "Unspliced excess residual",
    "velocity_residual": "Unspliced excess residual",
    "unspliced_excess_delta": "Unspliced excess (raw)",
    "velocity_delta": "Unspliced excess (raw)",
    "active_score": "Active score",
    "adaptive_score": "Adaptive active score",
    "mechanism_confidence": "Mechanism confidence",
    "mechanism_class": "Mechanism class",
    "logFC": r"$\log_2$ fold change",
    "p_adj": "Adjusted P",
}


def _prettify_column_label(col: str) -> str:
    """Convert known scATrans snake_case columns into publication-ready labels."""
    return _PRETTY_COLUMN_LABELS.get(str(col), str(col))
