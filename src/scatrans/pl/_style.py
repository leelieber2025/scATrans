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

# True once the user (or an active style_context) applied a scatrans style.
_STYLE_ACTIVE: bool = False
# True while a plotter runs with the default Arial-first font context.
_FONT_CONTEXT_ACTIVE: bool = False
# True while a plotter runs with a journal ``context=``.
_JOURNAL_ACTIVE: bool = False

_MM = 1.0 / 25.4

# Printed column widths (mm) from the journals' author guidelines:
# Nature 89 / 120-136 / 183, Cell Press 85 / 114 / 174, Science 57 / 121 / 184.
_JOURNAL_WIDTHS_MM: dict[str, dict[str, float]] = {
    "nature": {"single": 89.0, "onehalf": 120.0, "onehalf_wide": 136.0, "double": 183.0},
    "cell": {"single": 85.0, "onehalf": 114.0, "double": 174.0},
    "science": {"single": 57.0, "onehalf": 121.0, "double": 184.0},
}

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
    # Journal contexts are drawn at final printed size: 7 pt text (5.5 pt floor),
    # real column widths, 0.5 pt lines. Place the PDF at 100 % scale.
    "science": {
        "figsize": (121 * _MM, 92 * _MM),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 7,
        "label_fontsize": 6,
        "journal": "science",
    },
    "cell": {
        "figsize": (85 * _MM, 72 * _MM),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 7,
        "label_fontsize": 6,
        "journal": "cell",
    },
    "cns": {
        "figsize": (89 * _MM, 74 * _MM),
        "dpi": _DEFAULT_SAVE_DPI,
        "fontsize": 7,
        "label_fontsize": 6,
        "journal": "nature",
    },
}
_MIN_JOURNAL_FONTSIZE = 5.5


def journal_figsize(
    journal: str = "nature",
    columns: str = "single",
    *,
    aspect: float = 0.8,
    height_mm: float | None = None,
) -> tuple[float, float]:
    """Return ``figsize`` (inches) for a journal column width.

    Parameters
    ----------
    journal : {"nature", "cell", "science"}
    columns : {"single", "onehalf", "double"}
        Nature additionally allows ``"onehalf_wide"`` (136 mm).
    aspect
        Height / width, used when ``height_mm`` is not given.
    height_mm
        Explicit height in millimetres.

    Examples
    --------
    >>> scat.pl.volcano_plot(res, context="cns", figsize=scat.pl.journal_figsize("cell"))
    """
    key = str(journal).lower().strip()
    if key not in _JOURNAL_WIDTHS_MM:
        raise ValueError(f"journal must be one of {sorted(_JOURNAL_WIDTHS_MM)}; got {journal!r}")
    widths = _JOURNAL_WIDTHS_MM[key]
    if columns not in widths:
        raise ValueError(f"columns must be one of {sorted(widths)}; got {columns!r}")
    width = widths[columns]
    height = float(height_mm) if height_mm is not None else width * float(aspect)
    return width * _MM, height * _MM


def _use_constrained_layout(fig) -> None:
    """Fit axes, outside legends and labels into the canvas (constrained layout)."""
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("constrained")
    else:  # matplotlib < 3.6
        fig.set_constrained_layout(True)


def _is_journal_context(context: str | None) -> bool:
    ctx = _normalize_plot_context(context)
    return ctx is not None and "journal" in _CONTEXT_PRESETS[ctx]


def _sub_fs(fontsize: float, delta: float) -> float:
    """Secondary text size: ``fontsize - delta`` with a print-legible floor."""
    return max(min(_MIN_JOURNAL_FONTSIZE, float(fontsize)), float(fontsize) - float(delta))


def _cbar_fs(fontsize: float) -> float:
    """Colorbar titles: full size in print, where a smaller subscript drops below 5 pt."""
    return float(fontsize) if fontsize < 9 else float(fontsize) - 1.0


def _marker_scale(fontsize: float) -> float:
    """Marker-area factor so symbols shrink with the text at printed size."""
    return min(1.0, (float(fontsize) / _DEFAULT_FONTSIZE) ** 2)


def _journal_scaled_figsize(
    context: str, figsize: tuple[float, float], fontsize: float, *, single: bool = False
) -> tuple[float, float]:
    """Shrink a notebook-sized default to the nearest real column width."""
    pack = _CONTEXT_PRESETS[context]
    widths = _JOURNAL_WIDTHS_MM[str(pack["journal"])]
    scale = float(fontsize) / _DEFAULT_FONTSIZE
    if single:
        width = pack["figsize"][0]  # type: ignore[index]
    else:
        width = min((w * _MM for w in widths.values()), key=lambda w: abs(w - figsize[0] * scale))
    # 170 mm leaves room for the caption on a Nature page.
    return float(width), min(figsize[1] * scale, 170.0 * _MM)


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
        "cell_press": "cell",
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
    single_column: bool = False,
    default_fontsize: float = _DEFAULT_FONTSIZE,
) -> tuple[tuple[float, float], int, float, float]:
    """Apply optional context pack; preserve explicit caller overrides and rcParams.

    ``default_figsize`` is the plotter's own default. In a journal context a
    plotter whose default differs from the package default keeps its proportions
    and is scaled to a real column width; an explicit ``figsize`` is never touched.
    """
    ctx = _normalize_plot_context(context)
    if ctx is not None:
        pack = _CONTEXT_PRESETS[ctx]
        is_default_size = figsize is None or tuple(figsize) == tuple(default_figsize)
        if dpi is None or dpi == _DEFAULT_DPI:
            dpi = int(pack["dpi"])  # type: ignore[call-overload]
        if fontsize is None or fontsize == default_fontsize:
            fontsize = float(pack["fontsize"])  # type: ignore[arg-type]
        if label_fontsize is None:
            label_fontsize = float(pack["label_fontsize"])  # type: ignore[arg-type]
        if is_default_size:
            if "journal" in pack and tuple(default_figsize) != _DEFAULT_FIGSIZE:
                figsize = _journal_scaled_figsize(
                    ctx, default_figsize, fontsize, single=single_column
                )
            elif ctx != "paper" or tuple(default_figsize) == _DEFAULT_FIGSIZE:
                figsize = pack["figsize"]  # type: ignore[assignment]
            else:
                figsize = default_figsize
    if figsize is None:
        figsize = default_figsize
    if dpi is None:
        dpi = int(mpl.rcParams.get("figure.dpi", _DEFAULT_DPI))
    if fontsize is None:
        rc_fs = mpl.rcParams.get("axes.labelsize", _DEFAULT_FONTSIZE)
        fontsize = float(rc_fs) if isinstance(rc_fs, (int, float)) else float(_DEFAULT_FONTSIZE)
    if label_fontsize is None:
        label_fontsize = _sub_fs(fontsize, 1.5)
    return figsize, int(dpi), float(fontsize), float(label_fontsize)


def _gene_label_fontsize(label_fontsize: float | None, fontsize: float) -> float:
    if label_fontsize is not None:
        return float(label_fontsize)
    return _sub_fs(fontsize, 1.5)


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
    global _STYLE_ACTIVE
    _STYLE_ACTIVE = True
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
    global _VECTOR_FRIENDLY, _STYLE_ACTIVE
    original_style_active = _STYLE_ACTIVE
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
            _STYLE_ACTIVE = original_style_active


@contextmanager
def _style_context_if(use_style: bool, context: str | None = None):
    """Style scope for one plotter call.

    A journal ``context`` implies the package typography (Arial/Helvetica stack,
    0.5 pt lines): text sizes alone do not make a figure submission-ready. Even
    without ``use_style=True``, figures default to the Arial-first sans-serif
    stack (unless the caller already customized ``font.family`` or
    ``font.sans-serif``) without mutating global ``rcParams``.
    """
    global _JOURNAL_ACTIVE, _FONT_CONTEXT_ACTIVE
    journal = _is_journal_context(context)
    font_scope_used = False
    if journal and (use_style or not _STYLE_ACTIVE):
        fs = float(_CONTEXT_PRESETS[_normalize_plot_context(context)]["fontsize"])  # type: ignore[index,arg-type]
        scope: Any = style_context(
            linewidth=0.5,
            labelsize=fs,
            titlesize=fs,
            ticksize=_sub_fs(fs, 1.0),
            legendsize=_sub_fs(fs, 1.0),
        )
    elif use_style:
        scope = style_context()
    elif (
        not _STYLE_ACTIVE
        and list(mpl.rcParams["font.family"]) in (["sans-serif"], ["sans"])
        and list(mpl.rcParams["font.sans-serif"])[:1] == ["DejaVu Sans"]
    ):
        scope = mpl.rc_context(
            {
                "font.family": "sans-serif",
                "font.sans-serif": list(_SANS_FONTS),
            }
        )
        font_scope_used = True
    else:
        scope = nullcontext()
    previous_journal = _JOURNAL_ACTIVE
    previous_font = _FONT_CONTEXT_ACTIVE
    _JOURNAL_ACTIVE = journal or previous_journal
    _FONT_CONTEXT_ACTIVE = font_scope_used or previous_font
    try:
        with scope:
            yield
    finally:
        _JOURNAL_ACTIVE = previous_journal
        _FONT_CONTEXT_ACTIVE = previous_font


def _finalize_figure(fig, created: bool = True) -> None:
    """Make styling survive the plotter's scope; called once per finished figure."""
    _pin_fonts(fig)
    if created and _JOURNAL_ACTIVE:
        fig._scat_column_width = True


def _installed_sans_fonts() -> list[str]:
    from matplotlib import font_manager

    wanted = [str(f) for f in mpl.rcParams["font.sans-serif"]]
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in wanted if f in have]


def _pin_fonts(fig) -> None:
    """Write the active font family into the artists themselves.

    Matplotlib resolves the generic ``sans-serif`` family at *draw* time, so a
    figure styled inside a context and saved later silently fell back to the
    caller's rcParams (DejaVu Sans). Runs while a scatrans style or default
    Arial-first font scope is active.
    """
    if not (_STYLE_ACTIVE or _FONT_CONTEXT_ACTIVE) or not hasattr(fig, "findobj"):
        return
    family = _installed_sans_fonts()
    if not family or list(mpl.rcParams["font.family"]) not in (["sans-serif"], ["sans"]):
        return
    with suppress(Exception):
        fig.draw_without_rendering()  # materialise tick labels
    for ax in fig.findobj(mpl.axes.Axes):
        with suppress(Exception):  # labelfontfamily: matplotlib >= 3.8
            ax.tick_params(axis="both", which="both", labelfontfamily=family)
    for text in fig.findobj(mpl.text.Text):
        if text.get_fontfamily() in (["sans-serif"], ["sans"]):
            text.set_fontfamily(family)


def _fits_canvas(fig, tol: float = 0.02) -> bool:
    """True when everything drawn lies inside the figure's nominal size."""
    try:
        fig.draw_without_rendering()
        box = fig.get_tightbbox(fig._get_renderer())
    except Exception:
        return False
    width, height = fig.get_size_inches()
    return bool(
        box.x0 >= -tol and box.y0 >= -tol and box.x1 <= width + tol and box.y1 <= height + tol
    )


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
    max_avoid_points: int = 50000,
    marker_areas=None,
    drop_overlaps: bool = False,
) -> None:
    """Spread labels with :func:`scatrans.pl._labels.place_labels`.

    ``x``/``y`` are all points to steer clear of. Above ``max_avoid_points`` they
    are subsampled with a fixed seed to bound memory. Call this last, once titles,
    limits, legends and colorbars exist.
    """
    if not texts or not label_repel:
        return
    from ._labels import place_labels

    x = np.asarray(x)
    y = np.asarray(y)
    if x.size > max_avoid_points:
        logger.info(
            "%d points to avoid for label repelling exceeds max_avoid_points=%d; subsampling.",
            x.size,
            max_avoid_points,
        )
        idx = np.random.default_rng(0).choice(x.size, size=max_avoid_points, replace=False)
        x = x[idx]
        y = y[idx]
    dropped = place_labels(texts, x, y, ax, marker_areas=marker_areas, drop_overlaps=drop_overlaps)
    if dropped:
        logger.warning(
            "%d label(s) hidden because they would overlap: %s. "
            "Enlarge figsize or lower the number of labels to show them.",
            len(dropped),
            ", ".join(t.get_text().replace("\n", " ") for t in dropped[:5]),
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
        ``"tight"``, except for figures made with a journal ``context=`` whose
        content fits the canvas: those keep their exact column width.
        ``bbox_inches=None`` always saves the full canvas. ``transparent=None`` (the default) picks a format-aware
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
    if bbox_inches == "tight" and getattr(fig, "_scat_column_width", False) and _fits_canvas(fig):
        # Journal contexts are drawn at column width; a tight crop would change it.
        bbox_inches = None
    if bbox_inches is not None:
        save_kw.setdefault("bbox_inches", bbox_inches)
    else:
        # Override rcParams["savefig.bbox"] = "tight" set by set_style().
        save_kw.setdefault("bbox_inches", mpl.transforms.Bbox([[0, 0], fig.get_size_inches()]))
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
    global _STYLE_ACTIVE
    _STYLE_ACTIVE = False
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


# \mathregular makes math text use the label's own font, so sub/superscripts match.
_LABEL_LOG2FC = r"$\mathregular{log_2}$ fold change"
_LABEL_NEGLOG10 = r"$\mathregular{-log_{10}}$"
_LABEL_NEGLOG10_PADJ = _LABEL_NEGLOG10 + " adjusted P"


def _format_p(p: float, *, symbol: str = "P", floor: float = 1e-4) -> str:
    """Report a P value without printing ``P = 0``."""
    if not np.isfinite(p):
        return f"{symbol} = NA"
    if p < floor:
        return f"{symbol} < {np.format_float_positional(floor, trim='-')}"
    return f"{symbol} = {p:.2g}"


_PRETTY_COLUMN_LABELS: dict[str, str] = {
    "unspliced_excess_residual": "Unspliced excess residual",
    "velocity_residual": "Unspliced excess residual",
    "unspliced_excess_delta": "Unspliced excess (raw)",
    "velocity_delta": "Unspliced excess (raw)",
    "active_score": "Active score",
    "adaptive_score": "Adaptive active score",
    "mechanism_confidence": "Mechanism confidence",
    "mechanism_class": "Mechanism class",
    "logFC": _LABEL_LOG2FC,
    "p_adj": "Adjusted P",
    "GeneRatio": "Gene ratio",
    "FoldEnrichment": "Fold enrichment",
}


def _prettify_column_label(col: str) -> str:
    """Convert known scATrans snake_case columns into publication-ready labels."""
    return _PRETTY_COLUMN_LABELS.get(str(col), str(col))
