"""
scATrans plotting subpackage.

Utilities for generating clear, publication-suitable figures for active
transcription analysis results (volcano/comet, enrichment dotplots, rank plots,
bias diagnostics, phase portraits, heatmaps, etc.).

Design and architecture draw from best practices in:
- **Scanpy** (``scanpy.pl``) — modular plotting subpackage, ``set_figure_params``,
  ``vector_friendly`` rasterization, ``check_colornorm``, and high-capacity
  categorical palettes (``scanpy_20``, ``scanpy_28``, ``godsnot_102``)
- **decoupler** (``decoupler.pl``) — clean unified ``vmin``/``vcenter``/``vmax``
  color scaling, ``kw_scatter``/``kw_bar`` passthroughs, ``max_stat``/``max_sign``
  volcano clipping, and aligned dotplot/GSEA layouts
- **OmicVerse** (``omicverse.pl``) — publication style presets, count-annotated
  volcano legends, crisp text halos, and curated multi-omics palettes
- **cnsplots** & **ggVolcano** — Science/Nature/Cell typography and classic
  two-sided volcano conventions
"""

from __future__ import annotations

import logging

from .._utils import (
    LEGACY_VELOCITY_DELTA_COL,
    LEGACY_VELOCITY_RESIDUAL_COL,
    UNSPLICED_EXCESS_DELTA_COL,
    UNSPLICED_EXCESS_RESIDUAL_COL,
)
from ._compare_volcano import compare_volcano_plot
from ._diagnostics import (
    active_genes_heatmap,
    bias_diagnostic_plot,
    gamma_shrinkage_plot,
    velocity_phase_portraits,
)
from ._enrichment import (
    compare_dotplot,
    enrich_barplot,
    enrich_dotplot,
    enrich_network_plot,
    gseaplot,
)
from ._palettes import (
    BLUE,
    GRAY,
    GREEN,
    INK,
    MECHANISM_CLASS_COLORS,
    ORANGE,
    PURPLE,
    RED,
    TEAL,
    YELLOW,
    check_colornorm,
    colors_from_uns,
    get_cmap,
    list_palettes,
    palette,
)
from ._sets import (
    build_gene_membership,
    collect_gene_sets,
    common_genes,
    enrich_upsetplot,
    enrich_vennplot,
    gene_upsetplot,
    normalize_external_de,
)
from ._stats import (
    active_score_rankplot,
    composition_barplot,
    de_summary_barplot,
    group_stat_plot,
)
from ._style import (
    _DEFAULT_DPI as _DEFAULT_DPI,
)
from ._style import (
    _DEFAULT_SAVE_DPI as _DEFAULT_SAVE_DPI,
)
from ._style import (
    _maybe_repel_labels as _maybe_repel_labels,
)
from ._style import (
    add_panel_label,
    figure_export_context,
    get_vector_friendly,
    journal_figsize,
    reset_style,
    save_all_figures,
    savefig,
    set_figure_params,
    set_nature_style,
    set_science_style,
    set_style,
    set_vector_friendly,
    setup_ax,
    style_context,
    vector_friendly_context,
)
from ._temporal import compare_enrichment_map, enrich_sankey_plot
from ._temporal_compare import (
    compare_enrichment_scatter,
    compare_lollipop_plot,
    compare_module_plot,
    compare_module_scatter,
    temporal_enrichment_heatmap,
)
from ._volcano import (
    _volcano_collect_labels as _volcano_collect_labels,
)
from ._volcano import (
    comet_plot,
    volcano_3d,
    volcano_plot,
)

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


__all__ = [
    "compare_volcano_plot",
    "compare_enrichment_map",
    "compare_lollipop_plot",
    "compare_enrichment_scatter",
    "compare_module_plot",
    "compare_module_scatter",
    "temporal_enrichment_heatmap",
    "enrich_sankey_plot",
    "set_style",
    "set_science_style",
    "set_nature_style",
    "set_figure_params",
    "reset_style",
    "style_context",
    "set_vector_friendly",
    "get_vector_friendly",
    "journal_figsize",
    "vector_friendly_context",
    "setup_ax",
    "add_panel_label",
    "palette",
    "colors_from_uns",
    "list_palettes",
    "get_cmap",
    "check_colornorm",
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
    "RED",
    "BLUE",
    "GREEN",
    "PURPLE",
    "ORANGE",
    "YELLOW",
    "GRAY",
    "TEAL",
    "INK",
    "UNSPLICED_EXCESS_DELTA_COL",
    "UNSPLICED_EXCESS_RESIDUAL_COL",
    "LEGACY_VELOCITY_DELTA_COL",
    "LEGACY_VELOCITY_RESIDUAL_COL",
]


def __dir__():
    return sorted(__all__)
