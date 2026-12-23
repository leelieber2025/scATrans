# Plotting

Quick plots on a results table (`result.gene_table`, `all_results`, or a DE
frame). Full gallery: {doc}`../tutorials/t_synthetic_visualization`.

```python
import scatrans as scat

scat.pl.comet_plot(all_results, top_n=12, title="DE genes")
scat.pl.volcano_plot(all_results, top_n=10, label_genes=["YourGene1", "YourGene2"])
scat.pl.bias_diagnostic_plot(all_results)
```

**ggVolcano-style volcano plots**
([BioSenior/ggVolcano](https://github.com/BioSenior/ggVolcano)) are available
via `style=`:

```python
# Classic three-color volcano (Down=teal, Normal=gray, Up=orange; theme_bw; labels by FDR)
scat.pl.volcano_plot(
    all_results,
    style="ggvolcano",
    top_n=12,
    logfc_cutoff=0.35,
    pval_cutoff=0.05,
    legend_position="UL",  # UL / UR / DL / DR
    save_path="volcano_ggvolcano.png",
)

# Gradient fill + point size by -log10(FDR) (gradual_volcano)
scat.pl.volcano_plot(all_results, style="gradual", top_n=10)

# Legacy scATrans look (colors by the nascent excess residual when present) — default
scat.pl.volcano_plot(all_results, style="auto")
```

`style="ggvolcano"` labels the top `top_n` genes by smallest `p_adj` (FDR),
and accepts `label_genes=[...]` for manual labels. Custom palettes: `fills=`
/ `colors=` (Down, Normal, Up hex tuples).

Plotters support `ax=` / `axes=` for multi-panel figures and `save_path=`
(files are written at **≥300 dpi** even when on-screen `dpi` is lower).
PDF / SVG / PS exports keep **editable text** (TrueType, not outlined Type 3
glyphs), so labels can be changed in Illustrator, Inkscape, or Affinity.
Helpers such as `set_style` and `build_gene_membership` do not take `ax=`.

**Vector-friendly export** (scanpy `settings._vector_friendly`-style, **on by
default**): dense point clouds (`volcano_plot`, `comet_plot`, `volcano_3d`,
`bias_diagnostic_plot`, `velocity_phase_portraits`, `gamma_shrinkage_plot`,
and the node scatter in `enrich_network_plot`) are rasterized to a
high-resolution bitmap layer when saved as PDF/SVG/EPS, while axes, legends,
colorbars, and every text label stay real editable vector content —
matplotlib's `rasterized=True` only flattens the marked scatter artist, not
the rest of the figure. Files with tens of thousands of points stay small and
fast to open in Illustrator/Inkscape without losing editable text.

```python
scat.pl.set_vector_friendly(False)  # every point becomes a real vector path
with scat.pl.vector_friendly_context(False):
    scat.pl.volcano_plot(all_results, save_path="fully_vector.svg")
scat.pl.get_vector_friendly()  # current setting
```

## Display defaults (notebook-first)

Defaults are tuned for notebooks and docs, not full-page journal panels:

| Knob | Default | Paper / Science export |
|------|---------|------------------------|
| `dpi` | **150** (figure) | `context="paper"` / `"science"` → 300, or set `dpi=` |
| `figsize` | modest (~6×4.5) | `context="paper"` → 7.2×5.4 in; `"cns"` → 89 mm, `"cell"` → 85 mm, `"science"` → 121 mm wide |
| `fontsize` / gene labels | **10** / **8**, normal weight | journal contexts → 7 / 6 pt; italic gene symbols |
| `top_n` (comet / volcano) | **8** / **6** | raise if you want more labels |
| `save_path` | — | always ≥**300** dpi on disk; PDF/SVG keep editable TrueType / `<text>` |

```python
scat.pl.set_science_style()                              # AAAS / Science preset (Arial/Helvetica, editable text)
scat.pl.volcano_plot(all_results)                        # notebook defaults
scat.pl.volcano_plot(all_results, context="cns")         # Nature single column (89 mm, 7 pt)
scat.pl.volcano_plot(all_results, context="cell")        # Cell Press single column (85 mm)
scat.pl.volcano_plot(all_results, context="science")     # Science two columns (121 mm)
scat.pl.volcano_plot(all_results, context="paper")       # full-width paper panel (dpi=300)
scat.pl.volcano_plot(all_results, save_path="fig.pdf")   # vector PDF, editable TrueType text
fig, ax = scat.pl.volcano_plot(all_results, show=False)
scat.pl.savefig(fig, "fig.pdf")  # same contract if you save the Figure yourself
```

Journal contexts draw at final printed size, so place the PDF at 100 % scale. An
explicit `figsize` always wins, and widths come from `journal_figsize`:

```python
size = scat.pl.journal_figsize("nature", "double", height_mm=80)
scat.pl.volcano_plot(all_results, context="cns", figsize=size, title=None,
                     save_path="fig1a.pdf")
```

Plotters with wide defaults (enrichment maps, Sankey, two-panel diagnostics) pick
the nearest real column width themselves. All `scat.pl.*` figures default to the
Arial-first sans-serif stack (`Arial` → `Helvetica` → `Liberation Sans` → `Nimbus Sans`,
pinned onto text artists so saved files do not fall back to DejaVu Sans, without
mutating global `rcParams`). Install Arial or Helvetica (or Liberation Sans,
which has identical metrics) on the machine that renders the figures.

Default volcano **`style` remains `"auto"`**, coloring by the nascent excess
residual (`color_by="unspliced_excess_residual"`, legacy `velocity_residual`
also accepted) when present; pass `color_by="active_score"` for the legacy
composite coloring. For a classic two-sided teal/orange look use `style="ggvolcano"`.
Dense tables without `s=` log a warning suggesting fixed small points.

## Plotting style

Publication-ready **Science / AAAS** defaults (crisp 0.6 pt black spines, short
outward ticks, regular-weight labels and titles, common English sans-serif font
stack `Arial` → `Helvetica` → `Liberation Sans` / `Nimbus Sans` with matching
sans-serif `mathtext`, and editable TrueType PDF / `<text>` SVG export). Spines
are **flush** with the data box by default — no floating gap at the lower-left.
Optional floating axes remain available via `setup_ax(..., outward=4)`.

```python
import scatrans as scat
scat.pl.set_figure_params(dpi=150, palette_name="science")  # Scanpy/OmicVerse-style entry point
scat.pl.set_science_style()                # Science / AAAS preset (7–8.5 pt, AAAS palette)
scat.pl.set_nature_style()                 # Nature single-column preset (6–8 pt, NPG palette)
scat.pl.set_style(palette_name="science")  # customizable base style
scat.pl.reset_style()                      # restore Matplotlib default rcParams
# or (to limit scope without mutating global rcParams):
with scat.pl.style_context(palette_name="science", linewidth=0.6):
    scat.pl.comet_plot(...)         # inside block or pass use_style=True
# Default for pl.* functions is use_style=False (prevents surprising rcParams changes in notebooks).

# Optional: floating L-axes (outward offset in points)
fig, ax = scat.pl.comet_plot(all_results, show=False)
scat.pl.setup_ax(ax, outward=4)     # only if you want the gap
```

Helpers: `palette` / `list_palettes`, `get_cmap` (`scat_ScienceBlue`,
`scat_ScienceRed`, `scat_BuRd`, `scat_YlGnBu`, `scat_YlOrRd`), `check_colornorm`
(Scanpy/decoupler-style numeric or percentile `"p2"`/`"p98"` + `vcenter`
normalization), `setup_ax`, `add_panel_label`. Qualitative sets include
`science`, `nature`, `cell`, `okabe_ito`, `tol_bright`, `tol_muted`,
high-capacity single-cell sets `scanpy_20` (`vega_20_scanpy`), `scanpy_28`
(`zeileis_28`), and `omicverse_28`, plus domain sets `volcano` / `mechanism`.
Major continuous plotters accept `vmin=`, `vmax=`, `vcenter=`, and
`kw_scatter=` / `kw_bar=` passthroughs (decoupler convention). Continuous
defaults use `scat_ScienceBlue` / `scat_ScienceRed`
(high-contrast sequential maps for unipolar metrics such as $-\log_{10}(\mathrm{adj.}\ P)$
and positive `active_score`) and `scat_BuRd` / `scat_BuGyRd` (diverging maps
centered at zero via symmetric `TwoSlopeNorm`; `scat_BuGyRd` uses a light-gray
midpoint so near-zero scatter points stay visible on white).
The visualization tutorial shows every set as a strip and wires `cmap=` /
`fills=` / `set_color=` into the plotters:
{doc}`../tutorials/t_synthetic_visualization`.

`pl.MECHANISM_CLASS_COLORS` is a fixed colorblind-safe Okabe-Ito / Tol `{label: hex}`
mapping (same hexes as the `"mechanism"` qualitative palette) for
`mechanism_class` values (`transcription-driven` vermilion `#D55E00`,
`stabilization-driven` blue `#0072B2`, `ambiguous` neutral gray `#AEB4BC`,
`unclassified_down` wine `#882255`, `unknown` pale gray `#DCE0E5`).
`group_stat_plot` and `composition_barplot` apply it automatically whenever the
grouping/hue column holds those labels, so the same label gets the same color
across figures regardless of which subset is present or its order in the data.

All `scat.pl.*` functions support `ax=` / `axes=` (for embedding in
multi-panel figures), `save_path=`, `show=`, `use_style=`, `figsize=`, and
(on major plotters) `context=` for consistency. Most return `(fig, ax)`
(or `(fig, axes_list)` for grids like phase portraits). When embedding
`enrich_dotplot(..., ax=...)`, the size legend is drawn **inside** the axes
so multipanel layouts do not clip an exterior legend.

## Main plotting functions

- `scat.pl.comet_plot(results_df, top_n=8, point_scale=1.0, min_size=8, max_size=90, s=None, ...)`
  log fold change versus bias-corrected unspliced excess residual
  (`unspliced_excess_residual`), sized and colored by score magnitude
  (automatically uses sequential `scat_ScienceRed` for non-negative scores and
  zero-centered `scat_BuRd` when negative scores are present).
  - `s=12` (or 4–15): fixed point size.
  - `point_scale=0.5` + `min_size=4`: smaller points under quantile-rescaled variable sizing.

- `scat.pl.volcano_plot(results_df, top_n=6, label_genes=None, style="auto", ...)`
  2D volcano (logFC vs. -log10(p_adj)).
  - **`style="auto"`** (default): scATrans legacy — colors by the nascent excess residual (`color_by="unspliced_excess_residual"`) when present; otherwise up/down/ns.
  - **`style="ggvolcano"`**: [ggVolcano](https://github.com/BioSenior/ggVolcano) classic — teal Down / gray Normal / orange Up, `theme_bw` grid, dashed cutoffs, FDR-ranked labels, in-axes legend (`legend_position="UL"`).
  - **`style="gradual"`**: ggVolcano `gradual_volcano` — gradient color and point size by `-log10(FDR)`.
  - `label_genes=[...]` merges with `top_n` auto-labels; `label_by="p_adj"` (default for ggvolcano).
  - `s=` / `point_scale` / `min_size` / `max_size` for size; `color_by=` + `cmap=` (auto) or `fills=` / `colors=` (ggvolcano).

- `scat.pl.bias_diagnostic_plot(results_df, point_size=10, ...)`
  Before/after view of the effect of length+intron bias correction on the
  unspliced excess, annotated with Spearman $\rho$ and $P$ values and linear
  trendlines on both panels. `point_size` controls the gene cloud density.

- `scat.pl.de_summary_barplot(summary, mode="stacked", ...)` — bar chart of
  up/down-regulated gene counts across groups, e.g. the `.summary` table from
  `scat.compare_de_across_groups` (see {doc}`workflow`). `mode` is
  `"stacked"` (default; up+down stacked, matching the classic "total changed
  genes" summary bar), `"diverging"` (two-sided tornado bar, down below
  zero), `"grouped"` (side-by-side), or `"up"` / `"down"` for a single
  direction. `sort_by="total"` / `"up"` / `"down"` reorders groups;
  `show_values=True` (default) annotates bar/segment counts.

- `scat.pl.group_stat_plot(data, value_col, groupby, kind="violin", ...)` —
  compare a continuous column (e.g. `active_score`,
  `unspliced_excess_residual`, `mechanism_confidence`) across groups as a
  violin / box / bar / strip plot with pairwise significance brackets
  (Mann-Whitney U by default, `test="ttest"` for Welch's t-test; multiple
  comparisons get BH-FDR correction via `multiple_testing="fdr_bh"`).
  `comparisons=[(g1, g2), ...]` picks which pairs to annotate;
  `return_stats=True` also returns a DataFrame with the exact
  statistic/p-value/p_adj per comparison. When `groupby` values are scATrans
  `mechanism_class` labels, colors default automatically to
  `pl.MECHANISM_CLASS_COLORS` (same fixed transcription/stabilization/
  ambiguous hexes used everywhere else in the package).

  ```python
  scat.pl.group_stat_plot(
      result.gene_table, value_col="unspliced_excess_residual",
      groupby="mechanism_class", kind="violin",
      comparisons=[("transcription-driven", "stabilization-driven")],
  )
  ```

- `scat.pl.composition_barplot(data, groupby, hue, normalize=True, ...)` —
  100%-stacked (or raw-count) composition bar: the share of each `hue`
  category within every `groupby` level. The flagship use is a
  `mechanism_class` breakdown across cell types or programs (also
  auto-colored via `pl.MECHANISM_CLASS_COLORS` when applicable);
  `return_table=True` returns the plotted group x hue matrix.

- `scat.pl.volcano_3d(results_df, point_scale=..., min_size=2, s=None, ...)`
  3D version of the volcano. Same size controls (`s` for fixed size).

- `scat.pl.enrich_dotplot(enrich_df, ...)` works well with GSEA results too
  (auto defaults to `x="NES"`, diverging cmap for `color_by="NES"`).

- `scat.pl.gseaplot(ranked_genes, gsea_result, term=...)` — classic GSEA
  running-sum plot (uses precomputed curves from `run_gsea` when available).

- `scat.pl.enrich_dotplot(enrich_df, top_n=15, show_terms=None, x="GeneRatio", size_by="Count", color_by="Adjusted P-value", ...)`
  Enrichment dot plot (clusterProfiler style).
  - `x`: x-axis variable — "GeneRatio" (default for ORA), "FoldEnrichment", **"Count"**, "-log10(p.adj)", or "NES" (for GSEA).
  - `size_by` (dot size, default "Count"), `color_by` (default adjusted p-value; "NES" for GSEA uses diverging colormap).
  - `show_terms` accepts int (top N), "auto" (p.adjust <0.05 + Count>=2 smart selection), or list of term strings/Descriptions (exact or partial match, order preserved) — directly analogous to `dotplot(..., showCategory=...)`.
  - Also available as `enrich_barplot`.

- `scat.pl.compare_dotplot(enrich_df, top_n=5, cluster_col=None, size_by="GeneRatio", color_by="p.adjust", ...)`
  Multi-group comparison grid in the style of clusterProfiler
  `dotplot(compareCluster(...))`: **groups as columns** (x-axis), **terms as
  rows** (y-axis), with dot size/color encoding enrichment strength.
  - Designed for long tables from `scat.compare_enrichment` /
    `scat.concat_compare_results` (any table with a `Cluster` column plus
    `Term`/`Description` and `p.adjust`).
  - `top_n` keeps the top terms **per group** before taking the union across
    groups; `show_terms=` can pin an explicit term list.
  - Use `enrich_dotplot(..., facet_by_cluster=True)` when you prefer separate
    panels rather than a single compare grid.

- `scat.pl.enrich_network_plot(enrich_df, top_n=30, min_similarity=0.2, ...)`
  Enrichment map: a term-similarity network (clusterProfiler `emapplot`
  style) for one enrichment table. Nodes are the `top_n` most significant
  terms; an edge is drawn when two terms' gene sets have Jaccard (or
  `similarity="overlap"`) similarity ≥ `min_similarity`, so redundant/related
  GO terms visually cluster instead of listing flat. Node size defaults to
  `-log10(p.adjust)`, color to `p.adjust`. Layout uses a small built-in
  force-directed algorithm (pure numpy — no `networkx` dependency). The
  gene-list column is auto-detected (`Genes_list` / `Genes` / `leading_edge`
  / `geneID` / ...); pass `gene_col=` to override.

- `scat.pl.enrich_upsetplot(enrich_df, ...)` / `scat.pl.enrich_vennplot(enrich_df, ...)`
  Set-overlap views across clusters/contrasts (significant **terms** by
  `pval_cutoff` / `min_count`). Prefer UpSet for more than three groups.

- `scat.pl.gene_upsetplot(...)` — the **gene-level** UpSet: how genes overlap
  across several DE results or gene lists (companion to the term-level
  `enrich_upsetplot`). Pure matplotlib, no external `upsetplot` dependency.
  Accepts **scATrans DE tables** and **external** exports (DESeq2 / Seurat /
  limma / CSV); column aliases are auto-mapped via `normalize_external_de`.
  Works for 2, 3, or N conditions. Workflow:

  ```python
  # 1) tidy multiple DE results into a gene x set membership matrix
  #    (scATrans logFC/p_adj OR external log2FoldChange/padj/avg_log2FC — both OK)
  mem = scat.pl.build_gene_membership(
      {"wilcoxon": de_wilcox, "ttest": de_ttest, "pseudobulk": de_pb},
      direction="separate",          # each DE -> name::up and name::down
      pval_cutoff=0.05, logfc_cutoff=0.5,
  )
  # 2) draw it (common-up and common-down show up as their own columns)
  scat.pl.gene_upsetplot(membership=mem, save_path="gene_upset.png")
  # 3) per-condition lists + common_up / common_down (any number of conditions)
  gene_sets = scat.pl.collect_gene_sets(mem)
  up, down = gene_sets["common_up"], gene_sets["common_down"]
  enr = scat.run_enrichment(up, adata=adata)
  ```

  `build_gene_membership` also accepts ready-made `{name: [gene, ...]}` lists
  (no thresholds applied). Pass `gene_col` / `logfc_col` / `padj_col` when
  auto-detect fails; `already_filtered=True` for pre-thresholded DEG tables
  without p-values. `common_genes(..., min_sets=2)` relaxes the strict
  intersection to a "recovered by at least *k* sets" signature, and `sets=[...]`
  intersects an explicit subset of columns. Every visual element is recolorable
  (`set_color`, `intersection_color`, `dot_color`, `inactive_color`,
  `line_color`); pass a per-column list to `intersection_color` / `dot_color` to
  highlight specific intersections.

- `scat.pl.active_score_rankplot(results_df, top_n=15, context=None, ...)` —
  horizontal bar plot of the top-ranked genes (gradient fill by magnitude).
  Default `top_n` is 15 under notebook display defaults.

- `scat.pl.active_genes_heatmap(adata, genes, groupby=..., gene_annotation=None, ...)` —
  convenience wrapper around `scanpy.pl.heatmap` for selected genes.
  `gene_annotation` (a `str` naming an `adata.var` column, or a `{gene:
  category}` mapping/Series — e.g. built from `result.gene_table`'s
  `mechanism_class`) reorders genes into contiguous category blocks and adds
  a labeled bracket above the heatmap (lightweight version of SCP's
  `FeatureHeatmap` gene grouping — uses scanpy's own public
  `var_group_positions`/`var_group_labels`, no bundled TF/pathway database,
  no custom heatmap engine). `annotation_order=[...]` controls the
  left-to-right category order.

- `scat.pl.velocity_phase_portraits(adata, genes, groupby=..., ...)` — quick
  unspliced vs. spliced phase portraits for selected genes (useful for
  inspecting nascent excess).

- `scat.pl.gamma_shrinkage_plot(results_df, ...)` — empirical-Bayes gamma
  shrinkage weight vs expression depth. Requires a
  `gamma_shrinkage_weight` column (`gamma_method="empirical_bayes"`). Recolor
  with `cmap=` (when `effective_gamma` is present) or `color=` (single-color
  fallback).

- `scat.pl.set_style()`, `scat.pl.set_science_style()`, `scat.pl.set_nature_style()`,
  and `scat.pl.style_context()` — publication figure styles (common English
  sans-serif fonts `Arial`/`Helvetica`, matching sans-serif `mathtext`, crisp
  black spines/ticks, editable TrueType PDF & `<text>` SVG export).

- `scat.pl.compare_enrichment_map(comparison, node_style="split", terms=None, ...)` —
  multi-condition / temporal GSEA or ORA pathway similarity network with
  equal-angle sectors (symmetric `NES` for GSEA; sequential $-\log_{10}(\mathrm{FDR})$
  for ORA; custom `cmap=` supported), shared-topology `node_style="facet"`,
  neutral GO/KEGG database borders, community module hulls, and a bottom-right
  sector key. Pass `terms=[...]` to display only hand-picked pathways.
  See {doc}`temporal_enrichment`.

- `scat.pl.enrich_sankey_plot(comparison, mode="pathway", direction="up", terms=None, ...)` —
  identity-preserving alluvial/Sankey plot for GSEA or ORA pathway enrichment
  trajectories across two or more timepoints. Use `mode="pathway"` with
  `direction="up"` / `"down"` / `"changed"` or explicit `terms=[...]` to trace
  individual named GO/KEGG pathways, or `mode="status"` for count/percentage
  cohort summaries. See {doc}`temporal_enrichment`.

- `scat.pl.compare_lollipop_plot(comparison, style="auto", terms=None, ...)` —
  quantitative pathway shift plot across timepoints: defaults to a directional
  **dumbbell plot** (`style="dumbbell"`) for 2 timepoints and **dodged lollipops**
  (`style="dodged"`) for 3+ timepoints (also supports `style="delta"` and
  `conditions=(t1, t2)` slicing), with filled vs hollow significance markers and
  optional right-side `Δ` annotations. See {doc}`temporal_enrichment`.

- `scat.pl.compare_enrichment_scatter(comparison, conditions=None, terms=None, ...)` —
  2D quadrant pathway comparison (`T1` vs `T2`) colored by temporal pattern,
  `delta`, or `database`, with diagonal `y = x`, quadrant counts, Spearman
  correlation, and highlighted `terms=[...]`. See {doc}`temporal_enrichment`.

- `scat.pl.temporal_enrichment_heatmap(comparison, group_by="auto", terms=None, ...)` —
  temporal enrichment matrix heatmap for 2 or 3+ timepoints, grouped by dynamic
  pattern (with side color strip and dividers), module, or database, with
  significance stars (`*`/`**`/`***`), optional cell values, and explicit
  missing-cell (`×`) rendering. See {doc}`temporal_enrichment`.

- `scat.pl.compare_module_plot(comparison, style="auto", min_module_size=2, ...)` —
  module-level temporal enrichment comparison that summarizes hundreds or
  thousands of redundant GO/KEGG pathways into functional modules: renders a
  paired `T1 -> T2` dumbbell-bubble plot (with within-module IQR whiskers, `% sig`
  bubble sizing, and aligned right-hand term-pattern breakdown bar) for 2
  timepoints and a Module × Timepoint bubble matrix for 3+ timepoints. See
  {doc}`temporal_enrichment`.

- `scat.pl.compare_module_scatter(comparison, color_by="pattern", ...)` —
  2D module-level shift scatter (`T1` vs `T2`) with adaptive data-range zoom,
  within-module IQR crosshairs, and deterministic two-sided arrowed callout
  labels. See {doc}`temporal_enrichment`.

- `scat.pl.savefig(fig, path)` — save a matplotlib Figure with the same
  vector-text contract as `save_path=` (TrueType in PDF/PS; SVG as `<text>`).
  During PDF/SVG/EPS/PS export, any `path_effects` on text artists are
  temporarily suspended so gene and pathway labels are never flattened into
  uneditable glyph outlines. Prefer this over `fig.savefig(...)` when
  assembling panels yourself.

- `scat.pl.figure_export_context(directory=...)` /
  `scat.pl.save_all_figures(figures, directory=...)` — batch figure export
  helpers for multipanel manuscript figure packs (default `fmt="pdf"`
  keeps editable text).

Label placement is built in and deterministic; `label_repel=False` turns it off
(`label_repel=True` by default). With it off, labels stay at their data coordinates.
`comet_plot(..., positive_logfc_only=True)` (default) restricts the classic
active-driver view to upregulated genes; set `False` for the full logFC
range.
## Multi-comparison DE

See {doc}`compare_volcano` for `pl.compare_volcano_plot`: comparisons on x,
log₂ fold change on y, reproducible jitter, directional labels, and PDF/SVG export.
The {doc}`../tutorials/t_gse248765_temporal_comparison` tutorial combines this
with the split enrichment map and Sankey plot on public data.
