# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

## [0.12.1] - 2026-12-26

### Fixed (statistics & scientific methodology)

- **Log-scale U/S contrast & layer-specific normalization** (`_velocity.py`, `active.py`, `mechanism.py`, `partition.py`, `_permutation.py`):
  - Replaced the abundance-dependent linear residual with a scale-free log-scale U/S contrast (`delta_u`, `delta_s`, `log_us_ratio = dU - dS`, `mechanism_contrast = dU - 0.5*dS`, `transcription_fraction = dU/dS`) using Haldane–Anscombe `0.5` count stabilization.
  - Added independent layer-specific normalization (`layer_size_factors=True` by default) to remove between-group and inter-sample unspliced-fraction shifts.
  - Fixed the `transcription-driven` zero point (`dU - 0.5*dS` instead of `dU - dS`), recovering steady-state transcriptional upregulation and extending the same framework symmetrically to downregulated genes (`transcription-driven` / `destabilization-driven`).
  - `transcription_support` is now in log2 effect-size units (invariant to gene abundance and cell count), and `mechanism_confidence` is BH-FDR calibrated (`(1 - fdr) * reliability`).
- **EB & raw zero-count explosion fix & pseudobulk defaults** (`_velocity.py`, `active.py`, `pipeline.py`, `partition.py`):
  - Applied count-scale ratio-matched half-count offset (`0.5 * ratio0 / 0.5`) in `empirical_bayes` (and `raw`) gamma estimation and restricted EB prior estimation to `U > 0 & S > 0` genes, eliminating `S_r == 0` gamma explosions.
  - Switched pseudobulk default `gamma_method` to `"empirical_bayes"`, added Smyth (2004) limma-style moderated $t$-tests (`_limma_squeeze_var`) with Student-$t$ critical values, and added paired-donor within-donor differencing (`paired_replicates=True`).
  - Changed pseudobulk DE default `pb_use_total_for_x` to `False` (mature `spliced` layer only, avoiding `S + U` logFC dilution for stabilization-driven genes).
  - Enforced separate minimum count thresholds for both `U` (`min_unspliced_counts=10`) and `S` (`min_spliced_counts=20`); failing genes are marked `valid_expr=False` / `unknown`.
- **Program-level inference & permutation calibration** (`mechanism.py`, `calibration.py`):
  - Added $O(nm)$ CAMERA inter-gene correlation and variance inflation factor (`inter_gene_cor`, `vif`) to `program_mechanism` and `program_mechanism_induction_matched`, plus OLS-vs-nearest discordance warnings (`methods_concordant`).
  - Added `program_mechanism_sample_level` (per-sample program scores) and `program_mechanism_bootstrap` (within-condition bootstrap CIs and p-values valid under DE).
  - Fixed `program_mechanism_permutation_calibrated` when sample names repeat across conditions (`rep1/rep2/rep3`) under `paired_replicates=False` by pinning composite `condition::sample` IDs.
- **QC, kb-python, advanced smoothing, stratification, count splitting & bundled gene lengths** (`qc.py`, `active.py`, `partition.py`, `nascent.py`, `data/*.parquet`):
  - `regime_diagnosis` now restricts to contrast cells only, flags between-group and inter-sample unspliced-fraction imbalance, and incorporates per-gene count-depth reliability (`count_reliability`).
  - Auto-detected kb-python layers now use `mature + ambiguous` as `spliced` (`kb_include_ambiguous=True`).
  - `mode="advanced"` kNN moments smoothing now runs within each condition separately.
  - Added `stratify_by` (inverse-variance stratified contrasts for cell-composition control), `count_split=True` (independent binomial splitting for DE vs mechanism), and `post_stimulation_hours` (ODE pulse-attenuation identifiability diagnostics).
  - Fixed `de_reproducible` in `nascent_activity_score` to compare each fold against held-out cells.
  - Regenerated bundled gene feature parquet tables (`human_GRCh38_2024A`, `mouse_2020A`, `Mus_musculus.GRCm39.115`) with proper exon-interval union lengths.

## [0.12.0] - 2026-12-23

### Fixed (statistics; some results will change)

- `annotate_mechanism_class` and program tables: the robust center and scale use expressed genes only. Residuals of genes failing the expression filter are near zero, so support scores and labels depended on how many such genes the matrix carried. Those genes are now labelled `unknown`.
- Uncertainty gate: the residual must be significant in the direction of the label. A significantly negative residual could confirm `transcription-driven`.
- GSEA tables: a permutation FDR of 0 gave `neg_log10_padj` = 300; it is now capped at `-log10(1/nperm)`, also in the plots. `TermSize` counts the members present in the ranking, not the whole gene set.
- Permutation tests: with `auto_adjust_n_perm=False` and few samples, repeated shuffles gave P values below the exact test's minimum (3 vs 3: 0.05).
- ORA and `compare_enrichment`: ties in adjusted P are ordered by raw P; the order, and hence `top_n`, was arbitrary.
- PyDESeq2: `groupby` columns containing spaces or symbols no longer raise `FormulaSyntaxError`.
- `paired_replicates=True` with pseudobulk was ignored silently; it now warns that samples are treated as unpaired.
- MixedLM DE (`_run_mixedlm_de`): silenced repetitive per-gene `statsmodels` singular random-effects covariance `UserWarning` floods (failed-fit counts remain tracked in metadata).

### Fixed

- `pl.volcano_plot`: genes whose residual (or `color_by`) is missing were drawn fully transparent; they are now gray with a legend count. Strongly negative residuals are no longer drawn underneath weaker points.
- `pl.enrich_upsetplot` / `pl.enrich_vennplot`: the default `max_terms` cap (40 / 200) silently shrank the displayed set and intersection sizes. The default is now `None`; an explicit cap logs a warning.
- `pl.enrich_dotplot`: different terms sharing their first 50 characters were merged into one row.
- Styling applied through `use_style=True` was lost when the returned figure was saved later (text fell back to DejaVu Sans). Fonts are now stored on the figure.
- Gene and term labels were placed before the colorbar and title changed the axes size, so they overlapped in the saved file.
- `pl.gseaplot`: a permutation P of 0 is reported as `P < 1/nperm`, not `P = 0`.
- `pl.volcano_3d`: non-negative scores use a sequential map instead of a diverging map centered mid-range.

### Added

- `pl.journal_figsize()` for Nature, Cell Press and Science column widths; `context="cell"` (85 mm).
- `context=` for `volcano_3d`, `gamma_shrinkage_plot`, `velocity_phase_portraits`, `active_genes_heatmap`, `gseaplot`, `enrich_upsetplot`, `gene_upsetplot` and `enrich_vennplot`.
- `scat_BuGyRd`: diverging map with a gray midpoint, so near-zero points stay visible on white.

### Changed

- Journal contexts (`"cns"`, `"cell"`, `"science"`) now draw at final printed size for every plotter: real column widths kept exactly on export, 7 pt text, 0.5 pt axes, Arial/Helvetica stack. `"cns"` was 3.5 x 3.0 in with 8 pt text; `"science"` is now 121 mm wide. `"cell"` used to be an alias of `"cns"`.
- Labels are placed by a deterministic, layout-aware algorithm instead of adjustText; dropped the unused `adjustText` runtime dependency.
- `MECHANISM_CLASS_COLORS` and the `"mechanism"` palette now use a colorblind-safe scheme based on Okabe-Ito (`transcription-driven` vermilion, `stabilization-driven` blue, `ambiguous` neutral gray, `unclassified_down` wine, `unknown` pale gray).
- All figures now default to the Arial-first sans-serif font stack (pinned onto artists, without mutating global `rcParams`).
- Automatic diverging color limits are symmetric around the center.
- `volcano_plot` uses one compact point size for more than 400 genes and for Up/Down/NS coloring, unless `s`, `point_scale`, `min_size` or `max_size` is set.
- Term labels drop the trailing accession and wrap instead of being cut; it stays in the returned tables.

## [0.11.8] - 2026-12-23

### Added

- **Bundled GO DAG & Consensus LCA module naming** (`src/scatrans/enrich/_go_dag.py`, `src/scatrans/data/go_dag.tsv.gz`):
  - Added a compact (~630 KB, CC BY 4.0) Gene Ontology DAG table (38,092 active terms + alt-ID redirects) and `module_label_by="lca"` in `EnrichmentComparison.with_network` to summarize multi-term GO modules with their deepest high-coverage common ancestor (Consensus / Majority LCA), excluding overly generic top-level GO terms and gracefully falling back to stem-deduplicated keywords for KEGG-only modules.
- **Redesigned module-balanced enrichment map & tunable controls** (`pl.compare_enrichment_map`):
  - Rebuilt `level="module"` as a **module-balanced pathway network** that preserves every functional module (including smaller modules) while sublinearly scaling displayed terms per module between `min_terms_per_module` (default `3`) and `max_terms_per_module` (default `10`), ranked by combined `|NES|` and `-log10(FDR)`.
  - Added native `top_n` support directly on `compare_enrichment_map` for both raw results and already-prepared `EnrichmentComparison` objects.
  - Added `sector_size` modes `"equal"`, `"proportional"`, `"nes"`, `"fdr"`, and `"genes"` (enriched leading-edge gene count); when `mask_nonsignificant=True`, single-condition significant pathways occupy 100% of the circle.
  - Added `color_by="condition"` with `condition_colors` (solid, high-contrast per-condition hues without a redundant continuous colorbar; now the default for `level="module"` and proportional sectors when `color_by=None`).
  - Added `label_mode="module"` (boxed callouts with leader lines for ≥3-term modules; plain unboxed GO term names for 2-term pairs and singletons), `show_module_id=False` (default across module plots to avoid non-standard `M1:`/`M3:` prefixes), and tunable `module_spacing`, `node_spacing`, `node_border_width`.

### Changed

- **Community-aware & similarity-driven network layout** (`EnrichmentComparison.with_network`):
  - Softened cross-module bridge weights during spring layout so modules inside large connected components separate cleanly, and replaced the uniform grid packing of disconnected components with Classical MDS driven by continuous inter-component gene/pathway similarity.
- **Cleaner map aesthetics** (`pl.compare_enrichment_map`):
  - Omitted redundant background ellipses around single-node isolates, enlarged nodes with thinner outer borders, added pixel-space label deconfliction (`_deconflict_module_labels`), and made the condition sector key more compact.
  - Updated `docs/user_guide/temporal_enrichment.md` and re-executed `docs/tutorials/t_gse248765_temporal_comparison.ipynb`.

## [0.11.7] - 2026-12-21

### Fixed

- **Cell-level reference gamma & uncertainty-gated mechanism labels**:
  - `active_score` now defaults to `gamma_method="empirical_bayes"` on the cell-level
    path (while keeping `gamma_method="heuristic_shrink"` for pseudobulk), preventing
    additive `prior_weight=5` from compressing per-cell reference $\gamma$ toward a
    global constant and turning intrinsic U/S ratios into false mechanism calls.
  - Exposed `gamma_method` on `partition_de_by_mechanism` and `active_score_simple`
    (recorded in `result.meta["gamma_method"]`).
  - Added sparse-safe delta-method standard error estimation (`unspliced_excess_se`)
    and `uncertainty_z_threshold` (default `1.96`) in `annotate_mechanism_class` /
    `partition_de_by_mechanism` so genes whose residual is within sampling noise
    (or whose SE is `NaN`) stay `ambiguous` rather than receiving hard labels from
    relative MAD scaling alone, with unit-matched gating when
    `unspliced_excess_residual_abnorm` is used and proportional confidence discounting
    (`min(1, |z| / threshold)`; `0.0` when SE is `NaN`).
- **Sample-level & paired-donor permutation calibration & `block_col` validation**:
  - `program_mechanism_permutation_calibrated` now accepts `sample_col`,
    `paired_replicates` (default `False`, matching MixedLM), and `permute_unit`
    (`"auto"`, `"sample"`, `"cell"`):
    - Unpaired (`paired_replicates=False`): permutes condition labels at the sample
      level (treating reused sample names across conditions such as `rep1/rep2/rep3`
      as independent `(condition, sample)` units instead of guessing pairing).
    - Paired (`paired_replicates=True`): flips `target_group` ↔ `reference_group`
      labels per donor as a whole (`2^K` sign-flips), preserving donor-by-condition
      sample variance.
    - Cell-level fallback (when `sample_col` is omitted or `permute_unit="cell"`):
      emits a clear warning.
    - Warns on small permutation spaces (e.g., 3 vs 3 samples = 20 combinations) and
      skips redundant internal DE recomputation when a frozen `de=` DataFrame is
      supplied (setting `active_score` to `NaN` instead of a partial 1-leg score;
      `pl.comet_plot` automatically falls back to `transcription_support` /
      `unspliced_excess_residual` when `active_score` is all `NaN`).
  - Passing a `block_col` nested within `groupby` now raises `ValueError` instead of
    silently returning `p=1, null_sd=0`.
- **Pseudoreplication warning & ORA default universe**:
  - `partition_de_by_mechanism` now sets `meta["pseudoreplication_warning"] = True`
    whenever DE actually runs cell-level (including `<3` samples per group or a
    misspelled `sample_col`).
  - Without `store_raw_counts`, `partition_de_by_mechanism(..., run_go_enrichment=True)`
    now defaults `universe` to measured genes (`adata.var_names`) rather than all GO
    genes.
- **Strict enrichment kwargs, group labels, and sparse memory**:
  - `run_enrichment` now raises `TypeError` on unexpected keyword arguments.
  - `_normalize_group_label` now preserves literal `"None"` as a valid group label and
    keeps zero-padded IDs (`"01"`) distinct from `"1"`.
  - DE preprocessing helpers (`_x_looks_log_normalized`, `_reconcile_log1p_marker`,
    `_restore_log_from_scaled_x`, `_apply_de_preprocess`) no longer densify sparse
    matrices.
- **Documentation sync**:
  - Corrected `docs/method.md` and `_permutation.py` to reflect sample-level
    pseudobulk permutation and updated `0.10.x` references to `0.11.x`.

## [0.11.6] - 2026-12-19

### Added

- **Functional module grouping & summarization** in `EnrichmentComparison`:
  - `with_network()` now supports EnrichmentMap `similarity="combined"`
    (`0.5 * Jaccard + 0.5 * Overlap`), DAVID `similarity="kappa"`, and
    `similarity="hybrid"` (gene overlap fused with pure-NumPy TF-IDF term-name
    cosine similarity via `text_weight=0.3`), pure-NumPy Markov Clustering
    (`cluster_method="mcl"`, `inflation=2.0`), and automatic biological keyword
    module labels (`module_label_by="keywords"`).
  - `EnrichmentComparison.summarize_modules()` aggregates hundreds or thousands
    of GO/KEGG pathways into per-module temporal scores, within-module IQR
    spread, significant-term fractions, pattern breakdowns, unique gene counts,
    and inter-module gene-overlap edges.
  - `EnrichmentComparison.merge_modules()` merges selected fine-grained modules
    into custom higher-level biological themes while preserving full
    compatibility with all module-level and drill-down plotters.
- **Module-level temporal comparison plots**:
  - `pl.compare_module_plot`: paired 2-timepoint dumbbell-bubble plot (with
    within-module IQR whiskers, `% sig` bubble area, and aligned right-hand
    term-pattern breakdown bar), automatically switching to a Module × Timepoint
    bubble matrix for 3+ timepoints.
  - `pl.compare_module_scatter`: 2D module shift scatter (`T1` vs `T2`) with
    adaptive data-range zoom, IQR crosshairs, and deterministic two-sided
    arrowed callout labels.
  - `pl.compare_enrichment_map(..., level="module")`: collapsed super-node
    split-semicircle module network with automatic high-contrast sequential
    scaling when all modules share the same sign.
  - One-line module drill-down (`module="M1"` or list) across
    `pl.compare_lollipop_plot`, `pl.compare_enrichment_scatter`, and
    `pl.temporal_enrichment_heatmap`.
- **Publication-grade default palettes & tutorial**:
  - Upgraded temporal comparison defaults to Nature NPG condition colors
    (`#3C5488` / `#E64B35`) and curated `scat_BuRd` / `scat_YlOrRd` /
    `scat_ScienceBlue` colormaps across `pl._temporal_compare`,
    `pl._temporal` (`level="module"`), and `pl._diagnostics.gamma_shrinkage_plot`.
  - Updated `docs/tutorials/t_gse248765_temporal_comparison.ipynb` with
    executed Section 7 (module summarization, dumbbell-bubble, 2D shift scatter,
    collapsed module network, and single-module drill-down) and unified Nature /
    Cell publication styling across all figures, plus updated user-guide and API
    documentation.

### Fixed

- Fixed `pl.temporal_enrichment_heatmap(group_by="module")` reading `"module"`
  instead of `"module_id"` and casting string module IDs (`"M1"`) with `int()`.

## [0.11.5] - 2026-12-13

### Added

- `pl.compare_lollipop_plot`: quantitative temporal pathway comparison plot with
  directional **dumbbell** mode (`style="dumbbell"`, default for 2 timepoints),
  **dodged lollipop** mode (`style="dodged"`, automatic for 3+ timepoints), and
  diverging **delta** mode (`style="delta"`). Supports `conditions=(t1, t2)` pair
  slicing, explicit `terms=[...]` order preservation, filled vs hollow
  significance markers, balanced `-log10(FDR)` / `gene_set_size` dot scaling,
  right-side `Δ` annotations, and both GSEA and ORA inputs.
- `pl.compare_enrichment_scatter`: 2D quadrant pathway scatter plot (`T1` vs `T2`)
  with temporal-pattern / `delta` / `database` coloring, `y = x` diagonal,
  quadrant counts, Spearman `ρ`, white-halo repelled labels, and highlighted
  `terms=[...]`.
- `pl.temporal_enrichment_heatmap`: pattern-, module-, or database-grouped
  temporal enrichment matrix heatmap for 2 or 3+ timepoints with side annotation
  strip, block dividers, significance stars (`*`/`**`/`***`), optional numeric
  values, and explicit missing-cell (`×`) rendering.
- Updated `docs/tutorials/t_gse248765_temporal_comparison.ipynb` (executed
  Section 6 with embedded figures), `docs/user_guide/temporal_enrichment.md`,
  `docs/user_guide/plotting.md`, and `docs/api/index.md`.

## [0.11.4] - 2026-12-11

### Added

- Nominal P-value support (`p_type="nominal"`, matching `tl.filter` conventions)
  across `pl.compare_volcano_plot` (with `pval_col` and `y="signed_log10_pval"`),
  `prepare_comparative_enrichment`, `pl.compare_enrichment_map`
  (`color_by="neg_log10_pval"`), and `pl.enrich_sankey_plot` (`weight_by="pval"`).
  Defaults remain strict `p_type="adj"` without silent fallback; axis, colorbar,
  and footer labels update automatically when `p_type="nominal"` is requested.
- `pl.compare_enrichment_map` and `pl.enrich_sankey_plot` now accept
  `TemporalEnrichmentResult` (`run`) directly and transparently re-prepare from
  `run.enrichment_results` when `p_type`, `fdr_cutoff`, `top_n`, or `terms`
  overrides are supplied.
- `pl.compare_enrichment_map` and `prepare_comparative_enrichment` now support
  both **single-sample / single-condition** inputs (a single DataFrame, a
  1-condition dict, or `condition_order=["D1"]` subsetting a multi-timepoint
  `TemporalEnrichmentResult`, rendered as full 360° circle nodes) and
  **multi-sample / multi-condition** comparisons (split-sector nodes).
- aPEAR-inspired network decluttering controls in
  `EnrichmentComparison.with_network` and `pl.compare_enrichment_map`:
  inter-module edge pruning (`outer_cutoff`), minimum module size filtering
  (`min_cluster_size`), and PageRank / FDR / NES representative pathway naming
  (`module_label_by="pagerank"|"strength"|"fdr"|"nes"`).
- Updated `docs/tutorials/t_gse248765_temporal_comparison.ipynb` with executed
  Section 5 demonstrating nominal P-value mode and row-index curated `terms=`
  selection across both the split-node map and named-pathway Sankey.

## [0.11.3] - 2026-12-10

### Added

- `pl.compare_volcano_plot`: jjVolcano-style multi-comparison DE with signed
  logFC or signed significance, deterministic jitter, directional/manual/hidden
  gene labels (`show_labels`, `top_n`, `label_genes`), up/down counts and
  percentages (`show_counts`, `show_percentages`), missing-statistic auditing,
  and editable vector export.
- Executed GSE248765 public-data tutorial combining grouped DE, GO-BP/KEGG
  split enrichment maps, and pathway status / named-pathway Sankey plots;
  reproducible downloads and figure-generation script in
  `examples/temporal_real_data.py`.
- Comparative enrichment preparation (`prepare_comparative_enrichment`) with
  stable database/term identities, explicit missing states, cross-condition
  top-N (including GO-family caps), explicit hand-picked `terms=` selection,
  automatic signed **GSEA** / unsigned **ORA** (`analysis_type="auto"|"gsea"|"ora"`)
  detection, and intact pathway trajectories.
- `pl.compare_enrichment_map`: equal-angle or proportional sectors
  (`sector_size="equal"|"proportional"`, `NES` for GSEA, $-\log_{10}(\mathrm{FDR})$
  for ORA, custom `cmap` supported), shared split/facet layouts, `terms=`
  filtering, annotated-set Jaccard/overlap networks, optional Leiden/Louvain
  modules, neutral GO/KEGG database borders, smooth circular/elliptical module
  hulls, bottom-right sector orientation key, transparent wrapped labels and
  editable vector export.
- `pl.enrich_sankey_plot`: identity-preserving alluvial/Sankey plots for two or
  more conditions (GSEA and ORA), supporting both `mode="status"`
  (count/percentage cohorts with staggered non-overlapping ribbon labels and
  10 distinct two-timepoint colors) and `mode="pathway"` (individual named
  GO/KEGG pathway ribbons with `terms=`, `direction="up" | "down" | "changed" | "all"`,
  `max_pathways`, and `show_database`).
- `pl.savefig`: temporarily suspends text `path_effects` during PDF/SVG/EPS/PS
  export so every gene and pathway label across all plotters stays real
  editable TrueType / `<text>` rather than vector outlines.
- `run_temporal_enrichment`: composition of existing whole-population
  pseudobulk DE/GSEA, real-sample priority and explicitly exploratory
  time-by-treatment pseudo-replicate fallback. No changes to existing DE APIs.
- `temporal` optional dependencies, synthetic figures, single-cell workflow
  examples, regression tests and the temporal enrichment user guide.

### Fixed

- `pl.velocity_phase_portraits`: legend palette now matches the scatter
  (`nature`) palette so group colors are no longer inverted.
- `pl.volcano_3d`: improved 3D box zoom, colorbar padding, and staggered gene
  labels so axis labels and top genes no longer clip or collide.
- `pl.enrich_network_plot`: span-based axis padding prevents edge nodes from
  being clipped by axes borders.

## [0.11.2] - 2026-12-07

### Added

- **Modular `scatrans.pl` subpackage**: split the monolithic `src/scatrans/pl.py`
  into focused submodules (`_palettes.py`, `_style.py`, `_utils.py`,
  `_volcano.py`, `_enrichment.py`, `_sets.py`, `_stats.py`, `_diagnostics.py`)
  mirroring Scanpy / decoupler / OmicVerse conventions, with full backward
  compatibility and a package-layout guard in `tests/test_package_layout.py`.
- **Scanpy / decoupler / OmicVerse-style plotting helpers**:
  - `scat.pl.set_figure_params(...)` and `scat.pl.reset_style()` for familiar
    global figure configuration and clean rcParams reset.
  - `scat.pl.check_colornorm(vmin, vmax, vcenter, values)` supporting numeric
    bounds, Scanpy-style percentile strings (`"p2"` / `"p98"`), and
    decoupler-style symmetric `TwoSlopeNorm` centering.
  - High-capacity single-cell categorical palettes `scanpy_20`
    (`vega_20_scanpy`), `scanpy_28` (`zeileis_28`), and `omicverse_28`.
- **Plotter controls**: `vmin`/`vmax`/`vcenter` and `kw_scatter`/`kw_bar`
  passthroughs across core continuous plotters; `max_stat`, `max_sign`, and
  `show_counts=True` on `volcano_plot`; `strip_go_id=True` on `enrich_barplot`;
  and `show_n=False` on `group_stat_plot`.

### Changed

- **Publication visual polish across `scat.pl`**:
  - Replaced white rectangular label `bbox` cutouts on `comet_plot`,
    `volcano_plot`, and `enrich_network_plot` with crisp white text-halo
    `patheffects` strokes, and softened dense background clouds while keeping
    dark highlight rings on labeled top genes.
  - `enrich_dotplot` stacks the size legend and colorbar cleanly in a unified
    right-hand column (decoupler / Scanpy `DotPlot` style) instead of leaving a
    large vertical void.
  - `enrich_barplot` aligns GO ID stripping (`strip_go_id=True`) with
    `enrich_dotplot`, uses zero-centered diverging colormaps for signed metrics
    such as GSEA `NES`, respects `axes.titleweight`, and adds subtle vertical
    dotted gridlines.
  - `gseaplot` marks the peak enrichment score rank with a vertical dashed line
    and peak dot (`decoupler.pl.leading_edge` style).
  - `group_stat_plot` upgrades violin interiors to mini-boxplots (whisker +
    rounded IQR bar + white median dot), auto-orders `mechanism_class`
    canonically, and prettifies known scATrans column labels by default.
  - `bias_diagnostic_plot` moves trendline legends above each panel with
    left-aligned panel titles so legends never overlap scatter points.
- Refreshed the visualization gallery notebook
  (`docs/tutorials/t_synthetic_visualization.ipynb`) and plotting/API docs.

### Fixed

- Fixed `volcano_plot` classic categorical fallback legend mapping where `NS`
  and `Down` colors were swapped, and prevented `style="ggvolcano"`
  `legend_position="auto"` from colliding with top labeled genes.

## [0.11.1] - 2026-12-01

### Added

- **`scat.pl.set_science_style()` and `context="science"`**: AAAS / Science
  publication preset (`Arial` / `Helvetica` font stack with metric-exact
  `Liberation Sans` / `Nimbus Sans` Linux fallbacks, matching sans-serif
  `mathtext`, regular-weight axis/title typography, italic gene labels,
  0.6 pt black spines, short outward ticks, and editable TrueType PDF /
  `<text>` SVG export).
- **High-contrast sequential colormaps**: `scat_ScienceBlue` and
  `scat_ScienceRed`, plus raised low-end luminance floors on `scat_YlGnBu` and
  `scat_YlOrRd` so low values remain clearly visible on white paper.
- **`bias_diagnostic_plot` statistical annotations**: Spearman $\rho$ and $P$
  values plus linear trendlines on both Before and After panels.

### Changed

- **Publication-grade colormap and layout upgrades across `scat.pl`**:
  - `compare_dotplot` and unipolar `comet_plot` / `volcano_plot` use sequential
    colormaps instead of white-centered diverging maps; signed/bipolar
    quantities center diverging colormaps at zero via `TwoSlopeNorm(vcenter=0)`.
  - `comet_plot` and `volcano_plot` draw points sorted ascending by signal so
    top active/significant genes are never occluded by background points.
  - `enrich_dotplot` and `compare_dotplot` separate colorbar (bottom-right) and
    size legend (top-right) to prevent vertical overlap.
  - `enrich_upsetplot` and `gene_upsetplot` share axes (`sharex`/`sharey`)
    across bar and matrix panels and add alternating row shading.
  - `gseaplot` adds a rasterized 1D color strip, zero-cross rank marker,
    aligned y-labels, and switches to fast `fill_between` for genome-wide
    rankings (`>500` genes).
  - `group_stat_plot` adds inner IQR bars to violins, draws overlaid points on
    top (`zorder=3`), sorts significance brackets by span, and adapts x-tick
    rotation to label length.
  - `de_summary_barplot` uses WCAG luminance contrast (`mpl.colors.to_rgb`) for
    stacked bar labels and anchors non-diverging bars at `y=0`.

### Fixed

- **`set_style()` / `style_context()`**: fixed `sns.set_style("white")`
  clobbering outward ticks, black spines, and font stack; `style_context()`
  now uses `mpl.rc_context()` and restores the seaborn palette.
- **Plotting edge cases**: fixed `enrich_vennplot` caption y-coordinate
  (`-1.35` → `-0.06`), `volcano_plot(style="ggvolcano")` `DL`/`DR` legend
  anchoring and `Normal` draw order, `comet_plot`/`volcano_plot`/`volcano_3d`
  `return_data=True` on empty inputs, `velocity_phase_portraits` outside legend
  placement and single-string `genes`, `group_stat_plot` `<2`-point / constant
  group crashes and `NaN` propagation in `multipletests`, `gene_upsetplot` RGB
  tuple `dot_color`, `enrich_dotplot` single-string `show_terms`,
  `active_score_rankplot` `label_fontsize` overwrite, and `_safe_neg_log10`
  shape preservation / negative p-value handling.
- **Core analysis & enrichment bugs**:
  - `_utils._pseudobulk_with_layers`: fixed `IndexError` when `sample_col` or
    `groupby` contains missing values.
  - `enrich.run_gsea`: stopped coercing string columns `Tag_percent` and
    `Gene_percent` to `NaN`.
  - `_de`: normalized `obs[groupby]` labels before PyDESeq2 replicate count
    check; filtered non-finite p-values before BH correction in Memento DE.
  - `tl.compare_de_across_groups`: stopped default `padj_cutoff=0.05` from
    overriding `pval_cutoff` when `p_type="nominal"`, and skipped `NaN` groups.
  - `tl.annotate_mechanism_class`: guarded `induction_confound_quantile >= 0.99`
    against division by zero.
  - `qc.unspliced_global` / `qc.regime_diagnosis`: handled `NaN` counts safely
    instead of returning `regime="ok"` with `reliability=NaN`.
  - `tl.add_abundance_normalized_residual` & `tl.add_adaptive_score`: handled
    empty `valid_expr` and single `NaN` without crashing or poisoning the whole
    column; prevented `adaptive_active_score(add_gene_features=True)` from
    mutating caller's `adata.var` in place.
  - `tl.nascent_activity_score`: handled missing values in `sample_col`.
  - `enrich.compare_enrichment`: supported `DataFrame`/`Series` cluster inputs
    via `_expand_gene_list_input`; fixed PathwayDenester reverse-test
    intersection in `enrich.simplify_enrichment`.
  - `pp_bias.add_gene_features`: narrowed `FileNotFoundError` catch and
    supported duplicate `adata.var_names`.
- **Packaging**: excluded `**/.ipynb_checkpoints/*` in `MANIFEST.in` and
  `pyproject.toml` and removed stray checkpoint files from `src/scatrans/`.

## [0.11.0] - 2026-11-11

### Added

- **`scat.pl.colors_from_uns`**: category colors prefer `adata.uns["{groupby}_colors"]`
  and fall back to the active palette. `velocity_phase_portraits` uses it for
  both the scatter and the legend.
- **`de_summary_barplot` column aliases.** `n_up` / `n_down` and `num_up` /
  `num_down` are accepted. A non-empty table that still cannot be interpreted
  raises `ValueError` with the actual column names.
- **Optional Excel extra:** `pip install scatrans[excel]` installs
  `openpyxl>=3.0` for Excel report export.
- **Python 3.13** classifier and CI matrix entry. `requires-python` stays
  `>=3.9`.

### Removed

- **Tracked `PKG-INFO`.** That file is setuptools output and the committed
  copy was still 0.10.16. Builds regenerate it; it is gitignored.

### Changed

- **Raster saves default to an opaque white background.** PDF, SVG, and EPS
  stay transparent unless `transparent=` is set. This stops PNG files from
  looking black in dark viewers.
- **Enrichment plots color p-value columns as `-log10(p)`** (`enrich_dotplot`,
  `compare_dotplot`, `enrich_barplot`, `enrich_network_plot`). The colorbar
  label is `$-\log_{10}$(p.adjust)`. NES and other non-p-value columns are
  unchanged. Faceted `enrich_dotplot` shares one color scale across panels.
- **`active_score_rankplot` puts rank 1 at the top.**
- **`ggvolcano` legend position defaults to `"auto"`** (the emptiest corner,
  or outside the axes when every corner is crowded). `"UL"` / `"UR"` /
  `"DL"` / `"DR"` / `"outside"` still work.
- **`compare_dotplot` rotates x labels** when the real tick text, including
  `name (count)`, would collide.
- **`gseaplot`** default figure DPI is `_DEFAULT_DPI` (150), matching other
  plots. Saved files are still at least 300 DPI. The rank axis uses a short
  integer locator instead of one tick per gene.
- **`composition_barplot` y-axis labels** are `"Percentage (%)"` and
  `"Count"`. Override them with `ylabel=`.
- **`palette()` warns** when it has to cycle because there are more categories
  than colors.
- **Result-table sorting and row/column drops** no longer call
  `DataFrame.sort_values(..., inplace=True)` or `DataFrame.drop(..., inplace=True)`,
  which pandas 3 deprecates. Sorted contents match the previous order. The
  same DataFrame object and its `.attrs` are kept.
- **`scatrans[gene_features]` caps `gtfparse` below 3.1.** gtfparse 3.1
  requires pandas 3, and current AnnData (`0.12.19`, `pandas<3`) cannot
  write the Arrow string indexes that pandas 3 creates.

### Fixed

- **`use_style=True` no longer leaks global `rcParams`** in
  `bias_diagnostic_plot`, `active_score_rankplot`, `active_genes_heatmap`,
  and `velocity_phase_portraits`.
- **`velocity_phase_portraits` missing groups** are drawn in gray and do not
  steal a color from a real category. The legend shows an NA entry when any
  cells are missing.
- **Empty inputs still honor `save_path` / `show`** in `gseaplot`,
  `active_genes_heatmap`, and `velocity_phase_portraits`.
- **`active_genes_heatmap` returns `(Figure, Axes or dict)`** after the same
  save/show path as other plots, including when scanpy's heatmap returns a
  dict.
- **pandas 3 NA labels** in `enrich_barplot` and `enrich_network_plot` fall
  back to the term id instead of raising on a float `nan`.

## [0.10.18] - 2026-09-06

### Fixed

- Permutation tests conservatively count non-finite null statistics as
  exceedances instead of allowing failed calculations to lower p-values.
  Non-finite observed scores/residuals now receive p=1 and FDR=1.
  This supersedes the per-gene NaN behavior introduced in 0.10.17.
- Cross-group DE supports nullable grouping columns without crashing on
  missing cells, and rejects duplicate/string-colliding group names before
  results can silently overwrite one another.
- Require setuptools >=77.0.3 to match the SPDX license metadata used by the
  package; synchronize the Bioconda recipe version and build requirement.
  Its source checksum still needs the published release artifact.

## [0.10.17] - 2026-08-29

### Changed

- **`filter_active_genes` / `run_default_pipeline` default `select_by` is now `"de"`.**
  Gene-list membership is decided by the DE gates (padj < 0.05 and `|log2FC|` > 1
  by default). Pass `select_by="composite"` explicitly for the previous
  proxy-aware selection (`run_default_pipeline(select_by="composite")` remains
  deprecated).
- Named logFC cutoff constants (`PARTITION_LOGFC_CUTOFF=1.0`,
  `COMPARE_LOGFC_CUTOFF=0.25`; heuristic remains
  `HEURISTIC_FILTER_DEFAULTS["logfc_cutoff"]=0.35`) so the three thresholds stay
  distinct on purpose. Numeric defaults are unchanged.

### Fixed

- **`hasattr(series, "cat")` is always True** on pandas Series, so
  `group_stat_plot`, `composition_barplot`, and `compare_de_across_groups`
  crashed with `AttributeError` on object-dtype grouping columns (e.g.
  `mechanism_class`). They now detect pandas categoricals via dtype.
- **`assign_pseudo_replicates`** now assigns balanced labels so every replicate
  appears at least once when `n_cells >= n_replicates`, and raises `ValueError`
  when a group has fewer cells than `n_replicates`.
- **GTF exon-union length** (`pp_bias`) no longer requires pandas 2.2+
  `groupby.apply(..., include_groups=False)`; older pandas is retried without
  the keyword.
- **MixedLM failed-fit warning** claimed `logFC=0`; failed genes still get
  sample-mean logFC, with `mixedlm_coef=0` and `p_val=1`.
- **Permutation tests** no longer drop an entire shuffle when only some gene
  scores are NaN; per-gene NaNs count as non-exceedances. All-NaN / `None` /
  length-mismatched replicates are still discarded.

## [0.10.16] - 2026-08-26

### Added

- **Vector-friendly export, on by default** (`scat.pl.set_vector_friendly` /
  `get_vector_friendly` / `vector_friendly_context`, scanpy
  `settings._vector_friendly`-style). Dense point clouds (`volcano_plot`,
  `comet_plot`, `volcano_3d`, `bias_diagnostic_plot`,
  `velocity_phase_portraits`, `gamma_shrinkage_plot`, and the node scatter in
  the new `enrich_network_plot`) are rasterized to a high-resolution bitmap
  layer when saved as PDF/SVG/EPS, while axes, legends, colorbars, and every
  text label stay real editable vector content.
- **`scat.compare_de_across_groups`** + `CompareDEResult`: run the same DE
  contrast independently within every level of a grouping column (e.g. cell
  type) and summarize up/down-regulated gene counts (`.summary`, `.up`,
  `.down`, `.failed`). Pairs with two new plotters: `pl.de_summary_barplot`
  (`mode="stacked"` / `"diverging"` / `"grouped"` / `"up"` / `"down"`) and
  `pl.composition_barplot` (100%-stacked category-share bars, e.g. a
  `mechanism_class` breakdown by cell type).
- **`scat.assign_pseudo_replicates`**: randomly split the cells of each
  condition into synthetic subgroups when no real donor/individual column
  exists for pseudobulk `sample_col=`. Explicitly documented as
  pseudo-replicates, not biological replicates (p-values on the resulting
  column remain anti-conservative relative to a real multi-donor design).
- **`scat.pl.group_stat_plot`**: violin/box/bar/strip comparison of a
  continuous column (e.g. `active_score`, `unspliced_excess_residual`,
  `mechanism_confidence`) across groups, with pairwise significance brackets
  (Mann-Whitney U by default, Welch's t-test optional; BH-FDR corrected
  across multiple comparisons). `return_stats=True` returns the exact
  statistic/p-value/p_adj per comparison.
- **`scat.pl.enrich_network_plot`**: term-similarity "enrichment map" for one
  enrichment table (Jaccard/overlap gene-set similarity edges, built-in
  force-directed layout — no new `networkx` dependency).
- **`scat.pl.MECHANISM_CLASS_COLORS`**: fixed `mechanism_class` → color
  mapping, applied automatically by `group_stat_plot` / `composition_barplot`
  so the same label always gets the same color across figures.
- **`scat.pl.active_genes_heatmap(..., gene_annotation=...)`**: lightweight,
  SCP `FeatureHeatmap`-inspired gene grouping — reorders genes into
  contiguous blocks by a categorical annotation (an `adata.var` column, or a
  `{gene: category}` mapping/Series) and adds a labeled bracket above the
  heatmap, via scanpy's own public `var_group_positions`/`var_group_labels`
  (no bundled TF/pathway database, no new heatmap engine).

## [0.10.15] - 2026-08-25

### Changed

- Plot `save_path=` (and `figure_export_context` / `save_all_figures`) now
  always embed **editable TrueType text** in PDF/PS (`fonttype` 42) and keep
  SVG glyphs as text. Matplotlib's default Type 3 fonts cannot be edited in
  Illustrator / Inkscape. This no longer depends on `use_style=True`. New
  helper: `scat.pl.savefig(fig, "fig.pdf")`.

### Fixed

- **`AnnData.write()` no longer fails on `/uns/scatrans/history`.** A second
  `differential_expression` / `active_score` call stored previous-run summaries
  as a list of dicts. AnnData writes lists as arrays, and h5py then raises
  `TypeError: Can't implicitly convert non-string objects to strings`. History
  is now a nested mapping. Objects already in memory with the old list form
  can convert or drop that key before writing:

  ```python
  hist = adata.uns.get("scatrans", {}).get("history")
  if isinstance(hist, list):
      adata.uns["scatrans"]["history"] = {
          str(i): rec for i, rec in enumerate(hist) if isinstance(rec, dict)
      }
  adata.write("out.h5ad")
  ```
- Scanpy DE no longer leaves `_scatrans_rank_genes_groups` in `adata.uns`
  after `differential_expression` / `active_score`.
- `baseMean` is aligned to gene names rather than column position, so a
  working DE object whose `.var` order differs from the returned AnnData
  cannot silently mis-label expression means.

## [0.10.14] - 2026-08-23

### Fixed

- Suppressed only the known Matplotlib tight-layout incompatibility warning in
  enrichment UpSet plots; unrelated plotting warnings remain visible.

### Documentation

- Fixed a broken quickstart cross-reference and an invalid heading hierarchy so
  the public documentation builds cleanly with warnings treated as errors.

### Packaging

- Updated license metadata to SPDX form, excluded notebook checkpoint
  directories from source distributions, and removed an obsolete script-mode
  import fallback.

## [0.10.13] - 2026-08-15

### Fixed
- **Returned AnnData keeps unused `groupby` values.** After the 0.10.12
  sample-level obs fix, `adata, res = differential_expression(adata, …)`
  still dropped cells whose condition was not the target or reference.
  Contrast restriction is now internal. Only `subset_col` removes cells
  from the returned object. Same contract on `active_score` /
  `partition_de_by_mechanism`.
- **Pseudobulk attach no longer drops legacy `.var` columns.**
  `velocity_residual`, `velocity_delta_raw`, and `velocity_source` are
  copied onto the cell-level return object.
- PyDESeq2 pseudobulk recovers integer counts from `raw_snapshot` when
  `layers['counts']` is missing (the PB AnnData has empty `uns`).
- `extract_gene_lists` now recognizes Seurat `p_val_adj` (and other
  common adjusted-p aliases). Those tables used to yield an empty gene
  list because the cutoff was applied to a missing column.
- `enrich_dotplot` no longer treats the first numeric column as a
  p-value when `p.adjust` is absent. GSEA tables with only `NES` were
  losing every term with `|NES| > 1`.

### Documentation
- Method / statistical guidance / advanced: residual permutation shuffle
  unit matches the code (cell-level for scanpy / Memento / pseudobulk
  re-aggregation; sample / RE-cluster for MixedLM). Gamma is recomputed
  under the shuffle; only the EB prior is frozen.
- API: `active_score_simple` / `run_default_pipeline` do not call
  `recommend_workflow`. Auto-pseudobulk needs ≥3 samples per group.
  `datasets.load_toy` is in the autosummary. Broken `|log2FC|` table cell
  fixed.
- Tutorials trimmed to the calls a user would copy. American English;
  fewer demo-only helpers.
- Tutorials no longer treat raw-`p_val` top-N or largest logFC as a
  gene list. GSE96583 now gates up/down genes with `p_adj` + `|logFC|`,
  ranks DE tables by `p_adj`, and compares backends on those DE lists
  (Wilcoxon logFC-top-20 had 16/20 with `p_adj ≥ 0.05`). Enrichment
  tables sort by `p.adjust`. GA uses `padj_cutoff`. The EC UpSet
  nominal-p signature goes through `filter_active_genes(...,
  p_type="nominal")` instead of a hand-rolled mask.
- Visualization tutorial: color-system strip (`palette` / `get_cmap`)
  and custom colors on comet, volcano (`fills=` from journal palettes),
  enrichment dots/bars, compare-dot, UpSet/Venn, GSEA, and bias/gamma.
  Residual permutation (`unspliced_excess_fdr`), `facet_by_cluster`, and
  `figure_export_context` are now in the same notebook.
- GA tutorial: `diagnose_design` / `recommend_workflow`, plus volcano /
  enrich-dot / comet after the GO table.
- GSE96583: `restore_raw_counts` after log1p, and MixedLM on the 8-donor
  contrast.
- LPS / EC UpSet: `extract_gene_lists` and an explicit
  `normalize_external_de` step for bring-your-own tables.
- FAQ: unused `groupby` values stay on the returned AnnData.

## [0.10.12] - 2026-08-14

### Fixed
- **Pseudobulk no longer replaces the user's cell-level AnnData.**
  `differential_expression` / `active_score` (and therefore
  `*_simple`, `run_default_pipeline`, `partition_de_by_mechanism`) with
  `use_pseudobulk=True` used to return the intermediate sample-level
  object whose `obs` had only
  `[sample_col, groupby, n_cells, total_counts, pb_x_source]`. Following
  the documented `adata, res = scat.differential_expression(adata, ...)`
  pattern wiped cell metadata, embeddings, graphs, and
  `store_raw_counts` snapshots. Aggregation is now internal; the
  returned object stays cell-level. Only the result table is written to
  `.var` (same columns as the non-pseudobulk path). The sample-level
  object is not pasted back. Sample-level summary is in
  `adata.uns["scatrans"]["pseudobulk_obs"]`.
- `_pseudobulk_with_layers` now copies extra `obs` columns that are
  constant within each (sample, group) key (batch, sex, …) onto the
  internal sample-level object. Cell-level columns that vary within a
  key are omitted rather than silently reduced.
- `_merge_scatrans_uns` keeps `raw_snapshot` and
  `store_raw_counts_n_genes` across a DE / scoring run so a subsequent
  `restore_raw_counts` still works.

### Documentation
- FAQ, workflow, API table, quickstart, standalone DE, and the GSE96583
  tutorial now state that `use_pseudobulk=True` does not replace the
  returned AnnData with the sample-level working object.

## [0.10.11] - 2026-08-12

### Fixed
- `program_mechanism_permutation_calibrated` now shuffles only cells whose
  condition is `target_group` or `reference_group`. Other `groupby` values
  stay fixed, so a third condition or unused cell type cannot enter the
  contrast under the null.

### Changed
- External DE tables that match fewer than 20% of scored genes now emit a
  `UserWarning` (previously only recorded in `meta["de"]`).
- `program_mechanism` / `program_mechanism_induction_matched` warn on low
  gene-set mapping rates. Empty results use the same column set as a
  successful table.
- `PartitionResult.summary()` reports `padj_cutoff`, `logfc_cutoff`, and
  `logfc_direction`.
- Removed unused `_warn_if_not_integer_counts_matrix` and unused named colors
  (`BROWN`, `PINK`, `VIOLET`, `CHOCOLATE`) that were never referenced.

### Documentation
- API reference lists installed defaults as they are in the code
  (`select_by="composite"` on the pipeline/filter helpers, `organism="mouse"`,
  partition `logfc_cutoff=1.0`). Recommendations to pass `select_by="de"`
  are unchanged.

## [0.10.10] - 2026-08-07

### Added
- `scatrans.datasets` (new public submodule, scanpy-style): `load_toy()`
  returns a small synthetic AnnData with `spliced`/`unspliced` layers, real
  gene symbols (sampled from the bundled feature tables — no
  `add_gene_features` mapping-rate warning), and simulated
  transcription-driven / stabilization-driven / housekeeping / down gene
  categories in `adata.var["ground_truth_mechanism"]`.
  On default parameters, `partition_de_by_mechanism` labels DE-selected
  genes consistently with those simulated categories (no external download).
  Exported as `scat.datasets`. Tests: `tests/test_datasets.py`.

### Fixed
- `pl.compare_dotplot`: cluster x-tick labels rotated based on a flat
  character-count threshold (`>6` chars), which mis-fired for ordinary short
  names once there were only 2-3 clusters — e.g. "Monocyte" vs "CD4T" rotated
  and collided into unreadable text even though there was ample horizontal
  room. Rotation now compares estimated label width against the width
  actually available per column (from the resolved figure width and
  fontsize), so few-cluster comparisons with normal-length names stay
  horizontal while many/long labels still rotate. Existing rotation tests
  (`tests/test_pl_extended.py::test_compare_dotplot_rotates_long_cluster_labels`,
  `::test_compare_dotplot_short_labels_stay_horizontal`) still pass.

### Documentation
- New tutorial {doc}`tutorials/t_prepare_spliced_unspliced`:
  generating `spliced`/`unspliced` layers with velocyto / STARsolo /
  kb-python / alevin-fry (pinned versions and commands), merging into an
  existing AnnData (with a live barcode-suffix-mismatch demo), and the
  `regime_diagnosis` sanity check, including a before/after simulated
  contamination example.
- `README.md` / `docs/index.md` / `docs/quickstart.md`: the first-run code
  samples were not actually runnable (`adata` was undefined). Now use
  `scat.datasets.load_toy()` so they work end to end with no download.
- `docs/index.md`: added a text flow diagram (DE selects -> mechanism
  annotates -> program-level claims) above the API tables.
- Standalone DE + enrichment tutorial
  ({doc}`tutorials/t_gse96583_standalone_de_enrichment`, renamed from
  `t_ec_standalone_de_enrichment`) rebuilt on a new tutorial dataset,
  `kang_ifnb_tutorial_subset.h5ad` (Kang et al. 2018 IFN-β PBMC, 8 donors,
  GSE96583), replacing the underpowered 3-vs-3 `EC.h5ad` design for this
  tutorial: genome-wide DE is now well-powered (thousands of significant
  genes), so the full enrichment toolkit runs on a real significant
  candidate list instead of a nominal-*p* workaround. `simplify_enrichment`
  gained a concrete before/after example (which term got folded into which
  representative) and a paired dotplot visualization; `compare_enrichment`
  now compares two real cell types (Monocyte vs. CD4 T) instead of an
  up/down split within one cluster. Enrichment dotplots in this notebook use
  `color_by="neg_log10_padj"` instead of the default `"p.adjust"`: with many
  strongly significant terms, the default linear p-value color scale
  clusters almost every point at the same pale end of the colormap.
- `docs/references.md`: added the Kang/GSE96583 tutorial-dataset citation
  and provenance entry.
- `CITATION.cff`: added a `preferred-citation` entry for the bioRxiv
  preprint (now public); `README.md` Citation section updated to point to it
  instead of "manuscript when available".

## [0.10.9] - 2026-07-25

### Added
- `program_mechanism_permutation_calibrated` (`tl/calibration.py`): program mean
  `transcription_support` minus the same program's mean under shuffled condition
  labels (absolute mechanism-axis placement). Requires frozen `de=`; returns
  `calibrated`, `z`, and a Phipson–Smyth `(b+1)/(n+1)` p-value. Exported from
  `scatrans` / `scatrans.tl`. Tests: `tests/test_calibration.py`.

### Fixed
- Label checks now use the same normalization as `active_score` (strip,
  `"1.0"`↔`"1"`), so `target_group` matching no longer rejects valid contrasts.

### Documentation
- Docs aligned with manuscript package **0.10.9**: Methods
  subsection *Permutation-calibrated program placement*, locked GSE226488
  calibration numbers (ARE null ≈ −2.81), `null_sd` semantics, S4 return
  fields, competitive vs induction-matched vs calibrated tools, pin
  `scatrans==0.10.9` (method, workflow, FAQ, statistical guidance, API,
  domain assumptions, README).

## [0.10.8] - 2026-07-22

### Added
- `program_mechanism_induction_matched`: program-level mechanism tests that
  control for induction strength (OLS `support ~ logFC + membership`, optional
  nearest-logFC matching). Exposed as
  `partition_de_by_mechanism(induction_matched=True)` →
  `PartitionResult.programs_induction_matched`.
- `annotate_mechanism_class(..., flag_induction_confound=True)`: marks high-
  induction stabilization calls in `induction_confounded` and down-weights
  `mechanism_confidence` (does not relabel or change program tests). Penalty
  shapes: `graded` (default) or `smooth`.
- `annotate_mechanism_class(preset="high_precision")`: sets
  `class_threshold=1.0` (lower hard-call rate; explicit `class_threshold`
  overrides). Wired as `partition_de_by_mechanism(mechanism_preset=...)`.
- `annotate_mechanism_class(suppress_hard_labels_when_unreliable=True)`: when
  regime `reliability` is below `min_reliability_for_hard_labels` (default
  0.05), hard per-gene classes become `ambiguous` (support unchanged).

### Changed
- `PartitionResult.summary()`: program-level counts first; documents that
  per-gene classes are soft (`per_gene_labels_are_soft`).
- `partition_de_by_mechanism`: warns when `sample_col` is missing
  (`meta["pseudoreplication_warning"]`).
- `run_enrichment(..., allow_mechanism_class_ora=False)`: warns if the query
  table carries a `mechanism_class` column (ORA on mechanism subsets is
  discouraged). Set `allow_mechanism_class_ora=True` to silence.

### Fixed
- `program_mechanism_induction_matched`: drop `zip(..., strict=True)` so the
  function runs on Python 3.9 (CI matrix).
- `pl.enrich_barplot`: prefer non-null `Description`, else `Term` (avoids
  literal `"nan"` labels on bundled GO/KEGG tables).
- `pl.compare_dotplot`: rotate long or many cluster x-labels to reduce overlap.

### Documentation
- `program_mechanism`: docstring notes that arbitrary KEGG/GO screens are
  confounded by gene length; prefer mechanism-coherent sets.
- User guide / FAQ / API reference aligned with induction-matched programs,
  reliability hard-label suppression, and enrichment guards (this release).

## [0.10.7] - 2026-07-20

### Changed
- `active_score` / `active_score_simple` outputs now sort DE-first (`p_adj`, then
  `logFC`) instead of by the composite score. Display-order only — no value or
  metric changes. The composite `active_score` column is legacy; prefer
  `partition_de_by_mechanism` (or `filter_active_genes(select_by="de")`).
- `pl.volcano_plot(style="auto")` now colors and sizes points by the nascent
  excess residual by default (`color_by="unspliced_excess_residual"`, legacy
  `velocity_residual` accepted) instead of the composite `active_score`. Pass
  `color_by="active_score"` to restore the legacy composite coloring. Pure-DE
  tables (no residual column) fall back silently to up/down/ns categories.

### Documentation
- Removed the legacy 0–100 composite `active_score` score from the docs
  (API reference, quickstart, user guide, FAQ, statistical guidance, domain
  assumptions, method page). Its derived columns/cutoffs
  (`active_score_pval` / `active_score_fdr` / `active_score_cutoff` /
  `active_score_fdr_cutoff`) and "rank/color by `active_score`" guidance are no
  longer documented; docs now direct selection/ranking to DE (`p_adj`, `logFC`)
  and the nascent residual (`unspliced_excess_residual` / `unspliced_excess_fdr`).
  The `active_score()` function itself is unchanged and still documented. The
  method page renumbers the permutation equation (old Eq. 6 → Eq. 5) after
  dropping the composite-score equation. No code changes: the composite column
  is still produced by `active_score()`.
- Tutorials index: **Start here** learning path, comparison of the three
  partition notebooks, approximate runtimes/extras, and data-file table.
- `references.md`: GSE226488 / Derbois et al. 2023 citation, tutorial-object
  notes, and how large `.h5ad` files are distributed.
- User guide workflow: **Input data and layers** (what AnnData needs, layer
  names, raw counts, regime diagnostic).
- Tutorial notebooks: shorter intros (less composite-ranking / migration
  prose); standalone DE GSEA note points to the changelog instead of a long
  bug narrative; GSE226488 **Reproduce** section no longer depends on
  machine-local paths.

### Added
- **`scatrans.tl.nascent_activity_score(...)` and
  `partition_de_by_mechanism(add_nascent_score=True)`** — optional active-transcription
  **detection** columns, kept **decoupled** from the mechanism partition.
  - Score: pseudobulk (target vs reference) variance-stabilized Poisson-z of the
    nascent increase (`nascent_poisson_z`), without length/intron residualization
    (unlike the default `unspliced_excess_residual` used for mechanism).
  - Also: `dlog_unspliced` / `dlog_spliced`, and spliced-side DE-reproducibility
    flags `de_reproducible` / `de_repro_frac` (annotation only; do not gate
    membership). The flag cannot distinguish a DE false positive from a genuine
    stabilization-driven gene (both can show near-zero nascent excess).
  - **Decoupling:** the Poisson-z is an absolute, induction-coupled nascent
    increase. It is **never** used for transcription-vs-stabilization labels or
    program-level mechanism calls (those remain residual-based). Using it as
    `residual_col` would mis-label highly induced stabilization targets as
    transcription-driven.
  - `add_nascent_score=True` only **appends** columns; it does not change
    `transcription_support`, `mechanism_class`, or program directions. Errors
    are recorded in `meta["nascent_score"]`. Layers auto-resolve (`spliced`/`unspliced` or
    `mature`/`nascent`). Exported top-level and from `tl`. Tests:
    `tests/test_nascent.py`.

## [0.10.6] - 2026-07-20

### Added
- **`scatrans.partition_de_by_mechanism(...)`** — primary DE → mechanism workflow.
  (1) a pluggable **DE step selects** changed genes; (2) scATrans **partitions**
  them into transcription-driven vs stabilization-driven classes using the nascent
  residual. `de=` accepts `"builtin"`, a `de_method` name / kwargs dict routed to
  `differential_expression`, a precomputed DataFrame (`de_logfc_col` /
  `de_padj_col`), or a callable `adata -> DataFrame`. Always runs a reliability
  diagnostic (`regime_diagnosis`, scales `mechanism_confidence`), per-gene
  annotation (does not change DE membership), and optional program-level table when
  `gene_sets=` is provided. Returns `PartitionResult` (`adata`, `regime`,
  `gene_table`, `selected`, `programs`, `enrichment`, `meta`). Down-regulation is
  not yet mechanism-resolved (`unclassified_down`). Exported top-level and from
  `tl`. Tests: `tests/test_partition.py`.
- **`scatrans.qc.regime_diagnosis`** — maps global unspliced fraction to a
  dataset-level `reliability` in [0, 1] (U-shaped: high in a normal band, lower
  at low- or high-unspliced extremes) plus `regime` (`ok` / `low_unspliced` /
  `high_unspliced`) and a message. `run_default_pipeline` records `meta["regime"]`
  (errors do not abort the pipeline) and, when `annotate_mechanism=True`, scales mechanism confidence by
  `reliability`. This is a data-quality / gamma check only; dynamic-vs-steady-state
  detection is not implemented.
- **Mechanism annotation module `scatrans.tl.mechanism`** (annotation only; does
  not change gene-list membership):
  - `annotate_mechanism_class(...)` — `transcription_support`, `mechanism_class`,
    `mechanism_confidence` (scaled by dataset `reliability`). Per-gene labels are
    exploratory; prefer program-level pooling.
  - `program_mechanism(results, gene_sets, ...)` — threshold-free program-level
    inference (competitive Mann–Whitney + BH FDR on pooled support).
  - `threshold_sensitivity(results, ...)` — DE list size and Jaccard vs reference
    across a (padj, logFC) grid.
  - `run_default_pipeline(..., annotate_mechanism=True)` — optional add-on;
    diagnostics in `meta["mechanism"]` (default off).
- **`select_by="de"`** on `filter_active_genes` and `run_default_pipeline` —
  membership from DE gates only (`p_adj` / `logFC` + direction; defaults
  `padj<0.05` and `|log2FC|>1` when cutoffs omitted); nascent/composite gates are
  skipped (columns remain as annotations). Sort by `p_adj` then `logFC`. Default
  `select_by="composite"` preserves prior behavior; mode recorded in
  `meta["select_by"]`. Incompatible with `preset="significant"`.
- **First-class pipeline options** `bias_method=` and `adaptive_weighting=` /
  `adaptive_anchor=` on `run_default_pipeline` (optional, default off):
  - `bias_method="abundance"` / `"abundance_length"` →
    `unspliced_excess_residual_abnorm` (`meta["bias"]`).
  - `adaptive_weighting=True` → `adaptive_score` / `adaptive_score_pct`
    (`meta["adaptive"]`).
- **Configurable reliability anchor** for adaptive weighting (`anchor=` on
  `add_adaptive_score` / `adaptive_active_score`): `"de"` (default) or a callable /
  array / Series. Helper `scat.labeling_anchor(column="new_log2fc", threshold=1.0)`
  anchors reliability on a metabolic-labeling truth column when available.
  Diagnostics include `anchor` and `n_anchor_induced` (`n_anchor_de_induced`
  retained as a back-compat alias).

### Deprecated
- **`run_default_pipeline(select_by="composite")`** as a gene-discovery path —
  composite ranking mixes DE and nascent legs and is not recommended for production
  discovery. Still available (default unchanged) but emits `DeprecationWarning`;
  prefer `partition_de_by_mechanism(...)` or
  `run_default_pipeline(..., select_by="de", annotate_mechanism=True)`.

### Fixed
- **External DE path of `partition_de_by_mechanism`**: reported `logFC` / `p_adj`
  / `p_val` and mechanism direction now come from the *selecting* DE (not the
  builtin `active_score` DE). Missing external raw p clears `p_val` to NaN so a
  stale builtin p does not sit next to external stats.
- **`run_default_pipeline`**: invalid `select_by` raises; add-on columns
  (mechanism / bias / adaptive) are re-attached to `candidates` after annotate
  (with an explicit copy); if the regime diagnostic raises, `reliability`
  defaults to 0.5 rather than 1.0.
- **`filter_active_genes`**: residual cutoff of `-inf` truly disables the residual
  gate (no longer drops genes with missing residual).
- **`annotate_mechanism_class`**: missing/NaN `logFC` is `unknown`, not
  `unclassified_down`.
- **`program_mechanism`**: empty generic background falls back to competitive
  background with a warning; equal mean support is `ns` (not a directional call).
- **Enrichment**: `expand_enrichment_genes` accepts GSEA `leading_edge` /
  `Lead_genes` and warns when no gene-list column is present; Entrez-style
  numeric `Series` indexes are treated as gene IDs (aligned with DataFrame path).
- **Adaptive DE anchor** uses strict `logFC > 1` to match `filter_active_genes`
  / partition DE gates.

## [0.10.5] - 2026-07-18

### Added
- **Reliability-adaptive weighting of the nascent leg** (`scatrans.tl.adaptive`,
  exported as `scat.adaptive_active_score`, `scat.add_adaptive_score`,
  `scat.adaptive_weight`). An **additive** wrapper (core `active_score` is
  unchanged) that estimates how informative the unspliced-excess leg is on the
  data at hand — the AUC of `unspliced_excess_residual` for recovering the
  obvious DE-induced genes (`logFC >= 1` & `p_adj < 0.05`) — and produces an
  `adaptive_score` whose nascent leg is weighted by that reliability:
  `w = clip(k*(reliability-0.5), 0, w_max)` (defaults `k=4`, `w_max=2`). The
  proxy is shrunk to 0 when it anti-correlates with induction (e.g. steady-state
  / late velocity snapshots) and up-weighted (>1) when it is highly reliable
  (e.g. metabolic-labeling data). Returns diagnostics (`reliability_auc`,
  `w_proxy`, `verdict`). Heuristic ranking, not a calibrated FDR; the DE anchor
  is isolated in `_de_induced_anchor` for future swapping to a labeling anchor.
- **Abundance-/length-normalized unspliced-excess residual**
  (`scatrans.tl.bias`, exported as `scat.add_abundance_normalized_residual`).
  Adds `unspliced_excess_residual_abnorm`. `method="abundance"` (default) uses a
  scale-free excess `delta / (total_us_counts + quantile(total_us_counts,
  floor_quantile))` (default 0.75) that removes the abundance / nuclear-retention
  artifact — nuclear-retained lncRNAs (e.g. *MALAT1*) and very high-abundance
  genes no longer dominate the top of the ranking. `method="abundance_length"`
  additionally applies a gentle robust residualization on `log1p(gene_length)`
  and `log1p(intron_number)` to suppress long-gene artifacts. Improves
  interpretability of the residual ranking; it does not change the residual's
  reliability on steady-state snapshots (a kinetic, not a bias, limitation).

## [0.10.4] - 2026-07-15

### Added
- **Raw-count sidecar snapshot (survives HVG / cell subsetting)**:
  `store_raw_counts(..., sidecar=True)` (the new default) now also writes a
  label-indexed snapshot of the full obs × var count matrix to
  `adata.uns['scatrans']['raw_snapshot']`. Because `uns` is not tied to the
  obs/var axes, the snapshot survives HVG gene subsetting, cell subsetting,
  `copy()`, and `write_h5ad()` — unlike `layers['counts']` (trimmed on both
  axes) and `adata.raw` (trimmed on cells). It is aligned by cell/gene **name**,
  so it also tolerates reordering.
  - `restore_raw_counts(..., full_genes=True)` reconstructs the complete
    pre-HVG gene universe as a new AnnData (for DE / enrichment on all genes),
    even when called on an HVG-subsetted or cell-subsetted object.
  - `restore_raw_counts(..., prefer_snapshot=True)` (default) restores counts
    aligned to the current cells/genes, absorbing cell subsetting and gene
    reordering.
  - `store_raw_counts(sidecar='ondisk', snapshot_path=...)` writes the full
    matrix to a standalone `.h5ad` and keeps only a lightweight pointer in
    `uns`, avoiding a doubled count matrix in memory / in the main file for
    large datasets.
  - **Velocity layers preserved too**: `spliced`/`unspliced` (or
    `mature`/`nascent`) are captured into the snapshot and restored alongside
    the counts, so active-transcription analysis can run on the full gene set
    after HVG subsetting via `restore_raw_counts(full_genes=True)`.

### Changed
- **`store_raw_counts` gained `mode="force"|"auto"`**: `"auto"` is idempotent
  and recovery-aware (reuse an existing integer counts layer, or recover from
  `adata.raw` when `.X` is already normalized/log-transformed). This folds the
  former `ensure_raw_counts` logic into one function.
- **Density preserved through store → restore**: restoring no longer forces a
  dense matrix to sparse (or vice versa); the original matrix format round-trips.

### Fixed
- **`restore_raw_counts` no longer misreads a log-normalized `adata.raw` as
  counts**: the `adata.raw` fallback is used only when it actually looks like
  integer counts. Following the common scanpy convention where `adata.raw`
  holds log-normalized data, restoring it into `.X` as raw counts would have
  been a silent correctness bug; it now raises a clear error pointing to the
  sidecar snapshot instead.
- **Snapshot restore with duplicate cell/gene names**: label-aligned restore now
  fails with an actionable message (call `obs_names_make_unique()` /
  `var_names_make_unique()`) instead of pandas' cryptic `InvalidIndexError` when
  barcodes are duplicated (e.g. multiple batches before de-duplication).
- **Dead velocity `raw_*` layers removed**: `store_raw_counts` no longer writes
  `raw_spliced`/`raw_unspliced`/`raw_mature`/`raw_nascent` layers. They were
  position-aligned (so trimmed by HVG/cell subsetting) and never read back —
  the sidecar snapshot now preserves velocity correctly instead.

### Deprecated
- **`ensure_raw_counts()`** — use `store_raw_counts(..., mode="auto")`. The old
  name remains as a thin alias and emits a `DeprecationWarning`.
- **`store_raw_counts(save_raw=True)`** — `adata.raw` is commonly reserved for
  log-normalized data, so writing raw integer counts there is ambiguous. The
  sidecar snapshot supersedes it; `save_raw=True` now emits a
  `DeprecationWarning`.

## [0.10.3] - 2026-07-14

### Added
- **Gene-level UpSet (`scat.pl`)**: three new functions for comparing gene
  overlap across multiple DE results / gene lists — the gene-level companion to
  the term-level `enrich_upsetplot`.
  - `build_gene_membership(de_results, ...)` — tidies a `{name: de_df}` mapping
    (or ready-made `{name: [gene, ...]}` lists) into a gene × set 0/1 membership
    matrix. `direction="separate"` (default) splits each DE result into
    `name::up` / `name::down` sets so common-up and common-down genes are both
    visible; `"up"`/`"down"`/`"both"` give one set per result. DataFrame inputs
    are filtered via `filter_active_genes` (`pval_cutoff` / `padj_cutoff` /
    `logfc_cutoff`); per-set gene lists are stored in `membership.attrs["gene_sets"]`.
  - `gene_upsetplot(...)` — draws the UpSet (pure matplotlib, no external
    `upsetplot` dependency) from either a `{name: de_df}` mapping or a pre-built
    membership matrix. Fully recolorable (`set_color`, `intersection_color`,
    `dot_color`, `inactive_color`, `line_color`; `intersection_color`/`dot_color`
    also accept a per-column list to highlight specific intersections).
  - `common_genes(membership, direction="up"|"down", ...)` — pulls the
    intersection genes (strict, or relaxed via `min_sets=`, or an explicit
    `sets=` subset) back out as a list ready for `run_enrichment`.

### Changed
- **Plotting color customization**: `enrich_upsetplot` gained the same color
  parameters as `gene_upsetplot`; `bias_diagnostic_plot` gained
  `raw_color`/`corrected_color`/`trend_color`; `gamma_shrinkage_plot` gained
  `cmap`/`color`. All previously hardcoded their colors. Defaults are unchanged,
  so existing figures look identical.

### Fixed
- **Package layout / CI**: GitHub trees must not ship pre-split flat modules
  `src/scatrans/tl.py` or `src/scatrans/enrich.py` beside the `tl/` and
  `enrich/` packages (Python imports the package; the flat files are dead
  code and trip `tests/test_package_layout.py`). Release packaging refuses
  to include them and fails if they reappear in the source tree.

### Changed
- **Versioning (single source of truth)**: package version lives only in
  `src/scatrans/_version.py` (`__version__`). `pyproject.toml` reads it via
  `[tool.setuptools.dynamic]`; runtime import, Sphinx `release`, and
  `scripts/make_release_zips.py` all consume the same value. Removed
  `setuptools_scm` / `SETUPTOOLS_SCM_PRETEND_VERSION` and the multi-place
  `0.10.2` fallbacks. **To bump a release, edit `_version.py` (and
  CHANGELOG), then rebuild** — the release helper also syncs `CITATION.cff`
  and `packaging/ecosystem-packages/meta.yaml`.
- **Documentation (plotting)**: `docs/user_guide/plotting.md`,
  `docs/user_guide/enrichment.md`, and `docs/api/index.md` now document the
  full `scat.pl` surface aligned with current `pl.py`, including
  `compare_dotplot`, `context=` / notebook vs paper defaults, `label_repel`,
  `positive_logfc_only`, UpSet/Venn helpers, `gamma_shrinkage_plot`, and
  batch export helpers. American English spelling in public plot docstrings.
- **CI PyPI publish is manual only**: `.github/workflows/publish.yml` no longer
  runs on GitHub Release `published`. Creating a release/tag will not upload to
  PyPI. Use Actions → "Publish to PyPI" → Run workflow, or publish dist
  artifacts via your separate path. Build version is taken from `_version.py`.
- **Documentation / citations**: expanded `docs/references.md` with method papers
  (GSEA, Enrichr, DESeq2, RNA velocity, BH FDR, Phipson–Smyth permutation *p*,
  Huber, clusterProfiler, GSEApy paper) and verified external links; fixed
  broken GO license URL and README Read-the-Docs markdown; domain-assumptions
  README link points at in-repo `docs/domain_assumptions.md`.

### Fixed
- **`active_score` direction consistency**: the significance leg
  (`-log10(p_adj)`) is gated by upregulation (`logFC > 0`, or
  `mixedlm_coef > 0` under MixedLM so the gate matches what `p_adj` tests).
  Previously a strongly downregulated gene could still score ~50/100 from
  the directionless p-value term alone. Observed and permutation paths
  share `_composite_active_score_terms`.
- **`lambda_pval` scale**: estimated on direction-positive genes only, so
  extreme downregulated p-values no longer inflate λ and shrink s3 for
  true up genes.
- **`filter_active_genes` residual direction**: residual magnitude cutoffs
  now follow `logfc_direction` (`up` → residual > c; `down` → residual < -c;
  `both` → residual sign concordant with logFC). One-sided
  `unspliced_excess_fdr` is skipped for `down`/`both` (with a warning).
- **`padj_cutoff` alias**: `filter_active_genes` and `extract_gene_lists`
  accept `padj_cutoff` (preferred); `pval_cutoff` remains as a legacy name
  for the adjusted-p filter.
- **GSEA ranking metric**: `active_score` and other non-negative columns are
  no longer auto-selected for preranked GSEA (requires signed ranks for
  bidirectional NES). Auto-pick prefers `logFC` / t-stat-like columns; using
  a one-sided metric emits an explicit warning. Guarded by
  `tests/test_package_layout.py`.
- **Package layout guard**: `scatrans/tl.py` and `scatrans/enrich.py` must not
  reappear beside the `tl/` and `enrich/` packages (unreachable dead code after
  the package split). `MANIFEST.in` excludes them; layout tests enforce
  import paths resolve to package `__init__.py`.
- **Huber `valid_feat`**: require `gene_length > 0` (not `>= 0`). Length 0 is a
  missing-annotation sentinel; `log1p(0)=0` is an extreme x-leverage point that
  biased Huber slopes and all residuals. `intron_number >= 0` unchanged (0
  introns is valid). Warn when zero/missing lengths are present; GTF feature
  tables leave missing length as NaN instead of filling 0.
- **MixedLM significant / filter**: require `mixedlm_coef > 0` (or `< 0` for
  `logfc_direction="down"`) so p_adj direction matches the tested coefficient;
  sign-discordant genes no longer enter the built-in significant list. Discordance
  is logged at **warning** level.
- **`extract_gene_lists` p/logFC resolution**: warn when falling back from
  adjusted p to raw p (cutoff would otherwise silently inflate false positives);
  recognize Seurat `avg_log2FC` / `avg_logFC`; warn when no logFC column is found
  instead of silently returning empty lists.
- **`active_score` design diagnosis**: no longer discards `diagnose_design(...)`
  return value. Warnings (e.g. &lt;3 samples/group) are forwarded via
  `logger.warning` and stored under
  `adata.uns["scatrans"]["diagnostics"]["design"]`. Failures are logged at
  warning level instead of silent debug.
- **`run_gsea` mapping-rate check**: same 20% gate as ORA (`_check_gene_set_mapping_rate`).
  Warns with input vs gene-set symbol examples when overlap is low; returns empty
  with `reason="no_ranked_genes_mapped"` at zero overlap (avoids opaque
  gseapy "No gene sets passed" RuntimeWarnings from case/ID mismatches).
  Mapping stats stored under `attrs["gsea_info"]` / `gene_set_info["mapping"]`.
- **GTF gene features (`transcript_id`)**: missing/empty `transcript_id` on exons
  raises a clear `ValueError` (no bare KeyError). Non-positive `gene_length` from
  empty exon unions is stored as **NaN** (not 0). Simple-path
  `_maybe_add_gene_features` fills sparse tables (&lt;50% usable length) from the
  bundle without overwriting existing length&gt;0 — closes the "1% real / 99%
  missing never auto-completes" trap with partial GTF feature tables.
- **Regression tests for #1 / #4**: Huber fit must not let length=0 genes bias
  the slope; downregulated genes must not outrank mild-up on active_score when
  residual weight is 0.
- **Docs / FAQ**: top-N `active_score` is not DE-gated (nascent excess can rank
  alone); GSEA mapping/`gene_case` troubleshooting; design warnings under
  `diagnostics["design"]`; MixedLM coef gate on significant list.
- **CI statistical guards** (`tests/test_statistical_guards.py`, ~3s):
  (1) null-label permutation Type I @0.05 in [0.03, 0.07];
  (2) planted up/down ground-truth ranking (up in top-N, down not);
  (3) Huber `n_genes_used_for_fit` excludes length 0/NaN; active_score
  diagnostics match.
- **Domain assumptions doc** (`docs/domain_assumptions.md`): explicit list of
  product/domain conventions (active = upregulation-oriented; s2 independent
  of DE; `pval_cutoff` → adjusted p; GSEA signed ranks; Huber length &gt; 0;
  etc.) so semantic intent is not left implicit.
- **`active_score` scale is within-run only**: soft-scale λ =
  `median(positive)/ln(2)` from the run's gene vectors. Documented as
  high-risk if used for cross-dataset / cross-subset / HVG comparisons;
  lambdas + note stored in `diagnostics["scoring"]`; info log on each run;
  guard test in `test_statistical_guards`.
- **Domain-assumption verification suite**
  (`tests/test_domain_assumptions_verified.py`): locks documented semantics
  (λ data-dependence, s1/s3 gate, s2 DE-independence, MixedLM coef gate,
  Huber length filter, padj vs raw-p, GSEA signed ranks, empty significant
  without permutation).

## [0.10.2] - 2026-07-11

Patch release over PyPI `0.10.1` (CI / Python 3.9 compatibility).

### Fixed
- **Python 3.9 import**: `pl.py` was missing `from __future__ import annotations`,
  so PEP 604 annotations such as `str | None` raised `TypeError` at import
  time on 3.9 (CI matrix). Fixed; other `src/scatrans` modules already had
  the future import.
- **Python 3.9 `zip(strict=...)`**: `volcano_plot(style="ggvolcano")` used
  `zip(..., strict=True)` (3.10+ only), causing
  `TypeError: zip() takes no keyword arguments` on 3.9. Replaced with plain
  `zip` (fixed-length category tuples). Full `src/scatrans` scan found no other
  3.10+ constructs (`match`/`case`, `bit_count`, etc.).
- **PyDESeq2 `DeseqStats(n_cpus=...)`**: some installed pydeseq2 versions accept
  `n_cpus` only on `DeseqDataSet`, not `DeseqStats`. Init kwargs are now filtered
  by `inspect.signature(cls)` so optional args (`n_cpus`, `quiet`, …) are dropped
  when unsupported instead of raising `TypeError` (and without mypy
  ``[misc]`` on ``cls.__init__``).
- **CI base matrix (no optional extras)**: PyDESeq2 replicate-count gate and
  Memento non-integer `counts=` check now raise **before** importing the
  optional package (so `.[dev]`-only CI jobs get `ValueError` not
  `ImportError`). GSEA regression that needs `gseapy` is
  `@pytest.mark.skipif` when the extra is missing.

## [0.10.1] - 2026-07-11

### Added
- **API stability doc** (`docs/api_stability.md`): public surface vs
  implementation modules (`scatrans.tl.active`, …); linked from README and
  API reference.
- **Roadmap** (`docs/ROADMAP.md`): done vs open work (1.0 prep, coverage,
  packaging) for continuing after the 0.9.x / 0.10.x refactor track.
- **DE core tests** (`tests/test_de_core_coverage.py`): scanpy / PyDESeq2 /
  MixedLM / memento branches for default-suite coverage of `scatrans._de`.
- **High-risk combo regression tests** (`tests/test_combo_regressions.py`):
  `mode="advanced"` + permutation, `allow_advanced_pseudobulk` gate,
  Memento consistent/inconsistent null metadata, `ranking_mode="nascent_excess"`
  residual-only score (including DE-poisoned MixedLM null independence).
- **Sample / RE-cluster label shuffle** for MixedLM permutation nulls
  (`_shuffle_condition_labels` in `_permutation.py`).

### Changed
- **CI**: mypy on `src/scatrans` is a **hard fail** (Python 3.11 core job);
  coverage reports split into `coverage-default.xml` (no slow/plot) and
  `coverage-with-slow.xml`; default suite must keep `scatrans._de` line
  coverage ≥ 70%. Coverage steps install optional science deps
  (`pydeseq2`, `memento-de`, `gseapy`, `gtfparse`) so Codecov is not
  under-counted for DE / GSEA / gene-features when the matrix cell is only
  `.[dev]`.
- **`tl` / `enrich` package layout**: implementation split into submodules
  (`scatrans.tl.active`, `scatrans.enrich.ora`, …). Public imports
  (`import scatrans as scat`, `from scatrans.tl import active_score`) are
  unchanged.
- **`run_default_pipeline` returns `PipelineResult`**: a **read-only**
  `dict` subclass (so `isinstance(result, dict)` is still `True`) with
  attribute access (`result.candidates`). Item/attribute assignment and
  `update`/`pop`/`clear` raise `TypeError`; use `result.to_dict()` for a
  mutable shallow copy. New optional key `meta` always has
  `scatrans_version` / `organism`, and now also surfaces
  `diagnostics` plus selected run flags from `adata.uns["scatrans"]`
  (`use_permutation`, `gamma_method`, `mode`, …) when `active_score` ran.
- **Public `__all__` tightened** on `scatrans.pl`, `scatrans.qc`,
  `scatrans.tl`, and `scatrans.enrich` (private helpers no longer listed;
  import them from implementation submodules if needed).
- **Top-level API**: `generate_gene_features_main` is no longer re-exported
  from `scatrans` (CLI entry point `generate-gene-features` unchanged).

### Fixed
- **`use_mixed_model=True` + `use_permutation=True`**: with
  `perm_de_backend='same'` (default), each permutation now refits the same
  MixedLM (`condition + (1|sample)`) used for the observed DE so
  `active_score_pval` / `active_score_fdr` compare like with like. Previously
  the null always used scanpy `t-test_overestim_var` while logging that it
  used the “same” backend — invalid active_score FDR under sample structure.
  **Also:** MixedLM nulls shuffle labels at the **sample / RE-cluster** level
  (not independently per cell). Cell-level shuffle splits a biological sample
  across conditions and breaks hierarchical exchangeability; unpaired nulls
  reassign conditions to whole observed RE clusters and pin those cluster IDs
  as `sample_col` so `n_groups` cannot collapse. Paired designs
  (`paired_replicates=True`) shuffle within subject. Non-MixedLM backends keep
  cell-level shuffle. `perm_de_backend='fast'` still uses t-test (with warning);
  `unspliced_excess_fdr` remains DE-backend-independent.
  **Scope:** DE-null / shuffle-unit mismatches only affect composite
  `active_score_pval`/`fdr` when `weight_fc`/`weight_pval` are non-zero
  (default `ranking_mode="composite"`). Under
  `ranking_mode="nascent_excess"` those weights are forced to 0, so
  active_score FDR tracks residual only.
- **`extract_gene_lists`**: accepts `padj` / `p.adjust` / `log2FoldChange` etc.;
  warns when no p-value column exists (avoids silent empty lists).
- **`gseaplot` fallback RES**: sorts the ranked list high→low before the
  running ES walk (unsorted `all_results['logFC']` no longer draws a wrong curve).
- **`run_gsea` duplicate gene IDs**: keep max |score| per gene (not first row).
- **`active_score_simple` / `differential_expression_simple`**: always isolate
  a working copy before mutation so `copy_input=False` cannot write gene
  features into the caller's `.var`.
- **`perm_de_backend='fast'` on pseudobulk counts**: scanpy path now
  `normalize_log1p`s integer pb `.X` before `rank_genes_groups` (avoids
  expm1 overflow / inf logFC under `pb_use_total_for_x` + PyDESeq2 main).
- **Scanpy DE non-finite fill**: ±inf / NaN logFC and p-values neutral-filled
  after `rank_genes_groups` (defense if raw counts still reach scanpy).
- **Memento counts safety**: refuses non-integer `counts=` / `layers['counts']`
  (uses `_resolve_aligned_raw_counts` + integer check); no silent log-scale DE.
- **`volcano_plot` style='auto'**: labels respect `label_by` (default `p_adj`)
  instead of always preferring `active_score`.
- **`enrich_vennplot` 4-set**: fixed `NameError` (`groups` → `clusters`) that
  crashed any 4-cluster Venn after the region-legend addition.
- **`active_score` metadata**: `sample_col` is recorded under
  `uns["scatrans"]` for pseudobulk runs (not only MixedLM), matching
  `differential_expression`.
- **MixedLM + Memento**: mutually exclusive — raising instead of silently
  preferring MixedLM and ignoring Memento.
- **`paired_replicates=True` without shared sample IDs**: warning that
  pairing has no effect.
- **`ranking_mode='nascent_excess'`**: always forces residual-only weights
  `(0, 0, 1)`, overriding custom `weight_*` with a warning (no silent
  composite score under a residual-only mode name).
- **`gamma_method='raw'`**: zero-expression reference genes use the global
  U/S sum ratio instead of `eps/eps ≈ 1`.
- **PathwayDenester**: hypergeometric tail via `scipy.stats.hypergeom.sf`
  (exact combinatorial sum for large GO terms no longer hangs on `n!`).
- **`enrich_barplot`**: real horizontal barplot (not a dotplot alias).
- **4-set `enrich_vennplot`**: side legend lists all exclusive region sizes
  (pairwise/triple/all), not only on-circle uniques.
- **`copy_input=False`**: always isolates a working copy before mutation so
  the caller's AnnData is never modified (active_score / differential_expression).
- **`store_raw_counts` after HVG**: preserves prior full universe as
  `raw_gene_list_full` (sticky); ORA prefers it for enrichment background.
- **`robust_median` gamma**: median anchor now excludes zero-expression
  genes in the reference (same mask as EB); sparse data no longer pulls
  `base_gamma` toward 1 via `(eps/eps)`.
- **Size-factor U/S**: zero-total cells keep factor=1 (not `target/1e-8`).
- **`extract_gene_lists` / `_expand_gene_list_input`**: RangeIndex tables
  without a gene column no longer treat `logFC` as gene IDs (return empty +
  warning).
- **`diagnose_design`**: missing/wrong `sample_col` is a warning (not “no
  sample_col provided”); `workflow_preset="pseudobulk_report"` only when
  samples/group ≥ mixed-model minimum (avoids recommending permutation
  while also warning against it).
- **gseapy Enrichr organism**: map `mouse`→`Mouse` / `human`→`Human`;
  organism-less fallback logs a loud warning.
- **GSEA**: Entrez-style numeric index accepted; log when both `logFC`
  and `active_score` exist and default rank is logFC.
- **`expand_enrichment_genes`**: split genes on `;` or `,`.
- **`copy_input=False`**: docstring + runtime warning when the caller's
  object is mutated in place.
- **MixedLM diagnostics export**: `logFC_method` and
  `n_genes_logFC_mixedlm_sign_discordant` from `de_df.attrs` are now copied
  into `adata.uns["scatrans"]["diagnostics"]["mixed_model"]` for both
  `active_score` and `differential_expression` (previously only logged).
- **Permutation DE matrix matches observed**: each permutation re-resolves
  `layers['counts']` and forwards `min_counts_per_gene=pydeseq2_min_counts`
  into `_run_de_wrapper`, so null DE uses the same count source as the main
  PyDESeq2/Memento path (not post-aggregation `.X` = U+S). Fixes invalid
  `active_score_fdr` under recommended `store_raw_counts` + pseudobulk.
- **`subset_col` / `subset_values` label normalize**: numeric /
  CSV-style `"1.0"` labels match the same way as `groupby` contrasts.
- **`de_preprocess='normalize_log1p'` on PyDESeq2 path**: skipped (with
  warning) when `skip_auto=True` so counts are not log-transformed before
  DESeq2.
- **`uns['log1p']` with max>20**: trust the marker for non-integer data
  (high-depth / bulk-like log matrices) instead of clearing it and risking
  double `log1p`; still reject when the matrix looks raw + library-size
  dominated (stale marker).
- **DE label Categorical defense**: MixedLM / Memento / perm inject labels
  via `_as_contrast_categorical` (float `1.0` ↔ `"1"`).
- **`filter_active_genes` unknown preset message**: lists `significant`
  and aliases.
- **`strict_pydeseq2_counts` gap for aggregated `layers['counts']`**:
  `_pseudobulk_with_layers` now records pre-aggregation count-likeness for
  every aggregated layer (`pb_layer_is_count_like`, plus
  `pb_counts_is_count_like` for the `counts` layer). PyDESeq2 and
  `_resolve_aligned_raw_counts` honor that flag so a non-count matrix stored
  under `layers['counts']` cannot pass the safety net after `np.round()`
  (previously only `.X` / `pb_x_is_count_like` was protected).
- **MixedLM `logFC` is sample-aware**: effect size is the scanpy-style log2FC
  of *mean of per-sample means* within each condition (equal weight per
  biological sample), not a cell-weighted group mean that a large sample can
  dominate. `mixedlm_coef` remains the LMM fixed-effect coefficient that
  `p_val` tests; `attrs['logFC_method']` /
  `n_genes_logFC_mixedlm_sign_discordant` document the dual statistics.
- **`active_score(..., show_plot=True)`** after the `tl` package split used
  `from . import pl` (resolved to missing `scatrans.tl.pl`) and silently
  skipped plotting. Now imports `scatrans.pl` correctly.
- **`PipelineResult` read-only semantics** (dict-subclass edge cases):
  - `copy.copy` / `copy.deepcopy` / pickle via `__copy__` / `__deepcopy__` /
    `__reduce__` (all pickle protocols; no `__getstate__`/`__setstate__` —
    once `__reduce__` is defined those hooks are never called)
  - **`result |= {...}`** no longer silently mutates via C-level
    `dict.__ior__` (raises `TypeError`)
  - **`result | other`** returns a **new mutable** `dict` (left operand
    unchanged)
  - **`result.copy()`** matches **`to_dict()`** (mutable plain `dict`);
    `copy.copy(result)` still returns a read-only `PipelineResult`
- **`run_default_pipeline` `meta` now includes diagnostics**: previously the
  pipeline read `adata.uns["scatrans"]` only for a log branch, then overwrote
  a same-named `meta` variable with just version/organism. `result.meta`
  now merges the nested `diagnostics` block and selected run flags so the
  docstring / CHANGELOG promise matches runtime.
- **Memento DE `.attrs` after reindex**: `_run_memento_de` now re-assigns
  `n_genes_not_returned_by_memento` / `n_genes_missing_pval` after
  `reindex`/`fillna` instead of relying on experimental pandas
  `DataFrame.attrs` propagation (which can silently drop diagnostics).
- **`filter_active_genes` numeric validation**: residual / FDR /
  `effective_gamma_*` / `delta_variance_min` cutoffs now use the same
  `_coerce_numeric_cutoff` path as `active_score_cutoff` / `pval_cutoff` /
  `logfc_cutoff` (clear `ValueError` on non-numeric input; `None` still
  allowed for optional FDR / optional bounds).
- **`_compute_perm_velocity_delta`**: removed no-op if/else that called the
  same estimator on both branches; both tracks still share
  `_compute_velocity_delta` (layers encode the track).
- **`active_score` mode branch**: defensive `else: raise AssertionError` if
  an unhandled `mode` reaches velocity estimation (avoids silent all-NaN
  `gamma_ref` if a new mode is added without wiring).
- **`gseaplot` fallback RES**: removed incorrect min-max scaling of the
  approximate running enrichment score to [0, 1], which destroyed sign and
  contradicted negative NES annotations. Fallback now plots the signed
  weighted KS curve (and warns when precomputed `gsea_details` are missing).
- **`enrich_dotplot` multi-cluster term selection**: no longer applies a
  global positional `.head()` after per-cluster sampling that could drop
  entire later clusters; keeps a per-cluster union as documented.
- **`enrich_vennplot`**: full exclusive-region counts for 3-set diagrams;
  4-set warns that only exclusive counts are labeled (prefer upset).
- **`bias_diagnostic_plot`**: document and annotate that the left-panel
  trend is length-only 1D, while the real Huber correction uses
  length + intron number.
- **Cross-group enrichment p-adjust**: `run_go(..., adjust_across_all=True)`
  and `compare_enrichment(..., adjust_across_clusters=True)` now re-adjust
  with the same `p_adjust_method` as the sub-calls (via kwargs; default
  `fdr_bh`), instead of always hardcoding Benjamini–Hochberg.
- **PyDESeq2 uses `counts=` / `layers['counts']`**: count matrix for DESeq2
  no longer always comes from `.X`. Aligned `counts=` is preferred; when
  `use_pseudobulk` + `pydeseq2` and a `counts` layer exists, pseudobulk
  aggregates that layer into `.X` so log1p `.X` is not mistaken for counts.
- **MixedLM BH NaN safety**: non-finite Wald/LRT p-values are neutral-filled
  *before* `multipletests`; a single NaN no longer collapses all `p_adj` to 1.
- **Built-in `significant` list scale**: uses
  `PSEUDOBULK_FILTER_DEFAULTS` (residual > 0.05, active_score ≥ 5, …) when
  `is_pseudobulk=True`, matching `filter_active_genes(preset="pseudobulk")`.
- **Huber residual for unannotated genes**: after a successful fit, genes
  missing length/intron features get median-centered delta (not residual=0).
- **`velocity_delta_layer` metadata**: cell-level path correctly reports
  `size_factor_normalized_spliced_unspliced` (always normalized).
- **Default mouse gene features**: prefer `mouse_2020A_...` over
  lexicographic `Mus_musculus.GRCm39...`.
- **ORA term-count diagnostics**: `n_terms_tested` /
  `n_terms_size_excluded` replace the misnamed “filtered” counter; legacy
  key kept as alias of tested count.
- **Permutation failure vectors**: failed shuffle replicates return length
  `n_vars` (not `n_obs`).
- **MixedLM false “failed fits”**: no longer discard genes solely because
  statsmodels reports `converged=False` (common when random-effect variance
  is on the boundary / singular `cov_re`). Results are kept when the target
  condition coefficient and Wald p-value are finite; LRT falls back to Wald
  when log-likelihoods are non-finite. Fixes flaky reverse-contrast tests on
  small paired designs.
- **Permutation method note**: metadata now states that γ/DE/residual are
  recomputed under shuffled labels (layers fixed), not that gamma is frozen.
- **`.uns["scatrans"]` merge**: non-sticky keys from prior runs are cleared;
  `None` means “feature off” and removes the key (no sticky `sample_col` etc.).
- **Group label `"1.0"` strings**: `_normalize_group_label` maps CSV-style
  integer floats to `"1"` / `"2"` like true floats.
- **Advanced precomputed Mu/Ms**: after size-factor rewriting U/S, precomputed
  moments are discarded and recomputed (with warning).
- **Memento `counts=` alignment**: matrices go through the same shape/name
  coercion as PyDESeq2; misaligned counts raise clearly.
- **MixedLM `logFC`**: sample-aware (mean of per-sample means) scanpy-style
  log2FC for cutoffs; LMM coefficient stored as `mixedlm_coef` (see Unreleased
  Fixed for the cell-weighted → sample-aware correction).
- **Filter presets**: `effective_gamma_min/max` default to `None` (no silent
  drop when `show_effective_gamma=True`).
- **`differential_expression`**: default `pb_use_total_for_x=False` (do not
  silently DE on U+S total when velocity layers exist).
- **Enrichment `_apply_p_adjust`**: NaN-safe (finite-only multipletests).
- **Empty `significant` UX**: clearer warnings pointing to `filter_active_genes`.
- **Docs**: `docs/api/index.md` no longer claims `generate_gene_features_main`
  is importable from the top-level `scatrans` package.
- **mypy clean** under `mypy src/scatrans --ignore-missing-imports` (union
  narrowing for AnnData/matrices, `Path` vs `str`, heterogeneous
  `load_info` dicts, pl size-legend numerics, etc.).
- **Matrix union-type helpers** in `_utils` (`_dense_expression_matrix`,
  `_matrix_copy`, `_matrix_shape`, `_matrix_sum_axis0/1`,
  `_matrix_row_subset_sum_axis0`, `_as_var_dataframe`) used from `_de`,
  `_velocity`, `tl.active`, and pseudobulk paths so AnnData ``.X`` /
  ``.layers`` wide unions no longer need per-line mypy ignore. Also
  replace ``matplotlib.cm.viridis`` with ``plt.get_cmap("viridis")``.

## 2026-07-05

### Fixed
- **`run_gsea` made downstream `DataFrame` operations pathologically slow**: the
  per-term running-enrichment-score curves stored in `res_df.attrs["gsea_details"]`
  (tens of millions of floats for a genome-wide ranked list against thousands of
  gene sets) were deep-copied by pandas' `NDFrame.__finalize__` on essentially
  every subsequent `DataFrame` operation (`.head()`, `.copy()`, slicing, column
  assignment), including inside `scat.pl.enrich_dotplot` and `scat.pl.gseaplot`.
  This made those two plotting functions appear to hang indefinitely (in practice:
  several minutes) on real GSEA results, and made even a plain `gsea_res.head()`
  slow. `gsea_details` and `ranking` are now wrapped in a small dict subclass
  whose `__deepcopy__` is an O(1) identity return (safe: these payloads are
  write-once/read-only after `run_gsea` returns). `enrich_dotplot`/`gseaplot`
  on a real ~3700-term result went from indefinite/minutes to <0.1s / ~6s.
- **`run_gsea` returned several numeric columns (`ES`, `NES`, `pvalue`, `p.adjust`,
  `FWER_pval`, `Tag_percent`, `Gene_percent`) as `object` dtype** instead of
  `float`, inherited as-is from `gseapy`'s `res2d`. Now coerced explicitly via
  `pd.to_numeric`. Contributed to (but was not the root cause of) the hang above.

## 2026-07-04

### Added
- **`scat.pl.volcano_plot(style=...)`**: ggVolcano-inspired styles from
  [BioSenior/ggVolcano](https://github.com/BioSenior/ggVolcano) — ``style="ggvolcano"``
  (teal/grey/orange Up-Down-Normal, theme_bw, FDR labels) and ``style="gradual"``
  (gradient by ``-log10 FDR``). Default ``style="auto"`` keeps the previous look.
  Documented in README §3.4 and API reference.

### Fixed
- **PyDESeq2 pseudobulk tests**: use ``pb_x_layer="counts"`` + ``pb_use_total_for_x=False``
  (``spliced+unspliced`` sums are non-integer and correctly fail ``strict_pydeseq2_counts``).
- **MixedLM edge-case test**: design meets ≥4 samples/group after stricter mixed-model gates.
- **Small-sample edge tests** (`tests/test_small_sample_edges.py`): 1–2 cells/group, all-zero genes.
- **Regression tests**: ``max_avoid_points`` volcano subsampling, numpy ``raw_gene_list`` enrichment
  universe, and ``recommend_workflow`` auto-disabling ``use_permutation`` on small pseudobulk designs.
- **README**: mixed-model small-sample guidance (≥4 samples/group); documented ``paired_replicates``
  and ``filter_active_genes(preset='significant')``.
- **`run_enrichment` / `run_kegg` DataFrame `gene_list`**: gene symbols read from index
  (or ``gene`` / ``names`` columns), not column names.
- **`run_gsea` DataFrame `ranked_genes`**: index-based ``all_results`` support.
- **MixedLM**: NaN neutral-fill on degenerate fits; composite ``condition::sample``
  random-effect groups when replicate labels are reused across conditions (``paired_replicates=True``
  for paired designs).
- **CI pytest failure on matrix legs without `pydeseq2`**: two new pseudobulk regression tests
  (`test_strict_pydeseq2_counts_rejects_log_normalized_*`) now use the same
  `@pytest.mark.skipif(importlib.util.find_spec("pydeseq2") is None, ...)` guard as
  `tests/test_de_backends.py`, instead of relying on production-code check ordering.
  Restored PyDESeq2 `ImportError` (missing dependency) ahead of data-validation `ValueError`
  in `_run_de_wrapper`, so users without `pydeseq2` see the install hint first.
- **Pseudobulk `strict_pydeseq2_counts` check ran on already-rounded data**: `_pseudobulk_with_layers`
  always rounds aggregated sums to integers, so the PyDESeq2 count-likeness check in
  `_run_de_wrapper` (which inspected the rounded pseudobulk `.X`) could never detect that the
  underlying per-cell source (e.g. a `pb_x_layer` pointing at log-normalized data) was not raw
  counts. The check now runs on the pre-aggregation, pre-rounding source matrix inside
  `_pseudobulk_with_layers` and the verdict is carried via `adata.uns["pb_x_is_count_like"]` to
  `_run_de_wrapper`, so `strict_pydeseq2_counts=True` correctly rejects non-count pseudobulk input.
- **`de_preprocess="auto"` false "already log-normalized" detection regressed by real cell
  heterogeneity**: the per-cell library-size CV heuristic added to detect raw counts when
  `uns['log1p']` is missing (e.g. after `anndata.concat()`, which drops `.uns`) could misfire on
  correctly log-normalized data from heterogeneous cell populations (different cell types/states
  varying in expression breadth inflate per-cell CV even post-log1p), triggering a spurious
  second `normalize_total` + `log1p` pass that systematically compresses effect sizes. Added a
  cross-gene mean-variance dispersion check (`_x_gene_dispersion_looks_raw`), which is not
  confounded by cell-level heterogeneity, and now require it to corroborate the library-size CV
  signal before concluding data still needs normalization.

### Documentation
- README: noted that `anndata.concat()` drops `uns['log1p']` and recommends re-setting the marker
  or passing `de_preprocess="none"` explicitly after combining pre-normalized samples.

## 2026-07-03

### Changed (user-visible default behavior)
- **`active_score()` built-in `significant` list** now uses the same default thresholds as
  `filter_active_genes(preset="heuristic")`: `logFC > 0.35`, `unspliced_excess_residual > 1.0`,
  `active_score >= 55`, `active_score_fdr < 0.25`, plus `p_adj` / `unspliced_excess_fdr` cutoffs.
  Re-running analyses with defaults may return a **different** significant gene set than the
  2026-06-20 release (typically more genes when signal is present; aligns with the documented
  post-hoc workflow).
- **`active_score(logfc_cutoff=...)` default** lowered from `0.5` to `0.35` to match the heuristic
  preset (only affects the built-in significant mask and metadata; ranking in `all_results` unchanged).
- **`gamma_method="empirical_bayes"` + `prior_weight`**: fixed a numeric floor so `prior_weight` in
  the usual tuning range (0.5–5.0, including the default 5.0) now changes `count_pseudocount` and
  shrinkage weights instead of being pinned at 1.0. EB gamma values may differ from the 2026-06-20
  release at the same `prior_weight`.

### Fixed
- **`scat.pl.gseaplot`**: RES curve / hit ticks and the bottom ranked-metric bar now share the same
  gene order by preferring `gsea_result.attrs["ranking"]` over caller-supplied row order.
- **`scat.pl` robustness**: placeholder figures for empty or incomplete volcano/comet inputs;
  `bias_diagnostic_plot` validates external `axes`; `active_genes_heatmap` default `show=True` no
  longer hits a Python `UnboundLocalError` on `plt`.
- **PyDESeq2 pseudobulk DE**: log warning + `de_df.attrs` diagnostics when genes are skipped by
  `min_counts_per_gene` or marked NaN by DESeq2 independent filtering (neutral fill is not
  "tested and non-significant").
- **Memento DE**: log warning + `n_genes_not_returned_by_memento` when memento drops genes
  internally; reindexed neutral rows are documented in diagnostics.
- **`restore_raw_counts`**: reject `layers["counts"]` restore when `raw_gene_list` order differs
  from current `var_names` (same guard as `adata.raw`).
- **`active_score` pseudobulk**: `pb_x_layer="X"` now means `adata.X`, matching
  `differential_expression()`.
- **`_velocity._estimate_eb_prior_from_reference`**: removed unreachable trim fallback branch;
  trim-skipped path labeled `empirical_bayes_median_mad`.
- **`_utils._get_group_mean`**: removed redundant sparse/dense branches.

### Added
- Shared `HEURISTIC_FILTER_DEFAULTS` in `tl.py` (single source for heuristic preset + built-in
  significant mask).
- Tests: gseaplot ranking alignment, `prior_weight` EB sensitivity, significant vs heuristic
  filter parity, PyDESeq2/Memento diagnostic paths, `restore_raw_counts` order guard,
  `active_genes_heatmap` default show, `pb_x_layer="X"` sentinel.

### Documentation
- README built-in `significant` section updated to match `HEURISTIC_FILTER_DEFAULTS`.

## 2026-07-02

### Fixed
- **compare_enrichment / concat_compare_results metadata**: `attrs["clusters"]` now lists only clusters that contributed rows to the combined table (skipped, failed, and empty per-cluster runs remain in `per_cluster` diagnostics only). Fixes ghost cluster names in both the main compare API and the concat wrapper.
- **DE schema validation**: `_run_de_wrapper` validates that all backends return `logFC`, `p_val`, `p_adj` with at least one finite value per column.
- **MixedLM robustness**: near-constant genes use variance threshold; non-converged fits and missing condition coefficients are counted as failed fits instead of guessing the second coefficient; `failed_fit_rate` added to result attrs with percentage in warning log.
- **DE warnings**: selective `_de_warning_context()` suppresses deprecation/future noise only (scanpy/PyDESeq2/MixedLM/BH), no longer blanket `ignore` on all warning categories.
- **Memento audit column**: native adjusted p-values preserved as `memento_p_adj_native` when returned by memento-de; package `p_adj` still uses BH for cross-backend consistency.
- **DE edge-case tests**: new `tests/test_de_edge_cases.py` (schema validation, constant-gene MixedLM failure counting, scanpy direction agreement, all-zero gene finiteness).
- **Diagnostics / docs**: `failed_fit_rate` exposed in `active_score` mixed-model diagnostics and `differential_expression` metadata; README adds a short DE backend decision guide.
- **copy_input performance**: `active_score` and `differential_expression` now honor `copy_input=False` — combined obs filters (subset + target/reference) perform at most one `AnnData.copy()` when `copy_input=True`, and zero when `copy_input=False` and no obs filtering is required (previously an unconditional `[keep_mask].copy()` always ran).
- **filter_active_genes permissive mode**: default/permissive thresholds for `pval_cutoff`, `active_score_fdr_cutoff`, and `unspliced_excess_fdr_cutoff` now use `float("inf")` instead of `1.0`, so genes with adjusted p-value or permutation FDR exactly equal to 1.0 are no longer silently dropped (strict `<` vs `1.0` bug).
- **CI lint**: removed unused `import scanpy as sc` from `tl.py` and `_permutation.py` (leftover from permutation refactor); fixed `test_enrich_api.py` formatting.
- **CI tests**: `test_pp_bias_cli` GTF generator tests now `pytest.importorskip("gtfparse")` so base installs without `scatrans[gene_features]` skip instead of failing.

### Added
- Regression test `test_filter_active_genes_permissive_keeps_padj_one`.

## 2026-06-27

### Added / Improved
- Clarified and documented the `gamma_method="empirical_bayes"` implementation as **hierarchical (分层) gamma estimation** for the reference U/S ratio (README keeps the CN term; source now English-only).
- Stronger emphasis on "always pass explicit target_group/reference_group".

### Changed / Fixed (critical)
- **Bug 1**: Eliminated dead code — `tl.py` now calls the canonical `run_permutation_test(...)` in `_permutation.py` instead of duplicating the Parallel loop. Removed ~duplicated logic and the maintenance trap. `valid_expr` is passed explicitly for consistent behavior.
- **Bug 2**: Fixed double normalization (double log1p) in permutations. When `de_preprocess="normalize_log1p"` (or auto that applies), the value passed to permutation tasks is forced to "none" so that perm copies of the already-transformed adata are not re-normalized. Prevents systematically biased FDR.
- **Scientific Error 1**: Fixed EB gamma: `sigma2` in `_apply_empirical_bayes_gamma` now correctly includes the `n_ref` factor: `1.0 / (n_ref * U_r + c) + ...`. This was causing n_r-fold over-estimate of observation noise and excessive shrinkage (especially bad for the small-ref case EB is meant to help). `n_ref` is computed from r_mask in the caller.
- **Scientific Error 2**: Clarified `robust_median` docs in code/README: it is a heuristic variant of `heuristic_shrink` (different base_gamma estimator) and is **not** Bayesian/EB/hierarchical. Renamed descriptions to prevent user confusion.
- **Design fixes**:
  - Tightened Memento raw counts check from `>=` to exact `== n_vars` + `var_names` equality (prevents misaligned HVG/raw usage).
  - Renamed shadowing local `ad = ...` in `active_score_simple` / `differential_expression_simple` (avoids hiding `import anndata as ad`).
  - Made `min_cells_per_sample` private (`_min_cells_per_sample`) + doc note (was public but did nothing).
  - Removed all Chinese comments ("分层") from source (tl.py, _velocity.py); retained in README only.
  - Replaced risky bare `except TypeError` for PyDESeq2 design_factors/design compat with explicit `_pydeseq2_uses_design_factors()` using `importlib.metadata` version check.

- Reduced anndata category storage log noise during internal DE/perm (narrow logger level bump).
- All tests + targeted EB/perm/explicit-norm cases pass after fixes.

### Additional fixes (round 2)
- **Scientific Error 3**: `generate_gene_features_from_gtf()` now computes **true exon union length per gene** (merge overlapping intervals) instead of naively summing all exons across all transcripts. Prevents ~N_transcript-fold overestimation of gene_length for multi-isoform genes (affects only users who generate their own tables; bundled .parquet files are unaffected).
- **Scientific Error 4**: `logFC` is now normalized toward consistent **log2 scale** across backends inside `_run_de_wrapper`:
  - wilcoxon, mixedlm, memento: divided by ln(2)
  - t-test / PyDESeq2: left as native log2
  - Updated docstring. Makes `logfc_cutoff` semantically comparable.
- **Bug 3**: `_pseudobulk_with_layers` now uses a **per-run UUID-based private separator** (instead of fragile "||") to build internal keys. Completely eliminates split errors when sample names contain "||".
- **Bug 4**: Removed redundant `import warnings as _w` inside `with warnings.catch_warnings()` in `_fit_huber_bias_correction`.
- **Design 6**: `pval_cutoff` deprecation warning now fires **on every use** of the legacy name (previously only when != 0.05).
- **Design 7**: `run_go(ontology="CC"/"MF")` now emits a clear INFO log explaining that only BP is bundled and the others require gseapy + network.
- **Design 8**: Made the "max > 50" heuristic in `_prepare_log_normalized_expression` (mixed model prep) more robust: checks for negatives, uses lower threshold (20), better warning message.
- **Design 9**: `valid_expr` is now **explicitly passed** from `tl.py` into `run_permutation_test` (no more hidden reliance on adata.var after the fact).

### Post-review hardening
- **Fragility fix (high)**: Added explicit schema validation + safe column access + clear warning in `_run_memento_de` for expected 'de_coef'/'de_pval' from memento.binary_test_1d. Prevents silent fallback (or crash) if upstream memento-de changes column names/structure. Updated optional dep pin to "memento-de>=0.1.0,<0.3.0".
- **Cleanup + consistency (high)**: `run_permutation_test` now owns the small-space FDR decision (use_fdr=False + disabled_reason="small_permutation_space" when n_perm < 100). Removed vestigial dead `if not perm_use_fdr` and useless max_perm check/assign in tl.py. `disabled_reason` (and `perm_disabled_reason`) now properly returned and stored in adata.uns["scatrans"] metadata.
- **Diagnostics improvement**: MixedLM per-gene fits now count genes hitting the neutral-except fallback (`n_genes_failed_fit`). Recorded in diagnostics["mixed_model"] (active_score) and DE metadata (differential_expression). Warning emitted when >0 so users are not unaware of silent neutral (delta_var=0, p=1) genes.
- Only confirmed high-impact issues from the review list were addressed; medium/nuance items (e.g. EB small-ref prior, advanced fallback diag completeness) were already mitigated by existing diagnostics/fallbacks or not correctness bugs.

All new issues addressed. Full test suite green.

## 2026-06-20

### Added / Changed
- `filter_active_genes` now accepts `logfc_direction="up"|"down"|"both"` (default remains `"up"` for backward compatibility and "active" semantics).
  - `logfc_cutoff` is interpreted as a positive magnitude in all modes.
  - `"down"`: selects logFC < -cutoff (downregulated genes from differential_expression results).
  - `"both"`: selects |logFC| > cutoff.
  - Sorting for pure-DE tables is now direction-aware (most-negative-first for down, largest |logFC| for both).
  - This directly supports the common request for downregulated candidates in standalone DE workflows.
- Updated docstrings, tests, and examples.

## 2026-06-19

### Added
- `run_gsea(ranked_genes, gene_sets=..., nperm=..., ...)` — pre-ranked GSEA (via gseapy.prerank wrapper).
  Reuses the same gene-set loading, `gene_case`, diagnostics, and `.attrs` system as ORA.
  Returns DataFrame with `NES`, `ES`, `pvalue`, `p.adjust`, `leading_edge`, etc.
  Optional dependency: `pip install "scatrans[gsea]"`.
- `scat.pl.gseaplot(ranked_genes, gsea_result, term=...)` — classic GSEA running enrichment score plot.
  Automatically uses pre-computed RES curves + hits stored in `run_gsea` results (`.attrs["gsea_details"]`).
- `enrich_dotplot` now auto-detects GSEA results (defaults `x="NES"`, uses diverging colormap when `color_by="NES"`).
- Added `gsea` extra in `pyproject.toml`.

### Changed
- Minor internal cleanups and test coverage for the new GSEA path.
- All new functions follow the existing consistent signatures (`ax=`, `use_style=`, `save_path=`, etc.).

## 2026-06-18

### Added
- **Independent permutation statistics for unspliced excess**: `unspliced_excess_pval` and `unspliced_excess_fdr` (one-sided test on bias-corrected `unspliced_excess_residual`). Computed alongside existing `active_score_pval` / `active_score_fdr` when `use_permutation=True`.
- New parameter `unspliced_excess_fdr_cutoff` (default 0.05) for the built-in `significant` gene list and `filter_active_genes`.
- `filter_active_genes` parameters `unspliced_excess_residual_cutoff` and `unspliced_excess_fdr_cutoff`; heuristic/pseudobulk presets updated accordingly.
- `adata.uns["scatrans"]["significant_criteria"]` metadata documenting the built-in significance conjunction.

### Changed
- **Terminology**: primary result columns renamed from velocity to unspliced/nascent excess:
  - `unspliced_excess_delta` (was `velocity_delta_raw`)
  - `unspliced_excess_residual` (was `velocity_residual`)
  - Legacy `velocity_*` columns remain in `adata.var` as deprecated aliases.
- **Built-in `significant` gene list** now requires:
  - `logFC > logfc_cutoff`, `p_adj < pval_cutoff`, `unspliced_excess_residual > 0`, `unspliced_excess_fdr < unspliced_excess_fdr_cutoff`
  - `active_score` is no longer used for significance (ranking/visualization only).
  - Without `use_permutation=True`, the built-in `significant` list is empty (logged warning).
- Plotting functions accept primary or legacy column names; axis labels updated.
- README rewritten for the new significance model and column names.

### Deprecated
- `active_fdr_cutoff` (no longer used for built-in significance; use `unspliced_excess_fdr_cutoff`).
- `velocity_residual_cutoff` in `filter_active_genes` (use `unspliced_excess_residual_cutoff`).

## 2026-06-14

### Added (enrichment module — major paper-readiness upgrade)
- `run_go(ontology="BP"|"CC"|"MF"|"ALL", ...)` — direct wrapper analogous to clusterProfiler `enrichGO`. Supports `adjust_across_all=True` for a single BH correction across all GO terms when using "ALL".
- `save_enrichment_report(res, prefix=..., save_excel=True, save_csv=True, save_tsv=True, save_metadata=True, save_term_gene_table=True)` — one-call export of main table, term-gene long table (via `expand_enrichment_genes`), and rich `metadata.json` + xlsx sheet. Auto-creates parent directories. List columns (e.g. `Genes_list`) are sanitized to `;` strings for clean export.
- `expand_enrichment_genes(res)` — expands the `Genes` (semicolon) column into a long-format Term–Gene table (one row per gene). Preserves `Ontology` column when input came from `run_go(..., "ALL")`.
- Rich provenance in every result `.attrs` (success and empty):
  - `analysis_info`: package, version, timestamp, module
  - `gene_set_info`: `requested`/`resolved`, `requested_source` vs `actual_source` ("bundled", "gseapy", "gmt", "dict"), `library_name`, `n_terms`, `n_unique_genes`
  - `universe_info`: full details of background handling (provided size, restricted, dropped_by_annotation, force_universe, mapping counts)
  - Empty results now carry `reason` ("gene_list_empty", "universe_empty", "no_term_overlap_after_filters", ...) + the above fields so users can diagnose why nothing came back.
- New `run_enrichment` / `run_kegg` / `run_go` parameters: `padj_cutoff` (preferred modern name), `include_gene_list` (adds `Genes_list` python-list column), `adjust_across_all`.
- `list_bundled_gene_sets()` now clearly documents the 2026 organism-specific defaults.
- Improved low-mapping-rate warning (includes input examples + gene-set examples).
- `background` is now a documented deprecated alias of `universe`; passing both raises immediately.
- All empty-result DataFrames preserve consistent columns (including optional `Genes_list` when requested) and full diagnostic attrs.

### Changed / Improved
- `_load_gene_sets` now returns `(term_to_genes, term_to_desc, load_info)` so `actual_source` is always recorded accurately (even on gseapy fallback after bundled attempt).
- `run_kegg` fully synchronized with new parameters (`padj_cutoff`, `include_gene_list`, etc.).
- `enrich_dotplot` (pl.py) and various tl.py flows updated for new columns/attrs.
- README and docstrings extensively updated with manuscript-export examples, `run_go`, provenance details, and `adjust_across_all` guidance.
- Full test coverage for new paths (per-ontology attrs, within_ontology p.adjust, save+tsv+dir creation, expand with Ontology, dual-cutoff warning, etc.). All tests pass.

## 2026-06-09

### Added
- **Rich runtime diagnostics**: `active_score` now automatically computes global unspliced fraction (via integrated `qc.unspliced_global`), captures detailed bias-correction fit results (coefficients, n_genes_used, fallback status), stores per-gene `effective_gamma`, and records everything under `adata.uns["scatrans"]["diagnostics"]`. A concise run summary is logged at completion.
- New public helper `scat.pl.velocity_phase_portraits(adata, genes, groupby=...)` for quick visual inspection of U vs S relationships on top hits.
- `examples/real_data_template.py` — heavily commented, non-runnable but copy-adaptable template demonstrating the full recommended real-data workflow, QC, diagnostics inspection, and publication plotting.
- Explicit documentation of the permutation approximation (velocity layers fixed from original data; only labels shuffled) in code metadata, logs, and the new "Choosing mode" section of the README.
- `effective_gamma` column is now added to `adata.var` (and included in result tables when present) for transparency of the gamma used in the delta calculation.
- Mixed model support (`use_mixed_model=True` + `sample_col`): statsmodels LMM (~ condition + (1 | sample)) as cell-level replicate-aware DE backend (lightweight Python analogue to dreamlet/variancePartition/dreampy LMM + Libra mixed options). Replaces scanpy/pydeseq2 p/logFC when enabled.
- Delta Variance: `delta_variance` (condition-attributable variance fraction, 0-1, variancePartition-style) and `delta_var_pval` (LRT) computed during mixed fit; always surfaced in `all_results` / adata.var / diagnostics when mixed used.
- New `active_score` options: `use_delta_variance_pval` (bool) + `delta_var_pval_cutoff` to optionally include the delta LRT pval as supplementary filter in significant gene selection.
- Full backward compat; mixed path documented vs. pseudobulk; guidance + references to Libra, dreampy, NEBULA, dreamlet in README.
- Tests + direct verification cover mixed, delta col, filter option, incompatibility with pseudobulk, and no regression on legacy paths. All tests pass.
- Enhanced `README.md` with real-data workflow pointers and stronger emphasis on inspecting diagnostics.
- `scat.pl` now documents the new phase-portrait helper; all existing `ax=` support preserved.
- Internal: `_fit_huber_bias_correction` and velocity helpers now return extra fit/quality information (used for the new diagnostics) while preserving full backward compatibility of public results.

### Changed / Improved
- Major usability & paper-readiness upgrade to diagnostics, metadata, and user guidance.
- `qc.unspliced_global` is now called automatically inside `active_score` (result stored); the function remains directly usable as a diagnostic (`scat.qc.unspliced_global(adata)`).
- Added prominent "Choosing `mode`: heuristic vs advanced (and common pitfalls)" section + decision guide to README.
- **Major internal refactor** (2026-06-09): Core logic in `tl.py` (`active_score`) was extracted into private supporting modules (`_utils.py`, `_de.py`, `_velocity.py`, `_permutation.py`, plus bias correction in `pp_bias.py`). The public `active_score` function is now a thin, readable orchestrator while preserving 100% identical behavior, return values, and side effects on `adata`.
- Logging discipline: Library code in `pp_bias.py` and the gene-features generator now uses the `scatrans` logger instead of direct `print()` calls with emojis. CLI entrypoint configures basic logging for user-friendly output.
- Package data access (`add_gene_features`, etc.) now uses `importlib.resources` (with backport for Python < 3.9) for robustness across wheel, sdist, and editable installs.
- Plotting module docstrings and a few source comments cleaned of exaggerated language.
- `set_style` and plot functions now produce more consistent, vector-friendly output by default (pdf/ps fonttype 42, clean spines, etc.).
- README completely rewritten in calm, scientific English with detailed parameter tables, plotting settings, and usage guidance. All hype language removed.
- Test suite significantly expanded (heuristic + permutation, layer remapping, enrichment, plotting headless, error paths, etc.). All tests pass when using local source.

### Fixed
- `pydeseq2` is now properly declared as an optional dependency under the `pseudobulk` extra (was previously only imported dynamically).
- Various minor style and unused-variable issues addressed via ruff.
- Namespace pollution in `scat.*` reduced (internal modules are still importable for advanced use but top-level `dir(scat)` is cleaner).

### Deprecated / Notes
- The previous "review fixes applied" comment in `tl.py` was removed as part of the refactor.

## Earlier

Pre-refactor baseline introduced the dual-track (heuristic/advanced) engine, kb_python layer support, permutation testing, and the current public API surface. See git history and the original README for prior changes.