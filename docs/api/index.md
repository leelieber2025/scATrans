# API Reference

```python
import scatrans as scat
```

Public surface: top-level names in `scatrans.__all__`, plus `scat.pl` and
`scat.qc` (scanpy-style submodules). Other internal modules are not part of the
stable API. Narrative usage: {doc}`../user_guide/index`. Output semantics:
{doc}`../statistical_guidance`. Import stability: {doc}`../api_stability`.

## Core: scoring, filtering, DE

`partition_de_by_mechanism` is the recommended primary entry point (returns
{class}`~scatrans.PartitionResult`). `active_score` is the lower-level residual
and scoring engine; `differential_expression` is the DE path without nascent
layers. Scope and deprecated composite discovery ranking: {doc}`../faq`.

**Optional kwargs (`partition_de_by_mechanism`):**

| Parameter | Default | Effect |
|-----------|---------|--------|
| `add_nascent_score` | `False` | When `True`, append **detection** columns from {func}`~scatrans.nascent_activity_score` (`nascent_poisson_z`, `dlog_*`, `de_reproducible` / `de_repro_frac`). **Decoupled from mechanism** (residual-only labels). Fail-soft → `meta["nascent_score"]`. |
| `induction_matched` | `False` | When `True` and `gene_sets=` is set, also run {func}`~scatrans.program_mechanism_induction_matched` → `result.programs_induction_matched`. |
| `mechanism_preset` | `None` | Forwarded to {func}`~scatrans.annotate_mechanism_class` (e.g. `"high_precision"`). |
| `flag_induction_confound` | `True` | Forwarded; high-induction stabilization calls get `induction_confounded` + lower confidence. |
| `gamma_method` | `None` | Forwarded to `active_score`: `"empirical_bayes"` on cell-level, `"heuristic_shrink"` on pseudobulk (or explicit `"raw"`, `"robust_median"`). |
| `uncertainty_z_threshold` | `1.96` | Forwarded to {func}`~scatrans.annotate_mechanism_class`: demotes hard labels unless `residual/SE`, signed by the label's direction, reaches the threshold (or if SE is `NaN`) to `ambiguous` and discounts confidence. |
| `suppress_hard_labels_when_unreliable` | `True` | At low regime reliability, hard gene classes → `ambiguous`. |

**Program absolute placement** (separate call; not a partition kwarg;
package 0.11.x):
{func}`~scatrans.program_mechanism_permutation_calibrated` — requires frozen
`de=`; pass `sample_col=` (and `paired_replicates=True` for paired donors) when
replicates exist. Returns per program: `n_genes`, `observed_mean`, `null_mean`,
`null_sd`, `calibrated` ($=$ observed − null), `p_perm` (Phipson–Smyth),
`n_perm_effective`, and optional `z`. Usual absolute-placement report:
`calibrated` (+ `null_mean`); `p_perm` / `z` as needed. Use after partition
for an absolute mechanism-axis zero (see {doc}`../user_guide/workflow`,
{doc}`../method`).

In the table below "both" means `active_score` and `differential_expression` (the
low-level scorers). The convenience entry points `partition_de_by_mechanism` /
`active_score_simple` / `run_default_pipeline` instead default
`target_group`/`reference_group` to `"Disease"`/`"Control"`.

| Parameter | Applies to | Default | Options |
|-----------|-----------|---------|---------|
| `groupby` | both | `"condition"` | any `obs` column holding group labels |
| `target_group` / `reference_group` | both | `None` (required for the low-level scorers) | must be set explicitly to two values in `adata.obs[groupby]`; tutorials often use e.g. `"GA"` / `"Ctrl"` |
| `use_pseudobulk` + `sample_col` | both | `False` / `None` | On the **low-level** scorers, `use_pseudobulk=True` aggregates internally (needs `sample_col`). On `partition` / `*_simple` / `run_default_pipeline`, passing `sample_col` only turns on pseudobulk when there are **≥3 samples per group**. The returned AnnData stays cell-level; sample table is `uns["scatrans"]["pseudobulk_obs"]` |
| `pseudobulk_de_backend` | both | `"pydeseq2"` | `"pydeseq2"` (count-based DESeq2) or `"scanpy"` (rank_genes_groups on aggregated profiles) |
| `de_method` | low-level `active_score` / `differential_expression` | `"t-test_overestim_var"` | any `scanpy.tl.rank_genes_groups` method. The simple wrappers default to **Wilcoxon** (or PyDESeq2 when auto-pseudobulk fires) |
| `use_mixed_model` + `sample_col` | both | `False` | cell-level LMM with sample random intercept; needs ≥4 samples/group; `logFC` = sample-mean-of-means (not LMM coef); **incompatible with** `use_memento_de` |
| `use_memento_de` | both | `False` | method-of-moments cell-level DE (raw integer counts required); **incompatible with** `use_mixed_model` |
| `use_permutation` + `n_perm` + `perm_de_backend` | `active_score` | `False` / `100` / `"same"` | permutation FDR on unspliced excess; `perm_de_backend="fast"` trades accuracy for speed |
| `gamma_method` | `active_score` / `active_score_simple` / `partition_de_by_mechanism` | `None` (`"auto"`) | `None`/`"auto"` (`"empirical_bayes"` cell-level, `"heuristic_shrink"` pseudobulk), `"empirical_bayes"`, `"heuristic_shrink"`, `"robust_median"`, `"raw"` |
| `bias_correction` | `active_score` | `"huber_length_intron"` | `"huber_length_intron"` or `"none"` |
| `mode` | `active_score` | `"heuristic"` | `"heuristic"` or `"advanced"` (scVelo moments smoothing) |

`recommend_workflow(...)` inspects cell/sample counts and returns a
`WORKFLOW_PRESETS` suggestion for a hand-tuned `active_score` call.
`partition_de_by_mechanism` / `active_score_simple` / `run_default_pipeline`
do **not** call it. Those wrappers use a shorter rule: `sample_col` with
at least 3 samples per group → pseudobulk + PyDESeq2; otherwise cell-level
Wilcoxon. They do not turn on residual permutation.

`compare_de_across_groups(adata, split_by=..., groupby=..., target_group=...,
reference_group=..., de_kwargs={...})` runs `differential_expression`
independently within every level of `split_by` (e.g. cell type) and returns a
`CompareDEResult` (`.results`, `.up`, `.down` per level, `.summary` counts
table, `.failed` for levels DE could not run on). Pairs with
`pl.de_summary_barplot` / `pl.composition_barplot`. `assign_pseudo_replicates`
randomly splits cells within each condition into synthetic subgroups when no
real donor/individual column exists for pseudobulk `sample_col=` — these are
**pseudo-replicates, not biological replicates** (see
{doc}`../user_guide/workflow`).

```{eval-rst}
.. currentmodule:: scatrans

.. autosummary::
   :toctree: generated/
   :nosignatures:

   partition_de_by_mechanism
   PartitionResult
   datasets.load_toy
   active_score
   active_score_simple
   adaptive_active_score
   add_adaptive_score
   adaptive_weight
   labeling_anchor
   add_abundance_normalized_residual
   annotate_mechanism_class
   program_mechanism
   program_mechanism_induction_matched
   program_mechanism_permutation_calibrated
   nascent_activity_score
   threshold_sensitivity
   differential_expression
   differential_expression_simple
   compare_de_across_groups
   CompareDEResult
   assign_pseudo_replicates
   diagnose_design
   recommend_workflow
   run_default_pipeline
   PipelineResult
   filter_active_genes
   store_raw_counts
   ensure_raw_counts
   restore_raw_counts
```

**`PartitionResult` fields:** `adata`, `regime`, `gene_table`, `selected`,
`programs`, `enrichment`, `meta`, and optional `programs_induction_matched`
(when `induction_matched=True`). Useful `meta` keys: `de_source`, `select`,
`regime`, `mechanism`, `programs`, `programs_induction_matched`,
`nascent_score`, `pseudoreplication_warning`. Prefer
`result.summary()` for a program-first overview (per-gene classes are soft).
Default `run_go_enrichment=False` on partition (unlike
`run_default_pipeline`, which defaults to `True`).

### Installed defaults

These are the current keyword defaults. Recommendations elsewhere in the
docs do not change them.

| Call | Default | Notes |
|------|---------|--------|
| `partition_de_by_mechanism` | `organism="mouse"`, `logfc_cutoff=1.0`, `padj_cutoff=0.05`, `sample_col=None`, `de="builtin"`, `run_go_enrichment=False` | Cell-level Wilcoxon unless `sample_col` has ≥3 samples/group (then pseudobulk + PyDESeq2). Cutoffs used for the run are in `result.summary()`. |
| `run_default_pipeline` | `select_by="de"`, `run_go_enrichment=True`, `organism="mouse"` | Default is DE-only membership. Pass `select_by="composite"` explicitly for the deprecated proxy-aware path. |
| `filter_active_genes` | `select_by="de"`, `preset=None` | Default DE gates: padj < 0.05 and |logFC| > 1 when you do not pass cutoffs. `select_by="composite"` with no preset is permissive. |
| `add_gene_features` / enrichment | `organism="mouse"` | Pass `"human"` for human symbols. |

`filter_active_genes(results_df, preset=..., select_by=..., logfc_direction=...,
return_mask=...)` accepts `preset="heuristic"` (standard cutoffs), `"pseudobulk"`
(looser, post-aggregation), `"significant"` (replays the built-in strict mask;
requires `use_permutation=True` upstream), or `"permissive"`; or pass explicit
`*_cutoff` kwargs instead of a preset. The **default is `preset=None`** with **`select_by="de"`**, which applies DE
defaults (`padj<0.05`, `logFC>1`) when no cutoffs are given. Pass
`select_by="composite"` (or `preset="permissive"`) for the old no-cutoff path.

**`select_by`** (API default `"de"`):

| Value | Membership decided by | Proxy columns |
|-------|----------------------|---------------|
| `"de"` (**recommended**) | **DE only** (`p_adj` / `logFC`; defaults padj < 0.05 and absolute logFC > 1 when no cutoffs given) | Residual columns annotate only; they do not change membership. Sorted by `p_adj` then `logFC`. Incompatible with `preset="significant"` |
| `"composite"` (explicit opt-in; legacy) | DE gates **and** nascent/composite gates | Participate in selection — not recommended for production discovery |

### Pipeline add-ons (`run_default_pipeline`)

Optional kwargs (all default off / prior behavior):

| Kwarg | Effect | `meta` key |
|-------|--------|------------|
| `bias_method="abundance"` / `"abundance_length"` | Adds `unspliced_excess_residual_abnorm` | `meta["bias"]` |
| `adaptive_weighting=True` | Adds `adaptive_score` / `adaptive_score_pct`; `adaptive_anchor=` selects reliability anchor (`"de"` or `labeling_anchor()` / callable) | `meta["adaptive"]` |
| `select_by="de"` | Candidates from DE gates only (proxy annotates) | `meta["select_by"]` |
| `annotate_mechanism=True` | Adds `transcription_support` / `mechanism_class` / `mechanism_confidence` (confidence scaled by regime reliability) | `meta["mechanism"]` |

`run_default_pipeline` records `meta["regime"]` from
`scat.qc.regime_diagnosis` (global unspliced fraction). If the diagnostic
raises, the result is still returned. Optional add-ons skip missing
columns and record the error in `meta`; an invalid `bias_method` raises.

### Post-hoc ranking & mechanism helpers (additive; core `active_score` unchanged)

| Function | Adds / returns | When to use |
|----------|----------------|-------------|
| `add_adaptive_score` / `adaptive_active_score` | `adaptive_score`, `adaptive_score_pct` | Reliability-weighted nascent leg; `anchor=` (`"de"` or `labeling_anchor(...)`) chooses the induced-gene set used for reliability AUC |
| `labeling_anchor` | callable for `anchor=` | Metabolic-labeling truth (e.g. `new_log2fc`) instead of DE-induced genes |
| `add_abundance_normalized_residual` | `unspliced_excess_residual_abnorm` | Demote abundance / nuclear-retention artifacts (e.g. *MALAT1*) |
| `nascent_activity_score` | `nascent_poisson_z`, `dlog_unspliced` / `dlog_spliced`, `de_reproducible` / `de_repro_frac` | Pseudobulk variance-stabilized nascent **detection** score + spliced-side DE-reproducibility flag; opt-in on partition via `add_nascent_score=True` (**not** the mechanism residual) |
| `annotate_mechanism_class` | `transcription_support`, `mechanism_class`, `mechanism_confidence`, `induction_confounded` | Soft per-gene labels (**annotation only**); optional high-precision preset; suppresses hard labels at low reliability |
| `program_mechanism` | program-level DataFrame | Competitive pooling of support vs background (relative) |
| `program_mechanism_induction_matched` | program-level DataFrame | Induction-controlled program tests (preferred when induction varies) |
| `program_mechanism_permutation_calibrated` | `n_genes`, `observed_mean`, `null_mean`, `null_sd`, `calibrated`, `p_perm`, `n_perm_effective` (+ `z`) | Absolute program placement (observed − label-shuffle null; frozen `de=`; S4 index) |
| `threshold_sensitivity` | padj×logFC grid table | Report DE-list robustness instead of defending one cutoff |

See {doc}`../user_guide/advanced` and {doc}`../statistical_guidance`.

## Gene features

Used for optional bias correction inside `active_score` (length + intron
count regressed out of the raw unspliced-excess delta).

`WORKFLOW_PRESETS` is a public constant dict with keys `"explore"`, `"report"`,
`"pseudobulk_report"`, and `"nascent_focus"`. `recommend_workflow()` selects one
and returns its `active_score_kwargs` as `suggested_kwargs`; you apply them via
`scat.active_score(..., **rec["suggested_kwargs"])` (they are **not** a parameter of
`active_score_simple` / `run_default_pipeline`, which instead take `filter_preset`).
It is not autosummary'd here because it is data, not a callable.

The `generate-gene-features` console script maps to
`scatrans.generate_gene_features:main` (not re-exported on the top-level
`scatrans` package). Programmatic use is via `generate_gene_features_from_gtf()`
below, or `from scatrans.generate_gene_features import main` for the CLI
entrypoint function.

| Parameter | Function | Notes |
|-----------|----------|-------|
| `organism` | `add_gene_features` | `"mouse"` (default) or `"human"`, uses the bundled table |
| `gene_features_path` | `add_gene_features` | supply your own parquet instead of the bundled table |
| `gtf_path` / `organism` | `generate_gene_features_from_gtf` | build a custom table from a 10x/GENCODE GTF (`pip install "scatrans[gene_features]"`) |

```{eval-rst}
.. autosummary::
   :toctree: generated/
   :nosignatures:

   add_gene_features
   generate_gene_features_from_gtf
   list_available_gene_features
```

## Functional enrichment

All ORA-style functions (`run_enrichment`, `run_kegg`, `run_go`) share the
same universe-handling and gene-set-resolution machinery; `run_gsea` takes a
ranked list instead of a candidate gene list.

| Parameter | Applies to | Default | Options |
|-----------|-----------|---------|---------|
| `gene_sets` | `run_enrichment`, `run_gsea` | — | base name (e.g. `"GO_Biological_Process"`, auto-resolved per `organism`) or a full versioned Enrichr name (e.g. `"...2021"`) for a historical library |
| `organism` | all ORA/GSEA functions | `"mouse"` | `"mouse"` or `"human"` (not inferred) |
| `adata` | all ORA/GSEA functions | `None` | pass the object you called `store_raw_counts` on to auto-supply the measured-gene background/universe |
| `gene_set_source` | all ORA/GSEA functions | `"scatrans"` | `"scatrans"` (bundled) or `"enrichr"` (gseapy) |
| `ontology` | `run_go` | `"BP"` | `"BP"`, `"CC"`, `"MF"`, or `"ALL"` (with `adjust_across_all=True` for unified correction) |
| `method` | `simplify_enrichment` | `"jaccard"` | `"jaccard"` (fast, overlap-based) or `"pathway_denester"` (nested-pathway test) |

```{eval-rst}
.. autosummary::
   :toctree: generated/
   :nosignatures:

   run_enrichment
   run_kegg
   run_go
   run_gsea
   simplify_enrichment
   save_enrichment_report
   expand_enrichment_genes
   list_bundled_gene_sets
   compare_enrichment
   extract_gene_lists
   concat_compare_results
```

## Quality control (`scat.qc`)

| Function | Returns | When to use |
|----------|---------|-------------|
| `qc.unspliced_global` | float in [0, 1] | Raw global unspliced fraction; logs a warning if high |
| `qc.regime_diagnosis` | dict: `unspliced_fraction`, `reliability` [0, 1], `regime` (`ok` / `low_unspliced` / `high_unspliced`), `basis`, `message` | Pre-flight proxy **data-quality** reliability (U-shaped map of fraction → reliability). Pass `reliability` into `annotate_mechanism_class`; `partition_de_by_mechanism` always runs it; `run_default_pipeline` stores it in `meta["regime"]` and uses it when `annotate_mechanism=True` |

**Scope:** `regime_diagnosis` is the **data-quality / gamma** half of a regime
check (too little nascent signal, or too much ≈ nuclear/gDNA → gamma mis-fit).
It does **not** yet distinguish dynamic vs steady-state transcription (that
needs a velocity-magnitude signal such as `velocity_length`, pending
validation). High `reliability` means the proxy is not clearly corrupted, not
that it outperforms DE.

```{eval-rst}
.. autosummary::
   :toctree: generated/
   :nosignatures:

   qc.unspliced_global
   qc.regime_diagnosis
```

## Plotting (`scat.pl`)

Plotters accept `ax=`/`axes=` (multi-panel embedding), `save_path=`
(vector/300 dpi export with **editable TrueType text** in PDF/SVG), `show=`,
and `use_style=`; most return `(fig, ax)`. `scat.pl.savefig(fig, path)`
applies the same export contract when you save a Figure yourself. Helpers
such as `set_style`, `build_gene_membership`, and `normalize_external_de`
do not take `ax=`.

| Parameter | Applies to | Notes |
|-----------|-----------|-------|
| `style` | `volcano_plot` | `"auto"` (default; colors by `unspliced_excess_residual` when present), `"ggvolcano"` (3-color classic, with `show_counts=True` legend counts), `"gradual"` (FDR gradient); also supports decoupler-style `max_stat` / `max_sign` |
| `vmin` / `vmax` / `vcenter` | continuous plotters | Scanpy/decoupler-style color normalization (numeric or percentile strings like `"p2"`/`"p98"`, plus `TwoSlopeNorm` via `vcenter`); `kw_scatter` / `kw_bar` passthroughs |
| `context` | major plotters | `"notebook"` defaults vs `"science"` (121 mm), `"cns"` (Nature, 89 mm), `"cell"` (85 mm), all 7 pt at printed size, and `"paper"` (7.2×5.4 in, dpi=300); aliases include `"aaas"` / `"print"` / `"publication"` |
| `x` / `size_by` / `color_by` | `enrich_dotplot`, `enrich_barplot` | `x="GeneRatio"` (ORA) or `"NES"` (GSEA, auto-detected); `color_by` defaults to adjusted p-value; `enrich_barplot` supports `strip_go_id=True` and signed `NES` diverging norms |
| `show_terms` | `enrich_dotplot`, `compare_dotplot` | `int` (top N), `"auto"` (significance + count heuristic), or an explicit term list |
| `top_n` / `label_genes` / `label_repel` | `comet_plot`, `volcano_plot` | control auto-labeling; `label_genes=[...]` adds manual labels; `label_repel=False` keeps labels on their points |
| `s` / `point_scale` / `min_size` / `max_size` | comet / volcano / volcano_3d | `s=` forces fixed point size; otherwise score-based sizing with hard bounds |
| `use_style` / `set_style()` / `set_figure_params()` | all | opt-in publication style (off by default so notebooks are not surprised by global `rcParams` changes); `reset_style()` restores Matplotlib defaults |
| `pl.set_vector_friendly(bool)` / `pl.vector_friendly_context(bool)` | all dense-scatter plotters | rasterize dense point clouds on PDF/SVG/EPS export while axes/legends/text stay vector (default **on**, scanpy `_vector_friendly`-style); see {func}`~scatrans.pl.set_vector_friendly` |

`compare_dotplot` is the clusterProfiler ``compareCluster``-style multi-group
grid (groups on the x-axis, terms on the y-axis). Use it on the long table from
`compare_enrichment` / `concat_compare_results`. Prefer `enrich_dotplot` for a
single contrast or when faceting with `facet_by_cluster=True`.

`gene_upsetplot` is the **gene-level** UpSet (companion to the term-level
`enrich_upsetplot`): it shows how genes overlap across several DE results or
gene lists (scATrans or external DESeq2/Seurat/CSV tables; aliases via
`normalize_external_de`). Feed it either a `{name: de_df}` mapping (filtered
internally) or a pre-built membership matrix from `build_gene_membership`; in
the default `direction="separate"` mode each DE result contributes a
`name::up` and `name::down` set, so common-up and common-down genes appear as
their own intersection columns. `common_genes(membership, direction="up"|"down")`
or `collect_gene_sets(membership)` (per-condition lists + `common_up` /
`common_down` for any number of conditions) pull those genes out for enrichment.
Colors are fully customizable (`set_color`, `intersection_color`, `dot_color`,
`inactive_color`, `line_color`; the intersection/dot colors also accept a
per-column list to highlight specific intersections). The same color parameters
were added to `enrich_upsetplot`; `bias_diagnostic_plot`
(`raw_color`/`corrected_color`/`trend_color`) and `gamma_shrinkage_plot`
(`cmap`/`color`) are now recolorable too.

**Group-comparison plotters** (companions to `compare_de_across_groups`):
`de_summary_barplot` (up/down gene-count bars: `mode="stacked"` /
`"diverging"` / `"grouped"` / `"up"` / `"down"`), `group_stat_plot`
(violin/box/bar/strip comparison of a continuous column across groups with
Mann-Whitney/t-test pairwise significance brackets, BH-FDR corrected by
default — `return_stats=True` for the numbers), and `composition_barplot`
(100%-stacked category-share bars, e.g. `mechanism_class` breakdown by cell
type). All three auto-color `mechanism_class` labels via
`pl.MECHANISM_CLASS_COLORS` when applicable. `enrich_network_plot` draws a
term-similarity "enrichment map" for one enrichment table (Jaccard/overlap
gene-set similarity edges, built-in force-directed layout, no `networkx`
dependency).

```{eval-rst}
.. autosummary::
   :toctree: generated/
   :nosignatures:

   pl.comet_plot
   pl.volcano_plot
   pl.volcano_3d
   pl.bias_diagnostic_plot
   pl.de_summary_barplot
   pl.group_stat_plot
   pl.composition_barplot
   pl.enrich_dotplot
   pl.compare_dotplot
   pl.compare_volcano_plot
   pl.enrich_barplot
   pl.enrich_network_plot
   pl.enrich_upsetplot
   pl.gene_upsetplot
   pl.build_gene_membership
   pl.common_genes
   pl.collect_gene_sets
   pl.normalize_external_de
   pl.enrich_vennplot
   pl.gseaplot
   pl.active_score_rankplot
   pl.active_genes_heatmap
   pl.velocity_phase_portraits
   pl.gamma_shrinkage_plot
   pl.set_style
   pl.set_science_style
   pl.set_nature_style
   pl.set_figure_params
   pl.reset_style
   pl.style_context
   pl.check_colornorm
   pl.palette
   pl.list_palettes
   pl.get_cmap
   pl.colors_from_uns
   pl.set_vector_friendly
   pl.journal_figsize
   pl.get_vector_friendly
   pl.vector_friendly_context
   pl.figure_export_context
   pl.save_all_figures
   pl.savefig
```

## Temporal comparative enrichment

See {doc}`../user_guide/temporal_enrichment` for complete signatures and examples of
`prepare_comparative_enrichment`, `EnrichmentComparison.with_network`,
`EnrichmentComparison.summarize_modules`, `EnrichmentComparison.merge_modules`,
`run_temporal_enrichment`, `pl.compare_enrichment_map`, `pl.enrich_sankey_plot`,
`pl.compare_lollipop_plot`, `pl.compare_enrichment_scatter`,
`pl.compare_module_plot`, `pl.compare_module_scatter`, and
`pl.temporal_enrichment_heatmap`.
