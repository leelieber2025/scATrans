# Temporal comparative enrichment

Compare **Treatment versus Control within each timepoint**, then visualize the
same pathways across time. Supports both **signed GSEA** (`NES` + `FDR`) and
**unsigned ORA** (`p.adjust` + `Count`/`Genes`), whole-population sample-level DE,
mixed databases, explicit hand-picked `terms=` lists, two or more timepoints,
static split/facet enrichment maps, and both count-weighted and named-pathway
alluvial/Sankey plots (with editable TrueType PDF / `<text>` SVG export).

## Install and start

```bash
pip install -e '.[temporal,gsea,pseudobulk]'
```

For this development checkout, activate the `python` conda environment. The
editable installation imports directly from `src/scatrans`; restart an existing
notebook kernel after installation or source changes.

```python
import scatrans as scat
print(scat.__file__)
```

## From single-cell data to three comparative plots

Use a quality-controlled AnnData containing **raw counts**, gene identifiers
compatible with the selected species' libraries, and these `obs` columns:

| Column | Example | Meaning |
|---|---|---|
| `time` | Day 1 / Week 1 | Observation time |
| `condition` | Treatment / Control | Contrast, consistently oriented |
| `individual` | donor_01 | Biological individual, not sequencing batch |

All cells participate; no cell-type subdivision is performed. Cells are summed
within each sample and timepoint using the existing pseudobulk DE pipeline.

```python
run = scat.run_temporal_enrichment(
    adata,
    time_col="time",
    groupby="condition",
    target_group="Treatment",
    reference_group="Control",
    sample_col="individual",
    condition_order=["Day 1", "Week 1"],
    organism="human",                 # or "mouse"
    gene_sets={
        "GO-BP": "GO_Biological_Process",
        "KEGG": "KEGG",               # resolved by the existing species-aware loader
    },
    de_kwargs={"counts": "counts", "n_jobs": 1},  # adata.layers['counts']
    gsea_kwargs={"nperm": 200, "threads": 4},  # fast default; raise to 1000 for finer tail FDR
    comparison_kwargs={
        "top_n": {"GO": 500},
        "fdr_cutoff": 0.05,
        "build_network": True,
        "cluster_method": "leiden",
        "seed": 42,
    },
)
comparison = run.comparison
fig, ax = scat.pl.compare_volcano_plot(run, show=False)
scat.pl.savefig(fig, "temporal_de.pdf")
fig, ax = scat.pl.compare_enrichment_map(comparison, show=False)
scat.pl.savefig(fig, "temporal_map.pdf")
fig, ax, flows = scat.pl.enrich_sankey_plot(
    comparison, return_data=True, show=False,
)
scat.pl.savefig(fig, "temporal_sankey.svg")
```

If raw integer counts are already in `.X`, omit `counts` from `de_kwargs`.
The wrapper uses the existing `compare_de_across_groups`,
`differential_expression`, and `run_gsea`; it passes **full DE tables**, not
filtered significant/up/down gene lists, to GSEA. The default ranking is
`logFC`; set `score_column` to another signed column produced by your DE method.
Inspect `run.de_results`, `run.enrichment_results`, and `run.metadata`.

### Real individuals versus pseudo-replicates

Supply `sample_col` whenever biological individual identities exist. Technical
replicates should share their biological individual identifier. Each timepoint
must have at least two independent individuals per arm to enter this wrapper;
this is a computational minimum, not a claim of sufficient statistical power.
A real but under-replicated design raises an error and never falls back silently.

If individual identities are unavailable, set `sample_col=None`. The wrapper
calls existing `assign_pseudo_replicates` within **time × treatment** strata,
using `n_pseudo_replicates=3` and a reproducible seed. It copies AnnData rather
than adding columns to the caller's object. Output metadata records
`replicate_type='pseudo'`, the seed, and group counts. This is an **exploratory**
workflow: random cell partitions do not supply independent biological replicates
or estimate between-individual variation. Significance labels must be interpreted
in that context.

The convenience wrapper performs unpaired per-timepoint pseudobulk DE. Repeated
visits by an individual are kept separate by time. Paired treatment arms,
crossover, covariate-adjusted or interaction analyses require an appropriate
separately fitted model; supply its GSEA outputs to the shared preparation API.
Overall cell-population responses can reflect both cell-composition changes and
within-cell expression changes.

## From existing GSEA or ORA tables

Use complete tested-term tables where possible. Filtered-out or absent records
are **Missing**, never automatically nonsignificant. Provide stable library IDs
and database provenance. `analysis_type="auto"` (default) automatically detects
signed **GSEA** (when `NES` is present) or unsigned **ORA** (when `NES` is absent
across all tables, using `p.adjust` + `Count`/`Genes`). Nested dictionaries are
convenient for mixed databases:

```python
results = {
    "Day 1": {"GO-BP": go_day1, "KEGG": kegg_day1},
    "Week 1": {"GO-BP": go_week1, "KEGG": kegg_week1},
}
comparison = scat.prepare_comparative_enrichment(
    results,
    condition_order=["Day 1", "Week 1"],
    gene_sets={"GO-BP": go_gene_sets, "KEGG": kegg_gene_sets},
    top_n={"GO": 500},
    build_network=True,
    cluster_method="leiden",
)
```

### Selecting specific pathways (`terms=`) and multi-condition ORA

If you want to display only hand-picked pathways (for example after inspecting a
simplified GO table), pass `terms=` (term IDs, term names, or `(database, term_id)`
tuples) directly to `prepare_comparative_enrichment`, `compare_enrichment_map`, or
`enrich_sankey_plot`. For multi-condition ORA tables (without `NES`), `compare_enrichment_map`
automatically colors sectors by $-\log_{10}(\mathrm{FDR})$ and accepts any custom
Matplotlib `cmap` (such as a two-color `LinearSegmentedColormap`), and builds
edges from the `Genes` column if external `gene_sets` are not supplied:

```python
from matplotlib.colors import LinearSegmentedColormap

terms = go_top.loc[SELECT, "Term"].tolist()
cmap = LinearSegmentedColormap.from_list("two_color", ["#4575b4", "#d73027"])

ora_comp = scat.prepare_comparative_enrichment(
    {"Day 1": go_day1, "Week 1": go_week1},  # ORA tables with Term, p.adjust, Count, Genes
    terms=terms,
)
scat.pl.compare_enrichment_map(ora_comp, cmap=cmap, figsize=(6.5, 5.0))
scat.pl.enrich_sankey_plot(ora_comp, mode="pathway", terms=terms, figsize=(9.0, 4.5))
```

Alternatively, each condition can be a DataFrame with a `database` column.
Single-library scATrans results can obtain provenance from `attrs['gene_set_info']`.
Recognized columns include `Term` / `term_id` / `ID`, `Description` / `term_name`,
`NES`, `p.adjust` / `FDR` / `padj` / `FDR q-val`, `TermSize` / `gene_set_size`,
and `leading_edge` / `Lead_genes`. Duplicate database–term–condition records
raise an error rather than being merged. Identical names with different IDs
remain separate pathways.

`gene_sets` can map database names to term-to-genes dictionaries, bundled
library names or GMT paths; alternatively use `(database, term_id)` keys.
Provide `organism` when loading a named library/GMT without organism metadata.
Use one reference annotation version per database, one species and one gene
identifier namespace. The preparer does not guess Symbol/Ensembl/Entrez mappings,
change identifier case, or download annotations implicitly from result metadata.
Resolve mappings explicitly before comparing. The end-to-end wrapper loads each
library once and shares exactly those sets with every GSEA and the network.

## Restrict GO terms without losing late responses

```python
top_n = 500                       # all databases combined
top_n = {"GO": 500}              # all GO-prefixed databases combined; other databases uncapped
top_n = {"GO": 500, "KEGG": 100} # family-specific caps
top_n = None                      # no cap
```

Selection occurs **after** GSEA/FDR calculation. By default, select pathways
significant at any condition, sort by the minimum FDR over all conditions, then
break ties by database and term ID. Exact database keys override family keys.
Keep every selected term's observations at every timepoint. The cap is across
conditions, not independently per timepoint. There may be fewer than 500 terms
when fewer meet the significance criterion.

The comparison retains `full_table` before selection. `term_table`, matrices,
network, and transitions share the selected set. Neither plotting function
quietly applies another top-N filter to a prepared object. Conflicting FDR,
condition order, or selection settings raise an error. To compare selections,
prepare a second object from the original results.

Use `include_nonsignificant=True` during preparation to also retain pathways
never significant in the supplied observations. For raw-input Sankey calls the
same option can be passed directly. On a prepared object the setting is inherited.

## Network map

```python
fig, ax, data = scat.pl.compare_enrichment_map(
    comparison,
    node_style="split",             # or "facet": identical topology and coordinates
    sector_size="equal",            # or "proportional": sector angle proportional to |NES| / -log10(FDR)
    mask_nonsignificant=True,
    label_mode="representative",    # all / hub / none
    label_top_n=15,
    show_modules=True,
    show_module_labels=None,        # auto: avoids duplicating representative node labels
    show_isolates=True,
    return_data=True,
    show=False,
)
```

- Two conditions: first is the left semicircle; second is right. Pass
  `sector_size="proportional"` to scale each condition's sector angle by its
  enrichment strength (`|NES|` for GSEA or $-\log_{10}(\mathrm{FDR})$ for ORA)
  so dominant timepoints occupy a larger share of the node.
- Three or more: equal (or proportional) sectors clockwise from 12 o'clock;
  `split` mode includes a compact bottom-right sector orientation diagram.
- Signed NES uses one symmetric zero-centered diverging scale; gray means
  nonsignificant, white hatching means Missing. Masking never changes NES/FDR.
- Node area represents full annotated gene-set size. Database borders use
  neutral non-clashing colors with GO solid charcoal / KEGG dashed bronze /
  other dotted lines so borders never conflict with the red-blue NES colormap.
- Pathway labels wrap automatically with transparent backgrounds (never blocking
  nodes or edges underneath) and stay 100% editable TrueType / `<text>` in PDF
  and SVG exports (`scat.pl.savefig` or `save_path=`).
- Edge weights are gene-set similarity. Clustering and layout use the same
  thresholded, optionally top-k-pruned graph. Disconnected components are packed.
- Leiden and Louvain are optional dependencies; no silent algorithm fallback.
  `cluster_method='none'` disables clustering in the plotter.
- Representatives maximize weighted degree; FDR and stable IDs break ties.
  No LLM is used for names. Use `comparison.with_network(module_names={'M1': ...})`
  to override names, then pass the returned object to both plotters.

```python
network = comparison.with_network(
    similarity="jaccard",            # or "overlap"
    gene_set_mode="annotated",
    min_similarity=0.25,
    top_k=5,                         # keep an edge if either endpoint chooses it
    cluster_method="leiden",         # "louvain" or None
    seed=42,
)
```

Full annotations are mandatory for annotated mode; missing sets raise an error.
Explicit `gene_set_mode='leading_edge'` uses the **union across all conditions**
for each term, never a silent mixture. That topology is conditional on the
observations. Node size remains annotated size and requires available size data.
Cross-database edges always use gene overlap, not GO semantic similarity.

The seed makes layout and membership reproducible within a fixed dependency
version. `with_network` and plotting return derived copies. For identical display
coordinates across further plots, reuse `data['comparison']`; it contains the
final overlap-adjusted coordinates. `data['nodes']`, `data['edges']`, and
`data['sectors']` expose exact rendering data. Large graphs still benefit from
hub-only labels, stronger edge thresholds and top-k pruning.

## Status & named-pathway alluvial / Sankey

`enrich_sankey_plot` supports two modes and direction filtering:

- **`mode="pathway"`**: renders each individual GO/KEGG pathway as a distinct
  white-bordered ribbon with its pathway name aligned on the left margin.
  By default (`weight_by=None`), ribbon width is proportional to each pathway's
  peak enrichment strength (`|NES|` for GSEA or $-\log_{10}(\mathrm{FDR})$ for
  ORA); you can also pass `weight_by="gene_set_size"` (gene count) or
  `weight_by="count"` (uniform width). Combine with `direction="up"` (or
  `"down"` / `"changed"`) and `max_pathways` to highlight concrete upregulated,
  downregulated, or dynamic pathways.
- **`mode="status"`** (default): stacks complete trajectories as count-weighted
  cohorts across every timepoint, with 10 distinct colors for two-timepoint
  patterns and staggered non-overlapping ribbon count/percentage labels.

```python
# Named upregulated pathways only (e.g. specific GO-BP / KEGG terms)
fig, ax, data_up = scat.pl.enrich_sankey_plot(
    comparison,
    mode="pathway",
    direction="up",          # "all", "up"/"positive", "down"/"negative", "changed"/"dynamic"
    max_pathways=12,         # top N pathways by minimum FDR (None = all)
    show_database=True,      # prefix labels with [GO-BP] / [KEGG]
    return_data=True,
    show=False,
)
scat.pl.savefig(fig, "sankey_up_pathways.pdf")

# Named downregulated pathways only
fig, ax = scat.pl.enrich_sankey_plot(
    comparison,
    mode="pathway",
    direction="down",
    max_pathways=12,
    show_database=True,
    show=False,
)

# Cohort-level count & percentage summary across all pathways
fig, ax, data = scat.pl.enrich_sankey_plot(
    comparison,
    mode="status",
    show_counts=True,
    show_ribbon_counts=True,
    show_percentages=True,
    show_missing=True,
    return_data=True,
    show=False,
)
```

| State | Rule |
|---|---|
| Positive | GSEA: NES > 0 and FDR <= cutoff |
| Negative | GSEA: NES < 0 and FDR <= cutoff |
| Enriched | ORA: FDR <= cutoff |
| Not significant | Valid statistic and FDR > cutoff |
| Missing | Absent row or missing NES/FDR |

Invalid/infinite statistics and significant zero NES raise explicit errors.
Early, late, persistent and reversal patterns describe two observed enrichment
states, not independently tested temporal changes. For three or more timepoints,
mixed trajectories retain their full state sequence and receive categorical
colors; they are not forced into two-timepoint early/late categories.

Each ribbon represents a cohort with the same **complete** trajectory. Width is
pathway count, and every pathway contributes once per timepoint. `data['cohorts']`
contains member IDs; `data['trajectories']` is pathway-level; `data['links']` and
`data['nodes']` expose counts. Percentages use the retained pathway count.
`show_missing=False` excludes entire incomplete trajectories and reports the
excluded count, preserving conservation at internal timepoints. Missing is never
reclassified as nonsignificant. In `mode='pathway'`, `data['truncated_pathways']`
reports how many pathways were omitted by `max_pathways`, and `data['direction']`
records the applied direction filter. `mode='module'` and cell-type modes are reserved
and currently raise `NotImplementedError`; the comparison keeps module membership
for later use. Plotly is not required or implemented in this release.

The flow depicts changes in statistical enrichment state, **not causal flow
between biological pathways**. Nonsignificance is not evidence of no effect;
significance at only one time does not establish a between-time difference.
Treatment × Time effects require their own statistical model.

## Quantitative pathway comparisons: Dumbbell/Lollipop, 2D Scatter & Pattern Heatmap

To inspect exact pathway-level score changes alongside the network and Sankey views,
three quantitative plotters accept the same `EnrichmentComparison`,
`TemporalEnrichmentResult`, or raw `{condition: DataFrame}` mapping and support
explicit `terms=[...]` selection:

```python
# 1. Dumbbell plot for 2 timepoints (auto-switches to dodged lollipops for 3+ timepoints)
fig, ax, dumb_df = scat.pl.compare_lollipop_plot(
    comparison,
    top_n=15,
    style="auto",           # "dumbbell" | "dodged" | "delta"
    show_delta=True,
    return_data=True,
)

# 2. 2D quadrant scatter across two timepoints (slice 3+ timepoints via conditions=(t1, t2))
fig, ax, sc_df = scat.pl.compare_enrichment_scatter(
    comparison,
    color_by="pattern",     # "pattern" | "delta" | "database"
    terms=["TNF-alpha Signaling", "Glycolysis"],
    top_n_labels=8,
    return_data=True,
)

# 3. Pattern-grouped temporal heatmap (2 or 3+ timepoints)
fig, ax, hm_data = scat.pl.temporal_enrichment_heatmap(
    comparison,
    top_n=25,
    group_by="pattern",     # "auto" | "pattern" | "module" | "database" | None
    show_significance=True,
    show_values=True,
    return_data=True,
)
```

All three functions support both GSEA (`metric="nes"` by default, or
`"signed_neg_log10_fdr"`) and ORA (`metric="neg_log10_fdr"` by default), as well as
`p_type="nominal"` and one-line module drill-down via `module="M1"` (or a list of
module IDs / custom theme names).

## Functional module summarization for hundreds or thousands of GO/KEGG terms

When hundreds or thousands of GO/KEGG pathways are significant, inspecting
individual terms quickly becomes cluttered and dominated by redundant
parent/child terms. Use `with_network()` with hybrid gene + text similarity,
`summarize_modules()`, optional `merge_modules()`, and the module-level plotters:

```python
# 1. Cluster pathways into functional modules (hybrid gene + TF-IDF similarity)
comp_mod = comparison_500.with_network(
    similarity="hybrid",            # "jaccard" | "overlap" | "combined" | "kappa" | "hybrid"
    text_weight=0.3,
    min_similarity=0.25,
    top_k=10,
    cluster_method="leiden",        # "leiden" | "louvain" | "mcl" | None
    resolution=1.0,                 # lower (e.g. 0.4-0.6) for coarser macro modules
    module_label_by="lca",          # GO DAG consensus common ancestor (fallback: keywords)
    seed=42,
)
mod_summary = comp_mod.summarize_modules(min_module_size=3)

# Optional: merge fine-grained modules into custom macro-level biological themes
comp_macro = comp_mod.merge_modules(
    {"Immune & Cytokine": ["M1", "M4", "M5", "M6", "M11", "M22"]},
    keep_unlisted=True,
)

# 2. Paired 2-timepoint module dumbbell-bubble + right-hand pattern breakdown
fig, axes, mod_data = scat.pl.compare_module_plot(
    comp_mod, top_n=15, min_module_size=3, show_iqr=True, show_composition=True,
    return_data=True,
)

# 3. 2D module shift scatter (T1 vs T2) with IQR crosshairs & arrowed callouts
fig, ax, msc_data = scat.pl.compare_module_scatter(
    comp_mod, top_n=20, top_n_labels=10, color_by="delta", return_data=True,
)

# 4. Module-balanced enrichment map (preserves all modules; scales displayed nodes
#    sublinearly by module size using combined FDR + |NES|, with tunable spacing) + drill-down
fig, ax, mmap_data = scat.pl.compare_enrichment_map(
    comp_mod,
    level="module",
    top_n=None,                # optional global cap (e.g. 100 or 200) on prepared comparisons
    max_terms_per_module=10,
    min_terms_per_module=3,
    min_cluster_size=3,
    color_by="condition",      # solid per-timepoint hues (default for level="module" / proportional)
    sector_size="fdr",         # "equal", "proportional", "nes", "fdr", or "genes"
    label_mode="module",       # boxed callouts for >=3-term modules; plain GO names for <=2-term
    module_spacing=1.38,       # increase (e.g. 1.6-1.8) for wider gaps between modules
    node_spacing=1.48,         # spacing between circles inside each module
    node_scale=1.0,            # scale circle radii (>1 larger, <1 smaller)
    node_border_width=0.55,    # outer circle stroke width
    label_top_n=10,            # number of module callout labels
    return_data=True,
)
fig, ax = scat.pl.compare_lollipop_plot(comp_mod, module="M1", top_n=12, show_delta=True)
```

## Reproducible demonstrations and API

From the repository root:

```bash
python examples/temporal_enrichment.py
python examples/temporal_single_cell.py --output /tmp/temporal_single_cell
python examples/temporal_single_cell.py --pseudo --output /tmp/temporal_pseudo
```

The first creates two- and three-timepoint publication-oriented figures and
underlying tables under `examples/temporal_figures`, including PDF, SVG and PNG.
The second starts from synthetic cell counts and independent individuals, running
actual PyDESeq2 and GSEA. All synthetic gene sets are illustrative.

```{eval-rst}
.. autofunction:: scatrans.prepare_comparative_enrichment

.. autoclass:: scatrans.EnrichmentComparison
   :members: with_network, summarize_modules, merge_modules

.. autofunction:: scatrans.run_temporal_enrichment

.. autoclass:: scatrans.TemporalEnrichmentResult

.. autofunction:: scatrans.pl.compare_enrichment_map

.. autofunction:: scatrans.pl.enrich_sankey_plot

.. autofunction:: scatrans.pl.compare_lollipop_plot

.. autofunction:: scatrans.pl.compare_enrichment_scatter

.. autofunction:: scatrans.pl.compare_module_plot

.. autofunction:: scatrans.pl.compare_module_scatter

.. autofunction:: scatrans.pl.temporal_enrichment_heatmap
```

## Design references

- [enrichplot / clusterProfiler](https://github.com/YuLab-SMU/enrichplot): separate
  pairwise term similarity and comparative enrichment-map rendering.
- [GSEApy enrichment_map](https://gseapy.readthedocs.io/en/master/_modules/gseapy/plot.html):
  explicit node/edge tables and Jaccard/overlap coefficients.
- [ggalluvial alluvia and lodes](https://corybrunson.github.io/ggalluvial/articles/order-rectangles.html):
  preserve complete trajectory identity and stack cohorts within states.

These are design references; the new rendering implementation is native Python
and does not vendor R code or require an R runtime.

## Executed public-data tutorial

The {doc}`../tutorials/t_gse248765_temporal_comparison` tutorial combines the
three plots on GSE248765 (mouse bulk LPS time course, three biological replicates
per timepoint, shared baseline control). It includes automatic verified downloads,
full GO-BP/KEGG GSEA tables, a compact shared pathway selection, a GO≤500 example,
and PNG/PDF/SVG export. For grouped DE plot options see {doc}`compare_volcano`.
