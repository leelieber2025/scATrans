# Multi-comparison differential-expression plot

`scat.pl.compare_volcano_plot` places comparisons on the horizontal axis and
**log₂ fold change** on the vertical axis: upregulated genes above zero,
downregulated genes below zero. The design follows
[scRNAtoolVis jjVolcano](https://github.com/junjunlab/scRNAtoolVis/blob/master/R/jjVolcano.R).
It accepts the full output of `run_temporal_enrichment` or
`compare_de_across_groups`, a dictionary of DE tables, or a long-format table.

```python
fig, ax, data = scat.pl.compare_volcano_plot(
    run,                           # or {"Day 1": de_day1, "Week 1": de_week1}
    group_order=["Day 1", "Week 1"],
    logfc_cutoff=0.5,
    pval_cutoff=0.05,               # adjusted P, despite the legacy parameter name
    top_n=3,                       # labels per group per direction; not a gene filter
    figsize=(7.2, 5), fontsize=10, label_fontsize=8,
    s=4, alpha=0.65,
    show=False, return_data=True,
)
scat.pl.savefig(fig, "comparisons.pdf", dpi=300)
scat.pl.savefig(fig, "comparisons.svg")
data["summary"].to_csv("counts.csv")
```

Use the same target/reference orientation in every comparison. Red and blue
require both `abs(logFC) > logfc_cutoff` and adjusted P `< pval_cutoff`, matching
`volcano_plot`. Missing statistics are excluded, preserved in `data['excluded']`,
and counted separately. A missing FDR is never replaced by a raw P-value.
DESeq2, Seurat and scATrans column aliases are recognized; explicit
`gene_col`, `logfc_col`, and `padj_col` override detection. Duplicate genes within
one comparison raise an error. Inputs are not modified.

For a long table, specify `group_col="condition"`. `group_order` must contain
all supplied groups. `label_genes={"Day 1": ["IL1B", "CXCL2"]}` adds selected
labels; `top_n=0` turns off automatic labels. `label_by="p_adj"` ranks labels by
significance instead of absolute effect. `group_label_position="bottom"` keeps
labels away from near-zero points. Horizontal jitter is reproducible by seed,
group and gene; vertical measurements are never jittered.

The optional `y="signed_log10_padj"` displays signed significance instead of
fold change. `max_sign` caps that display; `max_stat` caps the logFC display.
Clipped points use triangles, and original values remain in `data['points']`.
Zero adjusted P-values use the shared numerical floor of 1e-300.

For publication, inspect the figure at its intended physical size. Keep labels
sparse and use `label_repel=True`. Dense points can be rasterized using the
existing `scat.pl.vector_friendly_context()` while text and axes remain vector.
For entirely vector points, use `scat.pl.vector_friendly_context(False)`.
PDF/SVG are suitable for editing; export PNG at 300 dpi or higher.

This plot does not test an interaction: significance at one time and not another
does not establish a significant change between times. Real independent samples
remain the DE replication unit. Whole-population single-cell results can also
reflect changing cell composition.

The executed {doc}`../tutorials/t_gse248765_temporal_comparison` contains all
three comparative plots using public data, downloads with SHA-256 verification,
and full GSEA tables. See {doc}`temporal_enrichment` to start with single-cell
AnnData and real sample IDs.

```{eval-rst}
.. autofunction:: scatrans.pl.compare_volcano_plot
   :no-index:
```
