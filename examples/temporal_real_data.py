"""GSE248765: two LPS contrasts, three plots, reproducible public-data downloads.

Run in the editable environment: python examples/temporal_real_data.py
Bulk RNA-seq, three biological replicates per timepoint; both contrasts share
0-minute baseline controls. This is not a time-matched single-cell experiment.
"""

import hashlib
import importlib.metadata
import json
from importlib.resources import files
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import scatrans as scat

CHECKSUMS = {
    30: "a18d00cd5e590f673d2205d9ebbfed561b650724ae278180420196ee7ddfdbff",
    60: "b9b3337e4b073583daa0812d81697c150fa3d0ed114a3fddfc4a710e3c921b6a",
}
BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE248nnn/GSE248765/suppl/"
LIBRARIES = {"GO-BP": "Mm_GO_Biological_Process_2026", "KEGG": "Mm_KEGG_2026"}


def load_de(cache):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    for minute, checksum in CHECKSUMS.items():
        name = f"GSE248765_DESeq2_{minute}min_output.txt.gz"
        path = cache / name
        if not path.exists():
            with urlopen(BASE + name, timeout=60) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch: {name}")
            path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch: {name}")
        results[f"{minute} min"] = pd.read_csv(path, sep="\t")
    return results


def enrich(results):
    # Full signed Wald statistics, including genes with NA adjusted P if their
    # ranking statistic exists. Never restrict GSEA to significant DE genes.
    return {
        condition: {
            database: scat.run_gsea(
                table["stat"].dropna(),
                gene_sets=library,
                organism="mouse",
                min_size=15,
                max_size=500,
                nperm=200,
                seed=42,
                threads=2,
            )
            for database, library in LIBRARIES.items()
        }
        for condition, table in results.items()
    }


def prepare_example(enrichment):
    """Explicit illustrative selection stratified by observed pattern/database.

    These displayed proportions are not estimates for all tested pathways.
    Keep the larger GO<=500 analysis for assessing the overall distribution.
    """
    analysis = scat.prepare_comparative_enrichment(
        enrichment,
        condition_order=["30 min", "60 min"],
        organism="mouse",
        gene_sets=LIBRARIES,
        top_n={"GO": 500},
        fdr_cutoff=0.05,
    )
    scores = analysis.term_table.groupby(["database", "term_id"]).FDR.min().rename("min_fdr")
    ranked = analysis.transition_table.join(scores, on=["database", "term_id"]).sort_values(
        ["min_fdr", "database", "term_id"], kind="stable"
    )
    selected = ranked.groupby(["pattern", "database"], sort=False).head(3)
    terms = list(selected[["database", "term_id"]].itertuples(index=False, name=None))
    comparison = scat.prepare_comparative_enrichment(
        enrichment,
        condition_order=["30 min", "60 min"],
        organism="mouse",
        gene_sets=LIBRARIES,
        terms=terms,
        fdr_cutoff=0.05,
        build_network=True,
        min_similarity=0.2,
        cluster_method="leiden",
        seed=42,
    )
    return comparison, analysis


def save_figure(fig, output, name):
    for ext in ("png", "pdf", "svg"):
        scat.pl.savefig(fig, output / f"{name}.{ext}", dpi=300)


def main():
    output = Path(__file__).resolve().parent / "temporal_real_figures"
    output.mkdir(exist_ok=True)
    results = load_de(Path.home() / ".cache/scatrans/GSE248765")
    fig, _, data = scat.pl.compare_volcano_plot(
        results,
        figsize=(7.2, 5),
        fontsize=10,
        label_fontsize=8,
        s=4,
        alpha=0.65,
        top_n=3,
        max_stat=10,
        title="LPS response in mouse macrophages",
        show=False,
        return_data=True,
    )
    save_figure(fig, output, "compare_volcano")
    plt.close(fig)
    data["summary"].to_csv(output / "de_counts.csv")
    enrichment = enrich(results)
    for condition, databases in enrichment.items():
        for database, table in databases.items():
            table.to_csv(output / f"{condition.replace(' ', '_')}_{database}_gsea.csv", index=False)
    comparison, comparison_500 = prepare_example(enrichment)
    for name, plot, options in [
        (
            "enrichment_map",
            scat.pl.compare_enrichment_map,
            {
                "figsize": (10, 8),
                "fontsize": 8,
                "label_mode": "representative",
                "label_top_n": 8,
                "show_module_labels": False,
                "title": "LPS response: GO-BP and KEGG",
            },
        ),
        (
            "enrichment_sankey",
            scat.pl.enrich_sankey_plot,
            {
                "figsize": (8, 5.5),
                "fontsize": 9,
                "title": "Pathway enrichment status: 30 to 60 min",
            },
        ),
    ]:
        fig, _, data = plot(comparison, show=False, return_data=True, **options)
        save_figure(fig, output, name)
        plt.close(fig)
        if name == "enrichment_sankey":
            data["links"].to_csv(output / "sankey_flows.csv", index=False)
    comparison.transition_table.to_csv(output / "pathway_trajectories.csv", index=False)
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "accession": "GSE248765",
                "sha256": CHECKSUMS,
                "libraries": LIBRARIES,
                "ranking": "DESeq2 Wald stat",
                "nperm": 200,
                "seed": 42,
                "selection": "GO<=500 then up to 3 terms per pattern/database ranked by min FDR",
                "fdr_cutoff": 0.05,
                "design": "30 and 60 min LPS versus shared 0 min baseline; bulk RNA-seq",
            },
            indent=2,
        )
    )
    environment = {
        name: importlib.metadata.version(name)
        for name in ["scatrans", "gseapy", "matplotlib", "numpy", "pandas", "igraph", "leidenalg"]
    }
    environment["annotation_sha256"] = {
        library + ".txt": hashlib.sha256(
            files("scatrans").joinpath("data", library + ".txt").read_bytes()
        ).hexdigest()
        for library in LIBRARIES.values()
    }
    (output / "environment.json").write_text(json.dumps(environment, indent=2))
    print(output)


if __name__ == "__main__":
    main()
