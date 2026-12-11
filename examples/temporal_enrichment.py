"""Reproducible two- and three-timepoint GSEA visualization demonstrations.

Run: python examples/temporal_enrichment.py --output examples/temporal_figures
Synthetic terms and memberships illustrate behavior, not biological findings.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import scatrans as scat


def synthetic_results(n_conditions=2):
    names = [
        "Interferon response",
        "Antigen presentation",
        "Cytokine signaling",
        "Innate immune response",
        "Oxidative phosphorylation",
        "Respiratory chain",
        "Mitochondrial translation",
        "Lipid metabolism",
        "Cell cycle",
        "DNA replication",
        "Stress response",
        "Independent pathway",
    ]
    first = [2.5, 2.1, 2.8, -0.4, -2.2, -2.7, -2.1, -0.2, 2.2, -2.4, 0.2, 1.9]
    second = [2.8, -0.3, -2.5, 2.3, -2.5, -0.4, 2.1, -2.4, 0.3, 2.6, -0.3, 2.0]
    rows, gene_sets = [], {}
    for i, name in enumerate(names):
        db = "KEGG" if i % 3 == 2 else "GO-BP"
        term = f"SYN:{i:03d}"
        # Three functional groups and one isolated term; cross-database edges.
        group = i // 4 if i < 11 else 9
        genes = {f"G{group}_{j}" for j in range(20)} | {f"U{i}_{j}" for j in range(i % 4 + 3)}
        gene_sets.setdefault(db, {})[term] = genes
        rows.append((db, term, name, len(genes), ";".join(sorted(genes)[:8])))
    results = {}
    conditions = ["Day 1", "Week 1", "Week 2"][:n_conditions]
    for time, condition in enumerate(conditions):
        nes = (
            first
            if time == 0
            else second
            if time == 1
            else [1.8, 2, -0.3, 1.5, -2, 0.1, 2.2, -0.3, -2.1, 2, 0.1, 1.7]
        )
        df = pd.DataFrame(
            rows, columns=["database", "Term", "Description", "TermSize", "leading_edge"]
        )
        df["NES"] = nes
        df["p.adjust"] = [0.001 * (i + 1) if abs(x) > 1 else 0.4 for i, x in enumerate(nes)]
        if time == 1:
            df = df[df.Term != "SYN:011"].copy()
        results[condition] = df
    return results, gene_sets


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    scat.pl.set_style()
    for count in (2, 3):
        results, genes = synthetic_results(count)
        comparison = scat.prepare_comparative_enrichment(
            results,
            gene_sets=genes,
            top_n={"GO": 500},
            build_network=True,
            cluster_method="leiden",
            seed=42,
        )
        for name, plot, kwargs in [
            (
                "map",
                scat.pl.compare_enrichment_map,
                {"label_mode": "representative", "show_module_labels": False},
            ),
            ("sankey", scat.pl.enrich_sankey_plot, {}),
        ]:
            fig, _, data = plot(comparison, show=False, return_data=True, **kwargs)
            for ext in ("pdf", "svg", "png"):
                scat.pl.savefig(fig, output / f"{count}_timepoints_{name}.{ext}")
            plt.close(fig)
            if name == "sankey":
                data["links"].to_csv(output / f"{count}_timepoints_flows.csv", index=False)
        export_table = comparison.term_table.copy()
        for column in ["gene_set", "leading_edge_genes"]:
            export_table[column] = export_table[column].map(lambda genes: ";".join(sorted(genes)))
        export_table.to_csv(output / f"{count}_timepoints_terms.csv", index=False)
        comparison.transition_table.to_csv(
            output / f"{count}_timepoints_trajectories.csv", index=False
        )
    print(f"Figures and data: {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/temporal_figures"))
    main(parser.parse_args().output)
