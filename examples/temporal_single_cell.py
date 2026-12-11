"""End-to-end whole-population temporal DE/GSEA from synthetic single-cell counts.

Run: python examples/temporal_single_cell.py --output /tmp/temporal_single_cell
Add --pseudo to demonstrate the explicitly exploratory no-donor fallback.
Requires scatrans[pseudobulk,gsea,temporal]. No biological interpretation of these
synthetic gene names or pathways is intended.
"""

import argparse
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

import scatrans as scat


def synthetic_cells(seed=42):
    rng = np.random.default_rng(seed)
    blocks, obs = [], []
    base = rng.uniform(8, 20, 160)
    for time in ["Day 1", "Week 1"]:
        for group in ["Control", "Treatment"]:
            for individual in range(3):
                mean = base * rng.lognormal(0, 0.12, 160)
                if group == "Treatment":
                    mean[:20] *= 3
                    mean[20:40] *= 0.3
                    mean[40:60] *= 3 if time == "Day 1" else 0.3
                    mean[60:80] *= 1 if time == "Day 1" else 3
                blocks.append(rng.negative_binomial(10, 10 / (10 + mean), size=(30, 160)))
                obs.extend(
                    {"time": time, "condition": group, "individual": f"{time}_{group}_{individual}"}
                    for _ in range(30)
                )
    observations = pd.DataFrame(obs, index=[f"cell_{i}" for i in range(len(obs))])
    data = ad.AnnData(
        sparse.csr_matrix(np.vstack(blocks)),
        obs=observations,
        var=pd.DataFrame(index=[f"G{i}" for i in range(160)]),
    )
    data.layers["counts"] = data.X.copy()
    genes = {
        "GO-BP": {f"SYN:GO:{i}": [f"G{j}" for j in range(i * 20, (i + 1) * 20)] for i in range(8)},
        "KEGG": {f"SYN:KEGG:{i}": [f"G{j}" for j in range(i * 20, i * 20 + 25)] for i in range(6)},
    }
    return data, genes


def main(output, pseudo=False):
    data, genes = synthetic_cells()
    run = scat.run_temporal_enrichment(
        data,
        time_col="time",
        groupby="condition",
        target_group="Treatment",
        reference_group="Control",
        sample_col=None if pseudo else "individual",
        condition_order=["Day 1", "Week 1"],
        organism="human",
        gene_sets=genes,
        de_kwargs={"counts": "counts", "n_jobs": 1},
        gsea_kwargs={"min_size": 10, "max_size": 100, "nperm": 100, "threads": 1},
        comparison_kwargs={"top_n": {"GO": 500}, "build_network": True, "cluster_method": "leiden"},
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, plot in [
        ("map", scat.pl.compare_enrichment_map),
        ("sankey", scat.pl.enrich_sankey_plot),
    ]:
        fig, _ = plot(run.comparison, show=False)
        for extension in ["pdf", "svg", "png"]:
            scat.pl.savefig(fig, output / f"single_cell_{name}.{extension}")
        plt.close(fig)
    run.comparison.term_table.to_csv(output / "terms.csv", index=False)
    print(run.metadata)
    print(f"Saved {output.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("examples/temporal_single_cell_figures")
    )
    parser.add_argument("--pseudo", action="store_true")
    args = parser.parse_args()
    main(args.output, args.pseudo)
