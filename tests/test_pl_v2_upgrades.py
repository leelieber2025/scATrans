"""Tests for Scanpy / decoupler / OmicVerse-inspired plotting upgrades."""

from __future__ import annotations

import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import Normalize, TwoSlopeNorm

matplotlib.use("Agg")

import scatrans as scat


def test_high_capacity_palettes_no_cycling_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p20 = scat.pl.palette("scanpy_20", n=20)
        p28 = scat.pl.palette("scanpy_28", n=28)
        ov28 = scat.pl.palette("omicverse_28", n=28)
    assert len(set(p20)) == 20
    assert len(set(p28)) == 28
    assert len(set(ov28)) == 28
    # Aliases
    assert scat.pl.palette("vega_20_scanpy", n=5) == p20[:5]
    assert scat.pl.palette("omicverse", n=5) == ov28[:5]


def test_check_colornorm_percentile_and_diverging():
    vals = np.linspace(-4.0, 6.0, 101)
    n1 = scat.pl.check_colornorm(vmin="p5", vmax="p95", values=vals)
    assert isinstance(n1, Normalize)
    assert np.isclose(n1.vmin, -3.5)
    assert np.isclose(n1.vmax, 5.5)

    n2 = scat.pl.check_colornorm(vcenter=0.0, values=vals)
    assert isinstance(n2, TwoSlopeNorm)
    assert n2.vcenter == 0.0

    # One-sided positive data with vcenter=0 expands symmetrically (decoupler pattern)
    n3 = scat.pl.check_colornorm(vcenter=0.0, values=np.array([1.0, 2.0, 3.0]))
    assert isinstance(n3, TwoSlopeNorm)
    assert n3.vmin == -3.0 and n3.vmax == 3.0


def test_set_figure_params_and_reset_style():
    try:
        scat.pl.set_figure_params(dpi=120, dpi_save=350, fontsize=9.0, palette_name="omicverse_28")
        assert matplotlib.rcParams["figure.dpi"] == 120
        assert matplotlib.rcParams["savefig.dpi"] == 350
        assert matplotlib.rcParams["axes.labelsize"] == 9.0
    finally:
        scat.pl.reset_style()
    assert matplotlib.rcParams["figure.dpi"] == matplotlib.rcParamsDefault["figure.dpi"]


@pytest.mark.plot
def test_volcano_max_stat_max_sign_and_show_counts():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "logFC": np.concatenate([rng.normal(0, 1.0, 40), [10.0, -9.0]]),
            "p_adj": np.concatenate([rng.uniform(1e-5, 0.5, 40), [1e-40, 1e-35]]),
        },
        index=[f"G{i}" for i in range(42)],
    )
    fig, ax, plotted = scat.pl.volcano_plot(
        df,
        style="ggvolcano",
        max_stat=5.0,
        max_sign=10.0,
        show_counts=True,
        return_data=True,
        show=False,
    )
    assert plotted["logFC"].abs().max() <= 5.0
    assert plotted["neg_log_pval"].max() <= 10.0
    leg_texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("(" in t and ")" in t for t in leg_texts)
    plt.close(fig)


@pytest.mark.plot
def test_enrich_barplot_strips_go_id_and_handles_signed_nes():
    df = pd.DataFrame(
        {
            "Term": [
                "immune response (GO:0006955)",
                "cell cycle (GO:0007049)",
                "translation (GO:0006412)",
            ],
            "NES": [2.4, -1.9, 1.2],
            "p.adjust": [1e-4, 2e-3, 0.04],
        }
    )
    fig, ax = scat.pl.enrich_barplot(df, x="NES", color_by="NES", strip_go_id=True, show=False)
    yt = [t.get_text() for t in ax.get_yticklabels()]
    assert all("GO:" not in label for label in yt)
    plt.close(fig)


@pytest.mark.plot
def test_group_stat_plot_canonical_mechanism_order_and_show_n():
    df = pd.DataFrame(
        {
            "mechanism_class": ["unknown", "stabilization-driven", "transcription-driven"] * 5,
            "unspliced_excess_residual": np.linspace(-1.0, 2.0, 15),
        }
    )
    fig, ax = scat.pl.group_stat_plot(
        df,
        "unspliced_excess_residual",
        "mechanism_class",
        kind="violin",
        show_n=True,
        show=False,
    )
    xlabels = [t.get_text() for t in ax.get_xticklabels()]
    assert xlabels[0].startswith("transcription-driven")
    assert xlabels[1].startswith("stabilization-driven")
    assert xlabels[2].startswith("unknown")
    assert all("(n=5)" in lbl for lbl in xlabels)
    assert ax.get_ylabel() == "Unspliced excess residual"
    plt.close(fig)
