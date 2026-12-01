#!/usr/bin/env python3
"""Figure: the saturation trichotomy for the minimal attention head.

Plots Efron curvature gamma(theta) on a log scale for three score triples with
the same top gap d1 = 1 and different second gaps d2. The slope of each line
approaches d1 - d2, so gamma diverges, levels off, or vanishes.

    python scripts/plot_trichotomy.py --out assets/trichotomy.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from attention_curvature import double_softmax_family, efron_gamma, saturation_exponent

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3

CASES = [
    ("Clustered runner-up, d2 = 0.5", "diverges", [0.0, -1.0, -1.5]),
    ("Arithmetic progression, d2 = 1", "finite", [0.0, -1.0, -2.0]),
    ("Spread out, d2 = 2", "vanishes", [0.0, -1.0, -3.0]),
]


def _fmt_slope(x: float) -> str:
    if abs(x) < 1e-12:
        return "0"
    return f"{x:+.1f}".replace("-", "\u2212")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("assets/trichotomy.png"))
    ap.add_argument("--beta", type=float, default=1.5)
    args = ap.parse_args()

    theta = torch.linspace(0.25, 12.0, 300, dtype=torch.float64)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
        }
    )
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    for (label, verdict, scores), color in zip(CASES, SERIES):
        g = efron_gamma(double_softmax_family(scores, beta=args.beta), theta)
        ax.plot(theta, g, color=color, lw=2, label=label)
        slope = saturation_exponent(scores)
        ax.annotate(
            f"{verdict}, slope {_fmt_slope(slope)}",
            xy=(theta[-1].item(), g[-1].item()),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=10,
        )

    ax.set_yscale("log")
    ax.set_xlim(0, 15.5)
    ax.set_xticks(range(0, 13, 2))
    ax.set_xlabel("sharpness θ")
    ax.set_ylabel("Efron curvature γ(θ), log scale")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(
        "Top-three gaps decide whether curvature diverges as attention saturates",
        loc="left",
        color=INK,
        fontsize=12,
        pad=24,
    )
    ax.text(
        0,
        1.015,
        f"Scores (0, −1, −1 − d2), β = {args.beta:g}. Asymptotic slope of log γ is d1 − d2.",
        transform=ax.transAxes,
        color=INK_2,
        fontsize=9.5,
        va="bottom",
    )
    ax.legend(frameon=False, loc="lower left", fontsize=9.5, labelcolor=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
