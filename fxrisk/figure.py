"""Figure of the README: the 2008 crisis seen by two models."""

import matplotlib.pyplot as plt
import pandas as pd

from .backtest import REPORTS
from .data import FILE

INK, MUTED, GREY = "#191919", "#666666", "#b8b8b8"


def main() -> None:
    b = pd.read_csv(FILE.parent / "backtest_days.csv", index_col=0, parse_dates=True).loc["2008-06":"2009-06"] / 1000
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=150)
    ax.bar(b.index, b["pnl"], width=1.2, color=GREY, label="Daily profit or loss")
    for name, label, colour in (("historical", "Limit, historical simulation", "#257de0"),
                                ("student", "Limit, Student-t with recent volatility", "#f47230")):
        ax.plot(b.index, -b[f"var_{name}"], color=colour, lw=2, label=label)
        hit = b[-b["pnl"] > b[f"var_{name}"]]
        ax.scatter(hit.index, hit["pnl"], s=44 if name == "historical" else 14, color=colour, edgecolor="white",
                   linewidth=0.8, zorder=3 if name == "historical" else 4)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("Thousand EUR", color=MUTED)
    ax.grid(axis="y", color="#e8e8e8", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_title("2008: a model with recent volatility adapts, historical simulation reacts too late",
                 loc="left", color=INK, fontsize=12, pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, labelcolor=INK, fontsize=9)
    fig.text(0.99, 0.01, "Dots: losses beyond the 99% limit", ha="right", color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS.parent / "docs" / "crisis_2008.png")


if __name__ == "__main__":
    main()
