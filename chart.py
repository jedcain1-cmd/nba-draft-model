"""Plot the difference in five-year Win Shares relative to real selections."""
import matplotlib.pyplot as plt
import pandas as pd

from evaluate import ROOT


def main():
    totals = pd.read_csv(ROOT / "results/metrics.csv").pivot(
        index="year", columns="model", values="top10_ws")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    fig.subplots_adjust(left=.11, right=.97, top=.73, bottom=.12)
    fig.text(.04, .89, "How much did each top ten gain or lose?", fontsize=19,
             weight="bold", color="#132c46")
    fig.text(.04, .81, "Five-year Win Shares above or below the NBA’s actual top ten",
             color="#43566a", fontsize=12)
    for field, offset, color, label in [
        ("final", -.18, "#4967b0", "Model alone"),
        ("hybrid", .18, "#00796b", "75% draft order + 25% model"),
    ]:
        gains = totals[field] - totals.NBA
        bars = ax.barh(totals.index + offset, gains, height=.30, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v:+.1f}" for v in gains], padding=5, color=color)
    ax.axvline(0, color="#263d54", lw=1)
    ax.set_yticks(totals.index)
    ax.invert_yaxis()
    ax.set_xlim(-36, 56)
    ax.set_xticks([])
    ax.tick_params(length=0, labelsize=12)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, -.2), ncol=2, frameon=False)
    fig.savefig(ROOT / "assets/top-ten.png", dpi=170)


if __name__ == "__main__":
    main()
