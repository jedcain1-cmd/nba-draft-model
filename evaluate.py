"""Recalculate the published tables from the player-level predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODELS = ["NBA", "expected", "upside", "final", "hybrid"]


def counts(values, scores):
    """Drop outcome ties and give half credit for tied predictions."""
    i, j = np.triu_indices(len(values), 1)
    actual = np.sign(values[i] - values[j])
    predicted = np.sign(scores[i] - scores[j])
    valid = actual != 0
    wins = (actual[valid] == predicted[valid]).sum() + 0.5 * (predicted[valid] == 0).sum()
    return wins, valid.sum()


def evaluate(predictions):
    rows = []
    for year, group in predictions.groupby("Year"):
        actual = set(group.nlargest(10, "ws").Pick)
        for model in MODELS:
            scores = group[model].to_numpy()
            wins, pairs = counts(group.ws.to_numpy(), scores)
            vw, vp = counts(group.vorp.to_numpy(), scores)
            top = group.nlargest(10, model)
            rows.append(dict(year=year, model=model, wins=wins, pairs=pairs,
                             vorp_wins=vw, vorp_pairs=vp, top10_ws=top.ws.sum(),
                             top10_vorp=top.vorp.sum(), true_top10_hits=len(actual & set(top.Pick))))
    return pd.DataFrame(rows)


def show(metrics):
    print(metrics.pivot(index="year", columns="model", values="top10_ws").round(1))
    totals = metrics.groupby("model").sum(numeric_only=True)
    totals["accuracy"] = totals.wins / totals.pairs
    totals["vorp_accuracy"] = totals.vorp_wins / totals.vorp_pairs
    print(totals[["top10_ws", "top10_vorp", "accuracy", "vorp_accuracy"]].round(4))


if __name__ == "__main__":
    metrics = evaluate(pd.read_csv(ROOT / "results/predictions.csv", float_precision="round_trip"))
    pd.testing.assert_frame_equal(metrics, pd.read_csv(ROOT / "results/metrics.csv"))
    show(metrics)
