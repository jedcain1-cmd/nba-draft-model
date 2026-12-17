"""Recreate the five rolling draft evaluations from local input files."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate import ROOT, evaluate, show
from features import build


def percentile(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def split(years, year):
    return years <= year - 5, years == year


def predict(players, features, year):
    train, test = split(players.Year, year)
    out = players.loc[test, ["Year", "Pick", "Name", "ws", "vorp"]].copy()
    out["NBA"] = -out.Pick
    ranks = players.groupby("Year").ws.rank(pct=True)

    def fit(estimator, target):
        pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                 StandardScaler(), estimator)
        return pipeline.fit(features[train], target[train])

    production = []
    for alpha in (150, 500, 1500):
        for target in (players.ws, np.arcsinh(players.ws / 10), ranks):
            model = fit(Ridge(alpha=alpha), target)
            production.append(percentile(model.predict(features[test])))
    out["expected"] = np.mean(production, axis=0)
    probabilities = []
    for strength in (0.01, 0.05, 0.2):
        classifier = fit(LogisticRegression(C=strength, max_iter=2000), ranks >= 0.8)
        probabilities.append(classifier.predict_proba(features[test])[:, 1])
    out["high_value_probability"] = np.mean(probabilities, axis=0)
    out["upside"] = percentile(out.high_value_probability)
    out["final"] = 0.5 * out.expected + 0.5 * out.upside
    out["hybrid"] = 0.75 * out.NBA.rank(pct=True) + 0.25 * out.final
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    args = parser.parse_args()
    players, features = build(args.data)
    print(f"{len(players)} players, {features.shape[1]} features")
    with threadpool_limits(limits=2):
        preds = pd.concat([predict(players, features, y) for y in range(2017, 2022)],
                          ignore_index=True)
    metrics = evaluate(preds)
    output = ROOT / "generated"
    output.mkdir(exist_ok=True)
    for name, table in [("predictions", preds), ("metrics", metrics)]:
        table.to_csv(output / f"{name}.csv", index=False)
        reference = pd.read_csv(ROOT / f"results/{name}.csv")
        pd.testing.assert_frame_equal(table, reference, atol=1e-8, rtol=1e-8)
    show(metrics)
    print("Predictions and metrics match the original experiment.")


if __name__ == "__main__":
    main()
