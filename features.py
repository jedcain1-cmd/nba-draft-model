"""Build predictors available by draft day and five-season NBA labels."""
import re
import unicodedata
from zipfile import ZipFile

import numpy as np
import pandas as pd

BASE = """Height Wingspan Weight G MP FGM FGA FG% 3PM 3PA 3P% FTM FTA FT%
REB AST BLK STL TO PF PTS TS% eFG% 3PAr FTAr USG% AST/USG AST/TO PER OWS/40
DWS/40 WS/40 OBPM DBPM BPM""".split()
BASE.insert(3, "Draft Age")
COLLEGE = {3: "games", 4: "minutes_pct", 5: "ortg", 6: "usage", 7: "efg", 8: "ts"}


def outcomes(folder):
    with ZipFile(folder / "archive.zip") as source:
        stats = pd.read_csv(source.open("Advanced.csv"))
        draft = pd.read_csv(source.open("Draft Pick History.csv"))
    draft = draft[(draft.lg == "NBA") & draft.season.between(2004, 2021)]
    draft = draft.rename(columns={"season": "Year", "overall_pick": "Pick"})
    players = pd.read_csv(folder / "draft_players.csv").merge(
        draft[["Year", "Pick", "player_id"]], on=["Year", "Pick"], validate="one_to_one"
    )
    # Prefer the multi-team total to individual team rows after a trade.
    stats = stats[(stats.lg == "NBA") & (stats.season <= 2026)].copy()
    stats["total"] = stats.team.str.fullmatch(r"\d+TM")
    stats = stats.sort_values("total", ascending=False).drop_duplicates(["player_id", "season"])
    stats = stats.merge(players[["Year", "Pick", "player_id"]], on="player_id")
    window = stats.season.between(stats.Year + 1, stats.Year + 5)
    labels = stats[window].groupby(["Year", "Pick"])[["ws", "vorp"]].sum()
    players = players.join(labels, on=["Year", "Pick"])
    players[["ws", "vorp"]] = players[["ws", "vorp"]].fillna(0)
    return players


def normalize(name):
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub("[^a-z0-9]", "", plain.lower())


def college_features(folder, players):
    files = sorted(folder.glob("trank_data*.csv"))
    if len(files) != 14:
        raise ValueError("Expected 14 college exports. See data/README.md.")
    college = pd.concat([pd.read_csv(f, header=None, low_memory=False) for f in files],
                        ignore_index=True)
    for col in COLLEGE:
        college[col] = pd.to_numeric(college[col], errors="coerce")
    keys = college.groupby([college[0].map(normalize), college[31]]).indices
    histories = college.groupby(32).indices
    rows = []
    for player in players.itertuples():
        idx = keys.get((normalize(player.Name), player.Year), [])
        if len(idx) != 1:
            rows.append({})
            continue
        current = college.iloc[idx[0]]
        history = college.iloc[histories.get(current[32], idx)]
        history = history[history[31] <= player.Year].sort_values(31)
        row = {"college_seasons": len(history), "college_match": 1}
        for col, label in COLLEGE.items():
            previous = history.iloc[-2][col] if len(history) > 1 else np.nan
            row["college_" + label] = current[col]
            row["college_prior_" + label] = previous
            row["college_delta_" + label] = current[col] - previous
        rows.append(row)
    return pd.DataFrame(rows, index=players.index)


def build(folder):
    players = outcomes(folder)
    x = players[BASE].apply(pd.to_numeric, errors="coerce")
    x["reach_diff"] = x.Wingspan - x.Height
    for col in "PTS REB AST BLK STL TO FTA 3PA".split():
        x[col + "_40"] = 40 * x[col] / x.MP.replace(0, np.nan)
    x = x.replace([np.inf, -np.inf], np.nan)
    x["age_sq"] = x["Draft Age"] ** 2
    for col in "PTS_40 AST_40 REB_40 STL_40 BLK_40 TS% FT% PER WS/40".split():
        x[col + "_relative"] = x[col] - x.groupby(players.Year)[col].transform("median")
        x[col + "_age"] = x[col] * (22 - x["Draft Age"])
    features = pd.concat([x, college_features(folder, players)], axis=1)
    return players, features.replace([np.inf, -np.inf], np.nan)
