"""Expected goals (xG) from shot locations and situations, trained on StatsBomb open data.

    python -m fa.models.xg          # train, compare, test once; writes reports/xg_model.md

xG = the probability that a shot becomes a goal, judged from where it was taken and how
(head or foot, volley, from a cross, one-on-one...). Penalties get a fixed value: the
conversion rate in the training data.

Three models, increasing in complexity, are fitted on the 2015/16 Premier League and
Serie A, compared on 2015/16 Ligue 1 + Bundesliga, and the chosen one is tested once on
the 2022 World Cup and Euro 2024. StatsBomb's own xG (built on far more data, plus
goalkeeper and defender positions) is the professional benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from fa.config import REPORTS_DIR

GEOMETRY = ["distance", "angle"]
FLAGS = ["first_time", "under_pressure", "one_on_one", "open_goal", "follows_dribble", "assisted",
         "assist_cross", "assist_through_ball", "assist_cutback", "assist_high"]
CATEGORIES = {
    "body_part": ["Head", "Other"],                                   # foot is the reference
    "shot_type": ["Free Kick", "Corner"],                             # open play is the reference
    "technique": ["Volley", "Half Volley", "Lob", "Backheel", "Overhead Kick", "Diving Header"],
    "play_pattern": ["From Counter", "From Corner", "From Free Kick", "From Throw In", "From Goal Kick"],
}


def features(shots: pd.DataFrame) -> pd.DataFrame:
    """Model inputs: geometry, flags and one-hot situations (no penalties)."""
    X = shots[GEOMETRY].astype(float).copy()
    X["log_distance"] = np.log(X.distance.clip(lower=0.5))
    for f in FLAGS:
        X[f] = shots[f].astype(float)
    for col, values in CATEGORIES.items():
        for v in values:
            X[f"{col}={v}"] = (shots[col] == v).astype(float)
    X["head_x_distance"] = X["body_part=Head"] * X.distance        # headers fade faster with distance
    return X


def is_penalty(shots: pd.DataFrame) -> pd.Series:
    return shots.shot_type == "Penalty"


def make_models() -> dict:
    geo = ColumnTransformer([("geo", SplineTransformer(n_knots=6, degree=3), ["distance", "angle"])],
                            remainder="drop")
    full = ColumnTransformer([("geo", SplineTransformer(n_knots=6, degree=3), ["distance", "angle"])],
                             remainder=StandardScaler())
    return {
        "Distance + angle (logistic)": make_pipeline(geo, LogisticRegression(max_iter=2000)),
        "All features (logistic)": make_pipeline(full, LogisticRegression(C=0.5, max_iter=4000)),
        "All features (gradient boosting)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=0),
    }


class XGModel:
    """A fitted model plus the penalty value: .predict(shots) works on any shot table."""

    def __init__(self, model, penalty_xg: float, name: str):
        self.model, self.penalty_xg, self.name = model, penalty_xg, name

    def predict(self, shots: pd.DataFrame) -> np.ndarray:
        out = np.full(len(shots), self.penalty_xg)
        open_ = ~is_penalty(shots).to_numpy()
        if open_.any():
            out[open_] = self.model.predict_proba(features(shots[open_]))[:, 1]
        return out


def scores(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log loss": log_loss(y, p, labels=[0, 1]), "Brier": brier_score_loss(y, p),
            "AUC": roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")}


def fit(shots: pd.DataFrame) -> dict:
    """Fit every candidate on the training split, score on validation and test."""
    train, valid, test = (shots[shots.split == s] for s in ("train", "valid", "test"))
    pen_rate = float(train[is_penalty(train)].goal.mean())
    results, fitted = [], {}
    for name, model in make_models().items():
        tr = train[~is_penalty(train)]
        model.fit(features(tr), tr.goal.astype(int))
        xg = XGModel(model, pen_rate, name)
        fitted[name] = xg
        row = {"model": name}
        for split, df in (("valid", valid), ("test", test)):
            np_ = df[~is_penalty(df)]
            for k, v in scores(np_.goal.astype(int).to_numpy(), xg.predict(np_)).items():
                row[f"{split} {k}"] = v
        results.append(row)
    # StatsBomb's own xG as the professional benchmark (same non-penalty shots)
    row = {"model": "StatsBomb xG (benchmark)"}
    for split, df in (("valid", valid), ("test", test)):
        np_ = df[~is_penalty(df)].dropna(subset=["statsbomb_xg"])
        for k, v in scores(np_.goal.astype(int).to_numpy(), np_.statsbomb_xg.to_numpy()).items():
            row[f"{split} {k}"] = v
    results.append(row)
    res = pd.DataFrame(results)
    best = res[res.model.isin(fitted)].sort_values("valid log loss").model.iloc[0]
    return {"results": res, "models": fitted, "best": best, "penalty_xg": pen_rate}


def calibration(y: np.ndarray, p: np.ndarray, bins=(0, .02, .05, .1, .2, .35, .5, 1.0001)) -> pd.DataFrame:
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append({"xG range": f"{lo:.2f}–{min(hi, 1):.2f}", "shots": int(m.sum()),
                         "average xG": p[m].mean(), "goal rate": y[m].mean()})
    return pd.DataFrame(rows)


_CACHE: dict = {}


def load_model() -> XGModel:
    """The chosen model, trained on first use (a few seconds; the shot data is cached)."""
    if "model" not in _CACHE:
        from fa.events.statsbomb import load_shots
        out = fit(load_shots())
        _CACHE["model"] = out["models"][out["best"]]
    return _CACHE["model"]


def main() -> None:
    from fa.events.statsbomb import load_shots
    shots = load_shots()
    out = fit(shots)
    res, best = out["results"], out["best"]
    xg = out["models"][best]
    test = shots[shots.split == "test"]
    np_ = test[~is_penalty(test)].dropna(subset=["statsbomb_xg"])
    ours, theirs = xg.predict(np_), np_.statsbomb_xg.to_numpy()
    cal = calibration(np_.goal.astype(int).to_numpy(), ours)
    per_team = np_.assign(ours=ours).groupby(["match_id", "team"]).agg(
        goals=("goal", "sum"), ours=("ours", "sum"), statsbomb=("statsbomb_xg", "sum"))
    corr = per_team[["ours", "statsbomb"]].corr().iloc[0, 1]

    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(f"\nChosen on validation: {best}. Penalties: {out['penalty_xg']:.2f} xG each.")
    lines = ["# Expected goals (xG) model", "",
             "Trained on StatsBomb open data: 2015/16 Premier League and Serie A "
             f"({int((shots.split == 'train').sum())} shots); models compared on 2015/16 Ligue 1 + "
             f"Bundesliga ({int((shots.split == 'valid').sum())} shots); the chosen model tested once on "
             f"the 2022 World Cup and Euro 2024 ({int((shots.split == 'test').sum())} shots), seven to "
             "nine years later and in different competitions. Penalties are excluded from the scores "
             f"(they get a fixed {out['penalty_xg']:.2f} xG, the training conversion rate).", "",
             "| Model | Valid log loss | Valid AUC | Test log loss | Test Brier | Test AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in res.itertuples():
        mark = " ✓" if r.model == best else ""
        lines.append(f"| {r.model}{mark} | {r._2:.4f} | {r._4:.3f} | {r._5:.4f} | {r._6:.4f} | {r._7:.3f} |")
    lines += ["", "Lower log loss and Brier are better; AUC (0.5 = guessing, 1 = perfect) measures how "
              "well the model ranks good chances above poor ones. StatsBomb's xG also sees where the "
              "goalkeeper and defenders were, which our features don't.", "",
              f"## Calibration on the test tournaments ({best})", "",
              "| xG range | Shots | Average xG | Goal rate |", "|---|---:|---:|---:|"]
    for r in cal.itertuples():
        lines.append(f"| {r[1]} | {r.shots} | {r[3]:.3f} | {r[4]:.3f} |")
    lines += ["", f"Per team per match on the test tournaments, our xG and StatsBomb's correlate at "
              f"**{corr:.2f}** ({len(per_team)} team-matches). Total: our xG {ours.sum():.0f}, "
              f"StatsBomb {theirs.sum():.0f}, actual non-penalty goals {int(np_.goal.sum())}.", "",
              f"**Known bias:** on the test tournaments our xG is {ours.sum() / np_.goal.sum() - 1:+.0%} "
              "above actual goals, mostly on the best chances: shots in the 2022–24 tournaments went in "
              "less often than in the 2015/16 leagues the model learned from. Training on recent seasons "
              "is the fix. It was not applied after seeing these results, so the test stays honest.", "",
              "*Data: StatsBomb open data.*"]
    path = REPORTS_DIR / "xg_model.md"
    path.write_text("\n".join(lines) + "\n")
    print(cal.round(3).to_string(index=False))
    print(f"team-match correlation with StatsBomb xG: {corr:.3f}; totals ours {ours.sum():.1f} "
          f"vs SB {theirs.sum():.1f} vs goals {int(np_.goal.sum())}")
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
