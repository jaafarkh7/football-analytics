"""xG for current matches: the shot details that both StatsBomb and Understat record.

    python -m fa.models.xg_lite build      # (once) shot table from the StatsBomb cache -> assets/
    python -m fa.models.xg_lite            # train, compare, test once; writes reports/xg_lite_model.md

Understat publishes every shot of the top five leagues within hours of full time, but with
fewer details than StatsBomb: position, body part, situation (open play, corner, set piece,
direct free kick, penalty) and the action before the shot (cross, through ball, dribble,
pass). This model uses only those, so it can be trained on StatsBomb's free historical data
and applied to this season's matches.

Protocol as for the full model (fa.models.xg): train on 2015/16 Premier League + Serie A,
choose on 2015/16 Ligue 1 + Bundesliga, test once on the 2022 World Cup + Euro 2024. The
model used for current matches is then refitted on all of it (more and more recent data);
its honest test is fa.events.understat check, on this season's shots.

The training table (assets/xg_training_shots.csv.gz, ~32,000 shots) is committed so the
daily bot can fit the model in seconds without downloading StatsBomb's event files.
Data: StatsBomb open data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from fa.config import REPORTS_DIR, ROOT
from fa.models.xg import calibration, scores

TRAINING_PATH = ROOT / "assets" / "xg_training_shots.csv.gz"
SCHEMA = ["x", "y", "distance", "angle", "body", "situation", "last_action", "goal", "split",
          "competition", "match_id", "team", "statsbomb_xg"]
BODY = ["Head", "Other"]                                            # foot is the reference
SITUATIONS = ["FromCorner", "SetPiece", "DirectFreekick"]           # open play is the reference
ACTIONS = ["Cross", "Throughball", "TakeOn", "Pass"]                # unassisted is the reference


def from_statsbomb(shots: pd.DataFrame) -> pd.DataFrame:
    """StatsBomb shot rows (fa.events.statsbomb) in the shared schema."""
    s = shots
    situation = np.select(
        [s.shot_type == "Penalty", s.shot_type == "Free Kick",
         s.play_pattern == "From Corner", s.play_pattern == "From Free Kick"],
        ["Penalty", "DirectFreekick", "FromCorner", "SetPiece"], "OpenPlay")
    last = np.select([s.assist_cross, s.assist_through_ball, s.follows_dribble, s.assisted],
                     ["Cross", "Throughball", "TakeOn", "Pass"], "None")
    body = np.where(s.body_part == "Head", "Head", np.where(s.body_part == "Other", "Other", "Foot"))
    out = pd.DataFrame({"x": s.x, "y": s.y, "distance": s.distance, "angle": s.angle, "body": body,
                        "situation": situation, "last_action": last, "goal": s.goal.astype(bool)})
    for c in ("split", "competition", "match_id", "team", "statsbomb_xg"):
        out[c] = s[c] if c in s else None
    return out[SCHEMA]


def features(shots: pd.DataFrame) -> pd.DataFrame:
    X = shots[["distance", "angle"]].astype(float).copy()
    X["log_distance"] = np.log(X.distance.clip(lower=0.5))
    for b in BODY:
        X[f"body={b}"] = (shots.body == b).astype(float)
    for v in SITUATIONS:
        X[f"situation={v}"] = (shots.situation == v).astype(float)
    for a in ACTIONS:
        X[f"last={a}"] = (shots.last_action == a).astype(float)
    X["head_x_distance"] = X["body=Head"] * X.distance
    X["cross_x_head"] = X["last=Cross"] * X["body=Head"]
    return X


def is_penalty(shots: pd.DataFrame) -> pd.Series:
    return shots.situation == "Penalty"


def make_models() -> dict:
    geo = ColumnTransformer([("geo", SplineTransformer(n_knots=6, degree=3), ["distance", "angle"])],
                            remainder="drop")
    full = ColumnTransformer([("geo", SplineTransformer(n_knots=6, degree=3), ["distance", "angle"])],
                             remainder=StandardScaler())
    return {
        "Distance + angle (logistic)": make_pipeline(geo, LogisticRegression(max_iter=2000)),
        "Shared features (logistic)": make_pipeline(full, LogisticRegression(C=0.5, max_iter=4000)),
        "Shared features (gradient boosting)": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, random_state=0),
    }


class LiteXG:
    def __init__(self, model, penalty_xg: float, name: str):
        self.model, self.penalty_xg, self.name = model, penalty_xg, name

    def predict(self, shots: pd.DataFrame) -> np.ndarray:
        out = np.full(len(shots), self.penalty_xg)
        open_ = ~is_penalty(shots).to_numpy()
        if open_.any():
            out[open_] = self.model.predict_proba(features(shots[open_]))[:, 1]
        return out


def _fit_one(model, shots: pd.DataFrame, name: str) -> LiteXG:
    np_ = shots[~is_penalty(shots)]
    model.fit(features(np_), np_.goal.astype(int))
    return LiteXG(model, float(shots[is_penalty(shots)].goal.mean()), name)


def fit(shots: pd.DataFrame) -> dict:
    train, valid, test = (shots[shots.split == s] for s in ("train", "valid", "test"))
    rows, fitted = [], {}
    for name, model in make_models().items():
        xg = _fit_one(model, train, name)
        fitted[name] = xg
        row = {"model": name}
        for split, df in (("valid", valid), ("test", test)):
            np_ = df[~is_penalty(df)]
            for k, v in scores(np_.goal.astype(int).to_numpy(), xg.predict(np_)).items():
                row[f"{split} {k}"] = v
        rows.append(row)
    row = {"model": "StatsBomb xG (benchmark)"}
    for split, df in (("valid", valid), ("test", test)):
        np_ = df[~is_penalty(df)].dropna(subset=["statsbomb_xg"])
        for k, v in scores(np_.goal.astype(int).to_numpy(), np_.statsbomb_xg.astype(float).to_numpy()).items():
            row[f"{split} {k}"] = v
    rows.append(row)
    res = pd.DataFrame(rows)
    best = res[res.model.isin(fitted)].sort_values("valid log loss").model.iloc[0]
    return {"results": res, "models": fitted, "best": best}


def load_training() -> pd.DataFrame:
    if not TRAINING_PATH.exists():
        raise SystemExit(f"{TRAINING_PATH} missing: run `python -m fa.models.xg_lite build`.")
    return pd.read_csv(TRAINING_PATH)


_CACHE: dict = {}


def load_model() -> LiteXG:
    """The production model: the chosen kind, refitted on every StatsBomb shot."""
    if "model" not in _CACHE:
        shots = load_training()
        best = fit(shots)["best"]
        _CACHE["model"] = _fit_one(make_models()[best], shots, best + ", all data")
    return _CACHE["model"]


def build() -> None:
    from fa.events.statsbomb import load_shots
    t = from_statsbomb(load_shots())
    TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    t.round({"x": 1, "y": 1, "distance": 3, "angle": 4, "statsbomb_xg": 4}).to_csv(
        TRAINING_PATH, index=False, compression="gzip")
    print(f"{len(t)} shots -> {TRAINING_PATH} ({TRAINING_PATH.stat().st_size / 1e3:.0f} kB)")


def main() -> None:
    shots = load_training()
    out = fit(shots)
    res, best = out["results"], out["best"]
    test = shots[shots.split == "test"]
    np_ = test[~is_penalty(test)]
    p = out["models"][best].predict(np_)
    cal = calibration(np_.goal.astype(int).to_numpy(), p)
    pd.set_option("display.width", 200)
    print(res.round(4).to_string(index=False))
    print(f"\nChosen on validation: {best}")
    print(cal.round(3).to_string(index=False))
    lines = ["# xG model for current matches (shared StatsBomb / Understat features)", "",
             "Uses only what Understat records for every shot: position, body part, situation and "
             "the action before the shot. Same protocol as the full model: trained on 2015/16 "
             "Premier League + Serie A, chosen on 2015/16 Ligue 1 + Bundesliga, tested once on the "
             "2022 World Cup + Euro 2024 (penalties excluded from the scores).", "",
             "| Model | Valid log loss | Valid AUC | Test log loss | Test Brier | Test AUC |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in res.itertuples():
        mark = " ✓" if r.model == best else ""
        lines.append(f"| {r.model}{mark} | {r._2:.4f} | {r._4:.3f} | {r._5:.4f} | {r._6:.4f} | {r._7:.3f} |")
    lines += ["", "For comparison, the full model with every StatsBomb detail (volleys, one-on-ones, "
              "pressure...) scores 0.2561 / AUC 0.786 on the same test: see "
              "[xg_model.md](xg_model.md).", "",
              f"## Calibration on the test tournaments ({best})", "",
              "| xG range | Shots | Average xG | Goal rate |", "|---|---:|---:|---:|"]
    for r in cal.itertuples():
        lines.append(f"| {r[1]} | {r.shots} | {r[3]:.3f} | {r[4]:.3f} |")
    lines += ["", f"Test totals: our xG {p.sum():.0f}, actual non-penalty goals {int(np_.goal.sum())}.", "",
              "The model used on current matches is then refitted on all the StatsBomb shots above. "
              "Its test is this season: `python -m fa.events.understat check` compares it with "
              "actual goals and with Understat's own xG (reports/xg_live_check.md).", "",
              "*Data: StatsBomb open data.*"]
    path = REPORTS_DIR / "xg_lite_model.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"Report: {path}")


if __name__ == "__main__":
    import sys
    build() if sys.argv[1:] == ["build"] else main()
