"""This season's shots from Understat, rated by our own xG model.

    python -m fa.events.understat list PL              # this season's results with Understat ids
    python -m fa.events.understat report 28000         # slides for one match -> reports/match_reports/u28000/
    python -m fa.events.understat check PL             # our xG vs goals vs Understat xG, this season
    python -m fa.events.understat xpts PL              # expected-points table from our xG

Understat (understat.com) publishes every shot of the Premier League, La Liga, Serie A,
Bundesliga and Ligue 1 shortly after full time: position, body part, situation, the action
before the shot, and their own xG. There is no official API: this reads the same JSON
their pages load. Be polite (cached, one request at a time) and credit Understat on
anything published.

Positions are Opta-style (0-1 along and across the pitch, attacking towards x = 1) and are
converted to StatsBomb's 120 x 80 pitch with mplsoccer, so the model and the charts treat
both sources the same way.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from fa.config import DATA_DIR, REPORTS_DIR
from fa.events.statsbomb import angle, distance

BASE = "https://understat.com"
CACHE = DATA_DIR / "raw" / "understat"          # data/raw is kept between GitHub Actions runs
CREDIT = "Data: Understat"
LEAGUES = {"PL": "EPL", "PD": "La_liga", "SA": "Serie_A", "BL1": "Bundesliga", "FL1": "Ligue_1"}
LEAGUE_TITLES = {"PL": "Premier League", "PD": "La Liga", "SA": "Serie A", "BL1": "Bundesliga",
                 "FL1": "Ligue 1"}
OUTCOMES = {"Goal": "Goal", "SavedShot": "Saved", "MissedShots": "Off T", "BlockedShot": "Blocked",
            "ShotOnPost": "Post", "OwnGoal": "Own Goal"}
ACTIONS = {"Cross": "Cross", "Throughball": "Throughball", "TakeOn": "TakeOn"}
BODY = {"Head": "Head", "OtherBodyParts": "Other", "RightFoot": "Foot", "LeftFoot": "Foot"}
PARTICLES = {"de", "da", "di", "do", "dos", "van", "von", "der", "den", "el", "al", "le", "la", "ter", "mac"}

_session: requests.Session | None = None


def season_of(day: pd.Timestamp | None = None) -> int:
    """Understat names a season by its first year: 2026 = 2026/27."""
    day = day or pd.Timestamp.now("UTC")
    return day.year if day.month >= 7 else day.year - 1


def _get(path: str):
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({"User-Agent": "Mozilla/5.0 (pitch-analytic research bot)",
                                 "X-Requested-With": "XMLHttpRequest"})
        _session.get(BASE, timeout=30)                 # their API expects the site's cookies
    for attempt in range(5):
        r = _session.get(f"{BASE}/{path}", timeout=60)
        if r.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        time.sleep(0.5)                                # one request at a time, gently
        if "json" not in r.headers.get("content-type", "") and not r.text.lstrip().startswith(("{", "[")):
            raise SystemExit("Understat sent a web page instead of data: the site is probably down for "
                             "maintenance (try https://understat.com in a browser). Nothing was changed.")
        return r.json()
    r.raise_for_status()


def league_matches(league: str = "PL", season: int | None = None, refresh: bool = True) -> pd.DataFrame:
    """Every match of a league season: ids, teams, scores and Understat's xG totals."""
    season = season or season_of()
    path = CACHE / f"league_{LEAGUES[league]}_{season}.json"
    if path.exists() and not refresh:
        data = json.loads(path.read_text())
    else:
        data = _get(f"getLeagueData/{LEAGUES[league]}/{season}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    rows = []
    for m in data["dates"]:
        played = bool(m.get("isResult"))
        rows.append({"id": int(m["id"]), "datetime": pd.Timestamp(m["datetime"]),
                     "home": m["h"]["title"], "away": m["a"]["title"],
                     "home_goals": int(m["goals"]["h"]) if played else None,
                     "away_goals": int(m["goals"]["a"]) if played else None,
                     "home_xg_understat": float(m["xG"]["h"]) if played else None,
                     "away_xg_understat": float(m["xG"]["a"]) if played else None,
                     "played": played, "league": league, "season": season})
    return pd.DataFrame(rows).sort_values("datetime").reset_index(drop=True)


def match_shots_raw(match_id: int) -> list[dict]:
    """All shots of a finished match (cached: a finished match never changes)."""
    path = CACHE / f"match_{match_id}.json"
    if path.exists():
        return json.loads(path.read_text())
    data = _get(f"getMatchData/{match_id}")
    shots = data["shots"]["h"] + data["shots"]["a"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(shots))
    return shots


def short_name(full: str) -> str:
    """'Bruno Fernandes' -> 'Fernandes', 'Virgil van Dijk' -> 'van Dijk'."""
    parts = full.split()
    if len(parts) <= 1:
        return full
    if len(parts) >= 3 and parts[-2].lower() in PARTICLES:
        return " ".join(parts[-2:])
    return parts[-1]


def to_shots(raw: list[dict]) -> pd.DataFrame:
    """Understat shots in the schema of fa.models.xg_lite (StatsBomb pitch coordinates)."""
    from mplsoccer import Standardizer
    if not raw:
        return pd.DataFrame()
    d = pd.DataFrame(raw)
    x, y = Standardizer(pitch_from="opta", pitch_to="statsbomb").transform(
        d.X.astype(float).to_numpy() * 100, d.Y.astype(float).to_numpy() * 100)
    team = np.where(d.h_a == "h", d.h_team, d.a_team)
    assisted = d.player_assisted.notna() & (d.player_assisted.astype(str).str.len() > 0) \
        & (d.player_assisted.astype(str) != "None")
    last = [ACTIONS.get(a, "Pass" if ok else "None") for a, ok in zip(d.lastAction, assisted)]
    out = pd.DataFrame({
        "id": d.id.astype(int), "match_id": d.match_id.astype(int), "team": team, "player": d.player,
        "minute": d.minute.astype(int), "x": x, "y": y,
        "distance": [distance(a, b) for a, b in zip(x, y)], "angle": [angle(a, b) for a, b in zip(x, y)],
        "body": d.shotType.map(BODY).fillna("Foot"), "situation": d.situation,
        "last_action": last, "outcome": d.result.map(OUTCOMES).fillna(d.result),
        "goal": d.result == "Goal", "understat_xg": d.xG.astype(float),
        "assister": d.player_assisted.where(assisted, None)})
    return out[out.outcome != "Own Goal"].reset_index(drop=True)


def load_match(match_id: int, info: pd.Series | dict | None = None) -> dict:
    """A match in the form fa.events.report draws (no passes, so no pass networks)."""
    from fa.models.xg_lite import load_model
    shots = to_shots(match_shots_raw(match_id))
    if shots.empty:
        raise SystemExit(f"No shots for Understat match {match_id} (not played yet?)")
    if info is None:
        raw = match_shots_raw(match_id)[0]
        info = {"home": raw["h_team"], "away": raw["a_team"], "home_goals": int(raw["h_goals"]),
                "away_goals": int(raw["a_goals"]), "datetime": pd.Timestamp(raw["date"]), "league": None}
    info = dict(info)
    info["home_goals"], info["away_goals"] = int(info["home_goals"]), int(info["away_goals"])
    model = load_model()
    shots["xg"] = model.predict(shots)
    shots["name"] = shots.player.map(short_name)
    shots["t"] = shots.minute.astype(float)
    shots["label_minute"] = shots.minute
    shots["shot_type"] = np.where(shots.situation == "Penalty", "Penalty", "Open Play")
    shots["period"] = np.where(shots.minute <= 45, 1, 2)
    return {"events": [], "shots": shots, "shootout": shots.iloc[0:0], "names": {},
            "home": info["home"], "away": info["away"], "match_id": f"u{match_id}",
            "goals": {info["home"]: info["home_goals"], info["away"]: info["away_goals"]},
            "ref_col": "understat_xg", "ref_label": "xG (Understat)", "credit": CREDIT,
            "penalty_xg": model.penalty_xg,
            "meta": {"home": info["home"], "away": info["away"], "home_score": info["home_goals"],
                     "away_score": info["away_goals"],
                     "competition": LEAGUE_TITLES.get(info.get("league"), info.get("league")),
                     "date": f"{pd.Timestamp(info['datetime']):%d %b %Y}"}}


# ---------------- expected points ----------------

def goal_distribution(xgs) -> np.ndarray:
    """P(0, 1, 2... goals) when each shot scores independently with its xG."""
    p = np.array([1.0])
    for q in xgs:
        p = np.convolve(p, [1 - q, q])
    return p


def match_probs(home_xgs, away_xgs) -> tuple[float, float, float]:
    """(home win, draw, away win) from the two teams' shots."""
    h, a = goal_distribution(home_xgs), goal_distribution(away_xgs)
    joint = np.outer(h, a)
    return float(np.tril(joint, -1).sum()), float(np.trace(joint)), float(np.triu(joint, 1).sum())


def season_shots(league: str = "PL", season: int | None = None, matches: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every shot of the season so far, rated by our model (downloads only new matches)."""
    from fa.models.xg_lite import load_model
    ms = matches if matches is not None else league_matches(league, season)
    played = ms[ms.played]
    frames = []
    for r in played.itertuples():
        s = to_shots(match_shots_raw(r.id))
        if len(s):
            frames.append(s.assign(home=r.home, away=r.away))
    shots = pd.concat(frames, ignore_index=True)
    shots["xg"] = load_model().predict(shots)
    return shots


def xpts_table(matches: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in matches[matches.played].itertuples():
        s = shots[shots.match_id == r.id]
        hw, d, aw = match_probs(s[s.team == r.home].xg, s[s.team == r.away].xg)
        hp = 3 if r.home_goals > r.away_goals else 1 if r.home_goals == r.away_goals else 0
        ap = 3 if r.away_goals > r.home_goals else 1 if r.home_goals == r.away_goals else 0
        for team, opp, gf, ga, pts, xpts in ((r.home, r.away, r.home_goals, r.away_goals, hp, 3 * hw + d),
                                             (r.away, r.home, r.away_goals, r.home_goals, ap, 3 * aw + d)):
            rows.append({"team": team, "played": 1, "points": pts, "xpts": xpts, "gf": gf, "ga": ga,
                         "xgf": s[s.team == team].xg.sum(), "xga": s[s.team == opp].xg.sum()})
    t = pd.DataFrame(rows).groupby("team").sum()
    t["diff"] = t.points - t.xpts
    return t.sort_values(["points", "xpts"], ascending=False)


# ---------------- honest test on this season ----------------

def check(league: str = "PL", season: int | None = None) -> Path:
    from fa.models.xg import calibration, scores
    from fa.models.xg_lite import is_penalty, load_model
    shots = season_shots(league, season)
    np_ = shots[~is_penalty(shots)]
    y = np_.goal.astype(int).to_numpy()
    ours, theirs = scores(y, np_.xg.to_numpy()), scores(y, np_.understat_xg.to_numpy())
    tm = np_.groupby(["match_id", "team"]).agg(goals=("goal", "sum"), ours=("xg", "sum"),
                                               understat=("understat_xg", "sum"))
    corr = tm[["ours", "understat"]].corr().iloc[0, 1]
    cal = calibration(y, np_.xg.to_numpy())
    season = season or season_of()
    lines = [f"# xG check: {LEAGUE_TITLES[league]} {season}/{str(season + 1)[2:]}, so far", "",
             f"{len(np_)} non-penalty shots in {np_.match_id.nunique()} matches, none of them seen "
             f"in training ({load_model().name}).", "",
             "| | Log loss | Brier | AUC | Total xG | Actual goals |", "|---|---:|---:|---:|---:|---:|",
             f"| Our model | {ours['log loss']:.4f} | {ours['Brier']:.4f} | {ours['AUC']:.3f} | "
             f"{np_.xg.sum():.0f} | {int(y.sum())} |",
             f"| Understat xG | {theirs['log loss']:.4f} | {theirs['Brier']:.4f} | {theirs['AUC']:.3f} | "
             f"{np_.understat_xg.sum():.0f} | {int(y.sum())} |", "",
             f"Per team per match, the two correlate at **{corr:.2f}** ({len(tm)} team-matches).", "",
             "| xG range | Shots | Average xG | Goal rate |", "|---|---:|---:|---:|"]
    for r in cal.itertuples():
        lines.append(f"| {r[1]} | {r.shots} | {r[3]:.3f} | {r[4]:.3f} |")
    lines += ["", "*Data: Understat (shots), StatsBomb open data (training).*"]
    path = REPORTS_DIR / "xg_live_check.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["list", "report", "check", "xpts"])
    ap.add_argument("arg", nargs="?", help="league code (PL, PD, SA, BL1, FL1) or match id")
    ap.add_argument("--season", type=int)
    args = ap.parse_args()
    if args.command == "report":
        from fa.events.report import make_slides
        m = load_match(int(args.arg))
        for p in make_slides(m, REPORTS_DIR / "match_reports" / m["match_id"]):
            print(p)
        return
    league = args.arg or "PL"
    if args.command == "list":
        ms = league_matches(league, args.season)
        done = ms[ms.played].tail(30)
        print(done[["id", "datetime", "home", "home_goals", "away_goals", "away",
                    "home_xg_understat", "away_xg_understat"]].to_string(index=False))
    elif args.command == "check":
        print(f"\nReport: {check(league, args.season)}")
    else:
        ms = league_matches(league, args.season)
        t = xpts_table(ms, season_shots(league, args.season, ms))
        print(t.round(2).to_string())


if __name__ == "__main__":
    main()
