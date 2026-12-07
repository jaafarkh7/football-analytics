"""League stats from results: who scores, who concedes, who finishes strong.
Written for the Lebanese Premier League, used for every league on the dashboard.

    python -m fa.lebanon.stats 2025          # print every table for 2025/26

Everything here comes from final scores, half-time scores, goals and cards
(fa.lebanon.data); no forecasts.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from fa.lebanon.data import load_events, load_results

GOAL_KINDS = ("goal", "penalty", "own_goal")
PERIODS = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75), (76, 90)]


def team_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Each match twice, once from each team's side."""
    r = results.copy()
    has_ht = r.ht_home.notna() & r.ht_away.notna()
    home = pd.DataFrame({"date": r.date, "team": r.home, "opp": r.away, "venue": "home",
                         "gf": r.home_goals, "ga": r.away_goals, "ht_gf": r.ht_home, "ht_ga": r.ht_away,
                         "has_ht": has_ht})
    away = pd.DataFrame({"date": r.date, "team": r.away, "opp": r.home, "venue": "away",
                         "gf": r.away_goals, "ga": r.home_goals, "ht_gf": r.ht_away, "ht_ga": r.ht_home,
                         "has_ht": has_ht})
    t = pd.concat([home, away], ignore_index=True)
    t[["gf", "ga"]] = t[["gf", "ga"]].astype(int)
    t["result"] = np.select([t.gf > t.ga, t.gf == t.ga], ["W", "D"], "L")
    t["pts"] = t.result.map({"W": 3, "D": 1, "L": 0})
    return t.sort_values(["date", "team"]).reset_index(drop=True)


def table(results: pd.DataFrame, venue: str | None = None) -> pd.DataFrame:
    """League table (all matches, or only home / away), with goals per game and form."""
    t = team_rows(results)
    if venue:
        t = t[t.venue == venue]
    g = t.groupby("team")
    out = pd.DataFrame({
        "P": g.size(), "W": g.result.apply(lambda s: (s == "W").sum()),
        "D": g.result.apply(lambda s: (s == "D").sum()), "L": g.result.apply(lambda s: (s == "L").sum()),
        "GF": g.gf.sum(), "GA": g.ga.sum(), "Pts": g.pts.sum()})
    out["GD"] = out.GF - out.GA
    out["PPG"] = out.Pts / out.P
    out["GF/G"], out["GA/G"] = out.GF / out.P, out.GA / out.P
    out["form"] = g.result.apply(lambda s: "".join(s.tail(5)))
    return out.sort_values(["Pts", "GD", "GF"], ascending=False)


def attack_defence(results: pd.DataFrame) -> pd.DataFrame:
    """Per team: clean sheets, failed to score, both teams scored, 3+ goals in the match."""
    t = team_rows(results)
    g = t.groupby("team")
    out = pd.DataFrame({
        "P": g.size(), "GF/G": g.gf.mean(), "GA/G": g.ga.mean(),
        "clean sheets": g.ga.apply(lambda s: (s == 0).sum()),
        "failed to score": g.gf.apply(lambda s: (s == 0).sum()),
        "both scored %": g.apply(lambda d: ((d.gf > 0) & (d.ga > 0)).mean() * 100, include_groups=False),
        "3+ goals %": g.apply(lambda d: ((d.gf + d.ga) >= 3).mean() * 100, include_groups=False)})
    return out.sort_values("GA/G")


def halves(results: pd.DataFrame) -> pd.DataFrame:
    """Goals scored and conceded before and after half-time, and points won or lost from the break."""
    t = team_rows(results)
    t = t[t.has_ht]
    if t.empty:
        return pd.DataFrame()
    t = t.assign(ht_gf=t.ht_gf.astype(int), ht_ga=t.ht_ga.astype(int))
    t["ht_pts"] = np.select([t.ht_gf > t.ht_ga, t.ht_gf == t.ht_ga], [3, 1], 0)
    g = t.groupby("team")
    out = pd.DataFrame({
        "P": g.size(), "1st half GF": g.ht_gf.sum(), "2nd half GF": (g.gf.sum() - g.ht_gf.sum()),
        "1st half GA": g.ht_ga.sum(), "2nd half GA": (g.ga.sum() - g.ht_ga.sum()),
        "points from losing at HT": g.apply(lambda d: d[d.ht_gf < d.ht_ga].pts.sum(), include_groups=False),
        "points dropped from winning at HT": g.apply(lambda d: (3 - d[d.ht_gf > d.ht_ga].pts).sum(),
                                                     include_groups=False)})
    out["2nd half GD"] = out["2nd half GF"] - out["2nd half GA"]
    out["comeback - collapse"] = out["points from losing at HT"] - out["points dropped from winning at HT"]
    return out.sort_values("comeback - collapse", ascending=False)


def streaks(results: pd.DataFrame) -> pd.DataFrame:
    """Current run per team: unbeaten / without a win / scoring / clean sheets."""
    t = team_rows(results)
    rows = {}
    for team, d in t.groupby("team"):
        d = d.sort_values("date")
        rows[team] = {"unbeaten": _run(d.result != "L"), "without a win": _run(d.result != "W"),
                      "scoring": _run(d.gf > 0), "clean sheets": _run(d.ga == 0), "last 5": "".join(d.result.tail(5))}
    return pd.DataFrame(rows).T


def _run(flags: pd.Series) -> int:
    n = 0
    for f in reversed(flags.tolist()):
        if not f:
            break
        n += 1
    return n


def top_scorers(events: pd.DataFrame, results: pd.DataFrame | None = None, n: int = 10) -> pd.DataFrame:
    """Goals, penalties and each player's share of their team's goals (own goals excluded)."""
    e = events[events.kind.isin(["goal", "penalty"]) & (events.player.fillna("") != "")]
    if e.empty:
        return pd.DataFrame()
    g = e.groupby(["player", "team"])
    out = pd.DataFrame({"goals": g.size(), "penalties": g.kind.apply(lambda s: (s == "penalty").sum())}).reset_index()
    team_goals = (table(results).GF if results is not None and len(results)
                  else events[events.kind.isin(GOAL_KINDS)].groupby("team").size())
    out["share of team goals %"] = out.apply(lambda r: 100 * r.goals / team_goals.get(r.team, np.nan), axis=1)
    return out.sort_values(["goals", "penalties"], ascending=[False, True]).head(n).reset_index(drop=True)


def goal_timing(events: pd.DataFrame) -> pd.DataFrame:
    """Goals per 15-minute period, scored and conceded, per team (stoppage time in the last period)."""
    e = events[events.kind.isin(GOAL_KINDS)].copy()
    if e.empty:
        return pd.DataFrame()
    e["period"] = pd.cut(e.minute.clip(1, 90), [0, 15, 30, 45, 60, 75, 90],
                         labels=[f"{a}-{b}" for a, b in PERIODS])
    e["conceding"] = np.where(e.team == e.home, e.away, e.home)
    scored = e.groupby(["team", "period"], observed=False).size().unstack(fill_value=0)
    conceded = e.groupby(["conceding", "period"], observed=False).size().unstack(fill_value=0)
    conceded.index.name = "team"
    return pd.concat({"scored": scored, "conceded": conceded}, axis=1).fillna(0).astype(int)


def discipline(events: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    c = events[events.kind.isin(["yellow", "red"])]
    if c.empty:
        return pd.DataFrame()
    played = team_rows(results).groupby("team").size()
    g = c.groupby("team")
    out = pd.DataFrame({"yellow": g.kind.apply(lambda s: (s == "yellow").sum()),
                        "red": g.kind.apply(lambda s: (s == "red").sum())})
    out["cards per game"] = (out.yellow + out.red) / played.reindex(out.index)
    return out.sort_values("cards per game", ascending=False)


def shooting(results: pd.DataFrame) -> pd.DataFrame:
    """Shots and shots on target per game, for and against, and how many become goals.
    Only for leagues whose results carry shot counts (empty otherwise)."""
    need = ["home_shots", "away_shots", "home_sot", "away_sot"]
    if not set(need) <= set(results.columns):
        return pd.DataFrame()
    r = results.dropna(subset=need)
    if r.empty:
        return pd.DataFrame()
    home = pd.DataFrame({"team": r.home, "gf": r.home_goals, "ga": r.away_goals, "sf": r.home_shots,
                         "sa": r.away_shots, "tf": r.home_sot, "ta": r.away_sot})
    away = pd.DataFrame({"team": r.away, "gf": r.away_goals, "ga": r.home_goals, "sf": r.away_shots,
                         "sa": r.home_shots, "tf": r.away_sot, "ta": r.home_sot})
    g = pd.concat([home, away]).groupby("team")
    s = g.sum()
    out = pd.DataFrame({"P": g.size(), "shots/G": s.sf / g.size(), "shots against/G": s.sa / g.size(),
                        "on target/G": s.tf / g.size(), "on target against/G": s.ta / g.size(),
                        "accuracy %": 100 * s.tf / s.sf.where(s.sf > 0),
                        "conversion %": 100 * s.gf / s.sf.where(s.sf > 0),
                        "keeper saves %": 100 * (1 - s.ga / s.ta.where(s.ta > 0))})
    out["shot share %"] = 100 * s.sf / (s.sf + s.sa)
    return out.sort_values("shot share %", ascending=False)


def league_summary(results: pd.DataFrame) -> dict:
    t = team_rows(results)
    h = t[t.venue == "home"]
    total = results.home_goals + results.away_goals
    return {"matches": len(results), "goals per match": float(total.mean()) if len(results) else 0.0,
            "home wins %": float((h.result == "W").mean() * 100) if len(h) else 0.0,
            "draws %": float((h.result == "D").mean() * 100) if len(h) else 0.0,
            "away wins %": float((h.result == "L").mean() * 100) if len(h) else 0.0,
            "both scored %": float(((results.home_goals > 0) & (results.away_goals > 0)).mean() * 100)
            if len(results) else 0.0,
            "biggest win": biggest_wins(results, 1).iloc[0].to_dict() if len(results) else None}


def biggest_wins(results: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    r = results.assign(margin=(results.home_goals - results.away_goals).abs(),
                       total=results.home_goals + results.away_goals)
    return r.sort_values(["margin", "total"], ascending=False).head(n)[
        ["date", "home", "home_goals", "away_goals", "away"]].reset_index(drop=True)


def main() -> None:
    season = int(sys.argv[1]) if len(sys.argv) > 1 else None
    r, e = load_results(season), load_events(season)
    if r.empty:
        raise SystemExit("No results stored yet: run `python -m fa.lebanon.data import <season>` first.")
    pd.set_option("display.width", 200)
    for title, df in (("TABLE", table(r)), ("HOME", table(r, "home")), ("AWAY", table(r, "away")),
                      ("ATTACK & DEFENCE", attack_defence(r)), ("HALVES", halves(r)), ("STREAKS", streaks(r)),
                      ("TOP SCORERS", top_scorers(e, r)), ("GOAL TIMING", goal_timing(e)),
                      ("DISCIPLINE", discipline(e, r)), ("BIGGEST WINS", biggest_wins(r))):
        print(f"\n== {title}")
        print(df.round(2).to_string() if len(df) else "(no data)")
    print("\n== LEAGUE")
    for k, v in league_summary(r).items():
        print(f"  {k}: {round(v, 2) if isinstance(v, float) else v}")


if __name__ == "__main__":
    main()
