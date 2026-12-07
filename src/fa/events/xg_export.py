"""Per-match xG and goal minutes for the top five leagues, from Understat shots, for the dashboard.

    python -m fa.events.xg_export            # this season, all five leagues -> records/

Writes two small files that the dashboard's team pages read:
    records/xg_matches.csv    one row per team per match: goals, xG for and against (our model and
                              Understat's), shots, big chances (shots worth 0.3 xG or more)
    records/goal_minutes.csv  one row per goal: team, opponent, minute, scorer, penalty or not
    records/player_xg.csv     one row per player: shots, goals, xG, non-penalty xG, and xA (the xG of
                              the shots they set up), all from our model

Understat's team names are matched to ours (football-data.co.uk) with fa.data.team_names, the
same matcher the bot uses elsewhere. Own goals aren't in Understat's shot lists, so they are
missing from goal_minutes (they are in the match scores). Run daily by fa.daily as an optional
step: if Understat is down, nothing changes and the rest of the day goes on.
"""
from __future__ import annotations

import pandas as pd

from fa.config import ROOT

XG_MATCHES = ROOT / "records" / "xg_matches.csv"
GOAL_MINUTES = ROOT / "records" / "goal_minutes.csv"
OUR_LEAGUE = {"PL": "EPL", "PD": "LALIGA", "SA": "SERIEA", "BL1": "BUNDESLIGA", "FL1": "LIGUE1"}
BIG_CHANCE = 0.3


def name_map(understat_names: list[str], our_names: list[str], league: str) -> dict[str, str]:
    from fa.data.team_names import assign
    theirs = [{"id": n, "name": n} for n in understat_names]
    rows = assign(theirs, our_names, league)
    bad = [r for r in rows if r["status"] in ("unmatched", "low-confidence")]
    for r in bad:
        print(f"  check: Understat '{r['their_name']}' -> '{r['our_name']}' ({r['status']})")
    return {r["their_name"]: r["our_name"] or r["their_name"] for r in rows}


def team_matches(shots: pd.DataFrame, matches: pd.DataFrame, names: dict, league: str) -> pd.DataFrame:
    rows = []
    played = matches[matches.played]
    for m in played.itertuples():
        s = shots[shots.match_id == m.id]
        for team, opp, venue, gf, ga in ((m.home, m.away, "home", m.home_goals, m.away_goals),
                                         (m.away, m.home, "away", m.away_goals, m.home_goals)):
            mine, theirs = s[s.team == team], s[s.team == opp]
            rows.append({"league": league, "season": int(m.season), "date": f"{m.datetime:%Y-%m-%d}",
                         "team": names.get(team, team), "opponent": names.get(opp, opp), "venue": venue,
                         "goals_for": int(gf), "goals_against": int(ga),
                         "xg_for": round(float(mine.xg.sum()), 3), "xg_against": round(float(theirs.xg.sum()), 3),
                         "understat_xg_for": round(float(mine.understat_xg.sum()), 3),
                         "understat_xg_against": round(float(theirs.understat_xg.sum()), 3),
                         "shots_for": len(mine), "shots_against": len(theirs),
                         "big_chances_for": int((mine.xg >= BIG_CHANCE).sum()),
                         "big_chances_against": int((theirs.xg >= BIG_CHANCE).sum())})
    return pd.DataFrame(rows)


def goal_minutes(shots: pd.DataFrame, matches: pd.DataFrame, names: dict, league: str) -> pd.DataFrame:
    info = matches.set_index("id")
    g = shots[shots.goal]
    rows = []
    for r in g.itertuples():
        m = info.loc[r.match_id]
        opp = m.away if r.team == m.home else m.home
        rows.append({"league": league, "season": int(m.season), "date": f"{m.datetime:%Y-%m-%d}",
                     "team": names.get(r.team, r.team), "opponent": names.get(opp, opp), "minute": int(r.minute),
                     "player": r.player, "penalty": r.situation == "Penalty", "xg": round(float(r.xg), 3)})
    return pd.DataFrame(rows)


PLAYER_XG = ROOT / "records" / "player_xg.csv"


def player_table(shots: pd.DataFrame, names: dict, league: str, season: int) -> pd.DataFrame:
    """Per player, from our model: shots, goals, xG (and without penalties), and xA, the xG of the
    shots they set up. Players are keyed by name and team (Understat gives no shared id here)."""
    s = shots.assign(team=shots.team.map(lambda t: names.get(t, t)))
    pen = s.situation == "Penalty"
    shooting = s.assign(npxg=s.xg.where(~pen, 0.0), npg=(s.goal & ~pen)).groupby(["player", "team"]).agg(
        shots=("xg", "size"), goals=("goal", "sum"), xg=("xg", "sum"), npxg=("npxg", "sum"),
        np_goals=("npg", "sum"), big_chances=("xg", lambda v: int((v >= BIG_CHANCE).sum())))
    a = s[s.assister.notna()] if "assister" in s else s.iloc[0:0]
    creating = a.groupby(["assister", "team"]).agg(key_passes=("xg", "size"), xa=("xg", "sum"),
                                                   assists=("goal", "sum"))
    creating.index = creating.index.set_names(["player", "team"])
    t = shooting.join(creating, how="outer").fillna(0).reset_index()
    for c in ("shots", "goals", "np_goals", "big_chances", "key_passes", "assists"):
        t[c] = t[c].astype(int)
    t[["xg", "npxg", "xa"]] = t[["xg", "npxg", "xa"]].round(3)
    t.insert(0, "season", season)
    t.insert(0, "league", league)
    return t.sort_values("xg", ascending=False).reset_index(drop=True)


def main() -> None:
    from fa.events import understat as us
    current = ROOT / "records" / "results_current.csv"
    ours = pd.read_csv(current) if current.exists() else pd.DataFrame(columns=["league", "home", "away"])
    all_matches, all_goals, all_players = [], [], []
    for code, league in OUR_LEAGUE.items():
        ms = us.league_matches(code)
        shots = us.season_shots(code, matches=ms)
        known = ours[ours.league == league]
        our_names = sorted(set(known.home) | set(known.away))
        und_names = sorted(set(ms.home) | set(ms.away))
        names = name_map(und_names, our_names, league) if our_names else {}
        tm, gm = team_matches(shots, ms, names, league), goal_minutes(shots, ms, names, league)
        all_matches.append(tm)
        all_goals.append(gm)
        if len(shots):
            all_players.append(player_table(shots, names, league, int(ms.season.iloc[0])))
        print(f"{league}: {len(tm) // 2} matches, {len(gm)} goals with minutes")
    pd.concat(all_matches, ignore_index=True).to_csv(XG_MATCHES, index=False)
    pd.concat(all_goals, ignore_index=True).to_csv(GOAL_MINUTES, index=False)
    if all_players:
        pd.concat(all_players, ignore_index=True).to_csv(PLAYER_XG, index=False)
    print(f"-> {XG_MATCHES.name}, {GOAL_MINUTES.name}, {PLAYER_XG.name}")


if __name__ == "__main__":
    main()
