"""One team's season in numbers, for the dashboard's team pages.

Inputs are plain tables, so the same functions serve every league:
    results       date, home, away, home_goals, away_goals, and when known ht_home, ht_away,
                  home_shots, away_shots, home_sot, away_sot
    xg            records/xg_matches.csv (one row per team per match; top five leagues, when
                  Understat is available)
    goals         records/goal_minutes.csv (one row per goal) or the Lebanese events file
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = ["1-15", "16-30", "31-45+", "46-60", "61-75", "76-90+"]
EDGES = [0, 15, 30, 45.99, 60, 75, 200]


def matches(results: pd.DataFrame, team: str) -> pd.DataFrame:
    """The team's matches from its own side: opponent, venue, goals, half-time, shots."""
    r = results[(results.home == team) | (results.away == team)].copy()
    home = r.home == team
    pick = lambda h, a: np.where(home, r[h], r[a]) if h in r and a in r else np.nan  # noqa: E731
    out = pd.DataFrame({"date": r.date.values, "opponent": np.where(home, r.away, r.home),
                        "venue": np.where(home, "home", "away"),
                        "gf": pick("home_goals", "away_goals"), "ga": pick("away_goals", "home_goals"),
                        "ht_gf": pick("ht_home", "ht_away"), "ht_ga": pick("ht_away", "ht_home"),
                        "shots": pick("home_shots", "away_shots"), "shots_against": pick("away_shots", "home_shots"),
                        "sot": pick("home_sot", "away_sot"), "sot_against": pick("away_sot", "home_sot")})
    out[["gf", "ga"]] = out[["gf", "ga"]].astype(int)
    out["result"] = np.select([out.gf > out.ga, out.gf == out.ga], ["W", "D"], "L")
    return out.sort_values("date").reset_index(drop=True)


def halves(m: pd.DataFrame) -> dict | None:
    k = m.dropna(subset=["ht_gf", "ht_ga"])
    if k.empty:
        return None
    return {"matches": len(k), "scored_1st": int(k.ht_gf.sum()), "scored_2nd": int((k.gf - k.ht_gf).sum()),
            "conceded_1st": int(k.ht_ga.sum()), "conceded_2nd": int((k.ga - k.ht_ga).sum()),
            "led_at_ht": int((k.ht_gf > k.ht_ga).sum()), "led_at_ht_and_won": int(((k.ht_gf > k.ht_ga) &
                                                                                    (k.result == "W")).sum()),
            "behind_at_ht": int((k.ht_gf < k.ht_ga).sum()),
            "behind_at_ht_points": int(k[k.ht_gf < k.ht_ga].result.map({"W": 3, "D": 1, "L": 0}).sum())}


def timing(goals: pd.DataFrame, team: str) -> pd.DataFrame | None:
    """Goals scored and conceded per 15-minute spell (stoppage time goes with its half's last spell)."""
    if goals is None or goals.empty or "opponent" not in goals:
        return None
    g = goals[(goals.team == team) | (goals.opponent == team)]
    if g.empty:
        return None
    # first-half stoppage (45+2 is recorded as 45 or 46-47 depending on the source) joins 31-45+;
    # everything from 76 on, stoppage included, is 76-90+
    spell = pd.cut(g.minute.astype(float).clip(lower=1), EDGES, labels=PERIODS)
    t = pd.DataFrame({"spell": spell, "side": np.where(g.team == team, "scored", "conceded")})
    out = t.groupby(["spell", "side"], observed=False).size().unstack(fill_value=0)
    return out.reindex(columns=["scored", "conceded"], fill_value=0).reindex(PERIODS, fill_value=0)


def goals_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """Lebanese events (team, home, away, minute, kind) -> the goal_minutes shape."""
    if events is None or events.empty:
        return pd.DataFrame()
    e = events[events.kind.isin(["goal", "penalty", "own_goal"])].copy()
    e["opponent"] = np.where(e.team == e.home, e.away, e.home)
    e["penalty"] = e.kind == "penalty"
    return e[["date", "team", "opponent", "minute", "player", "penalty"]]


def xg_rows(xg: pd.DataFrame | None, team: str) -> pd.DataFrame | None:
    if xg is None or xg.empty:
        return None
    x = xg[xg.team == team].sort_values("date").reset_index(drop=True)
    return x if len(x) else None


def highlights(m: pd.DataFrame, x: pd.DataFrame | None = None) -> list[tuple[str, str, str]]:
    """(label, value, detail) cards: extremes of the season so far."""
    out = []

    def game(r) -> str:
        return f"{'vs' if r.venue == 'home' else 'at'} {r.opponent}, {pd.Timestamp(r.date):%d %b}"

    wins, losses = m[m.result == "W"], m[m.result == "L"]
    if len(wins):
        r = wins.assign(margin=wins.gf - wins.ga).sort_values(["margin", "gf"], ascending=False).iloc[0]
        out.append(("Biggest win", f"{r.gf}–{r.ga}", game(r)))
    if len(losses):
        r = losses.assign(margin=losses.ga - losses.gf).sort_values(["margin", "ga"], ascending=False).iloc[0]
        out.append(("Heaviest defeat", f"{r.gf}–{r.ga}", game(r)))
    if m.shots.notna().any():
        r = m.loc[m.shots.idxmax()]
        out.append(("Most shots in a game", f"{int(r.shots)}", game(r)))
        r = m.loc[m.shots_against.idxmax()]
        out.append(("Most shots allowed", f"{int(r.shots_against)}", game(r)))
    if x is not None:
        xx = x
        r = xx.loc[xx.xg_for.idxmax()]
        out.append(("Highest xG in a game", f"{r.xg_for:.2f}", f"{game(r)} (scored {r.goals_for})"))
        r = xx.loc[xx.xg_against.idxmax()]
        out.append(("Highest xG allowed", f"{r.xg_against:.2f}", f"{game(r)} (conceded {r.goals_against})"))
        luck = xx.goals_for - xx.xg_for
        r = xx.loc[luck.idxmax()]
        out.append(("Most clinical", f"{_goals(r.goals_for)} from {r.xg_for:.1f} xG", game(r)))
        r = xx.loc[luck.idxmin()]
        out.append(("Most wasteful", f"{_goals(r.goals_for)} from {r.xg_for:.1f} xG", game(r)))
        lost_anyway = xx[(xx.goals_for < xx.goals_against)]
        if len(lost_anyway):
            r = lost_anyway.loc[(lost_anyway.xg_for - lost_anyway.xg_against).idxmax()]
            if r.xg_for > r.xg_against:
                out.append(("Unluckiest defeat", f"lost {r.goals_for}–{r.goals_against}",
                            f"{game(r)}, despite {r.xg_for:.1f} xG vs {r.xg_against:.1f}"))
        won_anyway = xx[(xx.goals_for > xx.goals_against)]
        if len(won_anyway):
            r = won_anyway.loc[(won_anyway.xg_for - won_anyway.xg_against).idxmin()]
            if r.xg_for < r.xg_against:
                out.append(("Luckiest win", f"won {r.goals_for}–{r.goals_against}",
                            f"{game(r)}, with {r.xg_for:.1f} xG vs {r.xg_against:.1f}"))
    return out


def _goals(n: int) -> str:
    return f"{int(n)} goal" + ("" if int(n) == 1 else "s")


def xg_summary(x: pd.DataFrame) -> dict:
    n = len(x)
    return {"matches": n, "xg_for": float(x.xg_for.sum()), "xg_against": float(x.xg_against.sum()),
            "goals_for": int(x.goals_for.sum()), "goals_against": int(x.goals_against.sum()),
            "finishing": float(x.goals_for.sum() - x.xg_for.sum()),
            "goalkeeping": float(x.xg_against.sum() - x.goals_against.sum()),
            "big_chances_for": int(x.big_chances_for.sum()), "big_chances_against": int(x.big_chances_against.sum())}


def league_rank(values: pd.Series, team: str, higher_is_better: bool = True) -> str:
    """'3rd of 20' for one team's value among the league."""
    order = values.rank(ascending=not higher_is_better, method="min")
    n = int(order.get(team, np.nan)) if team in order else None
    if n is None:
        return ""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} of {len(values)}"
