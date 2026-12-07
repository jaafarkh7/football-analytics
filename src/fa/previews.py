"""Head-to-head history for the upcoming matches, for the dashboard's match previews.

    python -m fa.previews             # -> records/h2h.csv

The dashboard only sees the repository, not the bot's database, so for every match in the
forecasts of the next 14 days this writes the two clubs' past league meetings (since 2014):
date, league, home, away, score. Champions League meetings come from the cl_matches table when
it's loaded. Run daily by fa.daily as an optional step.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from fa.config import DB_PATH, ROOT

H2H = ROOT / "records" / "h2h.csv"
DAYS_AHEAD = 14
COLS = ["pair", "date", "league", "home", "away", "home_goals", "away_goals"]


def pair_key(a: str, b: str) -> str:
    return " | ".join(sorted([a, b]))


def meetings(history: pd.DataFrame, pairs: set[str]) -> pd.DataFrame:
    h = history.assign(pair=[pair_key(a, b) for a, b in zip(history.home_team, history.away_team)])
    h = h[h.pair.isin(pairs)]
    out = h.rename(columns={"home_team": "home", "away_team": "away"})
    out["date"] = pd.to_datetime(out.date).dt.strftime("%Y-%m-%d")
    return out[COLS].sort_values(["pair", "date"], ascending=[True, False]).reset_index(drop=True)


def main() -> None:
    f = pd.read_csv(ROOT / "records" / "forecasts.csv", parse_dates=["date"])
    today = pd.Timestamp.now().normalize()
    f = f[(f.date >= today) & (f.date <= today + pd.Timedelta(days=DAYS_AHEAD))]
    pairs = {pair_key(a, b) for a, b in zip(f.home_team, f.away_team)}
    con = duckdb.connect(str(DB_PATH), read_only=True)
    cols = "date, league, home_team, away_team, home_goals, away_goals"
    hist = con.execute(f"SELECT {cols} FROM matches").df()
    try:
        cl = con.execute("SELECT date, 'UCL' AS league, home_team, away_team, home_goals, away_goals "
                         "FROM cl_matches").df()
        hist = pd.concat([hist, cl], ignore_index=True)
    except duckdb.CatalogException:
        pass
    con.close()
    out = meetings(hist, pairs)
    out.to_csv(H2H, index=False)
    print(f"{len(pairs)} upcoming pairings, {len(out)} past meetings -> {H2H}")


if __name__ == "__main__":
    main()
