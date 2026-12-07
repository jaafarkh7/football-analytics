"""Power rankings: one rating scale for every club in the top five leagues and the Champions League.

    python -m fa.power            # -> records/power_ratings.csv, power_history.csv, power_outcome.csv

The ratings are the cross-league Elo behind our Champions League forecasts (fa.models.cross_elo):
domestic results move clubs within a league, and European results set how strong the leagues
are against each other, so Napoli and Leverkusen can be compared directly. Clubs from outside
the five leagues (Benfica, PSV...) are rated from their Champions League games only.

Three files for the dashboard:
    power_ratings.csv   current rating, rank, league, change over the last 30 days
    power_history.csv   each club's rating at the end of every month since 2019
    power_outcome.csv   rating gap -> chances of win, draw, loss on a neutral pitch
                        (the same fitted model as the Champions League forecasts), over the
                        range of gaps the model has seen
Run daily by fa.daily as an optional step.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from fa.config import DB_PATH, ROOT

RATINGS = ROOT / "records" / "power_ratings.csv"
HISTORY = ROOT / "records" / "power_history.csv"
OUTCOME = ROOT / "records" / "power_outcome.csv"
HISTORY_FROM = "2019-07-01"
ACTIVE_DAYS = 400                 # clubs that haven't played for longer drop off the rankings
EMPTY_FX = pd.DataFrame(columns=["home_team", "away_team", "home_league", "away_league", "date", "stage"])


def compute(matches: pd.DataFrame, cl_hist: pd.DataFrame, cl_recent: pd.DataFrame,
            as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from fa.models.cl_predict import predict_cl
    log: list[tuple] = []
    out = predict_cl(matches, cl_hist, cl_recent, EMPTY_FX.copy(), as_of,
                     on_update=lambda d, t, r: log.append((d, t, r)))
    rated, outcome = out.attrs["rated"], out.attrs["outcome"]
    ratings, club_league = rated.attrs["ratings"], rated.attrs["club_league"]
    h = pd.DataFrame(log, columns=["date", "team", "rating"])
    h["date"] = pd.to_datetime(h.date)

    last = h.groupby("team").date.max()
    # This season's top-flight clubs, plus outside clubs with a recent European game. A club
    # relegated last May still has a rating but is no longer in the league, so it's left out.
    season = int(matches[matches.date < as_of].season.max())
    now_in = set(matches[matches.season == season].home_team) | set(matches[matches.season == season].away_team)
    recent = set(last[last >= as_of - pd.Timedelta(days=ACTIVE_DAYS)].index)
    active = [t for t in recent if t in now_in or club_league.get(t) is None]
    month_ago = h[h.date <= as_of - pd.Timedelta(days=30)].groupby("team").rating.last()
    cur = pd.DataFrame({"team": active, "rating": [ratings[t] for t in active]})
    cur["league"] = [club_league.get(t) or "OTHER" for t in cur.team]
    cur["change_30d"] = [ratings[t] - month_ago.get(t, ratings[t]) for t in cur.team]
    cur["last_match"] = [f"{last[t]:%Y-%m-%d}" for t in cur.team]
    cur = cur.sort_values("rating", ascending=False).reset_index(drop=True)
    cur.insert(0, "rank", range(1, len(cur) + 1))
    cur[["rating", "change_30d"]] = cur[["rating", "change_30d"]].round(1)

    hh = h[(h.date >= HISTORY_FROM) & h.team.isin(active)]
    hist = (hh.assign(month=hh.date.dt.to_period("M").dt.to_timestamp())
              .groupby(["team", "month"]).rating.last().round(1).reset_index())
    hist["month"] = hist.month.dt.strftime("%Y-%m-%d")

    # Only inside the rating gaps the model was fitted on: beyond them a three-way logistic model
    # can bend the wrong way (a much stronger side's win chance falling). Wider gaps take the edge
    # values (the dashboard's interpolation clamps), which is the cautious reading.
    seen = rated[rated.season >= 2015].elo_diff
    lo, hi = np.floor(seen.quantile(0.005) / 10) * 10, np.ceil(seen.quantile(0.995) / 10) * 10
    gaps = np.arange(lo, hi + 1, 10, dtype=float)
    p = outcome.predict_proba(pd.DataFrame({"elo_diff": gaps}))
    # Common sense as a rule: a bigger advantage never lowers the win chance or raises the loss chance.
    win = np.maximum.accumulate(p[:, 0])
    loss = np.minimum.accumulate(p[:, 2])
    draw = np.clip(1 - win - loss, 0, None)
    oc = pd.DataFrame({"gap": gaps, "p_win": win, "p_draw": draw, "p_loss": loss}).round(4)
    return cur, hist, oc


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    matches = con.execute("SELECT * FROM matches ORDER BY date").df()
    try:
        cl_hist = con.execute("SELECT * FROM cl_matches ORDER BY date").df()
    except duckdb.CatalogException:
        raise SystemExit("No Champions League history: run `python -m fa.data.load_european` first.")
    finally:
        con.close()
    for df in (matches, cl_hist):
        df["date"] = pd.to_datetime(df.date)
    recent = pd.DataFrame()
    try:
        from fa.data.fixtures_api import fetch_cl_results
        recent = fetch_cl_results()
        recent["date"] = pd.to_datetime(recent.date)
    except (Exception, SystemExit) as e:
        print(f"Recent Champions League results unavailable ({type(e).__name__}); using older seasons only")
    as_of = pd.Timestamp.now().normalize() + pd.Timedelta(days=1)
    cur, hist, oc = compute(matches, cl_hist, recent, as_of)
    cur.to_csv(RATINGS, index=False)
    hist.to_csv(HISTORY, index=False)
    oc.to_csv(OUTCOME, index=False)
    print(f"{len(cur)} clubs rated. Top five: " +
          ", ".join(f"{r.team} {r.rating:.0f}" for r in cur.head(5).itertuples()))
    print(f"-> {RATINGS.name}, {HISTORY.name} ({len(hist)} rows), {OUTCOME.name}")


if __name__ == "__main__":
    main()
