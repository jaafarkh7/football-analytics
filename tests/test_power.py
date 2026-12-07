"""Power rankings: one scale across leagues, history and neutral forecasts."""
import numpy as np
import pandas as pd

from fa import power


def _data():
    rng = np.random.default_rng(1)
    strong = {"A1": 1.0, "A2": 0.6, "A3": 0.2, "A4": -0.2}            # league A is stronger
    weak = {"B1": 0.4, "B2": 0.0, "B3": -0.4, "B4": -0.8}
    rows, cl = [], []
    mid = 0
    for season in range(2018, 2027):
        for lg, teams, base in (("EPL", strong, 0.3), ("LIGUE1", weak, -0.3)):
            for h in teams:
                for a in teams:
                    if h == a:
                        continue
                    mid += 1
                    d = pd.Timestamp(f"{season}-09-01") + pd.Timedelta(days=int(rng.integers(0, 240)))
                    hg, ag = rng.poisson(np.exp(0.3 + teams[h] - teams[a] * 0.5)), rng.poisson(np.exp(teams[a] - teams[h] * 0.5))
                    rows.append(dict(match_id=f"d{mid}", date=d, season=season, league=lg, home_team=h, away_team=a,
                                     home_goals=hg, away_goals=ag, result="H" if hg > ag else "D" if hg == ag else "A"))
        for h, a in (("A1", "B1"), ("B2", "A2"), ("A3", "B3"), ("B1", "A4"), ("A2", "B4"), ("B3", "A1")):
            mid += 1
            hs = {**strong, **weak}
            hg, ag = rng.poisson(np.exp(0.2 + hs[h] + (0.6 if h in strong else 0))), \
                rng.poisson(np.exp(hs[a] + (0.6 if a in strong else 0)))
            cl.append(dict(match_id=f"c{mid}", season=season, date=pd.Timestamp(f"{season + 1}-02-15"), neutral=False,
                           home_team=h, away_team=a, home_league="EPL" if h in strong else "LIGUE1",
                           away_league="EPL" if a in strong else "LIGUE1", home_goals=hg, away_goals=ag,
                           result="H" if hg > ag else "D" if hg == ag else "A"))
    return pd.DataFrame(rows), pd.DataFrame(cl)


def test_power_rankings_shapes_and_order():
    m, cl = _data()
    cur, hist, oc = power.compute(m, cl, pd.DataFrame(), pd.Timestamp("2027-06-01"))
    assert len(cur) == 8 and cur["rank"].tolist() == list(range(1, 9))
    assert cur.iloc[0].team == "A1"
    assert set(cur.league) == {"EPL", "LIGUE1"}
    means = cur.groupby("league").rating.mean()
    assert means["EPL"] > means["LIGUE1"]                               # European results lift league A
    assert hist.month.min() >= power.HISTORY_FROM and set(hist.team) <= set(cur.team)
    mid = oc.set_index("gap").loc[0.0]
    assert abs(mid.p_win + mid.p_draw + mid.p_loss - 1) < 1e-3
    assert oc.p_win.is_monotonic_increasing and oc.p_loss.is_monotonic_decreasing


def test_relegated_clubs_drop_out():
    m, cl = _data()
    gone = m[(m.season == 2026) & ((m.home_team == "B4") | (m.away_team == "B4"))].index
    m = m.drop(gone)                                                 # B4 not in the league this season
    cur, _, _ = power.compute(m, cl, pd.DataFrame(), pd.Timestamp("2027-06-01"))
    assert "B4" not in set(cur.team) and len(cur) == 7
