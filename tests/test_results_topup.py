"""Recent results from football-data.org fill the gap until football-data.co.uk publishes them."""
import numpy as np
import pandas as pd

from fa.data import load_results as lr
from fa.data.fixtures_api import matches_to_frame


def _couk():
    return pd.DataFrame({"date": pd.to_datetime(["2026-12-06", "2026-12-06"]), "home_team": ["Arsenal", "Chelsea"],
                         "away_team": ["Leeds", "Everton"], "home_goals": [2, 0], "away_goals": [0, 0],
                         "odds_home": [1.5, 2.0], "odds_draw": [4.0, 3.4], "odds_away": [6.0, 3.8],
                         "home_shots": [15, 9], "away_shots": [4, 8], "home_sot": [6, 2], "away_sot": [1, 3],
                         "ht_home_goals": [1, 0], "ht_away_goals": [0, 0], "source": "football-data",
                         "league": "EPL", "season": 2026, "result": ["H", "D"],
                         "match_id": ["EPL_20261206_Arsenal_Leeds", "EPL_20261206_Chelsea_Everton"]})


def test_top_up_adds_only_missing_matches():
    api = pd.DataFrame({"league": ["EPL", "EPL"], "date": pd.to_datetime(["2026-12-07", "2026-12-13"]),
                        "home_team": ["Arsenal", "Leeds"], "away_team": ["Leeds", "Chelsea"],
                        "home_goals": [2, 1], "away_goals": [0, 3], "ht_home": [1, 1], "ht_away": [0, 1]})
    out = lr.top_up(_couk(), api, 2026)
    assert len(out) == 3                                   # Arsenal-Leeds already there (dated a day apart)
    new = out[out.source == "football-data.org"].iloc[0]
    assert (new.home_team, new.away_team, new.result) == ("Leeds", "Chelsea", "A")
    assert new.ht_home_goals == 1 and np.isnan(new.home_shots) and np.isnan(new.odds_home)
    assert new.match_id == "EPL_20261213_Leeds_Chelsea" and out.match_id.is_unique
    kept = out[out.match_id == "EPL_20261206_Arsenal_Leeds"].iloc[0]
    assert kept.source == "football-data" and kept.home_shots == 15        # the richer row wins


def test_top_up_nothing_new():
    assert lr.top_up(_couk(), pd.DataFrame(), 2026).equals(_couk())


def test_api_parser_keeps_half_time():
    payload = {"matches": [{"status": "FINISHED", "utcDate": "2026-12-13T16:30:00Z",
                            "homeTeam": {"id": 341, "shortName": "Leeds"}, "awayTeam": {"id": 61, "shortName": "Chelsea"},
                            "score": {"duration": "REGULAR", "fullTime": {"home": 1, "away": 3},
                                      "halfTime": {"home": 1, "away": 1}}}]}
    fx = matches_to_frame(payload, "EPL", {341: ("EPL", "Leeds"), 61: ("EPL", "Chelsea")}, statuses={"FINISHED"})
    r = fx.iloc[0]
    assert (r.home_goals, r.away_goals, r.ht_home, r.ht_away) == (1, 3, 1, 1)
    assert r.home_league == "EPL" and r.away_league == "EPL"
