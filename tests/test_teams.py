"""Team pages: one team's matches, halves, goal timing, highlights and xG summary."""
import pandas as pd
import pytest

from fa import teams as tm

R = pd.DataFrame({
    "date": ["2026-08-10", "2026-08-17", "2026-08-24", "2026-08-31"],
    "home": ["Arsenal", "Chelsea", "Arsenal", "Leeds"], "away": ["Chelsea", "Arsenal", "Leeds", "Arsenal"],
    "home_goals": [3, 2, 0, 1], "away_goals": [0, 2, 1, 4], "ht_home": [1, 2, 0, 1], "ht_away": [0, 0, 0, 0],
    "home_shots": [20, 9, 25, 6], "away_shots": [5, 12, 3, 18], "home_sot": [8, 4, 6, 2], "away_sot": [1, 5, 1, 9]})

XG = pd.DataFrame({
    "date": ["2026-08-10", "2026-08-17", "2026-08-24", "2026-08-31"], "team": "Arsenal",
    "opponent": ["Chelsea", "Chelsea", "Leeds", "Leeds"], "venue": ["home", "away", "home", "away"],
    "goals_for": [3, 2, 0, 4], "goals_against": [0, 2, 1, 1], "xg_for": [2.1, 1.0, 2.8, 1.5],
    "xg_against": [0.3, 1.9, 0.4, 0.9], "big_chances_for": [2, 1, 3, 1], "big_chances_against": [0, 2, 0, 1]})


def test_matches_from_one_side():
    m = tm.matches(R, "Arsenal")
    assert m.opponent.tolist() == ["Chelsea", "Chelsea", "Leeds", "Leeds"]
    assert m.result.tolist() == ["W", "D", "L", "W"]
    assert m.shots.tolist() == [20, 12, 25, 18] and m.shots_against.tolist() == [5, 9, 3, 6]


def test_halves():
    h = tm.halves(tm.matches(R, "Arsenal"))
    assert h["scored_1st"] == 1 and h["scored_2nd"] == 3 + 2 + 0 + 4 - 1
    assert h["behind_at_ht"] == 2 and h["behind_at_ht_points"] == 1 + 3      # 2-2 draw and 4-1 win from behind
    assert h["led_at_ht"] == 1 and h["led_at_ht_and_won"] == 1


def test_timing_spells_and_stoppage():
    goals = pd.DataFrame({"team": ["Arsenal", "Arsenal", "Chelsea", "Arsenal", "Leeds"],
                          "opponent": ["Chelsea", "Chelsea", "Arsenal", "Leeds", "Arsenal"],
                          "minute": [3, 45, 47, 90, 77]})
    t = tm.timing(goals, "Arsenal")
    assert t.loc["1-15", "scored"] == 1 and t.loc["31-45+", "scored"] == 1      # 45' stays in the first half
    assert t.loc["46-60", "conceded"] == 1 and t.loc["76-90+", "scored"] == 1 and t.loc["76-90+", "conceded"] == 1
    assert tm.timing(pd.DataFrame(), "Arsenal") is None


def test_highlights_with_and_without_xg():
    m = tm.matches(R, "Arsenal")
    cards = dict((k, (v, d)) for k, v, d in tm.highlights(m))
    assert cards["Biggest win"][0] == "4–1" and cards["Heaviest defeat"][0] == "0–1"
    assert cards["Most shots in a game"][0] == "25" and "Leeds" in cards["Most shots in a game"][1]
    assert "Highest xG in a game" not in cards
    cards = dict((k, (v, d)) for k, v, d in tm.highlights(m, XG))
    assert cards["Highest xG in a game"][0] == "2.80" and "Leeds" in cards["Highest xG in a game"][1]
    assert cards["Highest xG allowed"][0] == "1.90"
    assert cards["Unluckiest defeat"][0] == "lost 0–1"
    assert cards["Most clinical"][0].startswith("4 goals")


def test_xg_summary_and_rank():
    s = tm.xg_summary(XG)
    assert s["xg_for"] == pytest.approx(7.4) and s["finishing"] == pytest.approx(9 - 7.4)
    assert s["goalkeeping"] == pytest.approx(3.5 - 4)
    v = pd.Series({"A": 10, "B": 30, "C": 20})
    assert tm.league_rank(v, "C") == "2nd of 3" and tm.league_rank(v, "C", higher_is_better=False) == "2nd of 3"
    assert tm.league_rank(v, "A", higher_is_better=False) == "1st of 3"


def test_goals_from_lebanese_events():
    ev = pd.DataFrame({"date": ["2026-10-01"] * 3, "home": ["Safa"] * 3, "away": ["Nejmeh"] * 3,
                       "team": ["Safa", "Nejmeh", "Safa"], "player": ["a", "b", "c"], "minute": [10, 50, 60],
                       "kind": ["goal", "penalty", "yellow"]})
    g = tm.goals_from_events(ev)
    assert len(g) == 2 and g.opponent.tolist() == ["Nejmeh", "Safa"] and g.penalty.tolist() == [False, True]


def test_xg_export_shapes():
    from fa.events import xg_export
    ms = pd.DataFrame({"id": [1], "datetime": [pd.Timestamp("2026-10-01 15:00")], "home": ["Manchester United"],
                       "away": ["Arsenal"], "home_goals": [1], "away_goals": [2], "played": [True], "season": [2026]})
    shots = pd.DataFrame({"match_id": [1] * 4, "team": ["Manchester United", "Arsenal", "Arsenal", "Arsenal"],
                          "xg": [0.5, 0.4, 0.1, 0.35], "understat_xg": [0.45, 0.3, 0.1, 0.4],
                          "goal": [True, True, False, True], "minute": [20, 30, 50, 88], "player": ["B", "S", "S", "H"],
                          "situation": ["OpenPlay", "Penalty", "OpenPlay", "OpenPlay"]})
    names = {"Manchester United": "Man United"}
    t = xg_export.team_matches(shots, ms, names, "EPL")
    mu = t[t.team == "Man United"].iloc[0]
    assert mu.opponent == "Arsenal" and mu.xg_for == pytest.approx(0.5) and mu.xg_against == pytest.approx(0.85)
    assert mu.big_chances_against == 2 and mu.shots_against == 3
    g = xg_export.goal_minutes(shots, ms, names, "EPL")
    assert len(g) == 3 and g[g.player == "B"].team.iloc[0] == "Man United" and g.penalty.sum() == 1


def test_player_xg_and_xa():
    from fa.events import xg_export
    shots = pd.DataFrame({"player": ["Saka", "Saka", "Havertz", "Havertz", "Palmer"],
                          "team": ["Arsenal", "Arsenal", "Arsenal", "Arsenal", "Chelsea"],
                          "xg": [0.4, 0.79, 0.2, 0.5, 0.1], "goal": [True, True, False, True, False],
                          "situation": ["OpenPlay", "Penalty", "OpenPlay", "OpenPlay", "OpenPlay"],
                          "assister": [None, None, "Saka", "Ødegaard", None]})
    t = xg_export.player_table(shots, {}, "EPL", 2026).set_index("player")
    assert t.loc["Saka", "shots"] == 2 and t.loc["Saka", "xg"] == pytest.approx(1.19)
    assert t.loc["Saka", "npxg"] == pytest.approx(0.4) and t.loc["Saka", "xa"] == pytest.approx(0.2)
    assert t.loc["Saka", "key_passes"] == 1 and t.loc["Saka", "assists"] == 0
    assert t.loc["Ødegaard", "shots"] == 0 and t.loc["Ødegaard", "assists"] == 1    # creator who never shot
    assert t.loc["Havertz", "goals"] == 1 and t.loc["Palmer", "xa"] == 0
