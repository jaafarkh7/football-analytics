"""Top scorers from football-data.org: parsing and team-name conversion."""
from fa.data import scorers

PAYLOAD = {"season": {"startDate": "2026-08-21"},
           "scorers": [{"player": {"name": "Erling Haaland", "nationality": "Norway", "section": "Offence"},
                        "team": {"id": 65, "name": "Manchester City FC", "shortName": "Man City"},
                        "playedMatches": 14, "goals": 16, "assists": 2, "penalties": 3},
                       {"player": {"name": "Bukayo Saka"}, "team": {"id": 57, "name": "Arsenal FC", "shortName": "Arsenal"},
                        "playedMatches": 14, "goals": 7, "assists": None, "penalties": None}]}


def test_parse_maps_teams_and_fills_missing():
    df = scorers.parse(PAYLOAD, "EPL", {57: "Arsenal"})
    assert df.season.tolist() == [2026, 2026]
    assert df.team.tolist() == ["Man City", "Arsenal"]          # unknown id falls back to their short name
    assert df.iloc[1].assists == 0 and df.iloc[1].penalties == 0
    assert df.iloc[0].goals == 16 and df.iloc[0].played == 14
    assert list(df.columns) == scorers.COLS


def test_parse_empty():
    assert scorers.parse({}, "UCL", {}).empty


def test_history_and_recent_form(monkeypatch, tmp_path):
    import pandas as pd
    monkeypatch.setattr(scorers, "HISTORY", tmp_path / "h.csv")
    day = lambda d, g, a: pd.DataFrame({"updated": [d], "competition": ["EPL"], "player": ["Saka"],  # noqa: E731
                                        "team": ["Arsenal"], "goals": [g], "assists": [a]})
    scorers.save_history(day("2026-11-20", 3, 1))
    scorers.save_history(day("2026-11-29", 5, 2))
    scorers.save_history(day("2026-12-07", 8, 2))
    scorers.save_history(day("2026-12-07", 8, 3))                     # re-run the same day replaces it
    h = pd.read_csv(scorers.HISTORY)
    assert len(h) == 3
    f = scorers.recent_form(h, days=7)
    assert f.iloc[0].goals_recent == 3 and f.iloc[0].assists_recent == 1 and f.iloc[0].since == pd.Timestamp("2026-11-29")
    assert scorers.recent_form(h[h.date == "2026-12-07"]).empty      # no week-old snapshot yet
