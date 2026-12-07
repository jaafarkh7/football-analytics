"""Match previews (head to head) and club crests."""
import pandas as pd

from fa import previews
from fa.data import crests


def test_head_to_head_either_way_round():
    hist = pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2023-05-01", "2024-02-01", "2024-03-01"]),
                         "league": ["EPL", "EPL", "UCL", "EPL"],
                         "home_team": ["Arsenal", "Chelsea", "Arsenal", "Arsenal"],
                         "away_team": ["Chelsea", "Arsenal", "Chelsea", "Spurs"],
                         "home_goals": [2, 1, 0, 3], "away_goals": [1, 1, 0, 0]})
    out = previews.meetings(hist, {previews.pair_key("Chelsea", "Arsenal")})
    assert len(out) == 3 and out.date.tolist() == ["2024-02-01", "2023-05-01", "2020-01-01"]
    assert set(out.pair) == {"Arsenal | Chelsea"} and "UCL" in set(out.league)


def test_crest_rows_cover_every_name():
    teams = [{"id": 57, "name": "Arsenal FC", "shortName": "Arsenal", "tla": "ARS", "crest": "https://x/57.png"},
             {"id": 1903, "name": "Sport Lisboa e Benfica", "shortName": "Benfica", "crest": "https://x/1903.png"},
             {"id": 9, "name": "No Crest FC"}]
    rows = crests.rows_for(teams, {57: "Arsenal"})
    names = {r["name"] for r in rows}
    assert {"Arsenal", "Arsenal FC", "ARS", "Benfica", "Sport Lisboa e Benfica"} <= names
    assert "No Crest FC" not in names
