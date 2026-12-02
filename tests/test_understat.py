"""Understat shots -> our xG -> slides and Telegram posts. Offline: Understat's API is faked."""
import json

import numpy as np
import pandas as pd
import pytest

from fa.events import understat as us
from fa.events import xg_posts
from fa.models import xg_lite


def _shot(i, side, minute, X, Y, result="MissedShots", situation="OpenPlay", body="RightFoot",
          last="Pass", assisted="Someone", player="Bukayo Saka", match_id=1, hg=1, ag=0):
    return {"id": str(i), "minute": str(minute), "result": result, "X": str(X), "Y": str(Y), "xG": "0.1",
            "player": player, "h_a": side, "player_id": "1", "situation": situation, "season": "2026",
            "shotType": body, "match_id": str(match_id), "h_team": "Arsenal", "a_team": "Chelsea",
            "h_goals": str(hg), "a_goals": str(ag), "date": "2026-11-29 16:30:00",
            "player_assisted": assisted, "lastAction": last}


def _match_shots(match_id=1, hg=1, ag=0):
    return [_shot(1, "h", 10, 0.885, 0.5, "Goal", "Penalty", match_id=match_id, hg=hg, ag=ag),
            _shot(2, "h", 30, 0.95, 0.55, "SavedShot", body="Head", last="Cross", match_id=match_id, hg=hg, ag=ag),
            _shot(3, "a", 50, 0.75, 0.3, "BlockedShot", last="TakeOn", assisted=None, player="Cole Palmer",
                  match_id=match_id, hg=hg, ag=ag),
            _shot(4, "a", 70, 0.9, 0.5, "OwnGoal", match_id=match_id, hg=hg, ag=ag),
            _shot(5, "a", 88, 0.92, 0.45, "Goal" if ag else "MissedShots", player="Cole Palmer",
                  match_id=match_id, hg=hg, ag=ag)]


def test_to_shots_converts_positions_and_details():
    s = us.to_shots(_match_shots())
    assert len(s) == 4                                         # the own goal is not a shot
    pen = s.iloc[0]
    assert pen.x == pytest.approx(108, abs=0.2) and pen.y == pytest.approx(40, abs=0.2)
    assert pen.situation == "Penalty" and pen.goal and pen.team == "Arsenal"
    head = s.iloc[1]
    assert head.body == "Head" and head.last_action == "Cross" and head.outcome == "Saved"
    drib = s.iloc[2]
    assert drib.team == "Chelsea" and drib.last_action == "TakeOn" and drib.outcome == "Blocked"
    assert set(s.last_action) <= {"Cross", "Throughball", "TakeOn", "Pass", "None"}


def test_short_name():
    assert us.short_name("Bukayo Saka") == "Saka"
    assert us.short_name("Virgil van Dijk") == "van Dijk"
    assert us.short_name("Rodri") == "Rodri"


def test_goal_distribution_and_match_probs():
    p = us.goal_distribution([0.5, 0.5])
    assert p == pytest.approx([0.25, 0.5, 0.25])
    h, d, a = us.match_probs([0.5], [])
    assert (h, d, a) == pytest.approx((0.5, 0.5, 0.0))
    h, d, a = us.match_probs([0.3, 0.2, 0.1], [0.4, 0.05])
    assert h + d + a == pytest.approx(1)


def test_xpts_table():
    ms = pd.DataFrame([{"id": 1, "home": "Arsenal", "away": "Chelsea", "home_goals": 1, "away_goals": 0,
                        "played": True},
                       {"id": 2, "home": "Chelsea", "away": "Arsenal", "home_goals": 2, "away_goals": 2,
                        "played": True}])
    shots = pd.DataFrame({"match_id": [1, 1, 2, 2], "team": ["Arsenal", "Chelsea", "Chelsea", "Arsenal"],
                          "xg": [0.9, 0.1, 0.5, 0.5]})
    t = us.xpts_table(ms, shots)
    assert t.loc["Arsenal", "points"] == 4 and t.loc["Chelsea", "points"] == 1
    assert t.loc["Arsenal", "xpts"] > t.loc["Chelsea", "xpts"]
    # Points available per match: 2 (draw) to 3 (win); xPts per match must sit in that range.
    assert 2 * 2 <= t.xpts.sum() <= 2 * 3


def test_lite_model_from_training_file():
    model = xg_lite.load_model()
    s = us.to_shots(_match_shots())
    p = model.predict(s)
    assert np.all((p > 0) & (p < 1))
    assert p[0] == pytest.approx(model.penalty_xg)
    near = s.iloc[[1]].assign(body="Foot", last_action="Pass")
    far = near.assign(distance=30.0, angle=0.2, x=90.0)
    assert model.predict(near)[0] > model.predict(far)[0]


def test_from_statsbomb_mapping():
    sb = pd.DataFrame({"x": [108.0, 100.0, 110.0], "y": [40.0, 30.0, 40.0], "distance": [12.0, 22.0, 10.0],
                       "angle": [0.6, 0.3, 0.7], "body_part": ["Right Foot", "Head", "Left Foot"],
                       "shot_type": ["Penalty", "Open Play", "Free Kick"],
                       "play_pattern": ["Regular Play", "From Corner", "From Free Kick"],
                       "assist_cross": [False, True, False], "assist_through_ball": [False] * 3,
                       "follows_dribble": [False] * 3, "assisted": [False, True, False], "goal": [True, False, False]})
    t = xg_lite.from_statsbomb(sb)
    assert t.situation.tolist() == ["Penalty", "FromCorner", "DirectFreekick"]
    assert t.body.tolist() == ["Foot", "Head", "Foot"] and t.last_action.tolist() == ["None", "Cross", "None"]


def _league(now):
    def m(i, h, a, hg, ag, hx, ax, hours_ago, played=True):
        return {"id": str(i), "isResult": played, "h": {"id": "1", "title": h, "short_title": h[:3]},
                "a": {"id": "2", "title": a, "short_title": a[:3]}, "goals": {"h": str(hg), "a": str(ag)},
                "xG": {"h": str(hx), "a": str(ax)},
                "datetime": f"{now - pd.Timedelta(hours=hours_ago):%Y-%m-%d %H:%M:%S}"}
    return {"dates": [m(1, "Arsenal", "Chelsea", 1, 0, 1.2, 0.4, 20),
                      m(2, "Arsenal", "Chelsea", 0, 2, 2.9, 0.6, 15),        # most surprising
                      m(3, "Arsenal", "Chelsea", 1, 1, 0.5, 0.5, 30),
                      m(4, "Arsenal", "Chelsea", 3, 0, 2.0, 0.2, 24 * 9),    # too old for the daily post
                      m(5, "Arsenal", "Chelsea", 0, 0, 0, 0, -48, played=False)],
            "teams": {}, "players": []}


def test_pick_recent_interesting_not_posted():
    now = pd.Timestamp("2026-11-30 06:00")
    us_ms = _frame(now)
    chosen = xg_posts.pick(us_ms, now, done=set(), n=2)
    assert chosen.id.tolist() == [2, 1]
    assert xg_posts.pick(us_ms, now, done={"2"}, n=2).id.tolist() == [1, 3]


def _frame(now):
    data = _league(now)
    rows = []
    for m in data["dates"]:
        played = m["isResult"]
        rows.append({"id": int(m["id"]), "datetime": pd.Timestamp(m["datetime"]), "home": m["h"]["title"],
                     "away": m["a"]["title"], "home_goals": int(m["goals"]["h"]) if played else None,
                     "away_goals": int(m["goals"]["a"]) if played else None,
                     "home_xg_understat": float(m["xG"]["h"]) if played else None,
                     "away_xg_understat": float(m["xG"]["a"]) if played else None, "played": played})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_understat(monkeypatch, tmp_path):
    now = pd.Timestamp("2026-11-30 06:00")
    league = _league(now)
    goals = {int(m["id"]): (int(m["goals"]["h"]), int(m["goals"]["a"])) for m in league["dates"]}

    def fake_get(path):
        if path.startswith("getLeagueData/"):
            return league
        mid = int(path.split("/")[-1])
        shots = _match_shots(mid, *goals[mid])
        return {"shots": {"h": [s for s in shots if s["h_a"] == "h"], "a": [s for s in shots if s["h_a"] == "a"]}}

    monkeypatch.setattr(us, "_get", fake_get)
    monkeypatch.setattr(us, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(xg_posts, "posted_ids", lambda: set())
    return now, tmp_path


def test_daily_xg_posts_end_to_end(fake_understat, monkeypatch):
    now, tmp = fake_understat
    folder = tmp / "cards"
    monkeypatch.setattr("sys.argv", ["x", "--folder", str(folder), "--xpts", "--now", str(now)])
    xg_posts.main()
    names = sorted(p.name for p in folder.glob("*.png"))
    assert "xg_2_1_summary_en.png" in names and "xg_2_3_xg_race_en.png" in names
    assert "xpts_PL_en.png" in names
    assert not any(n.startswith("xg_4_") or n.startswith("xg_3_") for n in names)   # old / third match
    caps = json.loads((folder / "xg_captions_en.json").read_text())
    assert caps["2"].startswith("Arsenal 0–2 Chelsea") and "but lost" in caps["2"]
    assert "xpts_PL" in caps

    from fa.telegram import CAPTIONS, xg_posts as plan_xg
    posts = plan_xg(folder, "en", CAPTIONS["en"])
    albums = [p for p in posts if p["kind"] == "xg"]
    assert len(albums) == 2 and all(len(p["files"]) == 3 for p in albums)
    assert [p for p in posts if p["kind"] == "xpts"][0]["caption"].startswith("Premier League")


def test_verdict_wording():
    s = pd.DataFrame({"team": ["A", "B"], "xg": [2.0, 0.5]})
    m = {"shots": s, "home": "A", "away": "B", "goals": {"A": 0, "B": 0}}
    assert xg_posts.verdict(m) == "A created the better chances (2.0 xG vs 0.5) but only drew."
    m["goals"] = {"A": 2, "B": 1}
    assert xg_posts.verdict(m).endswith("and won.")
    m["shots"] = pd.DataFrame({"team": ["A", "B"], "xg": [1.0, 0.9]})
    assert xg_posts.verdict(m).startswith("The chances were close")
