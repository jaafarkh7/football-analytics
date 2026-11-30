"""Event data: shot parsing, xG model and match-report helpers. No network: synthetic events."""
import math

import numpy as np
import pandas as pd
import pytest

from fa.events import statsbomb as sb
from fa.events import report
from fa.models import xg


def _ev(i, typ, team, player, minute=10, period=1, loc=(60, 40), **extra):
    e = {"id": f"e{i}", "type": {"name": typ}, "team": {"name": team}, "player": {"name": player},
         "minute": minute, "second": 0, "period": period, "location": list(loc),
         "play_pattern": {"name": "Regular Play"}}
    e.update(extra)
    return e


def _shot(i, team, player, loc, outcome="Saved", minute=10, period=1, key_pass=None, **shot):
    s = {"outcome": {"name": outcome}, "body_part": {"name": "Right Foot"}, "type": {"name": "Open Play"},
         "technique": {"name": "Normal"}, "end_location": [120, 40, 1], "statsbomb_xg": 0.1}
    if key_pass:
        s["key_pass_id"] = key_pass
    s.update(shot)
    return _ev(i, "Shot", team, player, minute, period, loc, shot=s)


def _pass(i, team, player, recipient, loc=(50, 40), end=(60, 30), minute=10, **p):
    d = {"recipient": {"name": recipient}, "end_location": list(end)}
    d.update(p)
    return _ev(i, "Pass", team, player, minute, 1, loc, **{"pass": d})


# ---------------- geometry ----------------

def test_distance_and_angle():
    assert sb.distance(120, 40) == 0
    assert sb.distance(108, 40) == pytest.approx(12)
    # From the penalty spot the posts are 4 yards either side, 12 yards out.
    assert sb.angle(108, 40) == pytest.approx(2 * math.atan(4 / 12))
    # Wider and further means a smaller opening.
    assert sb.angle(100, 10) < sb.angle(108, 40)
    assert sb.angle(119, 40) > sb.angle(108, 40)


def test_shots_from_events_reads_features():
    ev = [_pass(1, "A", "P1", "P2", cross=True, height={"name": "High Pass"}),
          _shot(2, "A", "P2", (114, 40), outcome="Goal", key_pass="e1",
                body_part={"name": "Head"}, first_time=True),
          _shot(3, "B", "Q1", (95, 20), under_pressure=False)]
    ev[1]["under_pressure"] = True
    df = sb.shots_from_events(ev, match_id=7)
    assert len(df) == 2 and set(df.match_id) == {7}
    head = df.iloc[0]
    assert head.goal and head.body_part == "Head" and head.first_time and head.under_pressure
    assert head.assisted and head.assist_cross and head.assist_high and not head.assist_through_ball
    assert head.distance == pytest.approx(6)
    other = df.iloc[1]
    assert not other.goal and not other.assisted and other.outcome == "Saved"


# ---------------- xG model ----------------

def _synthetic_shots(n=3000, seed=0):
    """Shots whose chance of scoring falls with distance, plus a few penalties."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(85, 119, n), rng.uniform(15, 65, n)
    d = np.hypot(120 - x, 40 - y)
    p = 1 / (1 + np.exp(-(1.5 - 0.18 * d)))
    df = pd.DataFrame({"x": x, "y": y, "distance": d, "angle": [sb.angle(a, b) for a, b in zip(x, y)],
                       "goal": rng.random(n) < p, "body_part": "Right Foot", "shot_type": "Open Play",
                       "technique": "Normal", "play_pattern": "Regular Play", "statsbomb_xg": p})
    for f in xg.FLAGS:
        df[f] = False
    pens = df.sample(min(150, n // 10), random_state=seed).index
    df.loc[pens, ["shot_type", "x", "y", "distance"]] = ["Penalty", 108, 40, 12]
    df.loc[pens, "goal"] = rng.random(len(pens)) < 0.78
    df["split"] = rng.choice(["train", "valid", "test"], n, p=[0.6, 0.2, 0.2])
    return df


def test_features_shape_and_flags():
    s = _synthetic_shots(50)
    s.loc[s.index[0], "body_part"] = "Head"
    X = xg.features(s)
    assert len(X) == 50 and not X.isna().any().any()
    assert X["body_part=Head"].iloc[0] == 1 and X["head_x_distance"].iloc[0] == pytest.approx(s.distance.iloc[0])


def test_fit_learns_distance_and_handles_penalties():
    out = xg.fit(_synthetic_shots())
    model = out["models"][out["best"]]
    assert 0.5 < out["penalty_xg"] < 1
    assert out["results"].shape[0] == 4                       # three candidates + StatsBomb benchmark
    near = _synthetic_shots(2).assign(distance=[3.0, 30.0], x=[117, 90], y=[40, 40],
                                      angle=[sb.angle(117, 40), sb.angle(90, 40)], shot_type="Open Play")
    p = model.predict(near)
    assert p[0] > p[1] and np.all((p > 0) & (p < 1))
    pen = near.assign(shot_type="Penalty")
    assert np.allclose(model.predict(pen), out["penalty_xg"])


def test_calibration_bins_cover_all_shots():
    y = np.array([0, 1, 0, 1, 0])
    p = np.array([0.01, 0.6, 0.03, 0.4, 0.15])
    cal = xg.calibration(y, p)
    assert cal.shots.sum() == 5


# ---------------- report helpers ----------------

def test_short_name():
    assert report.short_name("Lionel Andrés Messi Cuccittini", "Lionel Messi") == "Messi"
    assert report.short_name("Ángel Fabián Di María Hernández", "Ángel Di María") == "Di María"
    assert report.short_name("Kylian Mbappé Lottin", None) == "Lottin"
    assert report.short_name("Rodri", "Rodri") == "Rodri"


def _match():
    ev = [_shot(1, "A", "P1", (110, 40), outcome="Goal", minute=5),
          _shot(2, "A", "P1", (100, 30), outcome="Off T", minute=20),
          _shot(3, "B", "Q1", (108, 40), outcome="Goal", minute=30, type={"name": "Penalty"}),
          _ev(4, "Own Goal Against", "A", "P2", minute=40),
          _shot(5, "A", "P1", (108, 40), outcome="Goal", period=5, type={"name": "Penalty"}),
          _shot(6, "B", "Q1", (108, 40), outcome="Saved", period=5, type={"name": "Penalty"})]
    for k in range(4):                                          # P1 -> P2 four times, P2 -> P3 twice
        ev.append(_pass(10 + k, "A", "P1", "P2", minute=10 + k))
    ev += [_pass(20, "A", "P2", "P3", minute=12), _pass(21, "A", "P2", "P3", minute=13),
           _pass(22, "A", "P1", "P2", minute=70),              # after the substitution: ignored
           _pass(23, "A", "P1", "P2", minute=11, type={"name": "Corner"}),   # set piece: ignored
           _pass(24, "A", "P1", "P2", minute=11, outcome={"name": "Incomplete"}),
           _ev(30, "Substitution", "A", "P3", minute=60)]
    shots = sb.shots_from_events(ev, 1)
    shootout, shots = shots[shots.period == 5], shots[shots.period < 5].copy()
    shots["xg"] = [0.5, 0.05, 0.79]
    return {"events": ev, "shots": shots, "shootout": shootout, "names": {}, "home": "A", "away": "B",
            "meta": {}, "match_id": 1}


def test_summary_counts_own_goals_and_skips_shootout():
    s = report.summary_table(_match())
    assert s.loc["Goals", "A"] == 1 and s.loc["Goals", "B"] == 2      # B's penalty + A's own goal
    assert s.loc["Shots", "A"] == 2 and s.loc["On target", "A"] == 1
    assert s.loc["Big chances (0.3+ xG)", "B"] == 1
    assert s.loc["xG (our model)", "A"] == pytest.approx(0.55)


def test_shootout_line():
    assert report.shootout_line(_match()) == "A won 1–0 on penalties"
    m = _match()
    m["shootout"] = m["shootout"].iloc[0:0]
    assert report.shootout_line(m) == ""


def test_pass_network_until_first_sub_and_open_play_only():
    nodes, links, until = report.pass_network(_match(), "A", min_passes=3)
    assert until == 60
    assert set(nodes.index) == {"P1", "P2", "P3"}
    assert nodes.loc["P1", "passes"] == 4 and nodes.loc["P2", "passes"] == 2
    assert links.pair.tolist() == [("P1", "P2")] and links["count"].tolist() == [4]


def test_goal_labels_merge_same_spot():
    goals = pd.DataFrame({"x": [108.0, 108.0, 100.0], "y": [40.0, 40.0, 30.0], "t": [80, 118, 81],
                          "minute": [79, 117, 80], "name": ["Mbappé"] * 3,
                          "shot_type": ["Penalty", "Penalty", "Open Play"]})
    labels = [lab for _, _, lab in report._goal_labels(goals)]
    assert any("80'" in lab and "118'" in lab and "pens" in lab for lab in labels)
    assert any(lab.startswith("Mbappé 81'") for lab in labels)
