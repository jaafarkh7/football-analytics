"""Lebanese league: data entry, API parsing, stats and slides. Offline, in a temporary folder."""
import pandas as pd
import pytest

from fa.lebanon import cards, data, stats


@pytest.fixture
def store_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "DIR", tmp_path)
    monkeypatch.setattr(data, "RESULTS", tmp_path / "results.csv")
    monkeypatch.setattr(data, "EVENTS", tmp_path / "events.csv")
    return tmp_path


def _results(rows):
    return pd.DataFrame([dict(season=2025, date=d, round="", home=h, away=a, home_goals=hg, away_goals=ag,
                              ht_home=hh, ht_away=ha, source="manual", fixture_id=None)
                         for d, h, a, hg, ag, hh, ha in rows], columns=data.RESULT_COLS)


SEASON = _results([
    ("2025-09-01", "Ahed", "Nejmeh", 2, 1, 0, 1),     # Ahed come back from 0-1 down
    ("2025-09-08", "Nejmeh", "Ansar", 0, 0, 0, 0),
    ("2025-09-15", "Ansar", "Ahed", 3, 1, 1, 1),
    ("2025-09-22", "Nejmeh", "Ahed", 2, 2, 2, 0),     # Nejmeh throw away a 2-0 half-time lead
    ("2025-09-29", "Ahed", "Ansar", 1, 0, 1, 0),
    ("2025-10-06", "Ansar", "Nejmeh", 0, 3, 0, 1),
])


def test_parse_score_and_goals():
    assert data.parse_score("2-1") == (2, 1) and data.parse_score(" 0 : 3 ") == (0, 3)
    with pytest.raises(SystemExit):
        data.parse_score("two-one")
    g = data.parse_goals("Haidar 23, Haidar 67p | Choka 80, Saad 90+2og", "Ahed", "Nejmeh")
    assert [(x["team"], x["player"], x["minute"], x["kind"]) for x in g] == [
        ("Ahed", "Haidar", 23, "goal"), ("Ahed", "Haidar", 67, "penalty"),
        ("Nejmeh", "Choka", 80, "goal"), ("Nejmeh", "Saad", 90, "own_goal")]


def test_add_checks_goals_match_score_and_replaces(store_dir):
    data.add("2026-12-06", "Ahed", "2-1", "Nejmeh", "1-0", "Haidar 23, Haidar 67p | Choka 80", "", None)
    r, e = data.load_results(2026), data.load_events(2026)
    assert len(r) == 1 and r.iloc[0].home_goals == 2 and r.iloc[0].ht_home == 1 and len(e) == 3
    with pytest.raises(SystemExit):
        data.add("2026-12-06", "Ahed", "3-1", "Nejmeh", None, "Haidar 23 | Choka 80", "", None)
    data.add("2026-12-06", "Ahed", "3-1", "Nejmeh", None, None, "", None)      # corrected score, no scorers
    r, e = data.load_results(2026), data.load_events(2026)
    assert len(r) == 1 and r.iloc[0].home_goals == 3 and len(e) == 0


def _fixture(fid, home, away, hg, ag, ht=(0, 0), events=(), status="FT"):
    return {"fixture": {"id": fid, "date": "2025-10-05T13:00:00+03:00", "status": {"short": status}},
            "league": {"round": "Regular Season - 3"},
            "teams": {"home": {"name": home}, "away": {"name": away}},
            "goals": {"home": hg, "away": ag}, "score": {"halftime": {"home": ht[0], "away": ht[1]}},
            "events": [{"time": {"elapsed": m, "extra": x}, "team": {"name": t}, "player": {"name": p},
                        "type": ty, "detail": de} for m, x, t, p, ty, de in events]}


def test_parse_fixtures_and_own_goal_reconcile():
    fx = [_fixture(1, "Ahed", "Nejmeh", 2, 1, (1, 0), [
              (10, None, "Ahed", "Haidar", "Goal", "Normal Goal"),
              (55, None, "Ahed", "Choka", "Goal", "Own Goal"),          # listed under the scorer's side
              (60, None, "Nejmeh", "Saad", "Goal", "Missed Penalty"),
              (90, 4, "Ahed", "Maatouk", "Goal", "Penalty"),
              (30, None, "Nejmeh", "X", "Card", "Yellow Card"),
              (70, None, "Ahed", "Y", "Card", "Red Card"),
              (80, None, "Ahed", "Z", "subst", "Substitution 1")]),
          _fixture(2, "Ansar", "Safa", None, None, status="NS")]
    r, e = data.parse_fixtures(fx, 2025)
    assert len(r) == 1 and r.iloc[0].ht_home == 1 and r.iloc[0].fixture_id == 1
    assert e.kind.tolist() == ["goal", "own_goal", "penalty", "yellow", "red"]
    assert e[e.kind == "penalty"].minute.iloc[0] == 90
    # 3 goal events for Ahed vs a 2-1 score: swapping the own goal makes it add up
    fixed, bad = data.reconcile(r, e)
    assert bad == 0 and fixed[fixed.kind == "own_goal"].team.iloc[0] == "Nejmeh"


def test_table_and_form():
    t = stats.table(SEASON)
    assert t.loc["Ahed", "Pts"] == 7 and t.loc["Nejmeh", "Pts"] == 5 and t.loc["Ansar", "Pts"] == 4
    assert list(t.index) == ["Ahed", "Nejmeh", "Ansar"]
    assert t.loc["Ahed", "form"] == "WLDW" and t.P.sum() == 12
    home = stats.table(SEASON, "home")
    assert home.loc["Ahed", "P"] == 2 and home.loc["Ahed", "Pts"] == 6


def test_attack_defence_halves_streaks():
    a = stats.attack_defence(SEASON)
    assert a.loc["Nejmeh", "clean sheets"] == 2 and a.loc["Ansar", "failed to score"] == 3
    h = stats.halves(SEASON)
    assert h.loc["Ahed", "points from losing at HT"] == 4            # 2-1 win and 2-2 draw from behind
    assert h.loc["Nejmeh", "points dropped from winning at HT"] == 2 + 3   # 2-2 from 2-0, 1-2 from 1-0
    s = stats.streaks(SEASON)
    assert s.loc["Ahed", "unbeaten"] == 2 and s.loc["Ansar", "without a win"] == 2


def test_scorers_timing_discipline():
    ev = pd.DataFrame([dict(season=2025, date="2025-09-01", home="Ahed", away="Nejmeh", team=t, player=p,
                            minute=m, kind=k, fixture_id=None)
                       for t, p, m, k in [("Ahed", "Haidar", 50, "goal"), ("Ahed", "Haidar", 92, "penalty"),
                                          ("Nejmeh", "Choka", 10, "goal"), ("Ahed", "Y", 30, "yellow"),
                                          ("Nejmeh", "Z", 70, "red")]])
    sc = stats.top_scorers(ev, SEASON)
    assert sc.iloc[0].player == "Haidar" and sc.iloc[0].goals == 2 and sc.iloc[0].penalties == 1
    assert sc.iloc[0]["share of team goals %"] == pytest.approx(100 * 2 / 6)
    tm = stats.goal_timing(ev)
    assert tm.loc["Ahed", ("scored", "76-90")] == 1 and tm.loc["Nejmeh", ("conceded", "46-60")] == 1
    assert tm.loc["Ahed", ("conceded", "1-15")] == 1
    d = stats.discipline(ev, SEASON)
    assert d.loc["Nejmeh", "red"] == 1 and d.loc["Ahed", "yellow"] == 1


def test_league_summary_and_biggest_wins():
    s = stats.league_summary(SEASON)
    assert s["matches"] == 6 and s["goals per match"] == pytest.approx(15 / 6)
    assert stats.biggest_wins(SEASON, 1).iloc[0].away == "Nejmeh"          # 0-3


def test_cards_render(store_dir, tmp_path):
    data.store(SEASON, pd.DataFrame(columns=data.EVENT_COLS))
    paths = cards.make_cards(2025, tmp_path / "out")
    names = [p.name for p in paths]
    assert "leb_1_table.png" in names and "leb_6_halves.png" in names
    assert "leb_4_scorers.png" not in names                            # no goal events stored
    assert all(p.stat().st_size > 10_000 for p in paths)


def test_season_file_template_and_load(store_dir):
    data.store(SEASON, pd.DataFrame(columns=data.EVENT_COLS))          # earlier season -> names in template
    data.template(2026)
    text = data.season_file(2026).read_text()
    assert "Ahed, Ansar, Nejmeh" in text
    with pytest.raises(SystemExit):
        data.template(2026)                                            # never overwrites
    data.season_file(2026).write_text(text + "\n".join([
        "2026-09-20 | Ahed 2-1 Nejmeh | 1-0 | Haidar 23, Haidar 67p | Choka 80",
        "2026-09-21 | Ansar 0-0 Safa",
        "2026-09-27 | Nejmeh 3-1 Ansar | 2-1 | Choka 10, Choka 50, Saad 90+3 | Abata 30og",
        ""]))
    data.load_file(2026)
    data.load_file(2026)                                              # repeating doesn't double
    r, e = data.load_results(2026), data.load_events(2026)
    assert len(r) == 3 and r.iloc[1].ht_home != r.iloc[1].ht_home      # Ansar-Safa: no half-time (NaN)
    assert len(e) == 7 and e[e.kind == "own_goal"].team.iloc[0] == "Ansar"
    assert e[e.player == "Saad"].minute.iloc[0] == 90


def test_season_file_rejects_bad_lines_and_loads_nothing(store_dir):
    data.DIR.mkdir(parents=True, exist_ok=True)
    data.season_file(2026).write_text("\n".join([
        "2026-09-20 | Ahed 2-1 Nejmeh",
        "2026-09-21 | Ansar 2-0 Safa | | Abata 12",                       # scorers don't add up
        "20/09/2026 | Safa 1-1 Tripoli",                                  # wrong date format
        "2026-09-22 | Bourj 1-0 Racing | 2-0"]))                          # half-time above full-time
    with pytest.raises(SystemExit) as err:
        data.load_file(2026)
    msg = str(err.value)
    assert "line 2" in msg and "line 3" in msg and "line 4" in msg and "line 1" not in msg
    assert data.load_results(2026).empty


def test_shooting_stats():
    r = SEASON.assign(home_shots=[10, 8, 12, 9, 15, 6], away_shots=[5, 8, 7, 11, 4, 14],
                      home_sot=[4, 2, 6, 3, 5, 1], away_sot=[2, 3, 3, 5, 1, 6])
    s = stats.shooting(r)
    # Ahed: shots 10 + 7 + 11 + 15 = 43 for, 5 + 12 + 9 + 4 = 30 against, 5 goals from 43 shots
    assert s.loc["Ahed", "shots/G"] == pytest.approx(43 / 4)
    assert s.loc["Ahed", "shot share %"] == pytest.approx(100 * 43 / 73)
    assert s.loc["Ahed", "conversion %"] == pytest.approx(100 * 6 / 43)
    assert stats.shooting(SEASON).empty                               # Lebanon: no shot counts


def test_export_current_results(monkeypatch, tmp_path):
    from fa.data import load_results as lr
    monkeypatch.setattr(lr, "CURRENT_CSV", tmp_path / "results_current.csv")
    df = pd.DataFrame({"match_id": ["a", "b"], "league": ["EPL", "EPL"], "season": [2025, 2026],
                       "date": pd.to_datetime(["2026-03-01", "2026-09-01"]), "home_team": ["X", "Y"],
                       "away_team": ["Y", "X"], "home_goals": [1, 2], "away_goals": [0, 2],
                       "ht_home_goals": [1, 0], "ht_away_goals": [0, 1], "home_shots": [10, 12],
                       "away_shots": [5, 9], "home_sot": [4, 5], "away_sot": [1, 3]})
    path = lr.export_current(df, 2026)
    out = pd.read_csv(path)
    assert len(out) == 1 and out.iloc[0].home == "Y" and out.iloc[0].date == "2026-09-01"
    assert {"ht_home", "home_shots", "away_sot"} <= set(out.columns)
    assert len(stats.table(out)) == 2
