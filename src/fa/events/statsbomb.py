"""StatsBomb open data: every event of a match (passes, shots, carries...) with pitch locations.

    python -m fa.events.statsbomb shots       # build the shot dataset used by the xG model

Data: https://github.com/statsbomb/open-data. Free for research and analysis; anything
published from it must credit StatsBomb and show their logo (see their media pack).

Pitch coordinates are StatsBomb's: 120 x 80, every team attacking left to right, the goal
at x = 120 between the posts at y = 36 and y = 44.
"""
from __future__ import annotations

import gzip
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from fa.config import DATA_DIR

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
CACHE = DATA_DIR / "statsbomb"
CREDIT = "Data: StatsBomb (open data)"
GOAL_X, POST_LOW, POST_HIGH = 120.0, 36.0, 44.0

# Which competitions train, tune and test the xG model (competition_id, season_id).
SPLITS = {
    "train": [(2, 27), (12, 27)],            # Premier League 2015/16, Serie A 2015/16 (complete seasons)
    "valid": [(7, 27), (9, 27)],             # Ligue 1 2015/16 (complete), Bundesliga 2015/16 (34 matches)
    "test": [(43, 106), (55, 282)],          # World Cup 2022, Euro 2024
}


def _get_json(path: str, cache: bool = True):
    """A file from the open-data repo, cached gzipped under data/statsbomb/."""
    local = CACHE / (path + ".gz")
    if cache and local.exists():
        with gzip.open(local, "rt", encoding="utf-8") as f:
            return json.load(f)
    for attempt in range(8):
        r = requests.get(f"{BASE}/{path}", timeout=120)
        if r.status_code == 429:                       # too many requests: wait as asked, retry
            time.sleep(float(r.headers.get("Retry-After", 5)) + attempt)
            continue
        r.raise_for_status()
        break
    else:
        r.raise_for_status()
    data = r.json()
    if cache:
        local.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(local, "wt", encoding="utf-8") as f:
            json.dump(data, f)
    return data


def competitions() -> pd.DataFrame:
    return pd.json_normalize(_get_json("competitions.json"))


def matches(competition_id: int, season_id: int) -> pd.DataFrame:
    m = pd.json_normalize(_get_json(f"matches/{competition_id}/{season_id}.json"))
    return m.rename(columns={"home_team.home_team_name": "home_team",
                             "away_team.away_team_name": "away_team",
                             "competition.competition_name": "competition",
                             "season.season_name": "season",
                             "competition_stage.name": "stage"})


def events(match_id: int, cache: bool = True) -> list[dict]:
    return _get_json(f"events/{match_id}.json", cache=cache)


# ---------------- shots ----------------

def distance(x: float, y: float) -> float:
    return math.hypot(GOAL_X - x, 40.0 - y)


def angle(x: float, y: float) -> float:
    """Opening angle (radians) between the two posts, seen from the shot."""
    a = math.atan2(POST_HIGH - y, GOAL_X - x) - math.atan2(POST_LOW - y, GOAL_X - x)
    return abs(a)


def shots_from_events(ev: list[dict], match_id: int | None = None) -> pd.DataFrame:
    """One row per shot with the features the xG model uses."""
    passes = {e["id"]: e.get("pass", {}) for e in ev if e["type"]["name"] == "Pass"}
    rows = []
    for e in ev:
        if e["type"]["name"] != "Shot":
            continue
        s = e["shot"]
        x, y = e["location"][:2]
        kp = passes.get(s.get("key_pass_id"), {})
        technique = kp.get("technique", {}).get("name", "")
        rows.append({
            "match_id": match_id, "id": e["id"], "period": e["period"], "minute": e["minute"],
            "second": e["second"], "team": e["team"]["name"], "player": e["player"]["name"],
            "x": x, "y": y, "end_x": s.get("end_location", [None])[0],
            "end_y": (s.get("end_location", [None, None]) + [None])[1],
            "distance": distance(x, y), "angle": angle(x, y),
            "body_part": s.get("body_part", {}).get("name", "Other"),
            "shot_type": s.get("type", {}).get("name", "Open Play"),
            "technique": s.get("technique", {}).get("name", "Normal"),
            "play_pattern": e.get("play_pattern", {}).get("name", "Regular Play"),
            "first_time": bool(s.get("first_time", False)),
            "under_pressure": bool(e.get("under_pressure", False)),
            "one_on_one": bool(s.get("one_on_one", False)),
            "open_goal": bool(s.get("open_goal", False)),
            "follows_dribble": bool(s.get("follows_dribble", False)),
            "assisted": bool(s.get("key_pass_id")),
            "assist_cross": bool(kp.get("cross", False)),
            "assist_through_ball": bool(kp.get("through_ball", False)) or technique == "Through Ball",
            "assist_cutback": bool(kp.get("cut_back", False)),
            "assist_high": kp.get("height", {}).get("name") == "High Pass",
            "outcome": s.get("outcome", {}).get("name", ""),
            "goal": s.get("outcome", {}).get("name") == "Goal",
            "statsbomb_xg": s.get("statsbomb_xg"),
        })
    return pd.DataFrame(rows)


def build_shots(split_competitions: dict[str, list[tuple[int, int]]] = SPLITS, workers: int = 2,
                keep_events: bool = False) -> pd.DataFrame:
    """Shots from every match of the listed competitions. Events are discarded after
    parsing (a match file is ~4 MB) unless keep_events is set."""
    frames = []
    for split, comps in split_competitions.items():
        for comp, season in comps:
            done = CACHE / f"shots_{comp}_{season}.parquet"     # progress survives interruptions
            if done.exists():
                df = pd.read_parquet(done)
                frames.append(df)
                print(f"  {split:<5} {df.competition.iloc[0]}: {len(df)} shots (cached)")
                continue
            ms = matches(comp, season)

            def one(mid):
                return shots_from_events(events(int(mid), cache=keep_events), int(mid))

            with ThreadPoolExecutor(workers) as pool:
                parts = list(pool.map(one, ms.match_id))
            df = pd.concat(parts, ignore_index=True)
            df["split"], df["competition"] = split, f"{ms.competition.iloc[0]} {ms.season.iloc[0]}"
            done.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(done, index=False)
            frames.append(df)
            print(f"  {split:<5} {df.competition.iloc[0]}: {len(ms)} matches, {len(df)} shots")
    return pd.concat(frames, ignore_index=True)


SHOTS_PATH = CACHE / "shots.parquet"


def load_shots(refresh: bool = False) -> pd.DataFrame:
    if SHOTS_PATH.exists() and not refresh:
        return pd.read_parquet(SHOTS_PATH)
    print("Downloading StatsBomb events (only the shots are kept)...")
    df = build_shots()
    SHOTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SHOTS_PATH, index=False)
    return df


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["shots"]:
        d = load_shots(refresh=True)
        print(f"{len(d)} shots, {d.goal.sum()} goals -> {SHOTS_PATH}")
