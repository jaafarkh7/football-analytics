"""Lebanese Premier League: results, half-time scores, goals and cards.

    python -m fa.lebanon.data probe                 # league id, seasons, what the free plan allows (~3 requests)
    python -m fa.lebanon.data import 2025           # one season from API-Football (~10 requests)
    python -m fa.lebanon.data add 2026-12-06 "Al Ahed" 2-1 "Nejmeh" --ht 1-0 \\
        --goals "Haidar 23, Haidar 67p | Choka 80"  # type in a result yourself
    python -m fa.lebanon.data template 2026         # a season file to type results into
    python -m fa.lebanon.data load 2026             # load that file (safe to repeat)
    python -m fa.lebanon.data show 2026             # what's stored for a season

Two CSV files in records/lebanon/, committed like the rest of records/:
    results.csv  season, date, round, home, away, home_goals, away_goals, ht_home, ht_away, source
    events.csv   season, date, home, away, team, player, minute, kind  (goal, penalty, own_goal, yellow, red)

API-Football (free key, 100 requests a day) covers past seasons on the free plan; the current
season needs a paid plan or typing results in with `add`. The key stays in .env and is never
printed. Seasons are named by their first year: 2025 = 2025/26.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import numpy as np
import pandas as pd
import requests

from fa.config import DATA_DIR, ROOT
from fa.telegram import env

BASE = "https://v3.football.api-sports.io"
DIR = ROOT / "records" / "lebanon"
RESULTS = DIR / "results.csv"
EVENTS = DIR / "events.csv"
CACHE = DATA_DIR / "raw" / "apifootball"
RESULT_COLS = ["season", "date", "round", "home", "away", "home_goals", "away_goals", "ht_home", "ht_away",
               "source", "fixture_id"]
EVENT_COLS = ["season", "date", "home", "away", "team", "player", "minute", "kind", "fixture_id"]
KEY_SHAPE = re.compile(r"^[A-Za-z0-9]{20,64}$")
FINISHED = {"FT", "AET", "PEN", "AWD", "WO"}


class ApiError(Exception):
    pass


# ---------------- storage ----------------

def load_results(season: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=RESULT_COLS)
    if season is not None:
        df = df[df.season == season]
    return df.sort_values(["date", "home"]).reset_index(drop=True)


def load_events(season: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(EVENTS) if EVENTS.exists() else pd.DataFrame(columns=EVENT_COLS)
    if season is not None:
        df = df[df.season == season]
    return df.reset_index(drop=True)


def _save(results: pd.DataFrame, events: pd.DataFrame) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    results[RESULT_COLS].sort_values(["season", "date", "home"]).to_csv(RESULTS, index=False)
    events[EVENT_COLS].sort_values(["season", "date", "home", "minute"]).to_csv(EVENTS, index=False)


def store(new_results: pd.DataFrame, new_events: pd.DataFrame) -> tuple[int, int]:
    """Add or replace matches (same season, date, home, away) and their events."""
    key = ["season", "date", "home", "away"]
    old_r, old_e = load_results(), load_events()
    if len(new_results):
        keys = new_results[key].astype(str).agg("|".join, axis=1)
        old_r = old_r[~old_r[key].astype(str).agg("|".join, axis=1).isin(keys)]
        old_e = old_e[~old_e[key].astype(str).agg("|".join, axis=1).isin(keys)]
    _save(pd.concat([old_r, new_results], ignore_index=True), pd.concat([old_e, new_events], ignore_index=True))
    return len(new_results), len(new_events)


# ---------------- API-Football ----------------

def _key() -> str:
    key = env("API_FOOTBALL_KEY")
    if not key:
        raise SystemExit("No API_FOOTBALL_KEY in .env (add it with nano, never on the command line).")
    if not KEY_SHAPE.match(key):
        raise SystemExit("API_FOOTBALL_KEY doesn't look like a key (merged lines in .env?). Not shown.")
    return key


def get(path: str, **params) -> dict:
    """One API call, cached on disk (finished seasons don't change). Never prints the key."""
    name = path.strip("/").replace("/", "_") + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    cached = CACHE / f"{name}.json"
    if cached.exists():
        return json.loads(cached.read_text())
    try:
        r = requests.get(BASE + path, params=params, headers={"x-apisports-key": _key()}, timeout=30)
    except requests.RequestException as e:
        raise ApiError(f"network error ({type(e).__name__})") from None
    if r.status_code != 200:
        raise ApiError(f"HTTP {r.status_code}")
    data = r.json()
    errors = data.get("errors")
    if errors:
        msgs = errors.values() if isinstance(errors, dict) else errors
        raise ApiError("; ".join(str(m) for m in msgs))
    if path != "/status":
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(json.dumps(data))
    return data


def find_league() -> dict:
    """Lebanon's top division as API-Football lists it, with its seasons."""
    leagues = get("/leagues", country="Lebanon")["response"]
    top = [l for l in leagues if l["league"]["type"] == "League"]
    if not top:
        raise SystemExit("API-Football lists no Lebanese league.")
    top.sort(key=lambda l: ("premier" not in l["league"]["name"].lower(), l["league"]["id"]))
    return top[0]


def parse_fixtures(response: list[dict], season: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Finished fixtures (and any events they carry) -> our two tables."""
    results, events = [], []
    for f in response:
        if f["fixture"]["status"]["short"] not in FINISHED or f["goals"]["home"] is None:
            continue
        date = f["fixture"]["date"][:10]
        home, away = f["teams"]["home"]["name"], f["teams"]["away"]["name"]
        ht = f.get("score", {}).get("halftime") or {}
        results.append({"season": season, "date": date, "round": f["league"].get("round", ""),
                        "home": home, "away": away, "home_goals": f["goals"]["home"],
                        "away_goals": f["goals"]["away"], "ht_home": ht.get("home"), "ht_away": ht.get("away"),
                        "source": "api-football", "fixture_id": f["fixture"]["id"]})
        for e in f.get("events") or []:
            kind = event_kind(e.get("type"), e.get("detail"))
            if kind:
                t = e.get("time") or {}
                events.append({"season": season, "date": date, "home": home, "away": away,
                               "team": e["team"]["name"], "player": (e.get("player") or {}).get("name") or "",
                               "minute": t.get("elapsed") or 0,            # 90+3 counts as 90
                               "kind": kind, "fixture_id": f["fixture"]["id"]})
    return pd.DataFrame(results, columns=RESULT_COLS), pd.DataFrame(events, columns=EVENT_COLS)


def event_kind(etype: str | None, detail: str | None) -> str | None:
    etype, detail = (etype or "").lower(), (detail or "").lower()
    if etype == "goal":
        if "missed" in detail:
            return None
        return "own_goal" if "own" in detail else "penalty" if "penalty" in detail else "goal"
    if etype == "card":
        return "red" if "red" in detail else "yellow" if "yellow" in detail else None
    return None


def reconcile(results: pd.DataFrame, events: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Make each match's goal events add up to its score. Sources differ on which team an own
    goal is listed under; if swapping a match's own goals fixes its totals, swap them.
    Returns the events and how many matches still don't add up (left as they are)."""
    if events.empty:
        return events, 0
    ev = events.copy()
    bad = 0
    key = ["season", "date", "home", "away"]
    for r in results.itertuples():
        m = (ev.season == r.season) & (ev.date == r.date) & (ev.home == r.home) & (ev.away == r.away)
        goals = ev[m & ev.kind.isin(["goal", "penalty", "own_goal"])]
        if goals.empty:
            continue
        def totals(g):
            return (int((g.team == r.home).sum()), int((g.team == r.away).sum()))
        want = (int(r.home_goals), int(r.away_goals))
        if totals(goals) == want:
            continue
        og = goals.kind == "own_goal"
        swapped = goals.copy()
        swapped.loc[og, "team"] = np.where(swapped.loc[og, "team"] == r.home, r.away, r.home)
        if og.any() and totals(swapped) == want:
            ev.loc[swapped.index[og.to_numpy()], "team"] = swapped.loc[og, "team"]
        else:
            bad += 1
    return ev, bad


def import_season(season: int, with_events: bool = True) -> None:
    league = find_league()
    lid = league["league"]["id"]
    print(f"{league['league']['name']} (id {lid}), season {season}/{str(season + 1)[2:]}")
    fixtures = get("/fixtures", league=lid, season=season)["response"]
    results, events = parse_fixtures(fixtures, season)
    print(f"  {len(fixtures)} fixtures, {len(results)} finished")
    if with_events and len(results):
        ids = results.fixture_id.astype(int).tolist()
        parts = []
        for i in range(0, len(ids), 20):           # up to 20 fixtures per call, events included
            chunk = "-".join(str(x) for x in ids[i:i + 20])
            try:
                parts.append(parse_fixtures(get("/fixtures", ids=chunk)["response"], season)[1])
            except ApiError as e:
                print(f"  events: {e} (results kept; run import again tomorrow for the rest)")
                break
        if parts:
            events = pd.concat(parts, ignore_index=True)
    events, bad = reconcile(results, events)
    if bad:
        print(f"  {bad} matches have goal events that don't add up to the score (kept as they are)")
    n_r, n_e = store(results, events)
    print(f"  stored {n_r} results, {n_e} goals and cards -> {DIR}")


def probe() -> None:
    try:
        status = get("/status")["response"]
        sub, req = status.get("subscription", {}), status.get("requests", {})
        print(f"Plan: {sub.get('plan')} · requests today: {req.get('current')}/{req.get('limit_day')}")
        league = find_league()
    except ApiError as e:
        raise SystemExit(f"API error: {e}")
    print(f"League: {league['league']['name']} (id {league['league']['id']})")
    for s in league["seasons"][-6:]:
        cov = s.get("coverage", {})
        fx = cov.get("fixtures", {})
        print(f"  {s['year']}/{str(s['year'] + 1)[2:]}{' (current)' if s.get('current') else ''}: "
              f"events={fx.get('events')} statistics={fx.get('statistics_fixtures')} "
              f"top scorers={cov.get('top_scorers')}")
    current = [s["year"] for s in league["seasons"] if s.get("current")]
    if current:
        try:
            n = len(get("/fixtures", league=league["league"]["id"], season=current[0])["response"])
            print(f"Current season {current[0]}: available on your plan ({n} fixtures).")
        except ApiError as e:
            print(f"Current season {current[0]}: not on your plan ({e}).")


# ---------------- typing results in ----------------

def parse_score(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[-:–]\s*(\d+)\s*", s)
    if not m:
        raise SystemExit(f"Score '{s}' should look like 2-1.")
    return int(m.group(1)), int(m.group(2))


def parse_goals(text: str, home: str, away: str) -> list[dict]:
    """'Haidar 23, Haidar 67p | Choka 80, Saad 90og' -> goal rows. Left of | = home team's goals.
    'p' marks a penalty, 'og' an own goal (listed under the team it counted for)."""
    rows = []
    for team, part in zip((home, away), (text.split("|") + [""])[:2]):
        for item in filter(None, (x.strip() for x in part.split(","))):
            m = re.fullmatch(r"(.+?)\s+(\d+)(?:\+\d+)?\s*(p|og)?", item, flags=re.I)
            if not m:
                raise SystemExit(f"Goal '{item}' should look like 'Name 23', 'Name 67p' or 'Name 80og'.")
            kind = {"p": "penalty", "og": "own_goal"}.get((m.group(3) or "").lower(), "goal")
            rows.append({"team": team, "player": m.group(1).strip(), "minute": int(m.group(2)), "kind": kind})
    return rows


def add(date: str, home: str, score: str, away: str, ht: str | None, goals: str | None,
        round_: str, season: int | None) -> None:
    hg, ag = parse_score(score)
    hh, ha = parse_score(ht) if ht else (None, None)
    day = pd.Timestamp(date)
    season = season or (day.year if day.month >= 7 else day.year - 1)
    ev = parse_goals(goals, home, away) if goals else []
    if ev:
        hn = sum(1 for e in ev if e["team"] == home)
        an = len(ev) - hn
        if (hn, an) != (hg, ag):
            raise SystemExit(f"The goals add up to {hn}-{an}, but the score is {hg}-{ag}.")
    base = {"season": season, "date": f"{day:%Y-%m-%d}", "home": home, "away": away}
    results = pd.DataFrame([{**base, "round": round_, "home_goals": hg, "away_goals": ag, "ht_home": hh,
                             "ht_away": ha, "source": "manual", "fixture_id": None}], columns=RESULT_COLS)
    events = pd.DataFrame([{**base, **e, "fixture_id": None} for e in ev], columns=EVENT_COLS)
    store(results, events)
    print(f"Stored {home} {hg}-{ag} {away} ({season}/{str(season + 1)[2:]}), {len(ev)} goals.")
    others = load_results(season)
    others = others[~((others.date == base["date"]) & (others.home == home))]
    known = set(others.home) | set(others.away)
    for t in (home, away):
        if len(others) >= 5 and t not in known:
            print(f"  Note: '{t}' appears for the first time this season. Check the spelling matches: "
                  f"{', '.join(sorted(known))}")


# ---------------- a season file you keep up to date ----------------

def season_file(season: int):
    return DIR / f"season_{season}.txt"


TEMPLATE = """# Lebanese Premier League {label}: one line per match, then run
#     python -m fa.lebanon.data load {season}
# Loading again is safe: matches already stored are replaced, not doubled.
#
#   date       | home  score  away             | half-time | home scorers          | away scorers
#   2026-12-06 | Al Ahed 2-1 Nejmeh            | 1-0       | Haidar 23, Haidar 67p | Choka 80
#
# Only the date and the result are required; leave a part out if you don't have it:
#   2026-12-07 | Safa 0-0 Tripoli
# p = penalty, og = own goal (put it with the team it counted FOR). 90+3 is fine.
# Write each team exactly the same way every time.{teams}
"""


def template(season: int) -> None:
    path = season_file(season)
    if path.exists():
        raise SystemExit(f"{path} already exists: open it with nano and add lines.")
    known = load_results()
    names = sorted(set(known.home) | set(known.away)) if len(known) else []
    teams = ("\n# Names used in earlier seasons: " + ", ".join(names)) if names else ""
    DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(TEMPLATE.format(label=f"{season}/{str(season + 1)[2:]}", season=season, teams=teams))
    print(f"Created {path}")


LINE = re.compile(r"\s*(\d{4}-\d{2}-\d{2})\s*\|\s*(.+?)\s+(\d+)\s*[-:–]\s*(\d+)\s+(.+?)\s*$")


def parse_line(line: str, season: int) -> tuple[dict, list[dict]]:
    parts = [p.strip() for p in line.split("|")]
    m = LINE.fullmatch(" | ".join(parts[:2]))
    if not m:
        raise ValueError("should start like '2026-12-06 | Al Ahed 2-1 Nejmeh'")
    date, home, hg, ag, away = m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4)), m.group(5).strip()
    ht = parts[2] if len(parts) > 2 and parts[2] else None
    hh, ha = parse_score(ht) if ht else (None, None)
    goals = []
    if len(parts) > 3 and any(parts[3:5]):
        goals = parse_goals(" | ".join((parts[3:5] + [""])[:2]), home, away)
        hn = sum(1 for g in goals if g["team"] == home)
        if (hn, len(goals) - hn) != (hg, ag):
            raise ValueError(f"the scorers add up to {hn}-{len(goals) - hn}, but the score is {hg}-{ag}")
    if hh is not None and (hh > hg or ha > ag):
        raise ValueError(f"half-time {hh}-{ha} is more than the final {hg}-{ag}")
    result = {"season": season, "date": date, "round": "", "home": home, "away": away, "home_goals": hg,
              "away_goals": ag, "ht_home": hh, "ht_away": ha, "source": "manual", "fixture_id": None}
    base = {"season": season, "date": date, "home": home, "away": away, "fixture_id": None}
    return result, [{**base, **g} for g in goals]


def load_file(season: int) -> None:
    path = season_file(season)
    if not path.exists():
        raise SystemExit(f"No {path}: create it with `python -m fa.lebanon.data template {season}`.")
    results, events, errors = [], [], []
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip() if raw.lstrip().startswith("#") else raw.strip()
        if not line:
            continue
        try:
            r, e = parse_line(line, season)
            results.append(r)
            events += e
        except (ValueError, SystemExit) as err:
            errors.append(f"  line {n}: {err}\n    {raw.strip()}")
    if errors:
        raise SystemExit("Nothing loaded. Fix these lines first:\n" + "\n".join(errors))
    r = pd.DataFrame(results, columns=RESULT_COLS)
    dup = r[r.duplicated(["date", "home", "away"], keep=False)]
    if len(dup):
        raise SystemExit("Nothing loaded. The same match is listed twice:\n" + dup[["date", "home", "away"]].to_string())
    store(r, pd.DataFrame(events, columns=EVENT_COLS))
    teams = pd.concat([r.home, r.away]).value_counts()
    print(f"Loaded {len(r)} matches and {len(events)} goals for {season}/{str(season + 1)[2:]} "
          f"({len(teams)} teams).")
    rare = teams[teams == 1]
    if len(r) >= 12 and len(rare):
        print("Check the spelling of these (they appear only once): " + ", ".join(rare.index))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("probe")
    p = sub.add_parser("import"); p.add_argument("season", type=int)
    p.add_argument("--no-events", action="store_true")
    p = sub.add_parser("add")
    for a in ("date", "home", "score", "away"):
        p.add_argument(a)
    p.add_argument("--ht"); p.add_argument("--goals"); p.add_argument("--round", default="")
    p.add_argument("--season", type=int)
    p = sub.add_parser("show"); p.add_argument("season", type=int)
    p = sub.add_parser("template"); p.add_argument("season", type=int)
    p = sub.add_parser("load"); p.add_argument("season", type=int)
    a = ap.parse_args()
    try:
        if a.cmd == "probe":
            probe()
        elif a.cmd == "import":
            import_season(a.season, not a.no_events)
        elif a.cmd == "template":
            template(a.season)
        elif a.cmd == "load":
            load_file(a.season)
        elif a.cmd == "add":
            add(a.date, a.home, a.score, a.away, a.ht, a.goals, a.round, a.season)
        else:
            r, e = load_results(a.season), load_events(a.season)
            print(r[["date", "home", "home_goals", "away_goals", "away", "ht_home", "ht_away"]].to_string(index=False))
            print(f"\n{len(r)} matches, {int(e.kind.isin(['goal', 'penalty', 'own_goal']).sum())} goals "
                  f"and {int(e.kind.isin(['yellow', 'red']).sum())} cards recorded.")
    except ApiError as e:
        sys.exit(f"API error: {e}")


if __name__ == "__main__":
    main()
