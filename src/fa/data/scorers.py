"""Top scorers and assists for the five leagues and the Champions League (football-data.org).

    python -m fa.data.scorers          # -> records/scorers.csv (6 requests, about a minute)

football-data.org's scorers list gives, per player: team, matches played, goals, assists and
penalties. The list is ordered by goals and capped (we ask for the top 100 per competition), so
a player who sets up a lot but rarely scores can be missing from the assists ranking; the
dashboard says so. Team names are converted to ours through records/team_map.csv (by
football-data team id), so the dashboard can link players to team pages.
Run daily by fa.daily as an optional step.
"""
from __future__ import annotations

import pandas as pd

from fa.config import ROOT
from fa.data.fixtures_api import COMPETITIONS, TEAM_MAP_PATH, get_client

SCORERS = ROOT / "records" / "scorers.csv"
LIMIT = 100
COLS = ["competition", "season", "player", "nationality", "position", "team", "played", "goals", "assists",
        "penalties", "updated"]


def team_names() -> dict[int, str]:
    if not TEAM_MAP_PATH.exists():
        return {}
    m = pd.read_csv(TEAM_MAP_PATH).dropna(subset=["our_name"])
    return {int(r.id): r.our_name for r in m.itertuples()}


def parse(payload: dict, competition: str, names: dict[int, str]) -> pd.DataFrame:
    season = payload.get("season") or {}
    start = str(season.get("startDate") or "")[:4]
    rows = []
    for s in payload.get("scorers", []):
        p, t = s.get("player") or {}, s.get("team") or {}
        rows.append({"competition": competition, "season": int(start) if start.isdigit() else None,
                     "player": p.get("name"), "nationality": p.get("nationality"),
                     "position": p.get("section") or p.get("position"),
                     "team": names.get(t.get("id"), t.get("shortName") or t.get("name")),
                     "played": s.get("playedMatches"), "goals": s.get("goals") or 0,
                     "assists": s.get("assists") or 0, "penalties": s.get("penalties") or 0,
                     "updated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d")})
    return pd.DataFrame(rows, columns=COLS)


def main() -> None:
    client, names = get_client(), team_names()
    frames = []
    for ours, code in COMPETITIONS.items():
        try:
            payload = client.get(f"/competitions/{code}/scorers", limit=LIMIT)
        except (Exception, SystemExit) as e:                    # one competition failing keeps the rest
            print(f"  {ours}: skipped ({type(e).__name__}: {e})")
            continue
        df = parse(payload, ours, names)
        frames.append(df)
        top = df.iloc[0] if len(df) else None
        print(f"  {ours}: {len(df)} players" + (f", top: {top.player} ({top.team}) {top.goals}" if top is not None
                                                 else ""))
    if not frames:
        raise SystemExit("No scorers downloaded; records/scorers.csv left as it was.")
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(SCORERS, index=False)
    print(f"-> {SCORERS} ({len(out)} rows)")


if __name__ == "__main__":
    main()
