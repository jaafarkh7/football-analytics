"""Club crests for the dashboard, from football-data.org (6 requests).

    python -m fa.data.crests          # -> records/crests.csv

One row per name a club goes by on the dashboard (our name, football-data's short and full
names), each with the crest image address football-data.org publishes for apps built on its
API. The images stay on their server; we only store the links.
"""
from __future__ import annotations

import pandas as pd

from fa.config import ROOT
from fa.data.fixtures_api import COMPETITIONS, TEAM_MAP_PATH, get_client

CRESTS = ROOT / "records" / "crests.csv"


def rows_for(teams: list[dict], our_names: dict[int, str]) -> list[dict]:
    out = []
    for t in teams:
        crest = t.get("crest")
        if not crest:
            continue
        names = {our_names.get(t.get("id")), t.get("shortName"), t.get("name"), t.get("tla")}
        out += [{"name": n, "crest": crest, "team_id": t.get("id")} for n in names if n]
    return out


def main() -> None:
    client = get_client()
    tm = pd.read_csv(TEAM_MAP_PATH).dropna(subset=["our_name"]) if TEAM_MAP_PATH.exists() else pd.DataFrame()
    our_names = {int(r.id): r.our_name for r in tm.itertuples()} if len(tm) else {}
    rows = []
    for league, code in COMPETITIONS.items():
        try:
            teams = client.get(f"/competitions/{code}/teams").get("teams", [])
        except (Exception, SystemExit) as e:
            print(f"  {league}: skipped ({type(e).__name__})")
            continue
        rows += rows_for(teams, our_names)
        print(f"  {league}: {len(teams)} clubs")
    if not rows:
        raise SystemExit("No crests downloaded; records/crests.csv left as it was.")
    df = pd.DataFrame(rows).drop_duplicates("name")
    df.to_csv(CRESTS, index=False)
    print(f"-> {CRESTS} ({df.team_id.nunique()} clubs)")


if __name__ == "__main__":
    main()
