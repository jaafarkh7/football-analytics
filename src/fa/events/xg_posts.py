"""Daily xG posts from Understat shots, rated by our model (run by fa.daily after fa.cards).

    python -m fa.events.xg_posts                 # matches since yesterday -> today's cards folder
    python -m fa.events.xg_posts --xpts          # also the expected-points table (Mondays)

For each league in XG_LEAGUES, the most interesting finished matches of the last 36 hours
(most chances, or the result furthest from the chances) get summary, shot map and xG race
slides: files xg_<id>_<n>_<slide>_en.png. Matches already posted are skipped. Captions go
in xg_captions_en.json, which fa.telegram reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from fa.config import REPORTS_DIR
from fa.events import report, understat as us

XG_LEAGUES = ["PL"]
PER_DAY = 2                      # match reports per league per day (3 slides each)
WINDOW_HOURS = 36


def posted_ids() -> set[str]:
    """Understat ids whose slides are already in records/posted.csv."""
    from fa.telegram import already_posted
    ids = set()
    for key in already_posted():
        for part in key.split("|")[1:]:
            name = part.split("/")[-1]
            if name.startswith("xg_"):
                ids.add(name.split("_")[1])
    return ids


def interest(r) -> float:
    """Lots of chances, or a result far from the chances, makes a match worth a post."""
    gd = r.home_goals - r.away_goals
    xgd = r.home_xg_understat - r.away_xg_understat
    return r.home_xg_understat + r.away_xg_understat + abs(gd - xgd)


def pick(ms: pd.DataFrame, now: pd.Timestamp, done: set[str], n: int = PER_DAY) -> pd.DataFrame:
    recent = ms[ms.played & (ms.datetime >= now - pd.Timedelta(hours=WINDOW_HOURS)) & (ms.datetime <= now)]
    recent = recent[~recent.id.astype(str).isin(done)]
    if recent.empty:
        return recent
    return recent.assign(interest=[interest(r) for r in recent.itertuples()]).nlargest(n, "interest")


def verdict(m: dict) -> str:
    s, h, a = m["shots"], m["home"], m["away"]
    hx, ax = s[s.team == h].xg.sum(), s[s.team == a].xg.sum()
    hg, ag = m["goals"][h], m["goals"][a]
    if abs(hx - ax) < 0.4:
        return f"The chances were close to even ({hx:.1f} xG vs {ax:.1f})."
    better, bx, wx = (h, hx, ax) if hx > ax else (a, ax, hx)
    won = (hg > ag) if better == h else (ag > hg)
    end = "and won." if won else "but only drew." if hg == ag else "but lost."
    return f"{better} created the better chances ({bx:.1f} xG vs {wx:.1f}) {end}"


def caption(m: dict) -> str:
    return (f"{m['home']} {m['goals'][m['home']]}–{m['goals'][m['away']]} {m['away']}: every shot rated "
            f"by our own xG model.\n{verdict(m)}\nShots: Understat. Model trained on StatsBomb open data.")


# ---------------- expected-points table ----------------

def slide_xpts(table: pd.DataFrame, league: str, season: int, path: Path) -> None:
    """Points vs expected points (simulated from every shot's xG), season so far."""
    t = table.sort_values("xpts", ascending=False)
    games = int(t.played.sum() // 2)
    fig = report._slide("EXPECTED POINTS",
                        f"{us.LEAGUE_TITLES[league]} {season}/{str(season + 1)[2:]} · {games} matches · "
                        "ranked by the points the chances deserved",
                        {"credit": us.CREDIT})
    ax = fig.add_axes([0.06, 0.10, 0.88, 0.77])
    ax.axis("off")
    n = len(t)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n + 0.8)
    for x, label, ha in ((0.06, "TEAM", "left"), (0.50, "PTS", "center"), (0.60, "xPTS", "center"),
                         (0.80, "LUCK (PTS − xPTS)", "center")):
        ax.text(x, n + 0.3, label, color=report.DIM, fontsize=12, fontweight="bold", ha=ha)
    top = max(1.0, float(t["diff"].abs().max()))
    for i, (team, r) in enumerate(t.iterrows()):
        y = n - 1 - i
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.45), 1, 0.9, color=report.PANEL, lw=0))
        ax.text(0.0, y, f"{i + 1}", color=report.GREY, fontsize=15, va="center")
        ax.text(0.06, y, team, color=report.WHITE, fontsize=15, fontweight="bold", va="center")
        ax.text(0.50, y, f"{int(r.points)}", color=report.WHITE, fontsize=15, ha="center", va="center")
        ax.text(0.60, y, f"{r.xpts:.1f}", color=report.GOLD, fontsize=15, fontweight="bold", ha="center",
                va="center")
        w = 0.13 * r["diff"] / top
        col = report.HOME if r["diff"] >= 0 else report.AWAY
        ax.add_patch(plt.Rectangle((0.80, y - 0.22), w, 0.44, color=col, lw=0))
        d = round(float(r["diff"]), 1) + 0.0                       # no "-0.0"
        ax.text(0.80 + w + (0.01 if w >= 0 else -0.01), y, f"{d:+.1f}" if d else "0.0", color=col, fontsize=13,
                ha="left" if w >= 0 else "right", va="center")
    ax.plot([0.80, 0.80], [-0.5, n - 0.4], color=report.LINE, lw=1)
    fig.text(0.06, 0.07, "Each match replayed from its shots: every shot scores with its xG. Blue = more points "
             "than the chances deserved.", fontsize=12, color=report.DIM)
    fig.savefig(path, facecolor=report.BG)
    plt.close(fig)


def xpts_caption(table: pd.DataFrame, league: str) -> str:
    lucky, unlucky = table["diff"].idxmax(), table["diff"].idxmin()
    return (f"{us.LEAGUE_TITLES[league]}: points vs the points the chances deserved, from every shot "
            f"rated by our xG model.\nMost above their chances: {lucky} "
            f"({table.loc[lucky, 'diff']:+.1f}). Most below: {unlucky} ({table.loc[unlucky, 'diff']:+.1f}).\n"
            "Shots: Understat. Model trained on StatsBomb open data.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", help="cards folder (default: today's, as made by fa.cards)")
    ap.add_argument("--xpts", action="store_true", help="also the expected-points table")
    ap.add_argument("--now", help="pretend it's this time (UTC)")
    args = ap.parse_args()
    now = pd.Timestamp(args.now) if args.now else pd.Timestamp.now("UTC").tz_localize(None)
    folder = Path(args.folder) if args.folder else REPORTS_DIR / "cards" / f"{now:%Y-%m-%d}"
    folder.mkdir(parents=True, exist_ok=True)
    caps_path = folder / "xg_captions_en.json"
    caps = json.loads(caps_path.read_text()) if caps_path.exists() else {}
    done = posted_ids()
    for league in XG_LEAGUES:
        ms = us.league_matches(league, us.season_of(now))
        chosen = pick(ms, now, done)
        print(f"{league}: {int((ms.played & (ms.datetime >= now - pd.Timedelta(hours=WINDOW_HOURS))).sum())} "
              f"recent results, {len(chosen)} to post")
        for r in chosen.itertuples():
            m = us.load_match(r.id, r._asdict())
            for p in report.make_slides(m, folder, prefix=f"xg_{r.id}_", suffix="_en"):
                print(f"  {p.name}")
            caps[str(r.id)] = caption(m)
        if args.xpts:
            table = us.xpts_table(ms, us.season_shots(league, matches=ms))
            path = folder / f"xpts_{league}_en.png"
            slide_xpts(table, league, us.season_of(now), path)
            caps[f"xpts_{league}"] = xpts_caption(table, league)
            print(f"  {path.name}")
    caps_path.write_text(json.dumps(caps, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
