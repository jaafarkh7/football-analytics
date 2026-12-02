"""Post-match report from event data: summary, shot map, xG race, pass networks.

    python -m fa.events.report 3869685            # World Cup 2022 final, Argentina 3-3 France
    python -m fa.events.report --list 43 106      # match ids of a competition season

Four 1080x1350 slides (Instagram portrait) in reports/match_reports/<match_id>/. xG comes
from our model (fa.models.xg); StatsBomb's own xG is shown next to it on the summary.
Penalty shoot-outs (period 5) are left out of every chart.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
import pandas as pd                                   # noqa: E402
from matplotlib import font_manager                   # noqa: E402
from mplsoccer import Pitch, VerticalPitch           # noqa: E402

from fa.config import REPORTS_DIR, ROOT               # noqa: E402
from fa.events import statsbomb as sb                 # noqa: E402
from fa.models.xg import load_model                   # noqa: E402

BG, PANEL, LINE = "#0b0f14", "#121a23", "#2a3440"
WHITE, GREY, DIM = "#f2f2ee", "#9aa1a9", "#5c636b"
HOME, AWAY, GOLD = "#7cc4ff", "#ff7a59", "#e9ff5c"
SIZE = (10.8, 13.5)                                   # inches at 100 dpi = 1080 x 1350
for f in (ROOT / "assets" / "fonts").glob("*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({"font.family": "Noto Sans", "text.color": WHITE, "axes.labelcolor": GREY,
                     "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": LINE})


# ---------------- data ----------------

def short_name(full: str, nickname: str | None) -> str:
    """'Lionel Messi' -> 'Messi', 'Ángel Di María' -> 'Di María', no nickname -> last word."""
    if nickname:
        parts = nickname.split()
        return " ".join(parts[1:]) if len(parts) > 1 else nickname
    return full.split()[-1]


def load_match(match_id: int, competition_id: int | None = None, season_id: int | None = None) -> dict:
    ev = sb.events(match_id)
    lineups = sb._get_json(f"lineups/{match_id}.json")
    names = {p["player_name"]: short_name(p["player_name"], p.get("player_nickname"))
             for t in lineups for p in t["lineup"]}
    teams = []
    for e in ev:                                       # the first two teams in the starting XIs
        if e["type"]["name"] == "Starting XI" and e["team"]["name"] not in teams:
            teams.append(e["team"]["name"])
    meta = {}
    if competition_id is not None:
        ms = sb.matches(competition_id, season_id)
        row = ms[ms.match_id == match_id]
        if len(row):
            r = row.iloc[0]
            meta = {"home": r.home_team, "away": r.away_team, "home_score": int(r.home_score),
                    "away_score": int(r.away_score), "competition": r.competition, "season": r.season,
                    "stage": r.get("stage", ""), "date": r.match_date}
    home = meta.get("home", teams[0])
    away = meta.get("away", teams[1] if teams[1] != home else teams[0])
    shots = sb.shots_from_events(ev, match_id)
    shootout = shots[shots.period == 5]
    shots = shots[shots.period < 5].copy()
    shots["xg"] = load_model().predict(shots)
    shots["name"] = shots.player.map(names).fillna(shots.player)
    shots["t"] = shots.minute + shots.second / 60
    return {"events": ev, "shots": shots, "shootout": shootout, "names": names, "home": home,
            "away": away, "meta": meta, "match_id": match_id}


def summary_table(m: dict) -> pd.DataFrame:
    s = m["shots"]
    rows = {}
    for team in (m["home"], m["away"]):
        t = s[s.team == team]
        on_target = t.outcome.isin(["Goal", "Saved", "Saved To Post"]).sum()
        goals = m["goals"][team] if m.get("goals") else int(t.goal.sum()) + _own_goals_for(m, team)
        rows[team] = {"Goals": goals, "xG (our model)": t.xg.sum(),
                      m.get("ref_label", "xG (StatsBomb)"): t[m.get("ref_col", "statsbomb_xg")].sum(),
                      "Shots": len(t), "On target": int(on_target),
                      "Big chances (0.3+ xG)": int((t.xg >= 0.3).sum())}
    return pd.DataFrame(rows)


def _own_goals_for(m: dict, team: str) -> int:
    return sum(1 for e in m["events"] if e["type"]["name"] == "Own Goal Against" and e["team"]["name"] != team
               and e["period"] < 5)


def shootout_line(m: dict) -> str:
    so = m["shootout"]
    if so.empty:
        return ""
    h, a = int(so[so.team == m["home"]].goal.sum()), int(so[so.team == m["away"]].goal.sum())
    winner = m["home"] if h > a else m["away"]
    return f"{winner} won {max(h, a)}–{min(h, a)} on penalties"


def pass_network(m: dict, team: str, min_passes: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Average positions and completed-pass links, up to the team's first substitution."""
    ev = m["events"]
    subs = [e["minute"] for e in ev if e["type"]["name"] == "Substitution" and e["team"]["name"] == team]
    until = min(subs) if subs else 200
    passes = [e for e in ev if e["type"]["name"] == "Pass" and e["team"]["name"] == team
              and e["minute"] < until and "outcome" not in e["pass"] and e["pass"].get("recipient")
              and e["pass"].get("type", {}).get("name") not in ("Throw-in", "Corner", "Free Kick", "Kick Off", "Goal Kick")]
    df = pd.DataFrame({"passer": [m["names"].get(e["player"]["name"], e["player"]["name"]) for e in passes],
                       "recipient": [m["names"].get(e["pass"]["recipient"]["name"], e["pass"]["recipient"]["name"])
                                     for e in passes],
                       "x": [e["location"][0] for e in passes], "y": [e["location"][1] for e in passes],
                       "ex": [e["pass"]["end_location"][0] for e in passes],
                       "ey": [e["pass"]["end_location"][1] for e in passes]})
    # A player's position: the average of where they passed from and where they received.
    pos = pd.concat([df[["passer", "x", "y"]].rename(columns={"passer": "player"}),
                     df[["recipient", "ex", "ey"]].rename(columns={"recipient": "player", "ex": "x", "ey": "y"})])
    nodes = pos.groupby("player").agg(x=("x", "mean"), y=("y", "mean"), touches=("x", "size"))
    nodes["passes"] = df.groupby("passer").size().reindex(nodes.index).fillna(0).astype(int)
    pair = df.apply(lambda r: tuple(sorted((r.passer, r.recipient))), axis=1)
    links = pair.value_counts().rename_axis("pair").reset_index(name="count")
    links = links[links["count"] >= min_passes]
    return nodes, links, until


# ---------------- slides ----------------

def _credit(m: dict | None) -> str:
    if m and m.get("credit"):
        return m["credit"] + "  ·  xG: Pitch Analytic model, trained on StatsBomb open data"
    return sb.CREDIT + "  ·  xG: Pitch Analytic model"


def _slide(title: str, subtitle: str, m: dict | None = None):
    fig = plt.figure(figsize=SIZE, dpi=100, facecolor=BG)
    fig.text(0.06, 0.955, title, fontsize=34, fontweight="bold", color=WHITE, va="top")
    fig.text(0.06, 0.912, subtitle, fontsize=17, color=GREY, va="top")
    fig.text(0.06, 0.025, _credit(m), fontsize=12, color=DIM)
    fig.text(0.94, 0.025, "PITCH ANALYTIC", fontsize=13, fontweight="bold", color=GOLD, ha="right")
    return fig


def _headline(m: dict) -> str:
    meta, s = m["meta"], summary_table(m)
    hs, as_ = (meta.get("home_score"), meta.get("away_score")) if meta else (s.loc["Goals", m["home"]],
                                                                             s.loc["Goals", m["away"]])
    return f"{m['home']} {hs}–{as_} {m['away']}"


def _context(m: dict) -> str:
    meta = m["meta"]
    bits = [str(meta.get(k)) for k in ("competition", "stage", "date") if meta.get(k)]
    so = shootout_line(m)
    return "  ·  ".join(bits + ([so] if so else []))


def slide_summary(m: dict, path: Path) -> None:
    s = summary_table(m)
    fig = _slide(_headline(m).upper(), _context(m), m)
    ax = fig.add_axes([0.06, 0.12, 0.88, 0.72])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(s) + 1)
    ax.text(0.30, len(s) + 0.5, m["home"].upper(), color=HOME, fontsize=22, fontweight="bold", ha="center")
    ax.text(0.86, len(s) + 0.5, m["away"].upper(), color=AWAY, fontsize=22, fontweight="bold", ha="center")
    for i, (label, row) in enumerate(s.iterrows()):
        y = len(s) - i - 0.2
        h, a = row[m["home"]], row[m["away"]]
        fmt = (lambda v: f"{v:.2f}") if label.startswith("xG") else (lambda v: f"{int(v)}")
        ax.text(0.30, y, fmt(h), color=WHITE, fontsize=40, fontweight="bold", ha="center", va="center")
        ax.text(0.86, y, fmt(a), color=WHITE, fontsize=40, fontweight="bold", ha="center", va="center")
        ax.text(0.58, y, label, color=GREY, fontsize=16, ha="center", va="center")
        tot = h + a
        if tot > 0:                                            # a thin share bar under each row
            ax.add_patch(plt.Rectangle((0.08, y - 0.42), 0.84 * h / tot, 0.05, color=HOME, lw=0))
            ax.add_patch(plt.Rectangle((0.08 + 0.84 * h / tot, y - 0.42), 0.84 * a / tot, 0.05, color=AWAY, lw=0))
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def _label_minutes(shots: pd.DataFrame) -> list[int]:
    """The minute as broadcast: StatsBomb counts from 0 (minute 22 = 23'); Understat doesn't."""
    if "label_minute" in shots:
        return [int(v) for v in shots.label_minute]
    return [int(v) + 1 for v in shots.minute]


def _goal_labels(goals: pd.DataFrame) -> list[tuple[float, float, str]]:
    """One label per spot: goals from (nearly) the same place share it, e.g. penalties."""
    out = []
    for (_, _), g in goals.groupby([goals.x.round(0), goals.y.round(0)]):
        pens = (g.shot_type == "Penalty").all()
        mins = " ".join(f"{m}'" for m in _label_minutes(g))
        name = g.name.iloc[0] if g.name.nunique() == 1 else " / ".join(g.name.unique())
        out.append((g.x.mean(), g.y.mean(), f"{name} {mins}" + (" (pen)" if pens and len(g) == 1 else
                                                               " (pens)" if pens else "")))
    return out


def slide_shotmap(m: dict, path: Path) -> None:
    s = m["shots"]
    fig = _slide("SHOT MAP", "Circle size = xG · filled = goal · both teams attacking upwards", m)
    st = summary_table(m)
    deepest = float(s.x.min())                    # crop both halves to where the shots were
    pad = -max(0.0, min(deepest - 4 - 60, 40))
    for i, (team, col) in enumerate(((m["home"], HOME), (m["away"], AWAY))):
        pitch = VerticalPitch(pitch_type="statsbomb", half=True, pad_bottom=pad, pitch_color=BG,
                              line_color=LINE, linewidth=1.5)
        ax = fig.add_axes([0.20, 0.50 - 0.385 * i, 0.60, 0.36])
        pitch.draw(ax=ax)
        t = s[s.team == team]
        for g, face in ((False, "none"), (True, col)):
            sel = t.goal == g
            pitch.scatter(t.x[sel], t.y[sel], s=90 + 3400 * t.xg[sel], ax=ax, edgecolors=col,
                          facecolors=face, linewidths=2.2, alpha=0.95, zorder=3 if g else 2)
        # Labels sit outside the touchlines, joined to their circle, spread so they can't overlap.
        placed = {"low": [], "high": []}
        for x, y, label in sorted(_goal_labels(t[t.goal]), key=lambda r: -r[0]):
            side = "low" if y < 40 else "high"
            tx = x
            while any(abs(tx - p) < 4.5 for p in placed[side]):
                tx -= 4.5
            placed[side].append(tx)
            ty = -3 if side == "low" else 83
            pitch.annotate(label, (x, y), xytext=(tx, ty), ax=ax, va="center",
                           ha="left" if side == "low" else "right", fontsize=13, color=WHITE,
                           fontweight="bold", zorder=4,
                           arrowprops=dict(arrowstyle="-", color=col, lw=1.2, alpha=0.8))
        fig.text(0.06, 0.50 - 0.385 * i + 0.33, team.upper(), fontsize=20, fontweight="bold", color=col)
        fig.text(0.06, 0.50 - 0.385 * i + 0.29, f"{st.loc['xG (our model)', team]:.2f} xG", fontsize=24,
                 fontweight="bold", color=WHITE)
        fig.text(0.06, 0.50 - 0.385 * i + 0.26, f"{int(st.loc['Shots', team])} shots", fontsize=14, color=GREY)
        fig.text(0.06, 0.50 - 0.385 * i + 0.235, f"{int(st.loc['On target', team])} on target", fontsize=14,
                 color=GREY)
    note = f"Penalties count {m.get('penalty_xg', 0.79):.2f} xG." + ("" if m.get("goals") else " Shoot-out not included.")
    fig.text(0.06, 0.07, note, fontsize=12, color=DIM)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def slide_xg_race(m: dict, path: Path) -> None:
    s = m["shots"].sort_values("t")
    fig = _slide("xG RACE", "How the chances added up, minute by minute (goals marked)", m)
    ax = fig.add_axes([0.10, 0.17, 0.84, 0.66], facecolor=BG)
    end = max(95, float(s.t.max()) + 2)
    for team, col in ((m["home"], HOME), (m["away"], AWAY)):
        t = s[s.team == team]
        xs = np.concatenate([[0], t.t.to_numpy(), [end]])
        ys = np.concatenate([[0], t.xg.cumsum().to_numpy(), [t.xg.sum()]])
        ax.step(xs, ys, where="post", color=col, lw=3.5, label=team)
        last = -99
        for r, cum in zip(t.itertuples(), t.xg.cumsum()):
            if r.goal:
                ax.scatter([r.t], [cum], s=140, color=col, edgecolor=WHITE, linewidth=2, zorder=4)
                close = r.t - last < 6                     # stagger labels of goals close together
                ax.annotate(f"{r.name} {_label_minutes(t.loc[[r.Index]])[0]}'", (r.t, cum),
                            xytext=(10, -18) if close else (-8, 10), textcoords="offset points",
                            ha="left" if close else "right", fontsize=12, color=WHITE, fontweight="bold")
                last = r.t
        ax.text(end + 1, t.xg.sum(), f"{t.xg.sum():.2f}", color=col, fontsize=20, fontweight="bold", va="center")
    for mark, label, ha in ((45, "half-time", "center"), (90, "90'", "right"), (105, "105'", "left")):
        if end > mark + 2:
            ax.axvline(mark, color=LINE, lw=1, ls="--")
            ax.text(mark + (-1 if ha == "right" else 1 if ha == "left" else 0), ax.get_ylim()[1] * 0.98,
                    label, color=DIM, fontsize=11, ha=ha, va="top")
    ax.set_xlim(0, end + 8)
    ax.set_xlabel("minute", fontsize=14)
    ax.set_ylabel("cumulative xG", fontsize=14)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=15, loc="upper left", labelcolor=WHITE)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def slide_pass_networks(m: dict, path: Path) -> None:
    fig = _slide("PASS NETWORKS", "Average positions and links with 3+ completed passes, until the first substitution", m)
    pitch = Pitch(pitch_type="statsbomb", pitch_color=BG, line_color=LINE, linewidth=1.2)
    for i, (team, col) in enumerate(((m["home"], HOME), (m["away"], AWAY))):
        ax = fig.add_axes([0.05, 0.47 - 0.40 * i, 0.90, 0.36])
        pitch.draw(ax=ax)
        nodes, links, until = pass_network(m, team)
        top = links["count"].max() if len(links) else 1
        for r in links.itertuples():
            a, b = r.pair
            if a in nodes.index and b in nodes.index:
                pitch.lines(nodes.loc[a, "x"], nodes.loc[a, "y"], nodes.loc[b, "x"], nodes.loc[b, "y"],
                            lw=1 + 9 * r.count / top, color=col, alpha=0.25 + 0.6 * r.count / top, ax=ax, zorder=1)
        main = nodes[nodes.touches >= 5]
        pitch.scatter(main.x, main.y, s=180 + 9 * main.passes, color=BG, edgecolors=col, linewidth=2.5, ax=ax, zorder=2)
        for name, r in main.iterrows():
            ax.annotate(name, (r.x, r.y), xytext=(0, -24), textcoords="offset points", ha="center",
                        fontsize=10.5, color=WHITE, fontweight="bold", zorder=3)
        ax.set_title(f"{team.upper()}  ·  0–{until}'", color=col, fontsize=18, fontweight="bold", loc="left", pad=6)
    fig.text(0.06, 0.075, "Attacking left to right. Circle size = passes made; line width = passes between the pair.",
             fontsize=12, color=DIM)
    fig.savefig(path, facecolor=BG)
    plt.close(fig)


def make_slides(m: dict, out: Path, prefix: str = "", suffix: str = "") -> list[Path]:
    """Summary, shot map and xG race, plus pass networks when the match has pass events."""
    out.mkdir(parents=True, exist_ok=True)
    slides = [("summary", slide_summary), ("shotmap", slide_shotmap), ("xg_race", slide_xg_race)]
    if any(e["type"]["name"] == "Pass" for e in m["events"]):
        slides.append(("pass_networks", slide_pass_networks))
    paths = []
    for i, (name, draw) in enumerate(slides, 1):
        path = out / f"{prefix}{i}_{name}{suffix}.png"
        draw(m, path)
        paths.append(path)
    return paths


def make_report(match_id: int, competition_id: int | None = None, season_id: int | None = None,
                out: Path | None = None) -> list[Path]:
    m = load_match(match_id, competition_id, season_id)
    return make_slides(m, out or REPORTS_DIR / "match_reports" / str(match_id))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("match_id", nargs="?", type=int)
    ap.add_argument("--competition", type=int, default=43, help="StatsBomb competition id (for names/score)")
    ap.add_argument("--season", type=int, default=106)
    ap.add_argument("--list", nargs=2, type=int, metavar=("COMPETITION", "SEASON"))
    args = ap.parse_args()
    if args.list:
        ms = sb.matches(*args.list)
        print(ms[["match_id", "match_date", "home_team", "home_score", "away_score", "away_team", "stage"]]
              .sort_values("match_date").to_string(index=False))
        return
    for p in make_report(args.match_id, args.competition, args.season):
        print(p)


if __name__ == "__main__":
    main()
