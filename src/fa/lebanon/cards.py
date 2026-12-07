"""Lebanese Premier League in numbers: 1080 x 1350 slides.

    python -m fa.lebanon.cards 2025              # -> reports/lebanon/2025/*.png
    python -m fa.lebanon.cards 2026 --out DIR    # e.g. a Telegram cards folder

Slides (each skipped when its data is missing):
  1 table with form          4 top scorers (needs goal events)
  2 attack vs defence        5 when goals come (needs goal events)
  3 clean sheets and blanks  6 after half-time: comebacks and collapses (needs half-time scores)
                             7 home vs away
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fa.config import REPORTS_DIR
from fa.events.report import AWAY, BG, DIM, GOLD, GREY, HOME, LINE, PANEL, SIZE, WHITE
from fa.lebanon import stats
from fa.lebanon.data import load_events, load_results

LEAGUE = "Lebanese Premier League"
RESULT_COL = {"W": "#5fd08a", "D": GREY, "L": AWAY}


def season_label(season: int) -> str:
    return f"{season}/{str(season + 1)[2:]}"


def credit(results: pd.DataFrame) -> str:
    src = set(results.source.dropna())
    names = [{"api-football": "API-Football", "manual": "league results"}.get(s, s) for s in sorted(src)]
    return "Data: " + (", ".join(names) or "results")


def slide(title: str, subtitle: str, foot: str):
    fig = plt.figure(figsize=SIZE, dpi=100, facecolor=BG)
    fig.text(0.06, 0.955, title, fontsize=34, fontweight="bold", color=WHITE, va="top")
    fig.text(0.06, 0.912, subtitle, fontsize=17, color=GREY, va="top")
    fig.text(0.06, 0.025, foot, fontsize=12, color=DIM)
    fig.text(0.94, 0.025, "PITCH ANALYTIC", fontsize=13, fontweight="bold", color=GOLD, ha="right")
    return fig


def _save(fig, path: Path) -> Path:
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


def _rows_axes(fig, n: int, top: float = 0.87):
    ax = fig.add_axes([0.06, 0.08, 0.88, top - 0.08])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.6, n + 0.9)
    return ax


def _stripe(ax, y: float, i: int) -> None:
    if i % 2 == 0:
        ax.add_patch(plt.Rectangle((0, y - 0.45), 1, 0.9, color=PANEL, lw=0))


# ---------------- slides ----------------

def slide_table(r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path:
    t = stats.table(r)
    fig = slide("THE TABLE", sub, foot)
    n = len(t)
    ax = _rows_axes(fig, n)
    cols = [(0.43, "P"), (0.50, "W"), (0.56, "D"), (0.62, "L"), (0.70, "GD"), (0.78, "PTS")]
    for x, lab in cols:
        ax.text(x, n + 0.3, lab, color=DIM, fontsize=12, fontweight="bold", ha="center")
    ax.text(0.06, n + 0.3, "TEAM", color=DIM, fontsize=12, fontweight="bold")
    ax.text(0.92, n + 0.3, "LAST 5", color=DIM, fontsize=12, fontweight="bold", ha="center")
    for i, (team, s) in enumerate(t.iterrows()):
        y = n - 1 - i
        _stripe(ax, y, i)
        ax.text(0.0, y, f"{i + 1}", color=GREY, fontsize=15, va="center")
        ax.text(0.06, y, team, color=WHITE, fontsize=15, fontweight="bold", va="center")
        for (x, _), v in zip(cols, (s.P, s.W, s.D, s.L, f"{s.GD:+d}" if s.GD else "0", s.Pts)):
            ax.text(x, y, f"{v}", color=GOLD if x == 0.78 else WHITE, fontsize=15, ha="center", va="center",
                    fontweight="bold" if x == 0.78 else "normal")
        for k, res in enumerate(s.form.rjust(5)):
            if res != " ":
                ax.scatter(0.85 + k * 0.035, y, s=150, color=RESULT_COL[res], lw=0, zorder=3)
    fig.text(0.06, 0.06, "Last 5: green win · grey draw · orange loss (most recent on the right)",
             fontsize=12, color=DIM)
    return _save(fig, path)


def slide_attack_defence(r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path:
    a = stats.attack_defence(r)
    fig = slide("ATTACK vs DEFENCE", sub, foot)
    ax = fig.add_axes([0.11, 0.12, 0.83, 0.72], facecolor=BG)
    x, y = a["GF/G"], a["GA/G"]
    mx, my = x.mean(), y.mean()
    ax.axvline(mx, color=LINE, lw=1, zorder=0)
    ax.axhline(my, color=LINE, lw=1, zorder=0)
    ax.scatter(x, y, s=170, color=GOLD, edgecolor=BG, lw=1.5, zorder=3)
    pad_x, pad_y = (x.max() - x.min()) * 0.15 + 0.05, (y.max() - y.min()) * 0.15 + 0.05
    ax.set_xlim(x.min() - pad_x, x.max() + pad_x * 2.2)
    ax.set_ylim(y.max() + pad_y, y.min() - pad_y)              # fewer conceded = higher up
    for team, (dx, dy, ha) in _label_offsets(ax, fig, x, y).items():
        ax.annotate(team, (x[team], y[team]), xytext=(dx, dy), textcoords="offset points", fontsize=13,
                    color=WHITE, fontweight="bold", zorder=4, va="center", ha=ha,
                    arrowprops=dict(arrowstyle="-", color=DIM, lw=0.8) if abs(dy) > 14 else None)
    xl, yl = ax.get_xlim(), ax.get_ylim()
    for tx, ty, label, ha, va in ((xl[1], yl[1], "SCORE A LOT, CONCEDE LITTLE", "right", "top"),
                                  (xl[0], yl[1], "TIGHT AT THE BACK", "left", "top"),
                                  (xl[1], yl[0], "GOALS AT BOTH ENDS", "right", "bottom"),
                                  (xl[0], yl[0], "STRUGGLING", "left", "bottom")):
        ax.annotate(label, (tx, ty), xytext=(8 if ha == "left" else -8, -8 if va == "top" else 8),
                    textcoords="offset points", color=DIM, fontsize=12, fontweight="bold", ha=ha, va=va)
    ax.set_xlabel("Goals scored per game", fontsize=14, color=GREY)
    ax.set_ylabel("Goals conceded per game  (fewer = higher)", fontsize=14, color=GREY)
    ax.tick_params(colors=GREY, labelsize=12)
    for s in ax.spines.values():
        s.set_color(LINE)
    return _save(fig, path)


def _label_offsets(ax, fig, x: pd.Series, y: pd.Series) -> dict:
    """Where each name goes (offset in points, alignment) so it covers no other name and no dot:
    right of its dot first, then left, then stepping up or down with a leader line."""
    to_px = ax.transData.transform
    pt = 72 / fig.dpi                                    # points per pixel
    r = 9 / pt
    dots = {t: to_px((x[t], y[t])) for t in x.index}
    placed = [(px - r, py - r, px + r, py + r) for px, py in dots.values()]
    frame = ax.get_window_extent()
    out = {}
    for team in sorted(x.index, key=lambda t: (y[t], x[t])):
        px, py = dots[team]
        w, h = 0.62 * 13 * len(team) / pt, 17 / pt      # rough size of a 13-pt bold name, in pixels
        own = (px - r, py - r, px + r, py + r)
        others = [b for b in placed if b != own]
        choice = None
        for dy in (0, 18, -18, 34, -34, 50, -50, 66, -66):
            for side in (1, -1):
                x0 = px + side * 11 / pt
                box = (x0, py + dy / pt - h / 2, x0 + w, py + dy / pt + h / 2) if side > 0 else \
                      (x0 - w, py + dy / pt - h / 2, x0, py + dy / pt + h / 2)
                inside = frame.x0 <= box[0] and box[2] <= frame.x1 and frame.y0 <= box[1] and box[3] <= frame.y1
                if inside and not any(b[0] < box[2] and box[0] < b[2] and b[1] < box[3] and box[1] < b[3]
                                      for b in others):
                    choice = (side * 11, dy, "left" if side > 0 else "right", box)
                    break
            if choice:
                break
        if choice is None:
            choice = (11, 0, "left", (px, py, px + w, py + h))
        placed.append(choice[3])
        out[team] = choice[:3]
    return out


def slide_clean_sheets(r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path:
    a = stats.attack_defence(r).sort_values(["clean sheets", "failed to score"], ascending=[False, True])
    fig = slide("CLEAN SHEETS & BLANKS", sub, foot)
    n = len(a)
    ax = _rows_axes(fig, n)
    top = max(int(a["clean sheets"].max()), int(a["failed to score"].max()), 1)
    ax.text(0.33, n + 0.3, "CLEAN SHEETS", color=HOME, fontsize=12, fontweight="bold")
    ax.text(0.67, n + 0.3, "FAILED TO SCORE", color=AWAY, fontsize=12, fontweight="bold")
    for i, (team, s) in enumerate(a.iterrows()):
        y = n - 1 - i
        _stripe(ax, y, i)
        ax.text(0.0, y, team, color=WHITE, fontsize=14, fontweight="bold", va="center")
        for x0, v, col in ((0.33, s["clean sheets"], HOME), (0.67, s["failed to score"], AWAY)):
            w = 0.25 * v / top
            ax.add_patch(plt.Rectangle((x0, y - 0.22), w, 0.44, color=col, lw=0))
            ax.text(x0 + w + 0.01, y, f"{int(v)}", color=col, fontsize=14, fontweight="bold", va="center")
    return _save(fig, path)


def slide_scorers(r: pd.DataFrame, e: pd.DataFrame, sub: str, foot: str, path: Path) -> Path | None:
    s = stats.top_scorers(e, r, n=10)
    if s.empty:
        return None
    fig = slide("TOP SCORERS", sub, foot)
    n = len(s)
    ax = _rows_axes(fig, n)
    ax.text(0.62, n + 0.3, "GOALS", color=DIM, fontsize=12, fontweight="bold")
    ax.text(0.97, n + 0.3, "SHARE OF TEAM'S GOALS", color=DIM, fontsize=12, fontweight="bold", ha="right")
    top = s.goals.max()
    for i, p in s.iterrows():
        y = n - 1 - i
        _stripe(ax, y, i)
        ax.text(0.0, y + 0.13, p.player, color=WHITE, fontsize=15, fontweight="bold", va="center")
        ax.text(0.0, y - 0.2, p.team + (f" · {p.penalties} pen" if p.penalties else ""), color=GREY,
                fontsize=11.5, va="center")
        w = 0.20 * p.goals / top
        ax.add_patch(plt.Rectangle((0.52, y - 0.22), w, 0.44, color=GOLD, lw=0))
        ax.text(0.52 + w + 0.012, y, f"{p.goals}", color=GOLD, fontsize=16, fontweight="bold", va="center")
        share = p["share of team goals %"]
        if not np.isnan(share):
            ax.text(0.97, y, f"{share:.0f}%", color=WHITE, fontsize=15, ha="right", va="center")
    return _save(fig, path)


def slide_timing(e: pd.DataFrame, r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path | None:
    g = stats.goal_timing(e)
    if g.empty:
        return None
    order = stats.table(r).index
    g = g.reindex(order).fillna(0).astype(int)
    fig = slide("WHEN THE GOALS COME", sub, foot)
    periods = list(g["scored"].columns)
    for k, (part, col, x0) in enumerate((("scored", HOME, 0.30), ("conceded", AWAY, 0.64))):
        ax = fig.add_axes([x0, 0.10, 0.31, 0.74], facecolor=BG)
        data = g[part].to_numpy()
        ax.imshow(data, aspect="auto", cmap=_cmap(col), vmin=0, vmax=max(1, g.to_numpy().max()))
        for (yy, xx), v in np.ndenumerate(data):
            ax.text(xx, yy, str(v), ha="center", va="center", fontsize=12,
                    color=BG if v > 0.55 * max(1, g.to_numpy().max()) else WHITE)
        ax.set_xticks(range(len(periods)), [p.replace("76-90", "76-90+") for p in periods], fontsize=10.5,
                      color=GREY, rotation=0)
        ax.set_yticks([])
        ax.set_title(f"GOALS {part.upper()}", color=col, fontsize=15, fontweight="bold", loc="left")
        for s in ax.spines.values():
            s.set_visible(False)
        if k == 0:
            for yy, team in enumerate(g.index):
                fig.text(0.29, 0.10 + 0.74 * (1 - (yy + 0.5) / len(g)), team, ha="right", va="center",
                         fontsize=13, fontweight="bold", color=WHITE)
    fig.text(0.06, 0.065, "Goals per 15-minute spell, by minute of the goal. Teams in table order.",
             fontsize=12, color=DIM)
    return _save(fig, path)


def _cmap(col: str):
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("c", [PANEL, col])


def slide_halves(r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path | None:
    h = stats.halves(r)
    if h.empty or h.P.sum() == 0:
        return None
    fig = slide("AFTER HALF-TIME", sub, foot)
    n = len(h)
    ax = _rows_axes(fig, n, top=0.86)
    top = max(1, h["points from losing at HT"].max(), h["points dropped from winning at HT"].max())
    ax.text(0.55, n + 0.3, "POINTS WON FROM BEHIND", color=HOME, fontsize=12, fontweight="bold")
    ax.text(0.53, n + 0.3, "POINTS THROWN AWAY", color=AWAY, fontsize=12, fontweight="bold", ha="right")
    ax.plot([0.54, 0.54], [-0.5, n - 0.4], color=LINE, lw=1)
    for i, (team, s) in enumerate(h.iterrows()):
        y = n - 1 - i
        _stripe(ax, y, i)
        ax.text(0.0, y, team, color=WHITE, fontsize=14, fontweight="bold", va="center")
        won, lost = s["points from losing at HT"], s["points dropped from winning at HT"]
        wl, ww = 0.20 * lost / top, 0.20 * won / top
        ax.add_patch(plt.Rectangle((0.54 - wl, y - 0.22), wl, 0.44, color=AWAY, lw=0))
        ax.add_patch(plt.Rectangle((0.54, y - 0.22), ww, 0.44, color=HOME, lw=0))
        if lost:
            ax.text(0.54 - wl - 0.01, y, f"{int(lost)}", color=AWAY, fontsize=13, ha="right", va="center")
        if won:
            ax.text(0.54 + ww + 0.01, y, f"{int(won)}", color=HOME, fontsize=13, va="center")
        ax.text(1.0, y, f"2nd-half GD {int(s['2nd half GD']):+d}" if s["2nd half GD"] else "2nd-half GD 0",
                color=GREY, fontsize=12, ha="right", va="center")
    fig.text(0.06, 0.065, "Won from behind: points taken in matches they trailed at half-time. Thrown away: "
             "points lost from half-time leads.", fontsize=11.5, color=DIM)
    return _save(fig, path)


def slide_home_away(r: pd.DataFrame, sub: str, foot: str, path: Path) -> Path:
    home, away = stats.table(r, "home").PPG, stats.table(r, "away").PPG
    d = pd.DataFrame({"home": home, "away": away}).fillna(0)
    d = d.reindex(stats.table(r).index)
    fig = slide("HOME vs AWAY", sub, foot)
    n = len(d)
    ax = fig.add_axes([0.30, 0.10, 0.64, 0.75], facecolor=BG)
    ys = np.arange(n)[::-1]
    for y, (team, s) in zip(ys, d.iterrows()):
        ax.plot([s.away, s.home], [y, y], color=LINE, lw=3, zorder=1)
        fig.text(0.29, 0.10 + 0.75 * (y + 0.5) / n, team, ha="right", va="center", fontsize=13.5,
                 fontweight="bold", color=WHITE)
    ax.scatter(d.home, ys, s=150, color=HOME, zorder=3, label="at home")
    ax.scatter(d.away, ys, s=150, color=AWAY, zorder=3, label="away")
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(-0.08, 3.12)
    ax.set_xticks([0, 0.5, 1, 1.5, 2, 2.5, 3])
    ax.set_yticks([])
    ax.set_xlabel("Points per game", fontsize=14, color=GREY)
    ax.tick_params(colors=GREY, labelsize=12)
    ax.grid(axis="x", color=LINE, lw=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=2, frameon=False, fontsize=13,
              labelcolor=WHITE)
    return _save(fig, path)


def make_cards(season: int, out: Path | None = None, suffix: str = "") -> list[Path]:
    r, e = load_results(season), load_events(season)
    if r.empty:
        raise SystemExit(f"No {LEAGUE} results stored for {season_label(season)}: import or add some first.")
    out = out or REPORTS_DIR / "lebanon" / str(season)
    out.mkdir(parents=True, exist_ok=True)
    rounds = int(stats.team_rows(r).groupby("team").size().max())
    sub = f"{LEAGUE} {season_label(season)} · {len(r)} matches, {rounds} rounds"
    foot = credit(r)
    made = [
        slide_table(r, sub, foot, out / f"leb_1_table{suffix}.png"),
        slide_attack_defence(r, sub, foot, out / f"leb_2_attack_defence{suffix}.png"),
        slide_clean_sheets(r, sub, foot, out / f"leb_3_clean_sheets{suffix}.png"),
        slide_scorers(r, e, sub, foot, out / f"leb_4_scorers{suffix}.png"),
        slide_timing(e, r, sub, foot, out / f"leb_5_timing{suffix}.png"),
        slide_halves(r, sub, foot, out / f"leb_6_halves{suffix}.png"),
        slide_home_away(r, sub, foot, out / f"leb_7_home_away{suffix}.png"),
    ]
    return [p for p in made if p]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("season", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    for p in make_cards(a.season, Path(a.out) if a.out else None):
        print(p)


if __name__ == "__main__":
    main()
