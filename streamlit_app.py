"""Pitch Analytic: the project as an interactive dashboard.

    streamlit run streamlit_app.py

Reads only what the repository already holds (records/, reports/, assets/), so the hosted
copy updates itself every time the daily bot commits.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

# A floodlit pitch at night: turf, chalk lines, floodlight amber. Blue = home / for, pink = away / against.
BG, PANEL, LINE = "#0E1A14", "#15261D", "#2C4236"          # night turf, lit turf, chalk line at distance
CHALK, GREY = "#EDEFE6", "#93A39A"
GOLD = "#F2B134"                                            # floodlight amber, the one accent
BLUE, ORANGE, GREEN = "#8EC5FF", "#F27B9B", "#6FD08C"       # home/for, away/against, win
FONT, DISPLAY = "Barlow, sans-serif", "'Barlow Condensed', 'Arial Narrow', sans-serif"
LEAGUES = {"EPL": "Premier League", "LALIGA": "La Liga", "SERIEA": "Serie A", "BUNDESLIGA": "Bundesliga",
           "LIGUE1": "Ligue 1", "UCL": "Champions League"}
TELEGRAM = "https://t.me/pitchanalytic"
GITHUB = "https://github.com/jaafarkh7/football-analytics"

st.set_page_config(page_title="Pitch Analytic", page_icon=str(ROOT / "assets" / "logo_icon.svg"), layout="wide")
st.logo(str(ROOT / "assets" / "logo.svg"), icon_image=str(ROOT / "assets" / "logo_icon.svg"), size="large")

STYLE = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Barlow:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, p, li, label, input, textarea, button, select,
[data-testid="stWidgetLabel"], [data-testid="stCaptionContainer"] {{ font-family: Barlow, sans-serif; }}
.stApp {{ background: {BG}; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
h1, h2, h3, h4, h5, h6, [data-testid="stHeading"] * {{ font-family: {DISPLAY} !important; letter-spacing: .005em; }}
h1 {{ font-size: clamp(2.4rem, 5vw, 3.6rem) !important; font-weight: 700 !important; line-height: 1 !important; }}
h3 {{ font-weight: 700 !important; }}
h5 {{ font-size: 1.45rem !important; font-weight: 600 !important; color: {CHALK} !important;
      border-top: 1px solid {LINE}; padding-top: 1rem !important; margin-top: 1.4rem !important; }}
p, li {{ line-height: 1.55; }}
[data-testid="stMarkdownContainer"] p {{ max-width: 78ch; }}
[data-testid="stCaptionContainer"] {{ color: {GREY}; }}
[data-testid="stMetricValue"] {{ font-family: {DISPLAY}; font-weight: 600; font-size: 2.7rem; line-height: 1.05; }}
[data-testid="stMetricLabel"] p {{ color: {GREY}; font-size: .95rem; }}
[data-testid="stMetric"] {{ border-left: 2px solid {LINE}; padding-left: .9rem; }}
[data-testid="stSidebar"] {{ background: #0A140F; border-right: 1px solid {LINE}; }}
[data-testid="stSidebarNavLink"] p {{ font-family: {DISPLAY}; font-size: 1.12rem; font-weight: 500; }}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: {PANEL}; box-shadow: inset 3px 0 0 {GOLD}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {LINE}; border-radius: 4px; }}
a {{ color: {GOLD}; }}
:focus-visible {{ outline: 2px solid {GOLD} !important; outline-offset: 2px; }}

/* home: the scoreboard */
.board {{ position: relative; overflow: hidden; border: 1px solid {LINE}; border-radius: 6px; margin: .4rem 0 .6rem;
          background: repeating-linear-gradient(90deg, #12231A 0 64px, #102019 64px 128px); }}
.board svg.lines {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
.board-head {{ position: relative; display: flex; justify-content: space-between; align-items: baseline;
               padding: 1.1rem 1.4rem .4rem; gap: 1rem; flex-wrap: wrap; }}
.board-title {{ font-family: {DISPLAY}; font-size: clamp(1.9rem, 4vw, 2.6rem); font-weight: 700; line-height: 1;
                color: {CHALK}; }}
.board-head span {{ color: {GREY}; font-size: .95rem; }}
.fixture {{ position: relative; display: grid; grid-template-columns: 1fr minmax(150px, 2fr) 1fr;
            align-items: center; gap: 1rem; padding: .85rem 1.4rem; border-top: 1px solid rgba(237,239,230,.08); }}
.fixture .team {{ font-family: {DISPLAY}; font-weight: 700; font-size: clamp(1.15rem, 2.4vw, 1.6rem); line-height: 1.05; }}
.fixture .home {{ text-align: right; }}
.fixture .meta {{ display: block; font-family: Barlow, sans-serif; font-weight: 500; font-size: .8rem; color: {GREY}; }}
.fixture .bar {{ display: flex; height: 8px; border-radius: 4px; overflow: hidden; background: {LINE}; }}
.fixture .nums {{ display: flex; justify-content: space-between; font-size: .85rem; margin-top: .35rem;
                  font-variant-numeric: tabular-nums; }}
.fixture .nums b {{ font-family: {DISPLAY}; font-size: 1.15rem; font-weight: 600; }}
.fixture .mid {{ text-align: center; }}
.fixture .when {{ font-size: .8rem; color: {GREY}; margin-bottom: .35rem; }}
@media (max-width: 640px) {{
  .fixture {{ grid-template-columns: 1fr; gap: .4rem; text-align: center; }}
  .fixture .home {{ text-align: center; }}
}}

/* highlights: a stat line, not a box */
.stat {{ border-top: 2px solid {LINE}; padding: .6rem 0 1rem; }}
.stat .k {{ color: {GREY}; font-size: .9rem; }}
.stat .v {{ font-family: {DISPLAY}; font-weight: 700; font-size: 2rem; color: {GOLD}; line-height: 1.1; }}
.stat .d {{ font-size: .92rem; }}
.hero-copy {{ font-size: 1.12rem; color: {CHALK}; max-width: 62ch; margin: .2rem 0 1.4rem; }}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def layout(fig: go.Figure, height: int = 460) -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=CHALK, family=FONT, size=13), hoverlabel=dict(font_family=FONT),
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    fig.update_yaxes(gridcolor=LINE, zerolinecolor=LINE, linecolor=LINE)
    return fig


# ---------------- data ----------------

@st.cache_data(ttl=3600)
def track_record() -> pd.DataFrame:
    t = pd.read_csv(ROOT / "reports" / "track_record_matches.csv", parse_dates=["date"])
    probs = t[["p_home", "p_draw", "p_away"]].to_numpy()
    idx = t.result.map({"H": 0, "D": 1, "A": 2}).to_numpy()
    t["p_actual"] = probs[np.arange(len(t)), idx]
    t["log_loss"] = -np.log(np.clip(t.p_actual, 1e-9, 1))
    t["right"] = probs.argmax(axis=1) == idx
    m = t[["market_home", "market_draw", "market_away"]].to_numpy(dtype=float)
    t["market_log_loss"] = -np.log(np.clip(m[np.arange(len(t)), idx], 1e-9, 1))
    return t.sort_values("date")


@st.cache_data(ttl=3600)
def upcoming() -> pd.DataFrame:
    f = pd.read_csv(ROOT / "records" / "forecasts.csv", parse_dates=["date"])
    f = f.sort_values("created_at").drop_duplicates("match_id", keep="last")
    today = pd.Timestamp.now(tz="Asia/Beirut").normalize().tz_localize(None)
    return f[f.date >= today].sort_values(["date", "league"])


@st.cache_data(ttl=3600)
def season_sims() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "records" / "season_sims.csv")
    latest = s.groupby("league").as_of.transform("max")
    return s[s.as_of == latest]


@st.cache_resource
def xg_model():
    from fa.models import xg_lite
    shots = xg_lite.load_training()
    out = xg_lite.fit(shots)
    return xg_lite.load_model(), out["results"], out["best"], shots


# ---------------- pages ----------------

def _upset_line(r) -> str:
    who = {"H": r.home_team, "A": r.away_team}.get(r.result)
    score = f"{r.home_team} {int(r.home_goals)}–{int(r.away_goals)} {r.away_team}"
    if who:
        return f"**{score}** · we gave {who} only {r.p_actual:.0%}"
    return f"**{score}** · we gave the draw only {r.p_actual:.0%}"


def matches_to_watch(u: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """Close games between good teams first; Champions League nights get a nudge."""
    if u.empty:
        return u
    cur = current_results()
    pos = {}
    if len(cur):
        from fa.lebanon import stats
        for lg, r in cur.groupby("league"):
            for i, t in enumerate(stats.table(r).index, 1):
                pos[(lg, t)] = i
    def score(q):
        close = 1 - abs(q.p_home - q.p_away)
        ph, pa = pos.get((q.league, q.home_team), 10), pos.get((q.league, q.away_team), 10)
        top = 0.5 if ph <= 6 and pa <= 6 else 0.2 if min(ph, pa) <= 3 else 0
        return close + top + (0.35 if q.league == "UCL" else 0)
    return u.assign(interest=[score(q) for q in u.itertuples()]).nlargest(n, "interest").sort_values("date")


PITCH_LINES = (
    "<svg class='lines' viewBox='0 0 1200 400' preserveAspectRatio='xMidYMid slice' aria-hidden='true'>"
    "<g fill='none' stroke='rgba(237,239,230,0.07)' stroke-width='2'>"
    "<rect x='20' y='20' width='1160' height='360'/><line x1='600' y1='20' x2='600' y2='380'/>"
    "<circle cx='600' cy='200' r='70'/><rect x='20' y='110' width='120' height='180'/>"
    "<rect x='1060' y='110' width='120' height='180'/></g></svg>")


def scoreboard(picks: pd.DataFrame) -> str:
    rows = []
    for q in picks.itertuples():
        comp = LEAGUES.get(q.league, q.league)
        rows.append(
            f"<div class='fixture'>"
            f"<div class='team home'>{q.home_team}<span class='meta'>home</span></div>"
            f"<div class='mid'><div class='when'>{comp}, {pd.Timestamp(q.date):%a %d %b}</div>"
            f"<div class='bar' role='img' aria-label='{q.home_team} {q.p_home:.0%}, draw {q.p_draw:.0%}, "
            f"{q.away_team} {q.p_away:.0%}'>"
            f"<div style='width:{q.p_home:.1%};background:{BLUE}'></div>"
            f"<div style='width:{q.p_draw:.1%};background:{GREY}'></div>"
            f"<div style='width:{q.p_away:.1%};background:{ORANGE}'></div></div>"
            f"<div class='nums'><span><b>{q.p_home:.0%}</b></span><span>draw <b>{q.p_draw:.0%}</b></span>"
            f"<span><b>{q.p_away:.0%}</b></span></div></div>"
            f"<div class='team'>{q.away_team}<span class='meta'>away · likeliest score {q.top_score}</span></div>"
            f"</div>")
    return (f"<div class='board'>{PITCH_LINES}<div class='board-head'><div class='board-title'>Matches to watch</div>"
            f"<span>Close games between strong teams, next seven days</span></div>{''.join(rows)}</div>")


def home() -> None:
    st.title("Pitch Analytic")
    st.markdown("<p class='hero-copy'>Forecasts saved before kickoff and scored in public, an expected-goals model "
                "trained on 32,000 shots, and numbers on a league nobody else covers: the Lebanese Premier "
                "League.</p>", unsafe_allow_html=True)
    now = pd.Timestamp.now(tz="Asia/Beirut").normalize().tz_localize(None)
    u = upcoming()
    u = u[u.date <= now + pd.Timedelta(days=7)]
    picks = matches_to_watch(u)
    if picks.empty:
        st.caption("Forecasts for the coming days appear here after the bot's morning run.")
    else:
        st.markdown(scoreboard(picks), unsafe_allow_html=True)

    t = track_record()
    week = t[t.date >= t.date.max() - pd.Timedelta(days=7)]
    left, right = st.columns(2)
    with left:
        st.markdown("##### Last week's surprises")
        if week.empty:
            st.caption("No scored matches in the last week.")
        else:
            wins = week[week.result != "D"].nsmallest(4, "p_actual")      # upsets: wins we didn't see coming
            if len(wins) < 4:
                wins = pd.concat([wins, week[week.result == "D"].nsmallest(4 - len(wins), "p_actual")])
            for r in wins.itertuples():
                st.markdown(f"- {_upset_line(r)} ({LEAGUES.get(r.league, r.league)})")
            st.caption(f"Our model's week: {week.right.mean():.0%} of {len(week)} results called right "
                       f"(log loss {week.log_loss.mean():.3f}; guessing scores {np.log(3):.3f}).")
    with right:
        st.markdown("##### In form")
        from fa.data.scorers import recent_form
        form = recent_form(records_csv("scorers_history.csv"))
        if len(form):
            for r in form.head(5).itertuples():
                bits = [f"{r.goals_recent} goal{'s' if r.goals_recent != 1 else ''}"] if r.goals_recent else []
                if r.assists_recent:
                    bits.append(f"{r.assists_recent} assist{'s' if r.assists_recent != 1 else ''}")
                st.markdown(f"- **{r.player}** ({r.team}) · {' and '.join(bits)} "
                            f"<span style='color:{GREY}'>{LEAGUES.get(r.competition, r.competition)}</span>",
                            unsafe_allow_html=True)
            st.caption(f"Goals and assists since {pd.Timestamp(form.since.iloc[0]):%d %b}.")
        else:
            sc = records_csv("scorers.csv")
            if len(sc):
                st.caption("Top scorer in each competition (weekly form appears after a week of data):")
                for comp, g in sc.groupby("competition"):
                    r = g.sort_values(["goals", "assists"], ascending=False).iloc[0]
                    st.markdown(f"- **{r.player}** ({r.team}) · {int(r.goals)} goals "
                                f"<span style='color:{GREY}'>{LEAGUES.get(comp, comp)}</span>",
                                unsafe_allow_html=True)
            else:
                st.caption("Top scorers appear after the bot's next morning run.")

    st.markdown("##### The project in numbers")
    clubs = t[t.model == "blend_v1"]
    both = t.dropna(subset=["market_home"])
    xg_res = xg_model()[1]
    c = st.columns(4)
    c[0].metric("Forecasts scored", f"{len(t)}", help="Saved before kickoff, scored after full time.")
    c[1].metric("Results called right", f"{t.right.mean():.0%}", help="The most likely outcome happened.")
    gap = both.log_loss.mean() - both.market_log_loss.mean()
    c[2].metric("Gap to the bookmakers", f"{abs(gap):.3f}",
                delta="bookmakers ahead" if gap > 0 else "model ahead", delta_color="off",
                help=f"Difference in log loss on the {len(both)} matches with odds. Beating bookmakers is very "
                     "hard; a small gap means the model prices matches almost as well as the market.")
    best = xg_res[xg_res.model.str.startswith("Shared features (logistic)")].iloc[0]
    c[3].metric("xG model AUC (test)", f"{best['test AUC']:.3f}",
                help="How well it ranks good chances above bad ones on the 2022 World Cup and Euro 2024. "
                     "StatsBomb's own model: 0.804.")
    st.markdown("##### What's inside")
    st.markdown(
        "- **Forecasts & track record**: every prediction, how it did, and how it compares with the market.\n"
        "- **League stats**: attack, defence, shooting, comebacks and home form for the top five leagues "
        "and the Lebanese Premier League.\n"
        "- **Teams**: every team's season: when they score and concede, their best and worst games, xG, "
        "top scorers, next matches.\n"
        "- **Players**: top scorers, assists, and chances taken and created (xG and xA).\n"
        "- **Injuries**: who's out or doubtful at every club, with the reason.\n"
        "- **xG model**: pick a spot on the pitch and see what a shot from there is worth.\n"
        "- **Power rankings**: every club in Europe's top five leagues on one scale, and who would win any match.\n"
        "- **Season simulations**: the title, top-four and relegation races week by week, and where each team "
        "could finish.")
    st.markdown(f"Daily posts on [Telegram]({TELEGRAM}) · code and methods on [GitHub]({GITHUB}). "
                "Analysis, not betting advice.")
    st.caption(f"Track record from {clubs.date.min():%d %b %Y} to {t.date.max():%d %b %Y}. "
               "Everything here updates itself after the bot's morning run.")


def forecasts() -> None:
    st.title("Forecasts & track record")
    t = track_record()
    st.markdown("Every forecast is committed to GitHub **before kickoff** and scored after full time. "
                "Nothing is removed afterwards.")
    leagues = ["All"] + [l for l in LEAGUES if l in set(t.league)]
    pick = st.segmented_control("Competition", leagues, default="All", format_func=lambda l: LEAGUES.get(l, l))
    d = t if pick in (None, "All") else t[t.league == pick]
    if d.empty:
        st.info("No scored matches yet.")
        return
    c = st.columns(3)
    c[0].metric("Matches scored", len(d))
    c[1].metric("Results called right", f"{d.right.mean():.0%}")
    c[2].metric("Log loss (lower is better)", f"{d.log_loss.mean():.3f}", help="Guessing 1/3 each scores 1.099.",
                delta=f"{d.log_loss.mean() - np.log(3):+.3f} vs guessing", delta_color="inverse")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Running log loss: us, the market, guessing")
        d = d.reset_index(drop=True)
        fig = go.Figure()
        odds = d[d.market_home.notna()].reset_index(drop=True)
        fig.add_trace(go.Scatter(x=d.index + 1, y=d.log_loss.expanding().mean(), name="Our model, all matches",
                                 line=dict(color=GOLD, width=3)))
        if len(odds):
            fig.add_trace(go.Scatter(x=odds.index + 1, y=odds.log_loss.expanding().mean(),
                                     name="Our model, matches with odds", line=dict(color=GOLD, width=1.5, dash="dot")))
            fig.add_trace(go.Scatter(x=odds.index + 1, y=odds.market_log_loss.expanding().mean(),
                                     name="Betting market", line=dict(color=BLUE, width=2)))
        fig.add_hline(y=np.log(3), line=dict(color=GREY, dash="dot"), annotation_text="guessing 1/3 each")
        fig.update_xaxes(title="Matches scored", range=[10, len(d) + 2])
        fig.update_yaxes(title="Average log loss (lower is better)", range=[0.75, 1.15])
        st.plotly_chart(layout(fig), width="stretch")
    with right:
        st.markdown("##### Calibration: when we say 60%, does it happen 60% of the time?")
        probs = d[["p_home", "p_draw", "p_away"]].to_numpy().ravel()
        hit = np.stack([d.result == "H", d.result == "D", d.result == "A"], axis=1).ravel()
        bins = pd.cut(probs, [0, .15, .25, .35, .45, .55, .7, 1])
        cal = pd.DataFrame({"p": probs, "hit": hit, "bin": bins}).groupby("bin", observed=True).agg(
            p=("p", "mean"), hit=("hit", "mean"), n=("hit", "size"))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=GREY, dash="dot"),
                                 name="perfect"))
        fig.add_trace(go.Scatter(x=cal.p, y=cal.hit, mode="markers+lines", name="our forecasts",
                                 marker=dict(size=np.clip(cal.n / cal.n.max() * 30, 8, 30), color=GOLD),
                                 line=dict(color=GOLD), text=[f"{n} outcomes" for n in cal.n],
                                 hovertemplate="said %{x:.0%} · happened %{y:.0%}<br>%{text}<extra></extra>"))
        fig.update_xaxes(title="Forecast probability", tickformat=".0%", range=[0, 1])
        fig.update_yaxes(title="How often it happened", tickformat=".0%", range=[0, 1])
        st.plotly_chart(layout(fig), width="stretch")

    st.markdown("##### By competition")
    by = t.groupby("league").agg(matches=("log_loss", "size"), log_loss=("log_loss", "mean"),
                                 right=("right", "mean")).sort_values("log_loss")
    by.index = by.index.map(lambda l: LEAGUES.get(l, l))
    by["right"] *= 100
    st.dataframe(by, column_config={
        "matches": "Matches", "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f"),
        "right": st.column_config.ProgressColumn("Results right", format="%.0f%%", min_value=0, max_value=100)},
        width="stretch")

    st.markdown("##### Upcoming forecasts")
    u = upcoming()
    if pick not in (None, "All"):
        u = u[u.league == pick]
    if u.empty:
        st.info("No upcoming forecasts saved yet.")
    else:
        show = u.assign(match=u.home_team + " vs " + u.away_team,
                        league=u.league.map(lambda l: LEAGUES.get(l, l)),
                        p_home=u.p_home * 100, p_draw=u.p_draw * 100, p_away=u.p_away * 100)
        st.dataframe(show[["date", "league", "match", "p_home", "p_draw", "p_away", "top_score"]], hide_index=True,
                     width="stretch", column_config={
                         "date": st.column_config.DateColumn("Date", format="ddd D MMM"),
                         "league": "Competition", "match": "Match", "top_score": "Likeliest score",
                         **{c: st.column_config.ProgressColumn(n, format="%.0f%%", min_value=0, max_value=100)
                            for c, n in (("p_home", "Home win"), ("p_draw", "Draw"), ("p_away", "Away win"))}})


def xg_page() -> None:
    st.title("Expected goals (xG)")
    model, res, best, shots = xg_model()
    st.markdown("xG is the chance that a shot becomes a goal. This model learned it from **32,000 shots** "
                "in StatsBomb's free data, then was tested once on the 2022 World Cup and Euro 2024. "
                "Move the shot around the pitch:")
    left, right = st.columns([3, 2])
    with right:
        dist_y = st.slider("Distance from goal line (yards)", 1.0, 40.0, 11.0, 0.5)
        across = st.slider("Across the pitch (yards from the centre, + = right)", -30.0, 30.0, 0.0, 0.5)
        body = st.segmented_control("Body part", ["Foot", "Head", "Other"], default="Foot")
        situation = st.selectbox("Situation", ["OpenPlay", "FromCorner", "SetPiece", "DirectFreekick", "Penalty"],
                                 format_func=lambda s: {"OpenPlay": "Open play", "FromCorner": "After a corner",
                                                        "SetPiece": "After a free kick",
                                                        "DirectFreekick": "Direct free kick",
                                                        "Penalty": "Penalty"}[s])
        last = st.selectbox("What came before", ["Pass", "Cross", "Throughball", "TakeOn", "None"],
                            format_func=lambda a: {"Pass": "A pass", "Cross": "A cross", "Throughball":
                                                   "A through ball", "TakeOn": "A dribble",
                                                   "None": "Nothing (rebound, loose ball...)"}[a])
    from fa.events.statsbomb import angle, distance
    x, y = 120 - dist_y, 40 + across
    if situation == "Penalty":
        x, y = 108.0, 40.0
    shot = pd.DataFrame([{"x": x, "y": y, "distance": distance(x, y), "angle": angle(x, y), "body": body or "Foot",
                          "situation": situation, "last_action": last}])
    p = float(model.predict(shot)[0])

    # xG over the attacking half for these settings
    gx, gy = np.linspace(80, 119.5, 80), np.linspace(0.5, 79.5, 80)
    X, Y = np.meshgrid(gx, gy)
    grid = pd.DataFrame({"x": X.ravel(), "y": Y.ravel()})
    grid["distance"] = [distance(a, b) for a, b in zip(grid.x, grid.y)]
    grid["angle"] = [angle(a, b) for a, b in zip(grid.x, grid.y)]
    grid = grid.assign(body=body or "Foot", situation="OpenPlay" if situation == "Penalty" else situation,
                       last_action=last)
    Z = model.predict(grid).reshape(X.shape)
    with left:
        # goal at the top: across the pitch on x, distance from the goal line on y
        fig = go.Figure(go.Heatmap(x=gy, y=120 - gx, z=Z.T, zmin=0, zmax=0.6,
                                   colorscale=[[0, PANEL], [0.15, "#1D3A4A"], [0.4, BLUE], [1, GOLD]],
                                   colorbar=dict(title="xG", tickformat=".0%"),
                                   hovertemplate="xG %{z:.0%}<extra></extra>"))
        for a, b, c_, d_ in ((18, 62, 0, 18), (30, 50, 0, 6)):          # penalty box, six-yard box
            fig.add_shape(type="rect", x0=a, x1=b, y0=c_, y1=d_, line=dict(color="white", width=1.5))
        fig.add_shape(type="line", x0=36, x1=44, y0=0, y1=0, line=dict(color=GOLD, width=6))
        fig.add_trace(go.Scatter(x=[40], y=[12], mode="markers", marker=dict(color="white", size=5),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[y], y=[120 - x], mode="markers", showlegend=False,
                                 marker=dict(size=22, color=ORANGE, line=dict(color="white", width=2)),
                                 hovertemplate=f"this shot: {p:.0%}<extra></extra>"))
        fig.update_xaxes(range=[0, 80], visible=False)
        fig.update_yaxes(range=[40, 0], visible=False, scaleanchor="x")
        st.plotly_chart(layout(fig, 560), width="stretch")
    with right:
        st.metric("xG of this shot", f"{p:.2f}", help="Scored about this often by shots like it.")
        st.caption(f"Roughly **1 in {max(1, round(1 / p))}** shots like this go in." if p > 0 else "")

    st.markdown("##### How good is it?")
    show = res.copy()
    show["model"] = show.model.str.replace("Shared features", "Our model")
    st.dataframe(show[["model", "test log loss", "test Brier", "test AUC"]], hide_index=True, width="stretch",
                 column_config={"model": "Model",
                                "test log loss": st.column_config.NumberColumn("Test log loss ↓", format="%.4f"),
                                "test Brier": st.column_config.NumberColumn("Test Brier ↓", format="%.4f"),
                                "test AUC": st.column_config.NumberColumn("Test AUC", format="%.3f")})
    st.caption(f"Chosen on validation data before the test: {best.replace('Shared features', 'our model')}. "
               "StatsBomb's own xG also sees where the goalkeeper and defenders were, which ours doesn't. "
               "Data: StatsBomb open data.")


STATS_LEAGUES = {"EPL": "Premier League", "LALIGA": "La Liga", "SERIEA": "Serie A", "BUNDESLIGA": "Bundesliga",
                 "LIGUE1": "Ligue 1", "LEBANON": "Lebanese Premier League"}


@st.cache_data(ttl=3600)
def current_results() -> pd.DataFrame:
    path = ROOT / "records" / "results_current.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def league_stats_page() -> None:
    from fa.lebanon import stats
    from fa.lebanon.data import load_events, load_results
    st.title("League stats")
    cur = current_results()
    have = [l for l in STATS_LEAGUES if l == "LEBANON" or (len(cur) and l in set(cur.league))]
    pick = st.segmented_control("League", have, default=have[0], format_func=lambda l: STATS_LEAGUES[l]) or have[0]
    events = pd.DataFrame(columns=["kind"])
    if pick == "LEBANON":
        r_all = load_results()
        if r_all.empty:
            st.info("No Lebanese results stored yet.")
            return
        seasons = sorted(r_all.season.unique(), reverse=True)
        season = st.selectbox("Season", seasons, format_func=lambda s: f"{s}/{str(s + 1)[2:]}")
        r, events = load_results(season), load_events(season)
        source = "League results, typed in and checked against the official table."
    else:
        r = cur[cur.league == pick].reset_index(drop=True)
        season = int(r.season.iloc[0])
        source = "Results, half-time scores and shots: football-data.co.uk."
    if r.empty:
        st.info("No results yet this season.")
        return
    st.caption(f"{STATS_LEAGUES[pick]} {season}/{str(season + 1)[2:]} · {len(r)} matches. "
               "No forecasts here, just what happened.")
    summ = stats.league_summary(r)
    c = st.columns(4)
    c[0].metric("Goals per match", f"{summ['goals per match']:.2f}")
    c[1].metric("Home wins", f"{summ['home wins %']:.0f}%")
    c[2].metric("Draws", f"{summ['draws %']:.0f}%")
    c[3].metric("Both teams scored", f"{summ['both scored %']:.0f}%")

    t = stats.table(r)
    st.markdown("##### Table")
    form = t.form.map(lambda f: " ".join({"W": "🟢", "D": "⚪", "L": "🔴"}[c] for c in f))
    st.dataframe(t[["P", "W", "D", "L", "GF", "GA", "GD", "Pts"]].assign(**{"Last 5": form}).rename_axis("Team"),
                 width="stretch", height=35 * (len(t) + 1) + 3)

    a = stats.attack_defence(r)
    left, right = st.columns(2)
    with left:
        st.markdown("##### Attack vs defence")
        fig = go.Figure(go.Scatter(x=a["GF/G"], y=a["GA/G"], mode="markers+text", text=a.index,
                                   textposition="top center", marker=dict(size=13, color=GOLD),
                                   textfont=dict(size=11),
                                   hovertemplate="%{text}<br>scored %{x:.2f} · conceded %{y:.2f} per game"
                                                 "<extra></extra>"))
        fig.add_vline(x=a["GF/G"].mean(), line=dict(color=LINE))
        fig.add_hline(y=a["GA/G"].mean(), line=dict(color=LINE))
        fig.update_xaxes(title="Goals scored per game")
        fig.update_yaxes(title="Goals conceded per game (fewer = higher)", autorange="reversed")
        st.plotly_chart(layout(fig, 560), width="stretch")
    with right:
        st.markdown("##### Home vs away (points per game)")
        hm, aw = stats.table(r, "home").PPG, stats.table(r, "away").PPG
        d = pd.DataFrame({"home": hm, "away": aw}).reindex(t.index).fillna(0)[::-1]
        fig = go.Figure()
        for team, s_ in d.iterrows():
            fig.add_trace(go.Scatter(x=[s_.away, s_.home], y=[team, team], mode="lines",
                                     line=dict(color=LINE, width=3), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d.home, y=d.index, mode="markers", name="at home",
                                 marker=dict(size=12, color=BLUE)))
        fig.add_trace(go.Scatter(x=d.away, y=d.index, mode="markers", name="away", marker=dict(size=12, color=ORANGE)))
        fig.update_xaxes(range=[-0.1, 3.1], title="Points per game")
        st.plotly_chart(layout(fig, 560), width="stretch")

    st.markdown("##### Clean sheets, blanks and goals in games")
    st.dataframe(a[["P", "GF/G", "GA/G", "clean sheets", "failed to score", "both scored %", "3+ goals %"]]
                 .rename_axis("Team"), width="stretch", height=35 * (len(a) + 1) + 3, column_config={
                     "clean sheets": "Clean sheets", "failed to score": "Failed to score",
                     "GF/G": st.column_config.NumberColumn("Scored / game", format="%.2f"),
                     "GA/G": st.column_config.NumberColumn("Conceded / game", format="%.2f"),
                     "both scored %": st.column_config.NumberColumn("Both scored", format="%.0f%%"),
                     "3+ goals %": st.column_config.NumberColumn("3+ goals", format="%.0f%%")})

    h = stats.halves(r)
    if len(h):
        st.markdown("##### After half-time")
        st.caption("Points won from behind at half-time, and points thrown away from half-time leads.")
        hh = h.sort_values("comeback - collapse")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=hh.index, x=hh["points from losing at HT"], orientation="h", name="won from behind",
                             marker_color=BLUE))
        fig.add_trace(go.Bar(y=hh.index, x=-hh["points dropped from winning at HT"], orientation="h",
                             name="thrown away", marker_color=ORANGE,
                             customdata=hh["points dropped from winning at HT"],
                             hovertemplate="%{y}: %{customdata} points thrown away<extra></extra>"))
        fig.update_layout(barmode="relative")
        top = int(max(hh["points from losing at HT"].max(), hh["points dropped from winning at HT"].max(), 1))
        ticks = list(range(-top, top + 1, max(1, top // 4)))
        fig.update_xaxes(title="← points thrown away · points won from behind →", tickvals=ticks,
                         ticktext=[str(abs(v)) for v in ticks])
        st.plotly_chart(layout(fig, 35 * len(hh) + 120), width="stretch")

    sh = stats.shooting(r)
    if len(sh):
        st.markdown("##### Shooting")
        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Scatter(x=sh["shots/G"], y=sh["conversion %"], mode="markers+text", text=sh.index,
                                       textposition="top center", textfont=dict(size=11),
                                       marker=dict(size=13, color=GOLD),
                                       hovertemplate="%{text}<br>%{x:.1f} shots a game · %{y:.0f}% scored"
                                                     "<extra></extra>"))
            fig.add_vline(x=sh["shots/G"].mean(), line=dict(color=LINE))
            fig.add_hline(y=sh["conversion %"].mean(), line=dict(color=LINE))
            fig.update_xaxes(title="Shots per game")
            fig.update_yaxes(title="Shots that become goals (%)")
            st.plotly_chart(layout(fig, 520), width="stretch")
        with right:
            st.caption("Volume vs finishing. Right = shoot a lot; higher = clinical. A team high up on few "
                       "shots is often riding hot finishing, which rarely lasts.")
            st.dataframe(sh[["shot share %", "shots/G", "on target/G", "conversion %", "keeper saves %"]]
                         .rename_axis("Team"), width="stretch", height=35 * (len(sh) + 1) + 3, column_config={
                             "shot share %": st.column_config.ProgressColumn("Shot share", format="%.0f%%",
                                                                             min_value=0, max_value=100),
                             "shots/G": st.column_config.NumberColumn("Shots / game", format="%.1f"),
                             "on target/G": st.column_config.NumberColumn("On target / game", format="%.1f"),
                             "conversion %": st.column_config.NumberColumn("Conversion", format="%.0f%%"),
                             "keeper saves %": st.column_config.NumberColumn("Saves", format="%.0f%%")})

    sc = stats.top_scorers(events, r) if len(events) else pd.DataFrame()
    if len(sc):
        st.markdown("##### Top scorers")
        st.dataframe(sc, hide_index=True, width="stretch")
    st.caption("Data: " + source)


@st.cache_data(ttl=3600)
def records_csv(name: str) -> pd.DataFrame:
    path = ROOT / "records" / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _card(col, label: str, value: str, detail: str) -> None:
    col.markdown(f"<div class='stat'><div class='k'>{label}</div><div class='v'>{value}</div>"
                 f"<div class='d'>{detail}</div></div>", unsafe_allow_html=True)


def teams_page() -> None:
    from fa import teams as tm
    from fa.lebanon import stats
    from fa.lebanon.data import load_events, load_results
    st.title("Teams")
    cur = current_results()
    have = [l for l in STATS_LEAGUES if l == "LEBANON" or (len(cur) and l in set(cur.league))]
    league = st.segmented_control("League", have, default=have[0], format_func=lambda l: STATS_LEAGUES[l],
                                  key="team_league") or have[0]
    if league == "LEBANON":
        r_all = load_results()
        if r_all.empty:
            st.info("No Lebanese results stored yet.")
            return
        season = int(r_all.season.max())
        r = load_results(season)
        goals = tm.goals_from_events(load_events(season))
        xg = None
    else:
        r = cur[cur.league == league].reset_index(drop=True)
        season = int(r.season.iloc[0])
        gm, xm = records_csv("goal_minutes.csv"), records_csv("xg_matches.csv")
        goals = gm[(gm.league == league) & (gm.season == season)] if len(gm) else pd.DataFrame()
        xg = xm[(xm.league == league) & (xm.season == season)] if len(xm) else None
    table = stats.table(r)
    team = st.selectbox("Team", list(table.index), format_func=lambda t: f"{list(table.index).index(t) + 1}. {t}")
    m = tm.matches(r, team)
    row = table.loc[team]
    pos = list(table.index).index(team) + 1

    form = " ".join({"W": "🟢", "D": "⚪", "L": "🔴"}[c] for c in m.result.tail(5))
    st.markdown(f"## {team}")
    st.caption(f"{STATS_LEAGUES[league]} {season}/{str(season + 1)[2:]}. Last five: {form}")
    c = st.columns(5)
    c[0].metric("Position", f"{pos}", help=f"of {len(table)}")
    c[1].metric("Points", int(row.Pts), help=f"{int(row.W)} wins, {int(row.D)} draws, {int(row.L)} defeats")
    c[2].metric("Scored", int(row.GF), help=tm.league_rank(table.GF, team) + " for goals scored")
    c[3].metric("Conceded", int(row.GA), help=tm.league_rank(table.GA, team, higher_is_better=False) +
                " for fewest conceded")
    c[4].metric("Clean sheets", int((m.ga == 0).sum()))

    x = tm.xg_rows(xg, team)
    st.markdown("##### Season highlights")
    cards = tm.highlights(m, x)
    cols = st.columns(3)
    for i, (label, value, detail) in enumerate(cards):
        _card(cols[i % 3], label, value, detail)

    st.markdown("##### When they score and concede")
    t = tm.timing(goals, team)
    if t is not None and t.to_numpy().sum():
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.index, y=t.scored, name="scored", marker_color=BLUE))
        fig.add_trace(go.Bar(x=t.index, y=t.conceded, name="conceded", marker_color=ORANGE))
        fig.update_layout(barmode="group")
        fig.update_xaxes(title="Minute of the goal")
        fig.update_yaxes(title="Goals")
        st.plotly_chart(layout(fig, 380), width="stretch")
        best, worst = t.scored.idxmax(), t.conceded.idxmax()
        st.caption(f"Most dangerous: minutes **{best}** ({t.scored.max()} goals). Most vulnerable: minutes "
                   f"**{worst}** ({t.conceded.max()} conceded)." +
                   (" Own goals aren't included (they're not in the shot data)." if league != "LEBANON" else ""))
    else:
        h = tm.halves(m)
        if h:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=["1st half", "2nd half"], y=[h["scored_1st"], h["scored_2nd"]], name="scored",
                                 marker_color=BLUE))
            fig.add_trace(go.Bar(x=["1st half", "2nd half"], y=[h["conceded_1st"], h["conceded_2nd"]],
                                 name="conceded", marker_color=ORANGE))
            fig.update_layout(barmode="group")
            st.plotly_chart(layout(fig, 340), width="stretch")
            st.caption(f"Led at half-time {h['led_at_ht']} times and won {h['led_at_ht_and_won']} of them. "
                       f"Behind at half-time {h['behind_at_ht']} times and took {h['behind_at_ht_points']} points "
                       "from those games. Goal minutes (15-minute spells) appear here once they're in the data.")
        else:
            st.caption("Half-time scores and goal minutes aren't recorded for this league yet.")

    st.markdown("##### Chances (xG)")
    if x is not None:
        sx = tm.xg_summary(x)
        c = st.columns(4)
        c[0].metric("xG for", f"{sx['xg_for']:.1f}", help=f"{sx['goals_for']} goals scored")
        c[1].metric("xG against", f"{sx['xg_against']:.1f}", help=f"{sx['goals_against']} goals conceded")
        c[2].metric("Finishing", f"{sx['finishing']:+.1f}", help="Goals minus xG: above 0 = scoring more than "
                    "the chances were worth.")
        c[3].metric("Goalkeeping", f"{sx['goalkeeping']:+.1f}", help="xG against minus goals conceded: above 0 = "
                    "conceding fewer than the chances allowed.")
        lab = x.apply(lambda q: f"{'vs' if q.venue == 'home' else '@'} {q.opponent}<br>{pd.Timestamp(q.date):%d %b}",
                      axis=1)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=lab, y=x.xg_for, name="xG for", marker_color=BLUE))
        fig.add_trace(go.Bar(x=lab, y=-x.xg_against, name="xG against", marker_color=ORANGE,
                             customdata=x.xg_against, hovertemplate="%{customdata:.2f}<extra>xG against</extra>"))
        fig.add_trace(go.Scatter(x=lab, y=x.goals_for, mode="markers", name="goals scored",
                                 marker=dict(color=GOLD, size=10, symbol="diamond")))
        fig.add_trace(go.Scatter(x=lab, y=-x.goals_against, mode="markers", name="goals conceded",
                                 marker=dict(color="white", size=9, symbol="diamond")))
        fig.update_layout(barmode="relative")
        fig.update_yaxes(title="above 0: for · below 0: against")
        st.plotly_chart(layout(fig, 420), width="stretch")
        st.caption("xG from our own model on Understat's shot data. Big chances (0.3+ xG): "
                   f"{sx['big_chances_for']} created, {sx['big_chances_against']} allowed.")
    elif league == "LEBANON":
        st.caption("No shot data exists for the Lebanese league, so no xG.")
    else:
        st.info("xG per match appears here automatically once Understat is back online (the daily bot "
                "collects it). Shots and results are shown in the meantime.")

    inj = injuries()
    mine_inj = inj[(inj.league == league) & (inj.team == team)] if len(inj) else pd.DataFrame()
    st.markdown("##### Injuries and suspensions")
    if len(mine_inj):
        st.markdown(injury_list(mine_inj), unsafe_allow_html=True)
        st.caption(f"Updated {mine_inj.fetched_at.max():%d %b}.")
    elif len(inj) and league in set(inj.league):
        st.caption("Nobody reported out or doubtful.")
    else:
        st.caption("No injury news for this league yet.")

    sc = records_csv("scorers.csv")
    if league == "LEBANON":
        mine = lebanese_scorers()
        mine = mine[mine.team == team] if len(mine) else mine
    else:
        mine = sc[(sc.competition == league) & (sc.team == team)] if len(sc) else pd.DataFrame()
    if len(mine):
        st.markdown("##### Top scorers and creators")
        left, right = st.columns(2)
        g = mine.sort_values(["goals", "assists"], ascending=False).head(5)
        left.markdown("**Goals**  \n" + "  \n".join(f"{p.player} · {int(p.goals)}" +
                                                    (f" ({int(p.penalties)} pen)" if p.penalties else "")
                                                    for p in g.itertuples()))
        if mine.assists.notna().any() and mine.assists.sum() > 0:
            a_ = mine[mine.assists > 0].sort_values(["assists", "goals"], ascending=False).head(5)
            right.markdown("**Assists**  \n" + "  \n".join(f"{p.player} · {int(p.assists)}" for p in a_.itertuples()))
        share = g.goals.iloc[0] / max(1, int(row.GF))
        st.caption(f"{g.player.iloc[0]} has scored {share:.0%} of {team}'s league goals.")
    px = records_csv("player_xg.csv")
    px = px[(px.league == league) & (px.team == team)] if len(px) and league != "LEBANON" else pd.DataFrame()
    if len(px):
        st.markdown("##### Biggest threats (xG + xA)")
        th = px.assign(total=px.xg + px.xa).sort_values("total", ascending=False).head(5)
        st.dataframe(th[["player", "shots", "goals", "xg", "assists", "xa"]], hide_index=True, width="stretch",
                     column_config={"player": "Player", "shots": "Shots", "goals": "Goals", "assists": "Assists",
                                    "xg": st.column_config.NumberColumn("xG", format="%.1f"),
                                    "xa": st.column_config.NumberColumn("xA", format="%.1f")})

    st.markdown("##### Every match")
    show = m.assign(where=m.venue.map({"home": "home", "away": "away"}),
                    score=m.gf.astype(str) + "–" + m.ga.astype(str))
    cols = ["date", "where", "opponent", "result", "score"]
    if m.ht_gf.notna().any():
        show["half-time"] = show.ht_gf.astype("Int64").astype(str) + "–" + show.ht_ga.astype("Int64").astype(str)
        cols.append("half-time")
    if m.shots.notna().any():
        show["shots"] = show.shots.astype("Int64").astype(str) + "–" + show.shots_against.astype("Int64").astype(str)
        cols.append("shots")
    if x is not None:
        xs = x.set_index("date")
        show["xG"] = show.date.map(lambda d: f"{xs.xg_for.get(d, np.nan):.1f}–{xs.xg_against.get(d, np.nan):.1f}"
                                   if d in xs.index else "")
        cols.append("xG")
    st.dataframe(show[cols][::-1].rename(columns=str.capitalize), hide_index=True, width="stretch")

    if league != "LEBANON":
        u = upcoming()
        u = u[(u.home_team == team) | (u.away_team == team)].head(5)
        sims = season_sims()
        sm = sims[(sims.league == league) & (sims.team == team)]
        left, right = st.columns(2)
        with left:
            st.markdown("##### Next matches")
            if u.empty:
                st.caption("No forecasts saved yet for the next matches.")
            for q in u.itertuples():
                home = q.home_team == team
                win, draw, lose = (q.p_home, q.p_draw, q.p_away) if home else (q.p_away, q.p_draw, q.p_home)
                st.markdown(f"**{'vs' if home else 'at'} {q.away_team if home else q.home_team}** · "
                            f"{pd.Timestamp(q.date):%a %d %b}  \nwin {win:.0%} · draw {draw:.0%} · lose {lose:.0%}")
        with right:
            st.markdown("##### Season outlook")
            if sm.empty:
                st.caption("No simulation yet.")
            else:
                q = sm.iloc[0]
                st.markdown(f"Expected final points **{q.exp_points:.0f}** (average finish {q.exp_rank:.1f})  \n"
                            f"Title {q.p_title:.0%} · top four {q.p_top4:.0%} · relegation {q.p_relegation:.0%}")
                st.caption(f"From 10,000 simulated seasons, as of {pd.Timestamp(q.as_of):%d %b}.")


PLAYER_COMPS = {"EPL": "Premier League", "LALIGA": "La Liga", "SERIEA": "Serie A", "BUNDESLIGA": "Bundesliga",
                "LIGUE1": "Ligue 1", "UCL": "Champions League", "LEBANON": "Lebanese Premier League"}


def lebanese_scorers() -> pd.DataFrame:
    from fa.lebanon.data import load_events, load_results
    r = load_results()
    if r.empty:
        return pd.DataFrame()
    season = int(r.season.max())
    e = load_events(season)
    g = e[e.kind.isin(["goal", "penalty"]) & (e.player.fillna("") != "")]
    if g.empty:
        return pd.DataFrame()
    t = g.groupby(["player", "team"]).agg(goals=("kind", "size"),
                                          penalties=("kind", lambda k: int((k == "penalty").sum()))).reset_index()
    return t.assign(competition="LEBANON", season=season, assists=np.nan, played=np.nan)


def players_page() -> None:
    st.title("Players")
    sc = records_csv("scorers.csv")
    leb = lebanese_scorers()
    comps = [c for c in PLAYER_COMPS if (c == "LEBANON" and len(leb)) or (len(sc) and c in set(sc.competition))]
    if not comps:
        st.info("Top scorers appear here after the bot's next daily run.")
        return
    comp = st.segmented_control("Competition", comps, default=comps[0], format_func=lambda c: PLAYER_COMPS[c],
                                key="player_comp") or comps[0]
    d = leb if comp == "LEBANON" else sc[sc.competition == comp].copy()
    teams = ["All teams"] + sorted(d.team.dropna().unique())
    team = st.selectbox("Team", teams)
    if team != "All teams":
        d = d[d.team == team]
    d = d.assign(**{"goals + assists": d.goals + d.assists.fillna(0),
                    "non-penalty goals": d.goals - d.penalties.fillna(0)})
    has_assists = d.assists.notna().any()
    boards = [("Goals", "goals"), ("Assists", "assists"), ("Goals + assists", "goals + assists"),
              ("Non-penalty goals", "non-penalty goals")] if has_assists else [("Goals", "goals"),
                                                                              ("Non-penalty goals",
                                                                               "non-penalty goals")]
    tabs = st.tabs([b[0] for b in boards])
    for tab, (label, col) in zip(tabs, boards):
        with tab:
            top = d[d[col] > 0].sort_values([col, "goals"], ascending=False).head(25)
            if top.empty:
                st.caption("Nobody yet.")
                continue
            top = top.assign(rank=top[col].rank(ascending=False, method="min").astype(int))
            show_cols = ["rank", "player", "team", col] + [c for c in ("goals", "assists", "penalties", "played")
                                                           if c != col and c in top and top[c].notna().any()]
            per = top[col] / top.played if top.played.notna().any() else None
            if per is not None:
                top = top.assign(**{"per game": per})
                show_cols.append("per game")
            st.dataframe(top[show_cols].rename(columns=str.capitalize), hide_index=True, width="stretch",
                         height=35 * (len(top) + 1) + 3, column_config={
                             "Per game": st.column_config.NumberColumn(format="%.2f"),
                             col.capitalize(): st.column_config.ProgressColumn(
                                 label, format="%d", min_value=0, max_value=float(top[col].max()))})
    px = records_csv("player_xg.csv")
    px = px[px.league == comp] if len(px) else px
    if team != "All teams" and len(px):
        px = px[px.team == team]
    st.markdown("##### Chances taken and created (xG and xA)")
    if len(px):
        px = px.assign(**{"xG + xA": px.xg + px.xa, "goals − xG": px.goals - px.xg})
        sort = st.segmented_control("Rank by", ["xG + xA", "xg", "xa", "npxg", "goals − xG"], default="xG + xA",
                                    format_func=lambda c: {"xg": "xG", "xa": "xA", "npxg": "Non-penalty xG",
                                                           "goals − xG": "Finishing (goals − xG)"}.get(c, c),
                                    key="xg_sort") or "xG + xA"
        top = px.sort_values(sort, ascending=False).head(25)
        st.dataframe(top[["player", "team", "shots", "goals", "xg", "npxg", "key_passes", "assists", "xa",
                          "goals − xG"]], hide_index=True, width="stretch", height=35 * (len(top) + 1) + 3,
                     column_config={"player": "Player", "team": "Team", "shots": "Shots", "goals": "Goals",
                                    "xg": st.column_config.NumberColumn("xG", format="%.1f"),
                                    "npxg": st.column_config.NumberColumn("npxG", format="%.1f"),
                                    "key_passes": "Key passes", "assists": "Assists",
                                    "xa": st.column_config.NumberColumn("xA", format="%.1f"),
                                    "goals − xG": st.column_config.NumberColumn("Goals − xG", format="%+.1f")})
        pts = px.sort_values("xG + xA", ascending=False).head(30)
        fig = go.Figure(go.Scatter(x=pts.xg, y=pts.xa, mode="markers+text", text=pts.player.map(
            lambda n: n.split()[-1] if isinstance(n, str) else n), textposition="top center",
            textfont=dict(size=10), marker=dict(size=11, color=GOLD),
            customdata=pts[["player", "team"]].to_numpy(),
            hovertemplate="%{customdata[0]} (%{customdata[1]})<br>xG %{x:.1f} · xA %{y:.1f}<extra></extra>"))
        fig.update_xaxes(title="xG: chances he took")
        fig.update_yaxes(title="xA: chances he made")
        st.plotly_chart(layout(fig, 520), width="stretch")
        st.caption("From our own xG model on Understat's shot data. xA = the xG of the shots a player set up "
                   "(key passes), so it measures chance creation whether or not the shot went in. "
                   "Finishing above 0 = scoring more than the chances were worth.")
    elif comp == "LEBANON":
        st.caption("No shot data exists for the Lebanese league, so no xG or xA.")
    elif comp == "UCL":
        st.caption("xG and xA are available for the five leagues only (Understat doesn't cover the Champions League).")
    else:
        st.info("xG and xA per player appear here automatically once Understat is back online.")

    if comp == "LEBANON":
        st.caption("Goals from the scorers typed into the season file; matches without scorers aren't counted.")
    else:
        upd = sc[sc.competition == comp].updated.max()
        st.caption(f"Data: football-data.org, updated {upd}. Their list covers the top 100 scorers per competition, "
                   "so a player with many assists but few goals can be missing from the assists ranking. "
                   "Player ratings (like SofaScore's or FotMob's) are those sites' own formulas and aren't "
                   "available to reuse.")


INJURY_LEAGUES = {"EPL": "Premier League", "LALIGA": "La Liga", "SERIEA": "Serie A", "BUNDESLIGA": "Bundesliga",
                  "LIGUE1": "Ligue 1", "LEBANON": "Lebanese Premier League"}


@st.cache_data(ttl=3600)
def injuries() -> pd.DataFrame:
    df = records_csv("team_news.csv")
    if df.empty:
        return df
    df = df.assign(fetched_at=pd.to_datetime(df.fetched_at))
    return df[df.fetched_at >= df.fetched_at.max() - pd.Timedelta(days=3)]      # only the latest snapshot


def injury_list(rows: pd.DataFrame) -> str:
    """Out first, then doubtful; each with the reason as the club or league published it."""
    lines = []
    for kind, label, colour in (("out", "Out", ORANGE), ("doubt", "Doubtful", GOLD)):
        k = rows[rows.kind == kind].sort_values("minutes", ascending=False)
        for r in k.itertuples():
            said = isinstance(r.news, str) and "chance" in r.news
            chance = f" ({int(r.chance)}% chance of playing)" if kind == "doubt" and pd.notna(r.chance) and not said else ""
            news = f"<span style='color:{GREY}'> · {r.news}</span>" if isinstance(r.news, str) and r.news else ""
            lines.append(f"<div style='padding:.25rem 0'><b style='color:{colour}'>{label}</b> "
                         f"{r.player}{chance}{news}</div>")
    return "".join(lines)


def injuries_page() -> None:
    st.title("Injuries")
    inj = injuries()
    have = [l for l in INJURY_LEAGUES if len(inj) and l in set(inj.league)]
    if not have:
        st.info("Injury news appears here after the bot's next morning run.")
        return
    league = st.segmented_control("League", have, default=have[0], format_func=lambda l: INJURY_LEAGUES[l],
                                  key="inj_league") or have[0]
    d = inj[inj.league == league]
    counts = d.groupby("team").kind.value_counts().unstack(fill_value=0).reindex(columns=["out", "doubt"],
                                                                                    fill_value=0)
    counts = counts.sort_values(["out", "doubt"], ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=counts.index[::-1], x=counts.out[::-1], orientation="h", name="out", marker_color=ORANGE))
    fig.add_trace(go.Bar(y=counts.index[::-1], x=counts.doubt[::-1], orientation="h", name="doubtful",
                         marker_color=GOLD))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Players", dtick=1)
    st.markdown("##### Who's missing the most")
    st.plotly_chart(layout(fig, 30 * len(counts) + 120), width="stretch")
    st.markdown("##### Every club")
    cols = st.columns(2)
    for i, team in enumerate(counts.index):
        with cols[i % 2]:
            st.markdown(f"<div class='stat'><div class='v' style='color:{CHALK};font-size:1.5rem'>{team}</div>"
                        f"{injury_list(d[d.team == team])}</div>", unsafe_allow_html=True)
    src = "the official Fantasy Premier League feed" if league == "EPL" else "API-Football"
    st.caption(f"Injuries and suspensions from {src}, updated {d.fetched_at.max():%d %b %H:%M} UTC. "
               "Clubs not listed have nobody reported out or doubtful.")


@st.cache_data(ttl=3600)
def sims_history() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "records" / "season_sims.csv")
    s["as_of"] = pd.to_datetime(s.as_of)
    season = s.groupby("league").season.transform("max")
    s = s[s.season == season]
    return s.sort_values("created_at").drop_duplicates(["league", "as_of", "team"], keep="last")


def race_chart(h: pd.DataFrame, col: str, teams: list[str], height: int = 420) -> go.Figure:
    palette = [GOLD, BLUE, ORANGE, GREEN, "#C9A7FF", "#7FE0D6", "#F7D488", "#9FB7A8"]
    fig = go.Figure()
    for i, t in enumerate(teams):
        d = h[h.team == t].sort_values("as_of")
        fig.add_trace(go.Scatter(x=d.as_of, y=d[col] * 100, mode="lines+markers", name=t,
                                 line=dict(color=palette[i % len(palette)], width=3 if i == 0 else 2),
                                 hovertemplate=f"{t}: %{{y:.0f}}%<extra></extra>"))
    fig.update_yaxes(title="Chance (%)", range=[0, 100] if col != "p_relegation" else None, ticksuffix="%")
    return layout(fig, height)


def sims_page() -> None:
    st.title("Season simulations")
    s = season_sims()
    leagues = [l for l in LEAGUES if l in set(s.league)]
    pick = st.segmented_control("League", leagues, default=leagues[0], format_func=lambda l: LEAGUES[l]) or leagues[0]
    d = s[s.league == pick].sort_values("exp_points", ascending=False).copy()
    st.markdown(f"The rest of the season played out **10,000 times** with our match model, as of "
                f"{pd.Timestamp(d.as_of.iloc[0]):%d %b %Y}.")

    h = sims_history()
    h = h[h.league == pick]
    if h.as_of.nunique() > 1:
        st.markdown("##### The race so far")
        what = st.segmented_control("Show", ["p_title", "p_top4", "p_relegation"], default="p_title",
                                    format_func={"p_title": "Title", "p_top4": "Top four",
                                                 "p_relegation": "Relegation"}.get, key="race_what") or "p_title"
        latest = h[h.as_of == h.as_of.max()]
        peak = h.groupby("team")[what].max()
        contenders = [t for t in latest.sort_values(what, ascending=False).team if peak[t] >= 0.03][:8]
        st.plotly_chart(race_chart(h, what, contenders), width="stretch")
        st.caption("Each point is one weekly run of the simulations. Teams shown: those that reached 3% or more.")

    st.markdown("##### Where each team could finish")
    pos = records_csv("season_positions.csv")
    pos = pos[pos.league == pick] if len(pos) else pos
    if len(pos):
        grid = pos.pivot(index="team", columns="position", values="p").reindex(d.team)
        z = grid.to_numpy() * 100
        text = np.where(z >= 1, np.round(z).astype(int).astype(str), "")
        fig = go.Figure(go.Heatmap(z=z, x=[str(c) for c in grid.columns], y=grid.index, text=text,
                                   texttemplate="%{text}", textfont=dict(size=11),
                                   colorscale=[[0, PANEL], [0.25, "#2F5A44"], [0.6, BLUE], [1, GOLD]],
                                   zmin=0, zmax=max(60, float(np.nanmax(z))), showscale=False,
                                   hovertemplate="%{y}: %{z:.1f}% to finish %{x}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="Final position", side="top", type="category", tickmode="linear", dtick=1)
        st.plotly_chart(layout(fig, 34 * len(grid) + 110), width="stretch")
        st.caption("Percent of simulations in which each team finished in each position.")
    else:
        st.caption("The full position chart appears after the next weekly simulation run (Mondays).")

    st.markdown("##### Expected final table")
    for c in ("p_title", "p_top4", "p_relegation"):
        d[c] = d[c] * 100
    st.dataframe(d[["team", "played", "points", "exp_points", "p_title", "p_top4", "p_relegation"]],
                 hide_index=True, width="stretch", height=35 * (len(d) + 1) + 3, column_config={
                     "team": "Team", "played": "Played", "points": "Points now",
                     "exp_points": st.column_config.NumberColumn("Expected final points", format="%.1f"),
                     "p_title": st.column_config.ProgressColumn("Title", format="%.0f%%", min_value=0, max_value=100),
                     "p_top4": st.column_config.ProgressColumn("Top four", format="%.0f%%", min_value=0,
                                                               max_value=100),
                     "p_relegation": st.column_config.ProgressColumn("Relegation", format="%.0f%%", min_value=0,
                                                                     max_value=100)})


POWER_LEAGUES = {**{k: v for k, v in LEAGUES.items() if k != "UCL"}, "OTHER": "Outside the top five"}
HOME_ADV = 130            # rating points, the Champions League model's home advantage


def neutral_forecast(gap: float, outcome: pd.DataFrame) -> tuple[float, float, float]:
    g = outcome.gap.to_numpy()
    return tuple(float(np.interp(gap, g, outcome[c].to_numpy())) for c in ("p_win", "p_draw", "p_loss"))


def power_page() -> None:
    st.title("Power rankings")
    pr, ph, oc = records_csv("power_ratings.csv"), records_csv("power_history.csv"), records_csv("power_outcome.csv")
    if pr.empty:
        st.info("Power rankings appear here after the bot's next morning run.")
        return
    st.markdown("<p class='hero-copy'>Every club in the top five leagues on one scale. Results at home move "
                "clubs within their league; European results decide how strong the leagues are against each "
                "other.</p>", unsafe_allow_html=True)
    show = st.segmented_control("Clubs", ["ALL"] + [l for l in POWER_LEAGUES if l in set(pr.league)], default="ALL",
                                format_func=lambda l: "All" if l == "ALL" else POWER_LEAGUES[l], key="pw") or "ALL"
    t = pr if show == "ALL" else pr[pr.league == show]
    left, right = st.columns([3, 2])
    with left:
        top = t.head(25).assign(league=lambda x: x.league.map(POWER_LEAGUES))
        st.dataframe(top[["rank", "team", "league", "rating", "change_30d"]], hide_index=True, width="stretch",
                     height=35 * (len(top) + 1) + 3, column_config={
                         "rank": "Europe rank", "team": "Club", "league": "League",
                         "rating": st.column_config.NumberColumn("Rating", format="%.0f"),
                         "change_30d": st.column_config.NumberColumn("Last 30 days", format="%+.0f")})
    with right:
        st.markdown("##### League strength")
        lg = (pr[pr.league != "OTHER"].groupby("league").rating.mean().sort_values())
        fig = go.Figure(go.Bar(x=lg.values, y=[POWER_LEAGUES[l] for l in lg.index], orientation="h",
                               marker_color=GOLD, text=[f"{v:.0f}" for v in lg.values], textposition="inside",
                               hovertemplate="%{y}: average %{x:.0f}<extra></extra>"))
        fig.update_xaxes(range=[lg.min() - 80, lg.max() + 20], title="Average club rating")
        st.plotly_chart(layout(fig, 300), width="stretch")
        movers = pr.reindex(pr.change_30d.abs().sort_values(ascending=False).index).head(4)
        st.markdown("**Biggest moves this month**  \n" + "  \n".join(
            f"{r.team} {r.change_30d:+.0f}" for r in movers.itertuples()))

    st.markdown("##### Rating over time")
    default = list(pr.team.head(4))
    clubs = st.multiselect("Clubs", list(pr.sort_values("team").team), default=default, max_selections=6)
    if clubs and len(ph):
        h = ph[ph.team.isin(clubs)].assign(month=lambda x: pd.to_datetime(x.month)).rename(columns={"month": "as_of"})
        palette = [GOLD, BLUE, ORANGE, GREEN, "#C9A7FF", "#7FE0D6"]
        fig = go.Figure()
        for i, c in enumerate(clubs):
            d = h[h.team == c]
            fig.add_trace(go.Scatter(x=d.as_of, y=d.rating, mode="lines", name=c, line=dict(color=palette[i], width=2.5),
                                     hovertemplate=f"{c}: %{{y:.0f}}<extra></extra>"))
        fig.update_yaxes(title="Rating")
        st.plotly_chart(layout(fig, 420), width="stretch")

    st.markdown("##### Who would win?")
    names = list(pr.sort_values("rank").team)
    c = st.columns([2, 2, 2])
    a = c[0].selectbox("Club", names, index=0, key="cmp_a")
    b = c[1].selectbox("Against", names, index=1, key="cmp_b")
    venue = c[2].selectbox("Played at", ["Neutral ground", f"{a}'s stadium", f"{b}'s stadium"], key="cmp_v")
    if a == b:
        st.caption("Pick two different clubs.")
    elif len(oc):
        ra, rb = pr.set_index("team").rating[a], pr.set_index("team").rating[b]
        gap = ra - rb + (HOME_ADV if venue.startswith(a) else -HOME_ADV if venue.startswith(b) else 0)
        w, dr, l = neutral_forecast(gap, oc)
        st.markdown(
            f"<div class='board' style='padding:.2rem 0'><div class='fixture'>"
            f"<div class='team home'>{a}<span class='meta'>rating {ra:.0f}</span></div>"
            f"<div class='mid'><div class='bar'><div style='width:{w:.1%};background:{BLUE}'></div>"
            f"<div style='width:{dr:.1%};background:{GREY}'></div><div style='width:{l:.1%};background:{ORANGE}'></div>"
            f"</div><div class='nums'><span><b>{w:.0%}</b></span><span>draw <b>{dr:.0%}</b></span>"
            f"<span><b>{l:.0%}</b></span></div></div>"
            f"<div class='team'>{b}<span class='meta'>rating {rb:.0f}</span></div></div></div>",
            unsafe_allow_html=True)
        st.caption("From the same model as our Champions League forecasts, which is scored in public on the "
                   "Track record page.")


nav = st.navigation([st.Page(home, title="Home", icon=":material/home:", default=True),
                     st.Page(forecasts, title="Track record", icon=":material/query_stats:", url_path="forecasts"),
                     st.Page(xg_page, title="xG model", icon=":material/sports_soccer:", url_path="xg"),
                     st.Page(league_stats_page, title="League stats", icon=":material/leaderboard:", url_path="leagues"),
                     st.Page(teams_page, title="Teams", icon=":material/shield:", url_path="teams"),
                     st.Page(players_page, title="Players", icon=":material/person:", url_path="players"),
                     st.Page(injuries_page, title="Injuries", icon=":material/healing:", url_path="injuries"),
                     st.Page(power_page, title="Power rankings", icon=":material/military_tech:", url_path="power"),
                     st.Page(sims_page, title="Season simulations", icon=":material/casino:", url_path="simulations")])
with st.sidebar:
    st.markdown(f"[Telegram]({TELEGRAM}) · [GitHub]({GITHUB})")
    st.caption("Analysis, not betting advice.")
nav.run()
