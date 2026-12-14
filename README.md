# Football Match Analysis & Prediction

Pre-match predictions and post-match analysis for Europe's top 5 leagues, with honest,
reproducible evaluation.

**Status:** live — daily forecasts, scoring and Telegram posts run automatically on GitHub Actions.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src

python -m fa.data.load_results          # ~22k matches + odds -> data/football.duckdb
python -m fa.run_baselines              # week 1: tune Elo, evaluate baselines
python -m fa.run_week2                  # week 2: Dixon–Coles goals model (~30 s)
python -m fa.run_shots                  # week 2b: does shot data help? (~1 min)
python -m fa.run_form                   # week 2c: does form / this-season data help? (~1 min)
python -m fa.data.load_european         # Champions League history (once)
python -m fa.run_cl                     # week 2d: comparing clubs across leagues
python -m pytest -q                     # unit tests
```

## Weekly predictions

```bash
python -m fa.data.load_results          # pull the latest results first
python -m fa.predict                    # upcoming matches in the next 8 days
python -m fa.score                      # score past forecasts: the live track record
```

## Automation (GitHub Actions)

`.github/workflows/daily.yml` runs `python -m fa.daily --post` every day at 06:23 UTC on
GitHub's servers: download results, refresh forecasts, score finished matches, and post
to Telegram by day (every day: full-time reviews of the matches just played and xG
reports of the two most interesting Premier League matches; Monday: scorecard,
who-deserved-it, season tables, expected points; Tuesday: midweek forecasts; Friday: weekend
forecasts). It then commits `records/` and the reports, so
every forecast gets a public, timestamped commit before kickoff.

Setup, once, in the repo on github.com → **Settings → Secrets and variables → Actions**:

| Kind | Name | Value |
|---|---|---|
| Secret | `FOOTBALL_DATA_API_KEY` | your football-data.org key |
| Secret | `TELEGRAM_BOT_TOKEN` | your bot token from @BotFather |
| Secret | `GEMINI_API_KEY` | free key from Google AI Studio (optional: written analysis) |
| Variable | `TELEGRAM_CHAT_EN` | `@your_english_channel` |
| Variable | `TELEGRAM_CHAT_AR` | `@your_arabic_channel` (optional) |

Test with **Actions → Daily pipeline → Run workflow** (untick "Post" for a dry run).

**Reliable timing.** GitHub's own schedule (`on: schedule`) often starts runs hours late
or skips them on free accounts, which broke the 15-minute half-time checks. So a free
external timer, [cron-job.org](https://cron-job.org), starts both workflows through
GitHub's API, and GitHub's schedule stays only as a backup. The daily run is safe to
start twice: `--once-per-day` records finished days in `records/daily_done.csv`.

| cron-job.org job | Schedule (UTC) | POST to |
|---|---|---|
| Daily | 06:23 every day | `https://api.github.com/repos/<you>/football-analytics/actions/workflows/daily.yml/dispatches` |
| Half-time | every 15 min, 11:00–22:59 | `…/actions/workflows/live.yml/dispatches` |

Each with headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json`
and body `{"ref":"main"}`. The token is a fine-grained GitHub token for this repository
only, with the single permission **Actions: Read and write**.
Run the same thing locally with `python -m fa.daily` (dry run) or `--post`.

A second workflow, `.github/workflows/live.yml`, runs `python -m fa.live --send` every 15
minutes from 11:00 to 22:59 UTC (it exits in seconds on days with no forecast match): when
a forecast match reaches half-time, it posts the score and updated win chances, once.

What must survive between runs lives in `records/` (forecasts, season simulations, the
team-name map, the posted log). Local runs merge with it, so nothing is lost; run
`git pull` before working locally, since the workflow commits every day.

### Track record rules (fixed before any result was seen)

- For each match, only the **latest forecast made before kickoff** counts; kickoff times
  are stored in UTC with every forecast.
- The first forecasts (saved before kickoff times were stored) count only if made at
  least 2 hours before the match day began.
- Every eligible forecast is scored; nothing is removed afterwards. Backtests can't leak
  in: a forecast saved after kickoff is never eligible.

### Season simulations

```bash
python -m fa.season_sim                 # title / top-4 / relegation chances, saved weekly
python -m fa.season_sim --backtest      # check the simulator against past seasons
```

Remaining fixtures are the home/away pairs not yet played (every top-5 league is a double
round-robin). Each simulation draws a result from the production model, then a
consistent scoreline, so goal difference can break ties. Backtest from 1 Jan and 1 Mar
of 2024-25 and 2025-26: Brier 0.013 (title), 0.047 (top 4), 0.051 (relegation) against
0.049 / 0.165 / 0.132 without the model; final points within ~4 on average. Teams given
~28% relegation chances went down 17% of the time (29 teams), a hint of pessimism
about struggling sides worth rechecking. See `reports/season_sim_backtest.md`.

### Cards and Telegram

```bash
python -m fa.cards --handle @your_channel     # PNG cards in English and Arabic -> reports/cards/<date>/
python -m fa.telegram                         # dry run: what would be posted
python -m fa.telegram --send                  # post to Telegram
```

Cards are drawn in English for now (`CARD_LANGUAGES` in `src/fa/config.py`; Arabic is
built in and switched back on with `("en", "ar")`).
Cards: one per big match (the 10 biggest of the period) (probabilities, predicted score, goal markets, expected goals),
one per competition with every upcoming match, a weekly scorecard that includes the
misses, a season-simulation table per league (with the biggest movers since last week),
a post-match "who deserved it?" card per league built from shots on target, and a
**full-time review** per big match: the result next to the forecast saved before kickoff
(right or wrong), the result the chances deserved, and how the matchday moved the team's
title / top-4 / relegation chances (season simulated from just before and just after it).
Each match is reviewed once, as soon as its shot data is published (usually the next day). Premier League
reviews also list scorers, assists and yellow / red cards (Fantasy Premier League API, no
minutes; shown only when its score agrees with ours). Other leagues have no free source
for these: football-data.org keeps them for its paid plan. Arabic cards are laid out right to left; club names come from
`src/fa/data/team_names_ar.csv` (clubs missing there are shown in English and listed).
Premier League match cards also show **team news** (who is out or doubtful), from the
official Fantasy Premier League API (`python -m fa.data.team_news`, free, no key; saved to
`records/team_news.csv` and ignored once older than 2 days). The API-Football free plan
was checked first (`python -m fa.data.injuries_probe`): it has no current-season injuries.
Fonts: Noto Sans and Noto Sans Arabic (SIL Open Font License, see `assets/fonts/OFL.txt`).

Telegram setup: create a bot with @BotFather, add it as an admin of your channel, and
put `TELEGRAM_BOT_TOKEN=...` and `TELEGRAM_CHAT=@your_channel` (or `TELEGRAM_CHAT_EN` /
`TELEGRAM_CHAT_AR` for one channel per language) in `.env`. Posted cards are logged in
`records/posted.csv`, so nothing is posted twice.

`reports/track_record.md` shows log loss, accuracy, exact scores, over 2.5 / both teams
to score, model vs market, and breakdowns by competition and week.

Writes `reports/predictions/<date>.md` and appends every forecast, with a timestamp, to
the `forecasts` table, so forecasts can be scored once the matches are played.
Fixtures come from the football-data.org API (free key, see below), which lists the
whole season ahead plus the Champions League; market odds are merged in from
football-data.co.uk's `fixtures.csv` when it already lists the match. Without a key,
`fixtures.csv` alone is used (it only covers the next weekend, updated a few days before).

**API key (free):** register at football-data.org, then create `.env` in the project root:

```
FOOTBALL_DATA_API_KEY=your-key-here
```

`.env` is git-ignored: never commit a key.

**Team names** differ between sources ("Manchester City FC" vs "Man City"). For each
league the ~20 names are matched as a one-to-one assignment on name similarity, so
look-alikes can't collide; Champions League clubs are then matched by API team id.
The result is cached in `data/team_map.csv`; fix any mistake in
`src/fa/data/team_aliases.csv` and rerun with `--refresh-teams`.
Use `--as-of 2026-05-14 --fixtures file.csv` to backtest on a past date.

If football-data.co.uk is unreachable, use `--source github-mirror` (results + shots, no
odds) or `--source openfootball` (results only). Without odds, the bookmaker baseline is skipped. Downloads are cached in `data/raw/`.

## Data

| Source | What | Notes |
|---|---|---|
| [football-data.co.uk](https://www.football-data.co.uk) | Results + market odds, 2014-15 → now | Default. Check their terms before any commercial use. |
| [GitHub mirror](https://github.com/datasets/football-datasets) | Results + shots | Fallback copy of football-data.co.uk, no odds. |
| [football-data.org](https://www.football-data.org) API | This season's scores + half-time, within hours | Top-up only: fills in matches football-data.co.uk hasn't published yet (no shots or odds), so results are scored the morning after. Skip with `--no-api`. |
| [openfootball](https://github.com/openfootball/football.json) | Results only | Fallback. 2024-25 La Liga and Serie A each miss ~10 matches. |

Table `matches`: one row per match (`league, season, date, home_team, away_team,
home_goals, away_goals, result, odds_*`). Table `predictions`: every model's
H/D/A probabilities for scored seasons.

## Evaluation protocol

- **Time-based split, never shuffled:** train 2014-15 → 2023-24, tune on 2024-25,
  test once on 2025-26. Using the future to predict the past is the #1 football-model bug.
- **Elo predictions use only pre-match ratings** (enforced by `test_elo_has_no_lookahead`).
- **Metrics:** log loss, Ranked Probability Score (the football standard), Brier,
  accuracy, and calibration plots. Accuracy alone is misleading.
- **Significance:** paired bootstrap intervals on score differences.

## Baselines (week 1)

| Model | What it knows |
|---|---|
| Uniform | Nothing (1/3 each) |
| League base rates | Home advantage and draw rate per league |
| Elo | Team strength, updated after every match |
| Bookmakers | The market (margin removed) — the hardest bar |

Full results: [`reports/week1_baselines.md`](reports/week1_baselines.md).

## Goals model (week 2)

Dixon–Coles: each team gets attack and defence strengths; expected goals for both
sides give a full scoreline distribution (and so H/D/A). Recent matches are weighted
more (tuned half-life), teams with little data are shrunk toward average, promoted
teams start as weak, and the model is refit weekly so it never sees the future.

Main finding: Dixon–Coles and Elo are statistically tied on the test season; a blend
of the two is slightly better than either. Both only use results and goals, so closing
the gap to the market needs new information (shots, xG, lineups), not a new formula.

Full results: [`reports/week2_goals_model.md`](reports/week2_goals_model.md).

## Shots experiment (week 2b)

Same goals model, but team strengths are learned from a mix of real goals and
shot-based expected goals (≈ 0.35 × shots on target, fitted per league). Shots are a
less noisy signal than goals, so this is "new information" rather than a new formula.

Result: shots improve the goals model and the Elo blend on both validation and test
seasons, and the tuned half-life halves (365 → 180 days): with a cleaner signal the
model can track current form. The gains are consistent but, on one season of ~1,750
matches, not yet statistically conclusive.

Full results: [`reports/week2b_shots.md`](reports/week2b_shots.md).

## Form experiment (week 2c)

Hypothesis: predictions should lean on this season's results and recent form. Tested by
adding last-5 form (points, goal difference, shots-on-target difference), season-so-far
points and goal difference, and rest days to a stacked logistic regression over the
Elo and Dixon–Coles signals.

Result: season-so-far data adds nothing (Elo and the time-decayed goals model already
contain it), last-5 form helps by a statistically insignificant ~0.001, rest days nothing.
Notably, once everything else is known, shots-based form carries positive weight but
points-based form carries *negative* weight: teams winning without creating chances tend
to regress. The production model stays unchanged.

Full results: [`reports/week2c_form.md`](reports/week2c_form.md).

## Champions League: comparing leagues (week 2d)

All clubs share one rating pool. Domestic matches move points only within a league, so
only European matches can change a league's average: Champions League results set the
relative strength of the leagues. Clubs outside the top 5 learn only from Europe.

Data: openfootball Champions League results 2014-15..2019-20 and 2024-25 (932 matches),
plus this season's from the football-data.org API. The source spells some clubs
differently across seasons ("SL Benfica" / "Sport Lisboa e Benfica"); spellings are
merged within a country when one name's distinctive words contain the other's.

Result vs the same model with all leagues held equal: better on validation (0.940 vs
0.944) and clearly better on matches between two different top-5 leagues, tied overall
on the 2024-25 test season. Never worse, not statistically proven (~190 matches a season).
The Premier League comes out strongest and Ligue 1 weakest, by modest margins.

![League strength](reports/league_strength.png)

Full results: [`reports/week2d_champions_league.md`](reports/week2d_champions_league.md).

## Learning from results

```bash
python -m fa.learn                      # weekly self-check (~15 s); runs every Monday
```

Team strengths update every day from the latest results. On top of that, the model
learns from its own mistakes: every Monday it replays the last year of league matches as
it would have forecast them (only earlier data each week), searches three settings (the
mix of goals model and ratings model, how confident forecasts are, how likely draws are)
on the older weeks, and adopts new settings only if they also beat the current ones on
the most recent 8 weeks, which the search never saw. Settings in use:
`records/learned.json`; every decision: `records/learning_log.csv` and
[`reports/learning.md`](reports/learning.md). In the first run (on 2024-25 data) the
search found settings that fit the older weeks better but did worse on the recent ones,
so nothing changed: the check is there to stop chasing noise.

## Written analysis (Gemini, checked)

```bash
python -m fa.writer                     # paragraphs for the newest cards folder (needs GEMINI_API_KEY)
```

Each match card and review card gets a paragraph posted after the album: form, chances
created and conceded, finishing against chances, home/away record and our forecast
before the match; chances, the deserved result, the match against season averages,
scorers and cards (Premier League) and the season-outlook change after it.

The model only writes; `src/fa/facts.py` computes every number and hands it over
already formatted. `src/fa/writer.py` then checks each paragraph before it can be
posted, and sends rejected ones back with the problems listed (3 tries, then no
paragraph):

- every number must be in the fact sheet, by kind: a percentage must match a percentage
  and a decimal a decimal (so "55%" can't pass because a team scored 55 goals);
- every name (capitalised word mid-sentence) must be in the fact sheet;
- no claims our data can't support: tactics, flanks, possession, corners, minutes,
  betting language;
- one paragraph of 50 to 140 words.

Known gap: a made-up whole number can still pass if the same value appears elsewhere in
the facts ("won 7 of the last 8" when a team is 7th). The model picks the newest stable
Gemini Flash model available to the key (`GEMINI_MODEL` overrides). On the free tier,
Google may use prompts to improve its products; ours contain only public football data.

## Half-time win chances

```bash
python -m fa.run_halftime               # backtest (~1 min)
python -m fa.live                       # dry run: any forecast match at half-time right now?
```

The pre-match forecast becomes two Poisson scoring rates that reproduce its win
probabilities; the second half is then simulated from the half-time score. Two settings,
tuned on 2024-25: 60% of a match's goals come after the break, and the trailing side
scores 20% more (the leader 20% less). On the 2025-26 test season (1,752 matches):

| Forecast | Log loss |
|---|---:|
| Pre-match only | 0.992 |
| Half-time score only (historical frequencies) | 0.847 |
| **Pre-match forecast + half-time score** | **0.813** |

A separate pace for games with a leader, and rates from the goals model's xG instead of
the blended forecast, both fit 2024-25 slightly better and 2025-26 worse, so they were
dropped. Known bias: half-time leaders win a bit more often than predicted (home leaders
80% vs 74%). Full results: [`reports/halftime_model.md`](reports/halftime_model.md).
Half-time scores come from the same football-data.co.uk files (`ht_home_goals`,
`ht_away_goals`).

## Event data: xG model + match reports

Every pass, shot and carry with pitch coordinates, from [StatsBomb open data](https://github.com/statsbomb/open-data).

```bash
pip install mplsoccer pyarrow
python -m fa.events.statsbomb shots          # ~32,000 shots from 6 competitions (cached in data/statsbomb/)
python -m fa.models.xg                       # train + compare + test once -> reports/xg_model.md
python -m fa.events.report 3869685 --competition 43 --season 106   # World Cup 2022 final
python -m fa.events.report --list 43 106     # match ids of a competition season
```

**xG model.** The probability that a shot becomes a goal, from distance, angle (splines),
body part, technique, assist type (cross, through ball, cut-back), one-on-one, under pressure
and phase of play. Trained on 2015/16 Premier League + Serie A, models compared on 2015/16
Ligue 1 + Bundesliga, the chosen one tested once on the 2022 World Cup + Euro 2024:

| Model | Test log loss | Test AUC |
|---|---:|---:|
| Distance + angle only | 0.2737 | 0.739 |
| All features, logistic ✓ | 0.2561 | 0.786 |
| All features, gradient boosting | 0.2554 | 0.784 |
| StatsBomb xG (benchmark; also sees keeper and defenders) | 0.2468 | 0.804 |

Per team per match it correlates 0.95 with StatsBomb's xG. **Known bias:** +9% above actual
goals on the test tournaments (shots went in less often in 2022–24 than in 2015/16); not
refitted after seeing the test, so the number stays honest. Penalties get a fixed 0.79.
Full write-up with calibration: [`reports/xg_model.md`](reports/xg_model.md).

**Match report.** Four 1080×1350 slides in `reports/match_reports/<match_id>/`: summary
(goals, our xG vs StatsBomb's, shots, big chances), shot map, xG race, and pass networks
(average positions up to each team's first substitution). Shoot-outs are left out of the charts.

### Current matches: Understat shots + our model

StatsBomb's free data is historical, so this season's shots come from
[Understat](https://understat.com) (top five leagues, published shortly after full time).
Understat records fewer details per shot, so a second model uses only what both sources
share: position, body part, situation and the action before the shot
([`fa/models/xg_lite.py`](src/fa/models/xg_lite.py)). Same protocol, same test:

| Model (2022 World Cup + Euro 2024 test) | Log loss | AUC |
|---|---:|---:|
| Full model (every StatsBomb detail) | 0.2561 | 0.786 |
| Shared-feature model ✓ used on current matches | 0.2596 | 0.778 |
| StatsBomb xG | 0.2468 | 0.804 |

The production version is refitted on all ~32,000 StatsBomb shots (committed as
`assets/xg_training_shots.csv.gz`, so the bot fits it in seconds). Its honest test is this
season, which it never saw:

```bash
python -m fa.events.understat check PL       # our xG vs goals vs Understat's xG -> reports/xg_live_check.md
python -m fa.events.understat list PL        # recent results with Understat match ids
python -m fa.events.understat report <id>    # summary, shot map, xG race for one match
python -m fa.events.understat xpts PL        # expected-points table
```

Every day the bot posts the two most interesting Premier League matches of the last 36
hours (most chances, or the result furthest from the chances); on Mondays, an
expected-points table: every match replayed from its shots to get the points each team's
chances deserved. Both are optional steps: if Understat changes its site, the rest of the
day still runs. Understat has no official API; the bot reads the JSON their pages load,
one request at a time, caches finished matches, and credits Understat on every slide.

**Licence:** anything published from this data must credit StatsBomb and show their logo
(StatsBomb media pack). The slides carry the credit line; add the logo before posting.

## Dashboard

`streamlit_app.py` is the whole project as one interactive site: forecasts and their public
track record (running log loss against the betting market, calibration), league stats for the
top five leagues and Lebanon (attack, defence, shooting, comebacks), team pages (when each team
scores and concedes, best and worst games, xG for and against, top scorers), player
leaderboards (goals, assists, and xG and xA from our model; `python -m fa.data.scorers`, daily),
a "This week" home page (matches to watch, last week's upsets, players in form), match previews
(forecast, form, injuries, head to head; `python -m fa.previews`, daily), club crests
(`python -m fa.data.crests`, weekly), power
rankings across Europe (`python -m fa.power`, daily: one rating scale, rating histories, who
would win any match), the xG model (move a
shot around the pitch and see its value, plus the honest test results)
and season simulations (the title, top-four and relegation races week by week, and every team's
chance of each finishing position). Per-match xG and goal minutes for the top five leagues come from
`python -m fa.events.xg_export` (daily, optional: Understat shots rated by our model). Every page has its own shareable address (e.g. `/teams?league=EPL&team=Arsenal`,
`/preview?match=<id>`). It reads only files in this repository, so the hosted copy updates
itself whenever the daily bot commits.

```bash
streamlit run streamlit_app.py        # locally, at http://localhost:8501
```

Hosted free on Streamlit Community Cloud: share.streamlit.io → New app → this repository,
branch `main`, file `streamlit_app.py`.

## Lebanese Premier League in numbers

No forecasts here: tables and analysis from results, half-time scores, goals and cards.

```bash
python -m fa.lebanon.data probe             # league id, seasons, what your API-Football plan allows
python -m fa.lebanon.data import 2025       # a whole season (~10 of the 100 free daily requests)
python -m fa.lebanon.data template 2026    # season file to type results into: records/lebanon/season_2026.txt
python -m fa.lebanon.data load 2026        # load it (all lines checked first; safe to repeat)
python -m fa.lebanon.stats 2025             # every table in the terminal
python -m fa.lebanon.cards 2025             # slides -> reports/lebanon/2025/
```

The data lives in `records/lebanon/results.csv` and `events.csv`, committed like the
other records. API-Football's free plan covers past seasons; the current one needs a paid
plan or results typed in with `add` (left of `|` = home scorers; `p` = penalty, `og` = own
goal, listed under the team it counted for). Imported goals are checked against each
score; sources differ on which side an own goal is listed under, so those are swapped
when that makes a match add up.

Slides: the table with last-five form; attack vs defence (goals scored and conceded per
game); clean sheets and blanks; top scorers with their share of their team's goals; when
the goals come (15-minute spells, scored and conceded); after half-time (points won from
behind, points thrown away from leads); home vs away points per game.

## Layout

```
src/fa/
  config.py              leagues, seasons, split
  data/load_results.py   download + validate + load into DuckDB
  models/baselines.py    uniform, base rates, bookmaker
  models/elo.py          Elo ratings + rating-gap -> H/D/A model
  models/poisson.py      Dixon–Coles goals model + weekly walk-forward
  eval/metrics.py        log loss, RPS, Brier, bootstrap, calibration
  run_baselines.py       week 1 experiment
  run_week2.py           week 2 experiment
  run_shots.py           week 2b experiment
  run_form.py            week 2c experiment
  run_cl.py              week 2d experiment
  run_halftime.py        half-time model backtest
  live.py                half-time updates (scheduled every 15 min)
  learn.py               weekly learning from results
  facts.py               fact sheets for the written analysis
  writer.py              Gemini paragraphs + fact checker
  models/live.py         in-match win probabilities
  data/load_european.py  Champions League history
  models/cross_elo.py    one rating pool across leagues
  models/cl_predict.py   Champions League predictions
  features/form.py       form features (no look-ahead)
  predict.py             predictions for upcoming fixtures
  score.py               live track record
  daily.py               the whole pipeline for scheduled runs
  records.py             forecasts and simulations mirrored in records/*.csv
  cards.py               PNG cards, English + Arabic
  cards_season.py        season-table and who-deserved-it cards
  cards_review.py        full-time review cards
  season_sim.py          season simulations + backtest
  telegram.py            posts cards to Telegram
  data/fixtures_api.py   football-data.org client
  data/team_names.py     cross-source team-name matching
  data/team_news.py      Premier League injuries and suspensions (Fantasy PL API)
  data/match_events.py   Premier League scorers, assists and cards (Fantasy PL API)
  events/statsbomb.py    StatsBomb open data: events, shots dataset
  models/xg.py           expected-goals model
  events/report.py       post-match slides: summary, shot map, xG race, pass networks
  models/xg_lite.py      xG from the details StatsBomb and Understat share
  events/understat.py    this season's shots (Understat), xG check, expected points
  events/xg_posts.py     daily xG reports + Monday expected-points table for Telegram
  lebanon/data.py        Lebanese league results, goals, cards (API-Football or typed in)
  lebanon/stats.py       tables, attack/defence, halves, streaks, scorers, goal timing
  lebanon/cards.py       Lebanese league slides
tests/                   unit tests (incl. no-look-ahead checks)
```

## Roadmap

1. ✅ Data + baselines
2. ✅ Goals model (Dixon–Coles) + Elo blend, shots-informed ratings, form experiment
3. ✅ Post-match analysis from StatsBomb event data (own xG model, xG race, shot maps, pass networks)
4. ✅ LLM-written previews and reviews, grounded in computed numbers, checked for invented stats
5. ✅ Publish predictions before kickoff; score them after (public track record)
6. Write-up

*This project is for analysis and learning, not betting advice.*
