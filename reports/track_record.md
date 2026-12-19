# Track record · updated 2026-12-19

Every forecast here was saved *before* kickoff and scored afterwards. Only the latest pre-kickoff forecast per match counts; nothing is excluded after the fact.

Scored matches: **370** · forecasts waiting for results: 44

## Overall

| Model | Matches | Log loss ↓ | RPS ↓ | Result right | Exact score | Over 2.5 right | Both score right |
|---|---:|---:|---:|---:|---:|---:|---:|
| League model (Dixon–Coles + Elo) | 316 | 0.9888 | 0.2076 | 53% | 10% | 58% | 57% |
| Champions League model (cross-league Elo) | 54 | 1.0053 | 0.2086 | 54% | — | — | — |

For reference: guessing 1/3 each gives log loss 1.0986. Over a full season our test-season log loss was ~0.99 and the market's ~0.98. With few matches, expect big swings: one weekend says almost nothing.

## Model vs market (matches with odds)

| | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| Model | 240 | 0.9908 | 52% |
| Market | 240 | 0.9856 | 50% |

Model minus market: +0.0051 (95% interval [-0.0119, +0.0210]).

## By competition

| Competition | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| BUNDESLIGA | 55 | 0.9748 | 55% |
| EPL | 70 | 1.0428 | 47% |
| LALIGA | 62 | 0.9706 | 53% |
| LIGUE1 | 57 | 0.9983 | 54% |
| SERIEA | 72 | 0.9551 | 54% |
| UCL | 54 | 1.0053 | 54% |

## By week

| Week of | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| 2026-10-26 | 56 | 0.9028 | 61% |
| 2026-11-02 | 71 | 0.8941 | 59% |
| 2026-11-16 | 45 | 0.9862 | 56% |
| 2026-11-23 | 66 | 1.0260 | 52% |
| 2026-11-30 | 60 | 1.0284 | 47% |
| 2026-12-07 | 65 | 1.1164 | 42% |
| 2026-12-14 | 7 | 0.9056 | 71% |

## Calibration (all outcomes)

When the model says X%, does it happen about X% of the time?

| Predicted | Happened | Outcomes |
|---:|---:|---:|
| 15% | 15% | 190 |
| 27% | 28% | 588 |
| 49% | 48% | 237 |
| 68% | 70% | 90 |
| 86% | 60% | 5 |

## Biggest surprises

| Date | Match | Model H / D / A | Result |
|---|---|---|---|
| 2026-12-08 | Bayern Munich vs Slavia Praha | 88% / 9% / 3% | 3-5 |
| 2026-11-28 | Real Madrid vs Alaves | 75% / 17% / 8% | 1-2 |
| 2026-11-20 | Bayern Munich vs FC Koln | 87% / 10% / 3% | 1-1 |
| 2026-12-05 | Lens vs Le Havre | 72% / 18% / 10% | 0-1 |
| 2026-12-05 | Napoli vs Lecce | 69% / 20% / 11% | 0-1 |
