# Track record · updated 2026-12-30

Every forecast here was saved *before* kickoff and scored afterwards. Only the latest pre-kickoff forecast per match counts; nothing is excluded after the fact.

Scored matches: **419** · forecasts waiting for results: 64

## Overall

| Model | Matches | Log loss ↓ | RPS ↓ | Result right | Exact score | Over 2.5 right | Both score right |
|---|---:|---:|---:|---:|---:|---:|---:|
| League model (Dixon–Coles + Elo) | 365 | 0.9828 | 0.2056 | 53% | 10% | 58% | 58% |
| Champions League model (cross-league Elo) | 54 | 1.0053 | 0.2086 | 54% | — | — | — |

For reference: guessing 1/3 each gives log loss 1.0986. Over a full season our test-season log loss was ~0.99 and the market's ~0.98. With few matches, expect big swings: one weekend says almost nothing.

## Model vs market (matches with odds)

| | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| Model | 286 | 0.9803 | 53% |
| Market | 286 | 0.9729 | 52% |

Model minus market: +0.0077 (95% interval [-0.0076, +0.0227]).

## By competition

| Competition | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| BUNDESLIGA | 63 | 0.9695 | 56% |
| EPL | 93 | 1.0333 | 47% |
| LALIGA | 72 | 0.9333 | 58% |
| LIGUE1 | 57 | 0.9983 | 54% |
| SERIEA | 80 | 0.9681 | 54% |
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
| 2026-12-14 | 41 | 0.8840 | 68% |
| 2026-12-21 | 12 | 1.0562 | 50% |
| 2026-12-28 | 3 | 1.2289 | 0% |

## Calibration (all outcomes)

When the model says X%, does it happen about X% of the time?

| Predicted | Happened | Outcomes |
|---:|---:|---:|
| 15% | 15% | 205 |
| 27% | 27% | 679 |
| 49% | 49% | 268 |
| 68% | 71% | 99 |
| 85% | 67% | 6 |

## Biggest surprises

| Date | Match | Model H / D / A | Result |
|---|---|---|---|
| 2026-12-08 | Bayern Munich vs Slavia Praha | 88% / 9% / 3% | 3-5 |
| 2026-11-28 | Real Madrid vs Alaves | 75% / 17% / 8% | 1-2 |
| 2026-11-20 | Bayern Munich vs FC Koln | 87% / 10% / 3% | 1-1 |
| 2026-12-05 | Lens vs Le Havre | 72% / 18% / 10% | 0-1 |
| 2026-12-05 | Napoli vs Lecce | 69% / 20% / 11% | 0-1 |
