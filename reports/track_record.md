# Track record · updated 2026-12-03

Every forecast here was saved *before* kickoff and scored afterwards. Only the latest pre-kickoff forecast per match counts; nothing is excluded after the fact.

Scored matches: **241** · forecasts waiting for results: 79

## Overall

| Model | Matches | Log loss ↓ | RPS ↓ | Result right | Exact score | Over 2.5 right | Both score right |
|---|---:|---:|---:|---:|---:|---:|---:|
| League model (Dixon–Coles + Elo) | 205 | 0.9635 | 0.2050 | 56% | 10% | 55% | 58% |
| Champions League model (cross-league Elo) | 36 | 0.8648 | 0.1905 | 61% | — | — | — |

For reference: guessing 1/3 each gives log loss 1.0986. Over a full season our test-season log loss was ~0.99 and the market's ~0.98. With few matches, expect big swings: one weekend says almost nothing.

## Model vs market (matches with odds)

| | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| Model | 141 | 0.9475 | 57% |
| Market | 141 | 0.9349 | 56% |

Model minus market: +0.0125 (95% interval [-0.0077, +0.0310]).

## By competition

| Competition | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| BUNDESLIGA | 36 | 0.9801 | 58% |
| EPL | 40 | 1.0555 | 48% |
| LALIGA | 40 | 0.9929 | 55% |
| LIGUE1 | 39 | 0.9599 | 56% |
| SERIEA | 50 | 0.8572 | 62% |
| UCL | 36 | 0.8648 | 61% |

## By week

| Week of | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| 2026-10-26 | 56 | 0.9028 | 61% |
| 2026-11-02 | 71 | 0.8941 | 59% |
| 2026-11-16 | 45 | 0.9862 | 56% |
| 2026-11-23 | 66 | 1.0260 | 52% |
| 2026-11-30 | 3 | 0.8390 | 67% |

## Calibration (all outcomes)

When the model says X%, does it happen about X% of the time?

| Predicted | Happened | Outcomes |
|---:|---:|---:|
| 15% | 10% | 115 |
| 27% | 27% | 392 |
| 49% | 50% | 158 |
| 68% | 79% | 56 |
| 85% | 50% | 2 |

## Biggest surprises

| Date | Match | Model H / D / A | Result |
|---|---|---|---|
| 2026-11-28 | Real Madrid vs Alaves | 75% / 17% / 8% | 1-2 |
| 2026-11-20 | Bayern Munich vs FC Koln | 87% / 10% / 3% | 1-1 |
| 2026-11-22 | Marseille vs Le Mans | 70% / 18% / 12% | 2-3 |
| 2026-10-30 | Villarreal vs Espanol | 64% / 22% / 14% | 0-1 |
| 2026-11-28 | Hamburg vs Bayern Munich | 9% / 15% / 76% | 0-0 |
