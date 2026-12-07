# Track record · updated 2026-12-07

Every forecast here was saved *before* kickoff and scored afterwards. Only the latest pre-kickoff forecast per match counts; nothing is excluded after the fact.

Scored matches: **253** · forecasts waiting for results: 115

## Overall

| Model | Matches | Log loss ↓ | RPS ↓ | Result right | Exact score | Over 2.5 right | Both score right |
|---|---:|---:|---:|---:|---:|---:|---:|
| League model (Dixon–Coles + Elo) | 217 | 0.9559 | 0.2008 | 57% | 12% | 55% | 57% |
| Champions League model (cross-league Elo) | 36 | 0.8648 | 0.1905 | 61% | — | — | — |

For reference: guessing 1/3 each gives log loss 1.0986. Over a full season our test-season log loss was ~0.99 and the market's ~0.98. With few matches, expect big swings: one weekend says almost nothing.

## Model vs market (matches with odds)

| | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| Model | 152 | 0.9392 | 57% |
| Market | 152 | 0.9277 | 57% |

Model minus market: +0.0113 (95% interval [-0.0060, +0.0289]).

## By competition

| Competition | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| BUNDESLIGA | 36 | 0.9801 | 58% |
| EPL | 50 | 1.0233 | 50% |
| LALIGA | 42 | 0.9687 | 57% |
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
| 2026-11-30 | 15 | 0.8288 | 67% |

## Calibration (all outcomes)

When the model says X%, does it happen about X% of the time?

| Predicted | Happened | Outcomes |
|---:|---:|---:|
| 15% | 9% | 120 |
| 27% | 27% | 412 |
| 49% | 51% | 166 |
| 68% | 80% | 59 |
| 85% | 50% | 2 |

## Biggest surprises

| Date | Match | Model H / D / A | Result |
|---|---|---|---|
| 2026-11-28 | Real Madrid vs Alaves | 75% / 17% / 8% | 1-2 |
| 2026-11-20 | Bayern Munich vs FC Koln | 87% / 10% / 3% | 1-1 |
| 2026-11-22 | Marseille vs Le Mans | 70% / 18% / 12% | 2-3 |
| 2026-10-30 | Villarreal vs Espanol | 64% / 22% / 14% | 0-1 |
| 2026-11-28 | Hamburg vs Bayern Munich | 9% / 15% / 76% | 0-0 |
