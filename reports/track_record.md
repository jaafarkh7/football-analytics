# Track record · updated 2026-11-30

Every forecast here was saved *before* kickoff and scored afterwards. Only the latest pre-kickoff forecast per match counts; nothing is excluded after the fact.

Scored matches: **193** · forecasts waiting for results: 108

## Overall

| Model | Matches | Log loss ↓ | RPS ↓ | Result right | Exact score | Over 2.5 right | Both score right |
|---|---:|---:|---:|---:|---:|---:|---:|
| League model (Dixon–Coles + Elo) | 157 | 0.9370 | 0.1983 | 57% | 11% | 53% | 57% |
| Champions League model (cross-league Elo) | 36 | 0.8648 | 0.1905 | 61% | — | — | — |

For reference: guessing 1/3 each gives log loss 1.0986. Over a full season our test-season log loss was ~0.99 and the market's ~0.98. With few matches, expect big swings: one weekend says almost nothing.

## Model vs market (matches with odds)

| | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| Model | 98 | 0.9124 | 58% |
| Market | 98 | 0.8986 | 57% |

Model minus market: +0.0141 (95% interval [-0.0089, +0.0346]).

## By competition

| Competition | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| BUNDESLIGA | 27 | 0.8823 | 67% |
| EPL | 30 | 1.0240 | 53% |
| LALIGA | 30 | 0.9227 | 60% |
| LIGUE1 | 30 | 0.9943 | 50% |
| SERIEA | 40 | 0.8765 | 57% |
| UCL | 36 | 0.8648 | 61% |

## By week

| Week of | Matches | Log loss ↓ | Result right |
|---|---:|---:|---:|
| 2026-10-26 | 56 | 0.9028 | 61% |
| 2026-11-02 | 71 | 0.8941 | 59% |
| 2026-11-16 | 45 | 0.9862 | 56% |
| 2026-11-23 | 21 | 0.9442 | 52% |

## Calibration (all outcomes)

When the model says X%, does it happen about X% of the time?

| Predicted | Happened | Outcomes |
|---:|---:|---:|
| 15% | 8% | 99 |
| 27% | 27% | 305 |
| 49% | 52% | 124 |
| 68% | 80% | 49 |
| 85% | 50% | 2 |

## Biggest surprises

| Date | Match | Model H / D / A | Result |
|---|---|---|---|
| 2026-11-20 | Bayern Munich vs FC Koln | 87% / 10% / 3% | 1-1 |
| 2026-11-22 | Marseille vs Le Mans | 70% / 18% / 12% | 2-3 |
| 2026-10-30 | Villarreal vs Espanol | 64% / 22% / 14% | 0-1 |
| 2026-11-02 | Atalanta vs Parma | 62% / 23% / 16% | 0-3 |
| 2026-11-25 | Paris SG vs Roma | 69% / 17% / 14% | 2-2 |
