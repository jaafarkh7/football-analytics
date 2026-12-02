# xG model for current matches (shared StatsBomb / Understat features)

Uses only what Understat records for every shot: position, body part, situation and the action before the shot. Same protocol as the full model: trained on 2015/16 Premier League + Serie A, chosen on 2015/16 Ligue 1 + Bundesliga, tested once on the 2022 World Cup + Euro 2024 (penalties excluded from the scores).

| Model | Valid log loss | Valid AUC | Test log loss | Test Brier | Test AUC |
|---|---:|---:|---:|---:|---:|
| Distance + angle (logistic) | 0.2858 | 0.734 | 0.2737 | 0.0767 | 0.739 |
| Shared features (logistic) ✓ | 0.2683 | 0.782 | 0.2596 | 0.0730 | 0.778 |
| Shared features (gradient boosting) | 0.2704 | 0.776 | 0.2593 | 0.0729 | 0.778 |
| StatsBomb xG (benchmark) | 0.2568 | 0.804 | 0.2468 | 0.0692 | 0.804 |

For comparison, the full model with every StatsBomb detail (volleys, one-on-ones, pressure...) scores 0.2561 / AUC 0.786 on the same test: see [xg_model.md](xg_model.md).

## Calibration on the test tournaments (Shared features (logistic))

| xG range | Shots | Average xG | Goal rate |
|---|---:|---:|---:|
| 0.00–0.02 | 340 | 0.014 | 0.018 |
| 0.02–0.05 | 831 | 0.034 | 0.031 |
| 0.05–0.10 | 731 | 0.071 | 0.070 |
| 0.10–0.20 | 500 | 0.139 | 0.130 |
| 0.20–0.35 | 222 | 0.260 | 0.239 |
| 0.35–0.50 | 67 | 0.412 | 0.373 |
| 0.50–1.00 | 43 | 0.593 | 0.558 |

Test totals: our xG 266, actual non-penalty goals 250.

The model used on current matches is then refitted on all the StatsBomb shots above. Its test is this season: `python -m fa.events.understat check` compares it with actual goals and with Understat's own xG (reports/xg_live_check.md).

*Data: StatsBomb open data.*
