# Expected goals (xG) model

Trained on StatsBomb open data: 2015/16 Premier League and Serie A (19906 shots); models compared on 2015/16 Ligue 1 + Bundesliga (9654 shots); the chosen model tested once on the 2022 World Cup and Euro 2024 (2834 shots), seven to nine years later and in different competitions. Penalties are excluded from the scores (they get a fixed 0.79 xG, the training conversion rate).

| Model | Valid log loss | Valid AUC | Test log loss | Test Brier | Test AUC |
|---|---:|---:|---:|---:|---:|
| Distance + angle (logistic) | 0.2858 | 0.734 | 0.2737 | 0.0767 | 0.739 |
| All features (logistic) ✓ | 0.2654 | 0.787 | 0.2561 | 0.0721 | 0.786 |
| All features (gradient boosting) | 0.2667 | 0.781 | 0.2562 | 0.0719 | 0.783 |
| StatsBomb xG (benchmark) | 0.2568 | 0.804 | 0.2468 | 0.0692 | 0.804 |

Lower log loss and Brier are better; AUC (0.5 = guessing, 1 = perfect) measures how well the model ranks good chances above poor ones. StatsBomb's xG also sees where the goalkeeper and defenders were, which our features don't.

## Calibration on the test tournaments (All features (logistic))

| xG range | Shots | Average xG | Goal rate |
|---|---:|---:|---:|
| 0.00–0.02 | 405 | 0.014 | 0.010 |
| 0.02–0.05 | 794 | 0.034 | 0.038 |
| 0.05–0.10 | 702 | 0.071 | 0.058 |
| 0.10–0.20 | 488 | 0.139 | 0.143 |
| 0.20–0.35 | 220 | 0.262 | 0.223 |
| 0.35–0.50 | 65 | 0.411 | 0.354 |
| 0.50–1.00 | 60 | 0.642 | 0.550 |

Per team per match on the test tournaments, our xG and StatsBomb's correlate at **0.95** (229 team-matches). Total: our xG 273, StatsBomb 249, actual non-penalty goals 250.

**Known bias:** on the test tournaments our xG is +9% above actual goals, mostly on the best chances: shots in the 2022–24 tournaments went in less often than in the 2015/16 leagues the model learned from. Training on recent seasons is the fix. It was not applied after seeing these results, so the test stays honest.

*Data: StatsBomb open data.*
