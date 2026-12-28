# Learning from results

Every Monday the model replays the last year of league matches as it would have forecast them, searches its settings on the older weeks, and adopts new ones only if they also forecast the most recent 8 weeks better. Log loss: lower is better.

**In use since start:** goals model 55% / ratings model 45%, confidence ×1.00, draws +0.0%.

| Date | Decision | Mix (goals model) | Confidence | Draws | Recent weeks: current → candidate |
|---|---|---:|---:|---:|---|
| 2026-12-28 | kept current | 65% | ×1.10 | +12.5% | 0.9831 → 0.9840 (319 matches) |
| 2026-12-21 | kept current | 75% | ×1.10 | +12.5% | 0.9764 → 0.9775 (349 matches) |
| 2026-12-14 | kept current | 55% | ×1.05 | +10.0% | 0.9731 → 0.9748 (359 matches) |
| 2026-12-07 | kept current | 65% | ×1.05 | +10.0% | 0.9529 → 0.9543 (358 matches) |
| 2026-11-30 | kept current | 65% | ×1.05 | +7.5% | 0.9422 → 0.9429 (298 matches) |
| 2026-11-23 | kept current | 80% | ×1.10 | +12.5% | 0.9344 → 0.9378 (311 matches) |
| 2026-11-16 | kept current | 80% | ×1.10 | +12.5% | 0.9344 → 0.9378 (311 matches) |
| 2026-11-09 | kept current | 70% | ×1.05 | +10.0% | 0.9603 → 0.9635 (306 matches) |
