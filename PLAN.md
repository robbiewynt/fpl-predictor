# FPL Predictor – MVP Plan

Goal: a small, honest, end-to-end project:
**data snapshot → exploration → time-based validation → baselines → model comparison → calibration → deployed API.**

Started 2026-12-01. About 3–4 hours a week. 14 weeks plus 2 buffer weeks, so expect to finish around April 2027.

## Ground rules

- **Freeze the data.** `fantasy_football_scout/data/masterFinalDataset.csv` is the snapshot. No new scraping, no rewrite of the feature pipeline.
- **Python only.** All data work is in pandas.
- **Notebooks first.** Explore and model in notebooks. Stable code moves into the `fpl` package (`src/fpl/`) with tests:
  - the evaluation harness moves **the week after it's written** (Week 4), so every later notebook imports the same tested code;
  - everything else moves in Week 10.
- **Lock away 2025/26.** The first thing every notebook does is drop the 2025/26 season. Don't explore it, tune on it or look at it until Week 11, when it gets run **once**.
- **Validation is by date, never by row order.** Train on everything before a cutoff date and test after it.
- **Target = points given he plays.** The dataset only holds matches a player appeared in, so every result describes played matches only.
- **Metrics.** RMSE and within-gameweek Spearman rank correlation are primary. MAE is secondary. MAE is minimised by predicting the median (2 points), so it rewards models that never predict a haul. FPL needs *expected* points, which is a mean. Always report results per position.
- **Every exploration or experiment ends in a written "Finding → Decision".**
- **Workflow.** One branch per week (or per task), then a pull request into `main` and a merge. Ask Claude to review before merging.

### Season folds (the default cutoffs)

| Fold | Train seasons | Test season |
|---|---|---|
| 1 | 2018/19–2019/20 | 2020/21 |
| 2 | 2018/19–2020/21 | 2021/22 |
| 3 | 2018/19–2021/22 | 2022/23 |
| 4 | 2018/19–2022/23 | 2023/24 |
| 5 | 2018/19–2023/24 | 2024/25 |
| Final (locked) | 2018/19–2024/25 | 2025/26 |

The harness takes a **list of cutoff dates**, so the same code can also retrain monthly or weekly (Week 6 tests whether that matters).

### Notebooks

All notebooks live in `fantasy_football_scout/notebooks/`. The number is the order they run in. `xx_` marks scratch notebooks that aren't part of the pipeline. Old notebooks that the plan no longer uses live in `fantasy_football_scout/archive/`.

| # | Notebook | Week | What it does |
|---|---|---|---|
| 01 | `01_data_scraping.ipynb` | done | Scrapes match and player stats from Fantasy Football Scout |
| 02 | `02_player_lookalikes.ipynb` | done | Matches new players to lookalikes (writes `player_lookalike.csv`) |
| 03 | `03_player_lookalikes_update.ipynb` | done | Adds the 2025/26 lookalikes (writes `player_lookalike_v2.csv`) |
| 04 | `04_data_transformation.ipynb` | done | Builds the form/class features (writes `masterFinalDataset.csv`) |
| 05 | `05_explore_know_the_data.ipynb` | 1 | Row structure, target, leakage audit, lookalikes |
| 06 | `06_explore_find_signal.ipynb` | 2 | Which features carry signal |
| 07 | `07_evaluation_harness.ipynb` | 3 (+4) | Folds and metrics; imports from `fpl` after Week 4 |
| 08 | `08_baselines.ipynb` | 5 | B0–B4 |
| 09 | `09_ridge.ipynb` | 6 | Ridge and the yearly vs monthly retraining experiment |
| 10 | `10_model_comparison.ipynb` | 7 | Ridge vs gradient boosting vs Poisson/Tweedie |
| 11 | `11_tuning_and_significance.ipynb` | 8 | Tuning on the last training season; bootstrap |
| 12 | `12_calibration.ipynb` | 9 | Reliability plot and interval coverage |
| 13 | `13_final_check_2025_26.ipynb` | 11 | The one-time locked 2025/26 check |

Weeks 4, 10 and 12–14 are package code, not notebooks.

---

## Week 1 – Exploration A: know the data (notebook)
Notebook: `05_explore_know_the_data.ipynb`  
Learn: `groupby`, `shift`, `rolling`, and checking a dataset's assumptions.

- [ ] Load the snapshot, add a `season` column, drop 2025/26
- [ ] **Row structure:** `(match_id, full_name)` is unique; row counts by season × position; the 38 zero-minute rows explained; NaN columns explained
- [ ] **Target:** `FPL_points` distribution per position; mean vs median; share of scores ≥10; negative scores
- [ ] **Leakage audit:** recompute `form_points` as `groupby("full_name")["FPL_points"].shift(1).rolling(4).sum()`, compare with the stored column, and explain every mismatch
- [ ] **Lookalikes:** share of rows with `form_act_data_pct < 100` by season; do those rows score differently?
- [ ] Each section ends with "Finding → Decision"

## Week 2 – Exploration B: find the signal (notebook)
Notebook: `06_explore_find_signal.ipynb`  
Learn: binned-mean plots, rank correlation, telling signal from noise.

- [ ] Spearman correlation of every feature with `FPL_points`, per position, ranked
- [ ] Sums vs rates: compare `form_xg` with `form_xg / form_mins * 90`, and points per match
- [ ] Form vs class: decile plots of `form_points/4` and `class_points/15` against mean actual points
- [ ] Linearity: binned-mean plots, raw vs `log1p`. Transform a feature only if it straightens the relationship.
- [ ] Stability: the correlations computed per season
- [ ] Opponent effect: mean points by decile of opponent goals conceded
- [ ] Notebook passes Restart & Run All; decisions collected in `results/eda_findings.md`, including a shortlist of about 8 features

## Week 3 – Evaluation harness (notebook)
Notebook: `07_evaluation_harness.ipynb`  
Learn: designing a reusable function.

- [ ] `make_folds(df, cutoffs)` yields `(train, test)` pairs: train is everything before a cutoff, test runs up to the next cutoff
- [ ] `evaluate(predict_fn, df, cutoffs)` returns one row per fold × position: RMSE, within-gameweek Spearman, MAE
- [ ] Gameweek grouping defined from match dates (written down, including how midweek and double gameweeks are handled)
- [ ] Sanity checks in the notebook: a perfect predictor gives RMSE = 0; a constant predictor gives rank correlation ≈ 0 (or NaN, handled)

## Week 4 – Harness into the package, with tests
Learn: packages, editable installs (`pip install -e .`), pytest.

- [ ] `src/fpl/` package with `data.py` (load, season, 2025/26 lock) and `evaluation.py` (folds, metrics)
- [ ] `requirements.txt` fixed (no `itertools`) and installs into a fresh venv
- [ ] Tests: season edge cases (Aug 2024 → `2024_25`, May 2025 → `2024_25`); max train date < min test date for every fold; 2025/26 never appears; metric values on a tiny hand-made example
- [ ] The leakage audit from Week 1 runs as a test
- [ ] The Week 3 notebook now uses `from fpl.evaluation import evaluate` and gives identical numbers

## Week 5 – Baselines (notebook)
Notebook: `08_baselines.ipynb`  
Learn: why baselines come first; reading noisy metrics fold by fold.

- [ ] B0 global mean, B1 position mean, B2 `form_points/4`, B3 `class_points/15`, B4 blend (weight chosen on training seasons only)
- [ ] Results saved in `results/log.csv`, with 3 sentences of interpretation
- [ ] I can say which baseline is the one to beat, and by how much it beats B1

## Week 6 – Ridge and the retraining experiment (notebook)
Notebook: `09_ridge.ipynb`  
Learn: how sklearn `Pipeline` prevents leakage; reading coefficients.

- [ ] Rate features from the Week 2 shortlist
- [ ] Ridge inside a `Pipeline` (scaler + Ridge), fitted inside each fold
- [ ] Coefficient signs make football sense
- [ ] **Retraining experiment:** Ridge with yearly cutoffs vs monthly cutoffs, on the same test seasons. Finding → Decision on the default.
- [ ] Ridge vs the best baseline, logged

## Week 7 – Model comparison (notebook)
Notebook: `10_model_comparison.ipynb`  
Learn: comparing models fairly.

- [ ] Same harness and folds for: Ridge (reference), `HistGradientBoostingRegressor`, Poisson/Tweedie (decide how to handle negative scores)
- [ ] One model for all positions vs one model per position
- [ ] All results logged in `results/log.csv`

## Week 8 – Tuning and significance (notebook)
Notebook: `11_tuning_and_significance.ipynb`  
Learn: nested validation; bootstrap confidence intervals.

- [ ] Tuning inside each fold uses the **last training season as validation**. The test season is never used for tuning.
- [ ] Fold-by-fold comparison: does the best model win on every test season, or only on average?
- [ ] Bootstrap by gameweek: confidence interval on "best model minus Ridge"
- [ ] Written decision: which model goes forward (if the interval includes 0, the simpler model wins)

## Week 9 – Calibration and uncertainty (notebook)
Notebook: `12_calibration.ipynb`  
Learn: what calibration means for a regression model; empirical coverage.

- [ ] Reliability plot for the chosen model: mean predicted vs mean actual, by decile, per position
- [ ] 80% prediction interval from training-fold residual quantiles
- [ ] Coverage table per position, with a sentence on why any position over- or under-covers

## Week 10 – Move to production code
Learn: turning notebook code into tested modules.

- [ ] Features and the chosen model in `fpl.features` and `fpl.models`, with tests
- [ ] The notebooks import from the package and reproduce their logged numbers
- [ ] Pinned versions in `requirements.txt`

## Week 11 – Final check and training script
Notebook: `13_final_check_2025_26.ipynb`  
Learn: reproducibility; why the final test happens once.

- [ ] Locked 2025/26 check run **once**; result recorded, good or bad, next to the fold 1–5 results
- [ ] `python -m fpl.train` trains on all seasons and saves the model plus metadata (features, training seasons, git SHA, metrics)
- [ ] Test: the saved model gives identical predictions for a fixed input

## Week 12 – FastAPI
Learn: request validation (Pydantic), app lifecycle, `TestClient`.

- [ ] `/health` and `/predict` endpoints; model loaded at startup
- [ ] Runs locally with `uvicorn`
- [ ] Tests: a valid request returns 200; a bad request returns 422

## Week 13 – Docker
Learn: images, layers, ports, `.dockerignore`.

- [ ] `Dockerfile` and `.dockerignore` (excludes the venv and raw data)
- [ ] `docker build` and `docker run -p 8000:8000` work; `curl /predict` returns a prediction

## Week 14 – CI and deploy
Learn: GitHub Actions, environment configuration.

- [ ] pytest runs on every PR and is green
- [ ] Container deployed (Render, Fly.io or Cloud Run); public `/health` returns 200
- [ ] README: how to run it, the results table, and limitations ("points given he plays", "snapshot data")

## Buffer weeks (2)
Weeks 3, 8 and 12 are the heaviest. Use the buffer weeks if they spill over.

---

## Out of scope (version 2)
Live 2026/27 predictions (they need a live data pipeline) · a "will he play?" model · GW+2/+3 horizons · component models (goals, clean sheets, bonus) · fixing the lookalike fill (`sort desc` then `.tail()` borrows the *oldest* matches) · speeding up the feature build · home/away and price features (need joins from other tables).
