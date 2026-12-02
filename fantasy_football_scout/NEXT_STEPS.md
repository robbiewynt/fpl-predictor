# FPL Predictor – Next Steps

A plan for getting from "I have a dataset" to "I have a model I trust", one step at a time.
Work through the phases in order: each one gives you something to compare the next one against.

---

## Where things stand (Oct 2026)

- `data/masterFinalDataset.csv` – 87,758 rows, Aug 2018 → May 2026 (8 seasons, 2025/26 included).
- One row = one player in one match **he actually played in** (no 0-minute rows).
- Features are computed from matches *before* that row's match:
  - `form_*` = sum over the player's last **4** matches
  - `class_*` = sum over the **15** matches before those
  - `*_team_*` / `*_opponent_*` = the same, for his team and the opponent
  - `form_act_data_pct` / `class_act_data_pct` = % of that history that is his own (the rest is borrowed from a lookalike)
- `FPL_points` = points scored **in that row's match**, recalculated with the current scoring rules for every season (so the target is consistent across seasons).
- `mins` = minutes **in that match** → leakage, never use it as a feature.
- BPS is the old-rules BPS (we decided the 2026/27 BPS changes are too small to be worth correcting).

### Two things to know before modelling

1. **`FPL_points` is already the "next match" target.** The features stop before the match and the points are from the match. So `FPL_points` *is* your GW+1 target.
   `fpl_model_training_complete.ipynb` shifts it by another row (`target_gw1 = next row's FPL_points`). That is really predicting the match *after* the next one. It isn't leakage, but it's mislabelled and harder than it needs to be.
2. **The model predicts "points if he plays".** Because 0-minute rows aren't in the data, the model never learns about rotation, injuries or being benched. That's fine for now. Phase 5 adds a separate "will he play?" model.

---

## Phase 1 – Build the evaluation harness (do this first)

Everything after this is just plugging a model into it. Build it once, in a fresh notebook (e.g. `notebooks/01_baselines.ipynb`).

**Walk-forward by season:**

| Fold | Train | Test |
|---|---|---|
| 1 | 2018/19–2019/20 | 2020/21 |
| 2 | 2018/19–2020/21 | 2021/22 |
| 3 | 2018/19–2021/22 | 2022/23 |
| 4 | 2018/19–2022/23 | 2023/24 |
| 5 | 2018/19–2023/24 | 2024/25 |
| 6 | 2018/19–2024/25 | **2025/26 – final check only** |

- Add a `season` column first (Aug–May → e.g. `2024_25`); split on it, never on row position.
- Use folds 1–5 for **all** decisions (features, model type, settings). Only run fold 6 when you think you're done, as an honest "how would this have done last season?".
- Anything that learns from data (scalers, feature selection, tuning) happens **inside** each fold, on that fold's training seasons only.

**Write one function**, something like `evaluate(model_fn, df) -> results table`, that loops over the folds and returns one row per fold per position.

**Metrics to report:**

- **MAE** – average points error. Easy to read ("off by 1.9 points on average").
- **RMSE** – punishes big misses (hauls) more.
- **Spearman rank correlation within each gameweek** – *the one that matters most for FPL*. You don't need the exact number; you need to rank Salah above a 4.5 defender. Group test rows by date/gameweek, rank actual vs predicted, average the correlation.
- (Later) **Top-N hit rate** – of your top 20 predicted players each gameweek, how many were in the actual top 20?

Report them **per position** as well as overall, since keepers and forwards behave very differently.

> Expect low numbers. FPL points are very noisy (62% of rows score 2 or less, then occasional 15+ hauls). An R² of 0.05–0.15 is normal for single-match predictions. Rank correlation is a fairer scoreboard.

---

## Phase 2 – Baselines (a ladder, simplest first)

Each rung must beat the one below it, or it isn't worth the complexity. Fill in this table as you go:

| # | Baseline | How | MAE | RMSE | Rank corr |
|---|---|---|---|---|---|
| B0 | Global mean | Predict the training-set mean for everyone | | | |
| B1 | Position mean | Training-set mean per position | | | |
| B2 | Recent form | `form_points / 4` | | | |
| B3 | Longer form | `class_points / 15` | | | |
| B4 | Blend | `w * B2 + (1-w) * B3`, pick `w` on training folds | | | |
| B5 | Small linear model | `Ridge` per position on ~5 features: `form_points`, `class_points`, `form_xg`, `form_xa`, `class_team_cs` | | | |

Notes:

- B0/B1 can't rank players at all (rank correlation ≈ 0). They exist to sanity-check your MAE: anything that can't beat B1 on MAE is broken.
- **B3/B4 is your real baseline.** "Long-run average points per match" is what most FPL players eyeball. If a fancy model can't beat it, it's not adding anything.
- B5 is the bridge into ML: same harness, still simple enough to read the coefficients and check they make sense (e.g. xG should be positive).
- Do B0–B4 without any ML library: they're one-liners on the test set, which makes them a good test of the harness itself.

---

## Phase 3 – Feature engineering

Add **one group at a time**, re-run the harness, and keep a log (group, change in MAE/rank corr per position). Keep a group only if it helps on folds 1–5.

### 3a. Clean up what you already have (cheap, likely wins)

- **Per-match / per-90 rates** instead of sums. `form_points / 4` and `form_xg / form_mins * 90` compare players fairly. A sub who plays 20 minutes a week looks terrible on sums but not on per-90.
- **Minutes reliability**: `form_mins / 360` and `class_mins / 1350` (share of possible minutes). Strongly predicts whether he plays 60+ minutes (+1 point and the clean sheet).
- **Form vs class difference**: `form_xg/4 - class_xg/15`. Is he trending up or down?
- **Lookalike flag**: `form_act_data_pct < 100`. Lets the model trust borrowed history less.
- **Team attack vs opponent defence**: `form_team_xg / 4` × `form_opponent_xg_c / 4` style interactions; same for clean sheet chance (team defence vs opponent attack).

### 3b. New context features (need a bit of joining)

- **Home / away**. Currently missing, and one of the strongest single features in football prediction. The team stats / match pages have home and away teams.
- **Price** (`cost` in `master_fantasy.csv`). FPL's own price is a decent summary of how good the game thinks a player is, and it's known before kickoff.
- **Days since last match**: fixture congestion, European weeks.
- **Season stage**: matchday number, or "first 5 matches of the season" (form is least reliable early on).
- **Penalty / set-piece taker**: big for points. Start with "took a penalty in the last N matches" (you have `pen_miss`; goals from pens would need another scrape).

### 3c. Position-specific features

- **GK**: saves per match, opponent xG, team xG conceded, pen saves.
- **DEF**: clean sheet probability inputs, plus defensive contributions (CBI + tackles). Since 2025/26, DefCon makes these worth points directly.
- **MID / FWD**: xG + xA per 90, team xG, opponent xG conceded.

### 3d. External data worth researching (bigger wins, more work)

- **Betting odds**. Bookmaker win/clean-sheet/goal-scorer odds are the strongest known predictors, because they already combine team news, injuries and form. `football-data.co.uk` has free historical match odds (1X2, over/under) as CSVs for every Premier League season.
- **Team strength ratings** (Elo, e.g. `clubelo.com`, or your own). These are smoother than 4-match form.
- **Expected minutes / team news**: injuries, suspensions, predicted line-ups. Hard to get historically, but it matters a lot for Phase 5.

---

## Phase 4 – Better models

Only once Phases 2–3 give you a stable table to compare against.

1. **Ridge / Lasso** on all engineered features. A strong, honest benchmark.
2. **Gradient boosting** (`LightGBM` or `XGBoost`, or `sklearn`'s `HistGradientBoostingRegressor`). This is usually the best model type for tabular data like this.
3. Things to try once boosting works:
   - **One model with `position` as a feature vs one model per position.** One model shares data across positions, and keepers in particular have little data.
   - **Poisson or Tweedie loss.** Points are skewed counts with hauls, and these losses often fit better than plain squared error.
   - **Tuning** with `RandomizedSearchCV` inside folds 1–5 only.
4. **Explain it**: `SHAP` values or permutation importance. Check the model relies on things that make football sense.

---

## Phase 4b – Component models (predict the parts, then score them)

Instead of predicting points directly, predict each scoring event and apply the FPL scoring rules on top:

```
E[points] = P(plays) × [ appearance pts
          + E[goals] × goal_pts(pos) + E[assists] × 3
          + P(clean sheet) × cs_pts(pos)
          + E[saves]/3 (GK) + P(DefCon) × 2 − E[goals conceded penalty]
          + E[bonus] − E[cards] ... ]
```

**Why:**

- Scoring rule changes only change the formula, not the models.
- Each part has a cleaner signal and the right kind of model: goals, assists and saves are counts (Poisson), a clean sheet is yes/no (logistic).
- Clean sheets and goals conceded are **team** events. Model them once per team-match (team defence vs opponent attack, home/away) and share the result with that team's keeper and defenders.
- Easy to sanity-check, and betting odds plug straight in later (clean-sheet and goalscorer odds).

**Order to build:**

1. **Team clean sheet / goals conceded** (team-level, Poisson on goals conceded gives both). Simplest and best value.
2. **Player goals and assists** (Poisson on xG/xA rates, team xG, opponent xG conceded, minutes share).
3. **Saves** (GK) and **DefCon probability** (DEF/MID).
4. **Bonus**: hardest, since it depends on everyone else in the match. Start with recent bonus per match, or take it from the direct model.

**Watch out for:**

- Expected values add up even when the parts are related (goals and bonus come together), so `E[points]` is fine. Correlation only matters if you want a range of outcomes (e.g. the chance of a big haul).
- Threshold rules (−1 per 2 goals conceded, DefCon at 10+/12+, saves per 3) need a full probability distribution (e.g. Poisson), not just the average.

**Compare** the component total against the Phase 4 direct model on the same harness. If it wins or ties, prefer it, because it copes with rule changes.

---

## Phase 5 – "Will he play?" model

The final number FPL needs is:

```
expected points = P(plays) × (appearance points + E[points | plays])
```

- Phase 4 gives you `E[points | plays]`.
- For `P(plays)` / `P(60+ mins)` you need rows for squad players who **didn't** play. Check whether FFS lists unused subs, or use FPL's own data (vaastav's repo has every player every gameweek, including 0-minute ones).
- Even a simple version helps a lot: "played 60+ in X of the last 4 matches".

---

## Phase 6 – Multi-horizon and live use

- GW+2 / GW+3: the same features, but the target is points 2–3 *gameweeks* ahead, joined by gameweek/date (not just "next row", which skips blanks and crosses seasons).
- Retrain the chosen model on all 8 seasons.
- Only then: scrape 2026/27 so far, run it through `04_data_transformation`, and point `scripts/predict_fpl.py` at real current-gameweek rows.

---

## Research reading list

**Methodology**

- *Forecasting: Principles and Practice* – Hyndman & Athanasopoulos (free online at otexts.com). Read the chapter on evaluating forecast accuracy and time-series cross-validation.
- *Feature Engineering and Selection* – Kuhn & Johnson (free online at bookdown.org/max/FES). Practical, not too mathematical.
- scikit-learn user guide: "Cross-validation: evaluating estimator performance" (especially the time-series section), and "Common pitfalls" (data leakage).
- LightGBM docs: parameter tuning guide.
- SHAP docs (`shap.readthedocs.io`): understanding model predictions.

**FPL / football specific**

- Search **"OpenFPL"**: a 2025 open-source paper on FPL points forecasting that compares against commercial services. Good for what features and evaluation others use.
- **FPL Review** and **Fantasy Football Hub** write about their projection methods. Useful for ideas, though not fully open.
- **vaastav / Fantasy-Premier-League** on GitHub: the FPL data you already use for prices; it also has every gameweek's per-player data.
- **Dixon & Coles (1997)**, "Modelling Association Football Scores and Inefficiencies in the Football Betting Market": the classic team-strength model, if you want to build your own attack/defence ratings.
- Kaggle: search "FPL points prediction" for worked notebooks (useful for ideas; check their validation carefully, many leak).

---

## Pitfalls checklist

Before trusting any result, check:

- [ ] Split is by **season/date**, not by row order or player name.
- [ ] `mins` (and anything else from the match itself) is not a feature.
- [ ] Scaling, feature selection and tuning were fitted on training seasons only.
- [ ] The best model was chosen on folds 1–5, not on 2025/26.
- [ ] The target is what you think it is (`FPL_points` = this row's match).
- [ ] Results are reported per position, not just overall.
- [ ] The model beats B3/B4, not just B0.
