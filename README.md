# DSA210 – Football Player Valuation

Term project for **DSA 210 – Introduction to Data Science** at Sabancı University (Spring 2025).

**Question:** which factors drive a football player's transfer market value?
Using a 500-player sample from the 2019/20 season (Transfermarkt + FBref), I ran exploratory analysis, three hypothesis tests and two tree-based regression models.

## Key results

- **League matters:** Premier League players have the highest median value, about 3× Serie A (ANOVA, p < 0.001).
- **Scoring contribution matters:** goals + assists per 90 minutes is positively correlated with value (Pearson r = 0.36, p < 0.001).
- **Age has a small negative effect** (Spearman ρ = −0.13, p = 0.009).
- **Average match rating is the strongest predictor.** Adding it raised Random Forest R² from about 0.20 to **0.43** (MAE ≈ €7.4M).

## Data

| File | Description |
|------|-------------|
| `data/raw/transfermarkt_fbref_201920.csv` | Merged Transfermarkt + FBref dataset for 2019/20 |
| `data/processed/players_2019_20_tidy500.csv` | Cleaned 500-player sample |
| `data/processed/players_2019_20_tidy500_with_avg_match_rating_v3.csv` | Same sample, manually enriched with each player's 2019/20 average match rating |

Features: age, nationality, league, goals + assists per 90, cards per season, average match rating. Target: market value (€).

## Notebooks

| Notebook | Step |
|----------|------|
| `01_sample_generator.ipynb` | Draws the 500-player sample from the raw file and builds the tidy dataset |
| `02_sample_checker.ipynb` | Sanity checks on the sample |
| `03_eda_plots.ipynb` | Distribution, league and correlation plots |
| `04_eda_hypothesis_tests.ipynb` | EDA plots plus the three hypothesis tests |
| `05_random_forest.ipynb` | Random Forest model with match rating, example prediction |
| `06_hist_gradient_boosting.ipynb` | HistGradientBoosting with grid search, RF comparison, permutation importance |

## Hypothesis tests (α = 0.05)

| # | Test | H₀ | Statistic | p-value | Decision |
|---|------|----|-----------|---------|----------|
| 1 | One-way ANOVA: value by league | All leagues have the same mean value | F = 4.76 | < 0.001 | Reject H₀ |
| 2 | Spearman: age vs value | No monotonic relationship | ρ = −0.13 | 0.009 | Reject H₀ |
| 3 | Pearson: goals + assists / 90 vs value | No linear relationship | r = 0.36 | < 0.001 | Reject H₀ |

![Market value distribution](images/hist_market_value.png)

## Models

Both models use age, goals + assists per 90, cards, average match rating (numeric) and league, nationality (one-hot). 70/30 train/test split.

| Model | Test R² | Test MAE | Top features |
|-------|---------|----------|--------------|
| **Random Forest** | **0.429** | **€7.42M** | avg_match_rating, score_contrib_per90, age |
| HistGradientBoosting (`learning_rate=0.05`, `max_iter=200`, 5-fold grid search) | 0.308 | €8.40M | avg_match_rating, score_contrib_per90, cards |

Random Forest performed best. Example prediction: a 24-year-old Brazilian in Serie A with 0.50 goals + assists per 90, 5 cards and a 7.2 average rating is valued at about €38.6M.

| Random Forest feature importance (before adding match rating) | HistGradientBoosting permutation importance |
|---|---|
| ![RF feature importance](images/rf_feature_importance.png) | ![HGB permutation importance](images/hgb_with_rating_perm_importance.png) |

## Limitations and next steps

- 500 players from a single season; results may not hold for other seasons or lower leagues.
- Average match rating was added manually, which limits reproducibility.
- Possible extensions: contract length, injury days, position, and hyperparameter tuning for the Random Forest.

## Tech

Python, pandas, NumPy, SciPy, scikit-learn, matplotlib, seaborn.
