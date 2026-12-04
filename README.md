# What Makes an MLB Pitcher Successful? — Data & Analysis

**DS 201 Principles of Data Science · Lafayette College · Fall 2026**
**Team:** Tyler Kim & Jack Dawson

**Live web app:** https://mlb-pitching-success.streamlit.app
**Web app repository:** https://github.com/kimty-jpg/mlb-pitching-success-app

This repository holds the data, cleaning code, exploratory analysis and machine-learning models for our team
project. Our question: **which pitch and season statistics are most strongly associated with MLB pitcher success,
and how well can they predict a pitcher's performance in the following season?**

## Repository structure

```
mlb-pitching-success-analysis/
├── data/
│   └── raw/
│       └── savant_pitchers_2015_2025.csv   # Raw Baseball Savant export (8,543 pitcher-seasons, 53 columns)
├── notebooks/                               # Documented, executed Jupyter notebooks (run in order)
│   ├── 01_data_cleaning.ipynb               # Load, check, clean and derive features (FIP, K%, role, ...)
│   ├── 02_exploratory_analysis.ipynb        # League trends 2015-2025, year-to-year stability, survivorship check
│   ├── 03_drivers_and_hypothesis_test.ipynb # Standardized multiple regression (SP vs RP), velocity t-test
│   └── 04_modeling.ipynb                    # Next-season prediction: baselines, Ridge, RF, GBM; importance; archetypes
├── pipeline.py                              # End-to-end, reproducible pipeline used by the notebooks and the app
├── results/                                 # Every output table written by pipeline.py (copied into the app's data/)
│   ├── pitcher_seasons.csv                  # Cleaned analysis sample (5,425 pitcher-seasons, 100+ batters faced)
│   ├── league_trends.csv                    # League averages by season and role
│   ├── stability.csv                        # Year-to-year correlations
│   ├── drivers.csv                          # Standardized regression coefficients
│   ├── velo_change.csv                      # Velocity-gain hypothesis test groups
│   ├── model_results.csv                    # RMSE / MAE / R² for every model, feature set and target
│   ├── best_params.json                     # Tuned hyperparameters
│   ├── feature_importance.csv               # Permutation importance on the test seasons
│   ├── test_predictions.csv                 # Predicted vs actual, 2023-2025
│   ├── projections_2026.csv                 # Final-model projections from 2025 seasons
│   ├── archetypes.csv / archetype_profiles.csv  # k-means pitcher archetypes
│   └── summary.json                         # Sample sizes and test statistics
├── requirements.txt
└── README.md
```

### Where to find each step

| Step | Code | Output |
| --- | --- | --- |
| Data cleaning | `pipeline.clean()`, walked through in `notebooks/01_data_cleaning.ipynb` | `results/pitcher_seasons.csv` |
| Visualizations / EDA | `notebooks/02_exploratory_analysis.ipynb` (`pipeline.league_trends`, `pipeline.make_pairs`) | `league_trends.csv`, `stability.csv`, `survivorship.csv` |
| Statistical analysis | `notebooks/03_drivers_and_hypothesis_test.ipynb` | `drivers.csv`, `velo_change.csv`, `corr_matrix.csv` |
| Modeling | `pipeline.main()` (model section), explained in `notebooks/04_modeling.ipynb` | `model_results.csv`, `test_predictions.csv`, `feature_importance.csv`, `projections_2026.csv` |

## Data

- **Source:** [Baseball Savant](https://baseballsavant.mlb.com) custom pitcher leaderboard (MLB Statcast), regular
  seasons 2015–2025, all pitchers. Downloaded December 2026.
- **One row per pitcher per season**: results (ERA, earned runs, K, BB, HR, xERA), pitch characteristics (fastball
  velocity, spin, induced vertical break, pitch mix by type) and plate discipline / contact quality (whiff, chase,
  zone, hard-hit and barrel rates, xwOBA).
- **Analysis sample:** 5,425 pitcher-seasons with 100+ batters faced (1,657 pitchers); 2,377 consecutive-season pairs
  with 150+ batters faced in both years (pairs touching the 60-game 2020 season excluded).

## Methods in brief

1. **Cleaning & features:** innings to decimals, recomputed ERA, FIP with a season constant, WHIP, K%, BB%, K-BB%,
   starter/reliever role.
2. **EDA:** pitch- or batter-weighted league trends; year-to-year correlations.
3. **Association:** multiple linear regression of ERA on standardized skills with season effects, separately for
   starters and relievers; Welch's t-test for pitchers who gained 1+ mph.
4. **Prediction:** next-season ERA, FIP and K% from this season's stats. Ridge regression, Random forest and Gradient
   boosting on *Traditional*, *Statcast* and *Both* feature sets, against "league average" and "same as last year"
   baselines. Time-based split (train 2015–2021 → test 2022–2024 pairs) and grouped 5-fold CV by pitcher for tuning.
5. **Archetypes:** k-means (k = 4) on velocity, pitch mix, K%, BB%, zone% and hard-hit%.

## Key results

- Strikeout rate repeats year to year (r = 0.68); ERA barely does (r = 0.20). This year's K% predicts next year's ERA
  better than this year's ERA.
- Same-season ERA is driven mostly by K% (−0.6 runs per SD), barrel rate and walk rate (R² ≈ 0.50 SP, 0.42 RP).
- Pitchers who gained 1+ mph lowered their ERA by 0.58 the next season vs +0.29 for everyone else (Welch t = −8.8, p < 0.001).
- Statcast features beat traditional ones for every target. Best next-season ERA model: Ridge, RMSE 1.12 (R² 0.14),
  27% less error than "same as last year". Next-season K% is far more predictable (R² 0.50).

## Reproduce

```bash
pip install -r requirements.txt
python pipeline.py                 # writes everything in results/ (about 3-5 minutes)
jupyter notebook notebooks/        # open and run 01 -> 04
```

## Limitations & ethics

Survivorship bias (pitchers who are injured or demoted drop out of the next-season pairs, and they were worse to begin
with), rule changes during the window (2021 sticky-substance enforcement, 2023 pitch clock), and MLB-only data. Models
describe associations with substantial uncertainty and should not be used to judge individual players. A velocity drop
is not evidence of injury. Statcast data © MLB Advanced Media, used for educational purposes.
