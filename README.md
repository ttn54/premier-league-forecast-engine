# CMPT-310-Project

## Features and Elo

- `elo.py` computes each team's Elo rating before every match.
- `features.py` builds pre-match features (rolling form, venue stats, rest days, Elo) for each game.

To run:

```
pip install -r requirements.txt
python3 features.py        # regenerates features.csv from merged_premier_league_data.csv
python3 -m pytest          # runs the tests
```

## Evaluation

`evaluate.py` scores every model on the test seasons (2020/21 onwards) and compares them to the always-home baseline and Bet365's odds. The random forest, gradient boosting and neural network are loaded from `artifacts/`, so run `models.py` first. Every model is also trained with balanced class weights, to check whether that helps with draws. It saves a metrics table, a per-outcome table, confusion matrices, calibration plots and feature importance for logistic regression and the random forest to `results/`. The figures in `results/` are committed so they can go straight into the report; `artifacts/` is not.

```
python3 models.py      # trains and saves the tree models and neural network to artifacts/
python3 evaluate.py
```

## Stretch Goals: xG Features & Live 2026/27 Tracking

- `xg_features.py` combines match-level expected goals (xG) for 2014/15–2025/26 (Understat archive for 2014/15–2024/25 + Premier League xG for 2025/26), builds strictly pre-match rolling xG features (`features_xg.csv`), and runs a without-xG vs with-xG ablation across all models, saving comparison tables and feature-importance charts (`results/xg_*`).
- `live_tracker.py` pulls completed 2026/27 Premier League results (with `HxG`/`AxG` and Bet365 odds) and upcoming fixtures from Football-Data.co.uk, tracks pre-match model predictions against Bet365 and the always-home baseline (`live_2026_27/predictions_log.csv`, `live_2026_27/summary.csv`), predicts the upcoming matchweek (`live_2026_27/upcoming_predictions.csv`), and runs a live 2026/27 Monte Carlo season forecast (`live_2026_27/season_forecast_2026_27.csv`).

```
python3 xg_features.py             # builds features_xg.csv and runs the xG ablation (pass --fetch to re-download)
python3 live_tracker.py --refresh  # fetches latest 2026/27 results/fixtures and updates live_2026_27/ and results/
```
