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
