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

`evaluate.py` scores every model on the test seasons (2020/21 onwards) and compares them to the always-home baseline and Bet365's odds. It also checks class weighting for draws (logistic regression with `class_weight="balanced"`). It saves a metrics table, a per-outcome table, confusion matrices, calibration plots and logistic regression feature importance to `results/`.

```
python3 evaluate.py
```
