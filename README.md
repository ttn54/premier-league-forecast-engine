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
