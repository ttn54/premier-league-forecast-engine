"""Pre-match features for each game. Everything only uses earlier matches.

Columns come in home_ and away_ versions:
  ppg_N, gf_N, ga_N, shots_N, sot_N   averages over the last N games (N = 5, 10)
  venue_*_5                           same stats over the last 5 games at the same
                                      venue (home team's home games, away team's away games)
  rest_days                           days since the last match, capped at 14
  n_prior                             games played before this one in the current stint
plus the elo columns from elo.py.

Rolling stats are NaN when a team has no earlier games. If a team misses a whole
season its history restarts, like a newly promoted team. Run `python features.py`
to write features.csv.
"""

import argparse

import pandas as pd

from elo import compute_elo

VAL_START = "2019-08-01"
TEST_START = "2020-08-01"

REQUIRED_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]
ID_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

WINDOWS = (5, 10)
VENUE_WINDOW = 5
REST_CAP_DAYS = 14

# feature name -> column in the per-team table
STATS = {"ppg": "pts", "gf": "gf", "ga": "ga", "shots": "shots", "sot": "sot"}


def feature_columns(windows=WINDOWS, venue_window=VENUE_WINDOW):
    cols = [f"{name}_{w}" for w in windows for name in STATS]
    cols += [f"venue_{name}_{venue_window}" for name in STATS]
    return cols + ["rest_days", "n_prior"]


def _team_match_table(m):
    # one row per team per match
    home = pd.DataFrame({
        "match_id": m.index, "Date": m["Date"], "team": m["HomeTeam"], "is_home": True,
        "gf": m["FTHG"], "ga": m["FTAG"], "shots": m["HS"], "sot": m["HST"],
    })
    away = pd.DataFrame({
        "match_id": m.index, "Date": m["Date"], "team": m["AwayTeam"], "is_home": False,
        "gf": m["FTAG"], "ga": m["FTHG"], "shots": m["AS"], "sot": m["AST"],
    })
    long = pd.concat([home, away], ignore_index=True)
    long["pts"] = 3.0 * (long["gf"] > long["ga"]) + 1.0 * (long["gf"] == long["ga"])
    return long.sort_values(["Date", "match_id"], kind="stable").reset_index(drop=True)


def _add_spells(long):
    # a new spell starts when a team skips a whole season (relegated, then promoted back)
    season = long["Date"].dt.year - (long["Date"].dt.month < 8).astype(int)
    previous = season.groupby(long["team"]).shift(1)
    new_spell = previous.isna() | (season - previous > 1)
    long["spell"] = new_spell.astype(int).groupby(long["team"]).cumsum()


def _past_mean(series, window):
    # shift(1) so the current match is never included
    return series.shift(1).rolling(window, min_periods=1).mean()


def _add_rolling(long, keys, window, prefix=""):
    grouped = long.groupby(keys, sort=False)
    for name, column in STATS.items():
        long[f"{prefix}{name}_{window}"] = grouped[column].transform(lambda s: _past_mean(s, window))


def build_features(matches, windows=WINDOWS, venue_window=VENUE_WINDOW, elo_kwargs=None):
    missing = [c for c in REQUIRED_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    m = matches[REQUIRED_COLUMNS].copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.sort_values("Date", kind="stable").reset_index(drop=True)

    long = _team_match_table(m)
    _add_spells(long)
    spell = ["team", "spell"]
    for w in windows:
        _add_rolling(long, spell, w)
    _add_rolling(long, spell + ["is_home"], venue_window, prefix="venue_")
    long["rest_days"] = long.groupby(spell)["Date"].diff().dt.days.clip(upper=REST_CAP_DAYS)
    long["n_prior"] = long.groupby(spell).cumcount()

    cols = feature_columns(windows, venue_window)
    home = long[long["is_home"]].set_index("match_id")[cols].add_prefix("home_")
    away = long[~long["is_home"]].set_index("match_id")[cols].add_prefix("away_")

    out = m[ID_COLUMNS].join(home).join(away)
    return pd.concat([out, compute_elo(m, **(elo_kwargs or {}))], axis=1)


def drop_cold_start(features, min_prior=5):
    # keep matches where both teams already have at least min_prior earlier games
    keep = (features["home_n_prior"] >= min_prior) & (features["away_n_prior"] >= min_prior)
    return features[keep].reset_index(drop=True)

def train_val_test_split(features, val_start, test_start):
    # split by date, so that the validation and test sets are later than the training set
    df = features.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # sort by date
    df =df.sort_values("Date").reset_index(drop=True)

    train = df[df["Date"] < val_start].reset_index(drop=True)
    val = df[(df["Date"] >= val_start) & (df["Date"] < test_start)].reset_index(drop=True)
    test = df[df["Date"] >= test_start].reset_index(drop=True)
    
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="merged_premier_league_data.csv")
    parser.add_argument("--output", default="features.csv")
    parser.add_argument("--val_start", default=VAL_START)
    parser.add_argument("--test_start", default=TEST_START)
    args = parser.parse_args()

    raw = pd.read_csv(args.input, usecols=REQUIRED_COLUMNS)
    features = build_features(raw)

    # split into train/val/test sets
    features = drop_cold_start(features, min_prior=5)
    train, val, test = train_val_test_split(features, args.val_start, args.test_start)

    features.to_csv(args.output, index=False, float_format="%.4f")
    print(f"wrote {len(features)} rows, {features.shape[1]} columns to {args.output}")


if __name__ == "__main__":
    main()
