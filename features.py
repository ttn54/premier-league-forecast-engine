"""Leak-free pre-match features for the Premier League match predictor.

`build_features` turns the cleaned match table (one row per match, as produced
by merge_clean.py) into one row of model inputs per match. Every feature for a
match is computed from matches played *before* it: rolling windows are shifted
by one game, rest days look backwards, and Elo ratings are taken before the
match is recorded. Nothing from the match's own result is used as an input.

Features exist for both sides, prefixed `home_` and `away_`:

  ppg_N, gf_N, ga_N, shots_N, sot_N
      Averages over the team's last N matches (points per game, goals for and
      against, shots, shots on target), at home or away. N is in `WINDOWS`.
  venue_ppg_N, venue_gf_N, venue_ga_N, venue_shots_N, venue_sot_N
      The same averages over the last `VENUE_WINDOW` matches *at the same
      venue*: the home side's recent home games, the away side's recent away
      games (the home/away split).
  rest_days
      Days since the team's previous match, capped at `REST_CAP_DAYS` so the
      summer break reads as "fully rested" instead of a huge outlier.
  n_prior
      How many Premier League matches the team has played before this one in
      its current stint (see below). Rolling averages use however many games
      exist so far (min 1) and are NaN when n_prior is 0; use `drop_cold_start`
      to skip thin histories.

Plus the Elo columns from elo.py (elo_home, elo_away, elo_diff, elo_exp_home).
Windows run straight across season boundaries, so early-season rows describe
the end of the previous season. A team's history restarts if it misses a
whole season (relegated, then promoted back), so a returning team starts
cold, like a newly promoted one.

Run `python features.py` to write features.csv from merged_premier_league_data.csv.
"""

from __future__ import annotations

import argparse

import pandas as pd

from elo import compute_elo

REQUIRED_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]
ID_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

WINDOWS = (5, 10)
VENUE_WINDOW = 5
REST_CAP_DAYS = 14

# Feature name -> per-match column in the team-match table.
STATS = {"ppg": "pts", "gf": "gf", "ga": "ga", "shots": "shots", "sot": "sot"}


def feature_columns(windows=WINDOWS, venue_window=VENUE_WINDOW) -> list[str]:
    """Per-team feature names (before the home_/away_ prefix)."""
    return (
        [f"{name}_{w}" for w in windows for name in STATS]
        + [f"venue_{name}_{venue_window}" for name in STATS]
        + ["rest_days", "n_prior"]
    )


def _team_match_table(m: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, in chronological order."""
    home = pd.DataFrame(
        {
            "match_id": m.index,
            "Date": m["Date"],
            "team": m["HomeTeam"],
            "is_home": True,
            "gf": m["FTHG"],
            "ga": m["FTAG"],
            "shots": m["HS"],
            "sot": m["HST"],
        }
    )
    away = pd.DataFrame(
        {
            "match_id": m.index,
            "Date": m["Date"],
            "team": m["AwayTeam"],
            "is_home": False,
            "gf": m["FTAG"],
            "ga": m["FTHG"],
            "shots": m["AS"],
            "sot": m["AST"],
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    long["pts"] = 3.0 * (long["gf"] > long["ga"]) + 1.0 * (long["gf"] == long["ga"])
    return long.sort_values(["Date", "match_id"], kind="stable").reset_index(drop=True)


def _add_spells(long: pd.DataFrame) -> None:
    """Label each team's consecutive Premier League stints ('spells').

    A new spell starts when a team skips at least one whole season (relegated,
    then promoted back). History is not carried across spells, so a returning
    team's form window never reaches back to matches from years earlier; this
    matches how elo.py restarts returning teams at the newcomer rating.
    """
    season = long["Date"].dt.year - (long["Date"].dt.month < 8).astype(int)
    previous = season.groupby(long["team"]).shift(1)
    new_spell = previous.isna() | (season - previous > 1)
    long["spell"] = new_spell.astype(int).groupby(long["team"]).cumsum()


def _past_mean(series: pd.Series, window: int) -> pd.Series:
    """Mean of the previous `window` values; the current value is never included."""
    return series.shift(1).rolling(window, min_periods=1).mean()


def _add_rolling(long: pd.DataFrame, keys, window: int, prefix: str = "") -> None:
    grouped = long.groupby(keys, sort=False)
    for name, column in STATS.items():
        long[f"{prefix}{name}_{window}"] = grouped[column].transform(
            lambda s: _past_mean(s, window)
        )


def build_features(
    matches: pd.DataFrame,
    windows=WINDOWS,
    venue_window: int = VENUE_WINDOW,
    elo_kwargs: dict | None = None,
) -> pd.DataFrame:
    """One row of pre-match features per match, sorted by date.

    `matches` needs the columns in REQUIRED_COLUMNS. The result keeps the
    identifying columns and the final result (FTHG, FTAG, FTR) as labels,
    followed by the home_/away_ features and the Elo columns.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"matches is missing required columns: {missing}")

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


def drop_cold_start(features: pd.DataFrame, min_prior: int = 5) -> pd.DataFrame:
    """Keep matches where both teams already have at least `min_prior` earlier matches."""
    keep = (features["home_n_prior"] >= min_prior) & (features["away_n_prior"] >= min_prior)
    return features[keep].reset_index(drop=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Build pre-match features and Elo ratings.")
    parser.add_argument("--input", default="merged_premier_league_data.csv")
    parser.add_argument("--output", default="features.csv")
    args = parser.parse_args(argv)

    raw = pd.read_csv(args.input, usecols=REQUIRED_COLUMNS)
    features = build_features(raw)
    features.to_csv(args.output, index=False, float_format="%.4f")
    print(f"Wrote {len(features)} matches x {features.shape[1]} columns to {args.output}.")


if __name__ == "__main__":
    main()
