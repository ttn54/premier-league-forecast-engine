from pathlib import Path

import pandas as pd
import pytest

from elo import compute_elo
from features import REQUIRED_COLUMNS, build_features, drop_cold_start, feature_columns

DATA = Path(__file__).parent / "merged_premier_league_data.csv"


def make_matches(rows):
    # rows: date, home, away, home goals, away goals, home shots, away shots, home sot, away sot
    df = pd.DataFrame(
        rows, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST"]
    )
    df["FTR"] = ["H" if h > a else "D" if h == a else "A" for h, a in zip(df.FTHG, df.FTAG)]
    return df[REQUIRED_COLUMNS]


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(DATA, usecols=REQUIRED_COLUMNS)


@pytest.fixture(scope="module")
def full(raw):
    return build_features(raw)


def test_later_matches_dont_change_earlier_rows(raw, full):
    cutoff = pd.Timestamp("2015-01-01")
    truncated = build_features(raw[pd.to_datetime(raw["Date"]) < cutoff])
    earlier = full[full["Date"] < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, truncated.reset_index(drop=True))


def test_own_result_not_in_own_features(raw, full):
    idx = 4000
    row = full.loc[idx]
    changed = raw.copy()
    mask = (
        (pd.to_datetime(changed["Date"]) == row["Date"])
        & (changed["HomeTeam"] == row["HomeTeam"])
        & (changed["AwayTeam"] == row["AwayTeam"])
    )
    assert mask.sum() == 1
    changed.loc[mask, ["FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]] = [9, 0, "H", 40, 0, 30, 0]
    after = build_features(changed)
    cols = [c for c in full.columns if c not in ("FTHG", "FTAG", "FTR")]
    pd.testing.assert_series_equal(full.loc[idx, cols], after.loc[idx, cols])


def test_no_nans_after_dropping_cold_starts(raw, full):
    assert len(full) == len(raw)
    assert full["Date"].is_monotonic_increasing
    ready = drop_cold_start(full, min_prior=5)
    assert 0.9 * len(full) < len(ready) < len(full)
    inputs = [c for c in ready.columns if c.startswith(("home_", "away_", "elo_"))]
    assert not ready[inputs].isna().any().any()


def test_rest_days_capped(full):
    assert full["home_rest_days"].max() <= 14
    assert full["away_rest_days"].min() >= 1


def test_rolling_features_by_hand():
    m = make_matches([
        ("2020-08-15", "A", "B", 2, 0, 10, 4, 6, 1),
        ("2020-08-22", "B", "A", 1, 1, 8, 12, 3, 5),
        ("2020-09-04", "A", "B", 0, 3, 9, 9, 2, 4),
    ])
    third = build_features(m).iloc[2]
    # A before match 3: points 3, 1 / goals for 2, 1 / shots 10, 12
    assert third["home_ppg_5"] == pytest.approx(2.0)
    assert third["home_gf_5"] == pytest.approx(1.5)
    assert third["home_shots_5"] == pytest.approx(11.0)
    # B before match 3: points 0, 1 / goals against 2, 1
    assert third["away_ppg_5"] == pytest.approx(0.5)
    assert third["away_ga_5"] == pytest.approx(1.5)
    # A's only earlier home game is match 1, B's only earlier away game is match 1
    assert third["home_venue_gf_5"] == pytest.approx(2.0)
    assert third["home_venue_shots_5"] == pytest.approx(10.0)
    assert third["away_venue_ga_5"] == pytest.approx(2.0)
    assert third["away_venue_shots_5"] == pytest.approx(4.0)
    assert third["home_rest_days"] == 13 and third["away_rest_days"] == 13
    assert third["home_n_prior"] == 2


def test_first_match_has_no_history():
    row = build_features(make_matches([("2020-08-15", "A", "B", 1, 0, 5, 5, 2, 2)])).iloc[0]
    assert row["home_n_prior"] == 0 and row["away_n_prior"] == 0
    assert pd.isna(row["home_ppg_5"]) and pd.isna(row["home_rest_days"])
    assert row["elo_home"] == 1500.0 and row["elo_away"] == 1500.0


def test_team_that_misses_a_season_starts_over():
    m = make_matches([
        ("2006-08-19", "A", "B", 1, 0, 5, 5, 2, 2),
        ("2007-08-18", "A", "B", 1, 0, 5, 5, 2, 2),
        ("2009-08-15", "A", "B", 1, 0, 5, 5, 2, 2),  # skipped 2008/09
    ])
    f = build_features(m)
    assert list(f["home_n_prior"]) == [0, 1, 0]
    assert pd.isna(f.loc[2, "home_ppg_5"])


def test_feature_column_names():
    f = build_features(make_matches([("2020-08-15", "A", "B", 1, 0, 5, 5, 2, 2)]))
    for side in ("home_", "away_"):
        assert [side + c for c in feature_columns()] == [c for c in f.columns if c.startswith(side)]


def test_elo_update_matches_hand_calculation():
    m = make_matches([
        ("2020-08-15", "A", "B", 1, 0, 5, 5, 2, 2),
        ("2020-08-22", "A", "B", 1, 0, 5, 5, 2, 2),
    ])
    e = compute_elo(m)
    expected = 1 / (1 + 10 ** (-60 / 400))
    change = 20 * (1 - expected)
    assert e.loc[0, "elo_exp_home"] == pytest.approx(expected)
    assert e.loc[1, "elo_home"] == pytest.approx(1500 + change)
    assert e.loc[1, "elo_away"] == pytest.approx(1500 - change)
    assert e.loc[1, "elo_diff"] == pytest.approx(2 * change)


def test_elo_goal_difference_multiplier():
    def home_gain(goals):
        m = make_matches([
            ("2020-08-15", "A", "B", goals, 0, 5, 5, 2, 2),
            ("2020-08-22", "A", "B", 1, 0, 5, 5, 2, 2),
        ])
        return compute_elo(m).loc[1, "elo_home"] - 1500

    assert home_gain(4) == pytest.approx(home_gain(1) * (11 + 4) / 8)


def test_elo_new_season_and_newcomers():
    m = make_matches([
        ("2020-08-15", "A", "B", 1, 0, 5, 5, 2, 2),
        ("2021-08-14", "A", "C", 1, 0, 5, 5, 2, 2),  # B is gone, C is promoted
    ])
    e = compute_elo(m)
    expected = 1 / (1 + 10 ** (-60 / 400))
    a_rating = 1500 + 20 * (1 - expected)
    assert e.loc[1, "elo_home"] == pytest.approx(a_rating + 0.25 * (1500 - a_rating))
    assert e.loc[1, "elo_away"] == 1400.0
