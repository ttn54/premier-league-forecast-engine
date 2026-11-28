from pathlib import Path

import pandas as pd
import pytest

from features import REQUIRED_COLUMNS, drop_cold_start
from xg_features import (
    XG_ERA_START,
    build_xg_features,
    merge_xg_into_matches,
    normalize_team_name,
    split_feature_sets,
    xg_feature_columns,
)

ROOT = Path(__file__).parent
RAW_DATA = ROOT / "merged_premier_league_data.csv"
XG_DATA = ROOT / "xg_matches.csv"
FEATURES_XG = ROOT / "features_xg.csv"


def make_xg_matches(rows):
    # rows: date, home, away, hg, ag, hs, as_, hst, ast, hxg, axg
    df = pd.DataFrame(
        rows,
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HxG", "AxG"],
    )
    df["FTR"] = ["H" if h > a else "D" if h == a else "A" for h, a in zip(df.FTHG, df.FTAG)]
    return df[REQUIRED_COLUMNS + ["HxG", "AxG"]]


def test_normalize_team_name():
    assert normalize_team_name("Manchester City") == "Man City"
    assert normalize_team_name("Manchester United") == "Man United"
    assert normalize_team_name("Man Utd") == "Man United"
    assert normalize_team_name("Spurs") == "Tottenham"
    assert normalize_team_name("Nottingham Forest") == "Nott'm Forest"
    assert normalize_team_name("Wolverhampton Wanderers") == "Wolves"
    assert normalize_team_name("  Arsenal  ") == "Arsenal"


def test_merge_xg_exact_and_one_day_fallback():
    matches = pd.DataFrame(
        [
            {"Date": "2024-08-17", "HomeTeam": "Arsenal", "AwayTeam": "Wolves"},
            {"Date": "2024-08-18", "HomeTeam": "Chelsea", "AwayTeam": "Man City"},
        ]
    )
    xg = pd.DataFrame(
        [
            {"Date": "2024-08-17", "HomeTeam": "Arsenal", "AwayTeam": "Wolverhampton Wanderers", "HxG": 1.8, "AxG": 0.4},
            # Off by 1 day due to UTC/local date boundary
            {"Date": "2024-08-19", "HomeTeam": "Chelsea", "AwayTeam": "Manchester City", "HxG": 1.1, "AxG": 1.6},
        ]
    )
    merged = merge_xg_into_matches(matches, xg)
    assert len(merged) == 2
    assert merged["HxG"].tolist() == pytest.approx([1.8, 1.1])
    assert merged["AxG"].tolist() == pytest.approx([0.4, 1.6])


def test_xg_rolling_features_by_hand():
    m = make_xg_matches(
        [
            ("2020-08-15", "A", "B", 2, 0, 10, 4, 6, 1, 1.5, 0.5),
            ("2020-08-22", "B", "A", 1, 1, 8, 12, 3, 5, 0.8, 1.9),
            ("2020-09-04", "A", "B", 0, 3, 9, 9, 2, 4, 0.4, 2.6),
        ]
    )
    third = build_xg_features(m).iloc[2]
    # A prior matches: match 1 (xg_for=1.5, xg_against=0.5, gf=2 -> overperf=+0.5),
    #                  match 2 (xg_for=1.9, xg_against=0.8, gf=1 -> overperf=-0.9)
    assert third["home_xg_for_5"] == pytest.approx((1.5 + 1.9) / 2)
    assert third["home_xg_against_5"] == pytest.approx((0.5 + 0.8) / 2)
    assert third["home_xg_diff_5"] == pytest.approx(((1.5 - 0.5) + (1.9 - 0.8)) / 2)
    assert third["home_xg_overperf_5"] == pytest.approx((0.5 - 0.9) / 2)
    # A's only prior home match is match 1; B's only prior away match is match 1
    assert third["home_venue_xg_for_5"] == pytest.approx(1.5)
    assert third["home_venue_xg_against_5"] == pytest.approx(0.5)
    assert third["away_venue_xg_for_5"] == pytest.approx(0.5)
    assert third["away_venue_xg_against_5"] == pytest.approx(1.5)


def test_xg_own_result_not_in_own_features():
    m = make_xg_matches(
        [
            ("2020-08-15", "A", "B", 2, 0, 10, 4, 6, 1, 1.5, 0.5),
            ("2020-08-22", "B", "A", 1, 1, 8, 12, 3, 5, 0.8, 1.9),
            ("2020-09-04", "A", "B", 0, 3, 9, 9, 2, 4, 0.4, 2.6),
        ]
    )
    before = build_xg_features(m)
    changed = m.copy()
    changed.loc[2, ["FTHG", "FTAG", "FTR", "HxG", "AxG"]] = [7, 0, "H", 6.5, 0.01]
    after = build_xg_features(changed)
    cols = [c for c in before.columns if c not in ("FTHG", "FTAG", "FTR")]
    pd.testing.assert_series_equal(before.loc[2, cols], after.loc[2, cols])


def test_xg_later_matches_dont_change_earlier_rows():
    raw = pd.read_csv(RAW_DATA, usecols=REQUIRED_COLUMNS)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw[raw["Date"] >= XG_ERA_START].copy()
    xg = pd.read_csv(XG_DATA, parse_dates=["Date"])
    merged = merge_xg_into_matches(raw, xg).dropna(subset=["HxG", "AxG"]).reset_index(drop=True)

    full = build_xg_features(merged)
    cutoff = pd.Timestamp("2020-01-01")
    truncated = build_xg_features(merged[merged["Date"] < cutoff])
    earlier = full[full["Date"] < cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, truncated.reset_index(drop=True))


def test_xg_matches_and_features_have_no_nans():
    xg = pd.read_csv(XG_DATA, parse_dates=["Date"])
    assert len(xg) == 4560
    assert xg[["Date", "HomeTeam", "AwayTeam", "HxG", "AxG"]].notna().all().all()

    df = pd.read_csv(FEATURES_XG, parse_dates=["Date"])
    ready = drop_cold_start(df, min_prior=5)
    base_cols, all_cols = split_feature_sets(ready)
    assert len(all_cols) == len(base_cols) + 2 * len(xg_feature_columns())
    assert not ready[all_cols].isna().any().any()
