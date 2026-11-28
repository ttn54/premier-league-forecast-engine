from pathlib import Path

import pandas as pd
import pytest

from evaluate import ODDS_COLUMNS
from features import REQUIRED_COLUMNS
from merge_clean import clean_matches, load_raw_csvs, merge_and_clean, standardize_team_name

DATA = Path(__file__).parent / "merged_premier_league_data.csv"


def test_standardize_team_name():
    assert standardize_team_name("  Arsenal ") == "Arsenal"
    assert standardize_team_name("Man Utd") == "Man United"
    assert standardize_team_name("Spurs") == "Tottenham"
    assert standardize_team_name("Nottingham Forest") == "Nott'm Forest"
    assert pd.isna(standardize_team_name(float("nan")))


def test_clean_matches_parses_mixed_uk_dates_and_sorts():
    df = pd.DataFrame(
        [
            {"Date": "24/05/2026", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 1, "FTAG": 2, "FTR": "A"},
            {"Date": "19/08/06", "HomeTeam": "Arsenal", "AwayTeam": "Aston Villa", "FTHG": 1, "FTAG": 1, "FTR": "D"},
            {"Date": "02/01/2015", "HomeTeam": "Liverpool", "AwayTeam": "Leicester", "FTHG": 2, "FTAG": 2, "FTR": "D"},
        ]
    )
    cleaned = clean_matches(df)
    assert list(cleaned["Date"]) == [
        pd.Timestamp("2006-08-19"),
        pd.Timestamp("2015-01-02"),
        pd.Timestamp("2026-05-24"),
    ]


def test_clean_matches_drops_incomplete_rows():
    df = pd.DataFrame(
        [
            {"Date": "15/08/2020", "HomeTeam": "Arsenal", "AwayTeam": "Fulham", "FTHG": 3, "FTAG": 0, "FTR": "H"},
            {"Date": "16/08/2020", "HomeTeam": None, "AwayTeam": "Chelsea", "FTHG": 1, "FTAG": 1, "FTR": "D"},
            {"Date": "17/08/2020", "HomeTeam": "Everton", "AwayTeam": "Leeds", "FTHG": None, "FTAG": 1, "FTR": "A"},
            {"Date": "not-a-date", "HomeTeam": "Wolves", "AwayTeam": "Burnley", "FTHG": 2, "FTAG": 0, "FTR": "H"},
        ]
    )
    cleaned = clean_matches(df)
    assert len(cleaned) == 1
    assert cleaned.loc[0, "HomeTeam"] == "Arsenal"


def test_clean_matches_strips_and_normalizes_teams():
    df = pd.DataFrame(
        [
            {"Date": "20/08/2022", "HomeTeam": " Man Utd ", "AwayTeam": " Spurs ", "FTHG": 2, "FTAG": 1, "FTR": "H"},
        ]
    )
    cleaned = clean_matches(df)
    assert cleaned.loc[0, "HomeTeam"] == "Man United"
    assert cleaned.loc[0, "AwayTeam"] == "Tottenham"


def test_merge_and_clean_reads_directory_and_writes_csv(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pd.DataFrame(
        [{"Date": "18/08/2018", "HomeTeam": "Chelsea", "AwayTeam": "Arsenal", "FTHG": 3, "FTAG": 2, "FTR": "H"}]
    ).to_csv(raw_dir / "E0_2018.csv", index=False)
    pd.DataFrame(
        [{"Date": "12/08/17", "HomeTeam": "Arsenal", "AwayTeam": "Leicester", "FTHG": 4, "FTAG": 3, "FTR": "H"}]
    ).to_csv(raw_dir / "E0_2017.csv", index=False)

    out_csv = tmp_path / "merged.csv"
    merged = merge_and_clean(raw_dir, out_csv)

    assert out_csv.exists()
    assert len(merged) == 2
    assert list(merged["Date"]) == [pd.Timestamp("2017-08-12"), pd.Timestamp("2018-08-18")]


def test_load_raw_csvs_raises_when_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_csvs(tmp_path)


def test_committed_merged_dataset_integrity():
    df = pd.read_csv(DATA, usecols=REQUIRED_COLUMNS + ODDS_COLUMNS)
    df["Date"] = pd.to_datetime(df["Date"])
    assert len(df) == 7600
    assert df["Date"].is_monotonic_increasing
    assert df["Date"].min() == pd.Timestamp("2006-08-19")
    assert df["Date"].max() == pd.Timestamp("2026-05-24")
    assert df[REQUIRED_COLUMNS + ODDS_COLUMNS].notna().all().all()
    assert (df["HomeTeam"] == df["HomeTeam"].str.strip()).all()
    assert (df["AwayTeam"] == df["AwayTeam"].str.strip()).all()
