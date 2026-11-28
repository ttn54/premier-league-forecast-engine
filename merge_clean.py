"""Merge and clean raw Premier League season CSVs from Football-Data.co.uk.

Reads all season CSV files from `data/` (e.g. E0_2006.csv through E0_2025.csv),
parses mixed UK date formats, drops incomplete match rows, standardizes team
names, sorts matches chronologically, and writes `merged_premier_league_data.csv`.
"""

import argparse
from pathlib import Path

import pandas as pd

CRITICAL_COLUMNS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]

TEAM_NAME_FIXES = {
    "Man Utd": "Man United",
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Spurs": "Tottenham",
    "Tottenham Hotspur": "Tottenham",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Queens Park Rangers": "QPR",
    "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
}


def standardize_team_name(name):
    if pd.isna(name):
        return name
    cleaned = str(name).strip()
    return TEAM_NAME_FIXES.get(cleaned, cleaned)


def load_raw_csvs(data_dir="data"):
    """Load and concatenate all season CSV files from `data_dir`."""
    files = sorted(Path(data_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}/'. Download Premier League season CSVs "
            "(E0.csv) from https://www.football-data.co.uk/englandm.php into data/."
        )
    frames = [pd.read_csv(file, encoding="unicode_escape", low_memory=False) for file in files]
    return pd.concat(frames, ignore_index=True)


def clean_matches(df):
    """Parse UK dates, drop incomplete matches, standardize team names, and sort by date."""
    cleaned = df.copy()

    # dayfirst=True handles UK date formats across 20 seasons (DD/MM/YY and DD/MM/YYYY)
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], dayfirst=True, format="mixed", errors="coerce")

    # Drop rows where a match hasn't happened or critical fields are missing
    required = [c for c in CRITICAL_COLUMNS if c in cleaned.columns]
    cleaned = cleaned.dropna(subset=required).copy()

    # Strip whitespace and standardize team names
    cleaned["HomeTeam"] = cleaned["HomeTeam"].map(standardize_team_name)
    cleaned["AwayTeam"] = cleaned["AwayTeam"].map(standardize_team_name)

    cleaned = cleaned.sort_values(by="Date", kind="stable").reset_index(drop=True)
    return cleaned


def merge_and_clean(data_dir="data", output_path=None):
    """Load raw season CSVs, clean them, and optionally save to `output_path`."""
    raw = load_raw_csvs(data_dir)
    merged = clean_matches(raw)
    if output_path is not None:
        merged.to_csv(output_path, index=False)
    return merged


def main():
    parser = argparse.ArgumentParser(
        description="Merge and clean raw Football-Data.co.uk Premier League season CSVs."
    )
    parser.add_argument("--data-dir", default="data", help="Directory containing raw season CSVs.")
    parser.add_argument(
        "--output",
        default="merged_premier_league_data.csv",
        help="Path to save the merged and cleaned CSV.",
    )
    args = parser.parse_args()

    merged_df = merge_and_clean(args.data_dir, args.output)
    print(f"Successfully merged and cleaned {len(merged_df)} matches -> {args.output}")


if __name__ == "__main__":
    main()
