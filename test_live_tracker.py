from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import REQUIRED_COLUMNS, build_features
from live_tracker import (
    build_upcoming_features,
    per_match_log_loss,
    remaining_round_robin_fixtures,
)
from xg_features import build_xg_features

ROOT = Path(__file__).parent
LIVE_DIR = ROOT / "live_2026_27"


def make_history(rows):
    df = pd.DataFrame(
        rows,
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HxG", "AxG"],
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df["FTR"] = ["H" if h > a else "D" if h == a else "A" for h, a in zip(df.FTHG, df.FTAG)]
    df["HS"], df["AS"], df["HST"], df["AST"] = 12, 8, 5, 3
    return df[REQUIRED_COLUMNS + ["HxG", "AxG"]]


def test_remaining_round_robin_fixtures():
    completed = pd.DataFrame(
        [
            {"Date": "2026-08-22", "HomeTeam": "A", "AwayTeam": "B"},
            {"Date": "2026-08-22", "HomeTeam": "C", "AwayTeam": "D"},
            {"Date": "2026-08-29", "HomeTeam": "B", "AwayTeam": "A"},
        ]
    )
    rem = remaining_round_robin_fixtures(completed)
    # 4 teams -> 4*3 = 12 total double-round-robin matches; 3 played -> 9 remaining
    assert len(rem) == 9
    pairs = set(zip(rem["HomeTeam"], rem["AwayTeam"]))
    assert ("A", "B") not in pairs
    assert ("C", "D") not in pairs
    assert ("B", "A") not in pairs
    assert ("D", "C") in pairs
    assert all(h != a for h, a in pairs)


@pytest.mark.parametrize("use_xg", [False, True])
def test_build_upcoming_features_matches_independent_and_no_leakage(use_xg):
    history = make_history(
        [
            ("2026-08-21", "A", "B", 2, 0, 1.9, 0.6),
            ("2026-08-22", "C", "D", 1, 1, 1.1, 1.0),
            ("2026-08-29", "B", "C", 0, 2, 0.5, 2.1),
            ("2026-08-30", "D", "A", 1, 2, 0.9, 1.8),
        ]
    )
    upcoming = pd.DataFrame(
        [
            {"Date": pd.Timestamp("2026-09-12"), "HomeTeam": "A", "AwayTeam": "C"},
            {"Date": pd.Timestamp("2026-09-12"), "HomeTeam": "B", "AwayTeam": "D"},
            {"Date": pd.Timestamp("2026-09-19"), "HomeTeam": "C", "AwayTeam": "A"},
        ]
    )
    batched = build_upcoming_features(history, upcoming, use_xg=use_xg)
    assert len(batched) == 3

    # Verify each row matches computing that fixture independently on top of history
    expected = []
    cols = REQUIRED_COLUMNS + (["HxG", "AxG"] if use_xg else [])
    for _, fix in upcoming.iterrows():
        placeholder = {
            "Date": fix["Date"],
            "HomeTeam": fix["HomeTeam"],
            "AwayTeam": fix["AwayTeam"],
            "FTHG": 0,
            "FTAG": 0,
            "FTR": "D",
            "HS": 0,
            "AS": 0,
            "HST": 0,
            "AST": 0,
        }
        if use_xg:
            placeholder["HxG"] = 0.0
            placeholder["AxG"] = 0.0
        combined = pd.concat([history[cols], pd.DataFrame([placeholder])], ignore_index=True)
        feat = build_xg_features(combined) if use_xg else build_features(combined)
        expected.append(feat.iloc[-1])

    pd.testing.assert_frame_equal(batched, pd.DataFrame(expected).reset_index(drop=True))


def test_per_match_log_loss():
    losses = per_match_log_loss(["H", "D", "A"], [[0.5, 0.3, 0.2], [0.2, 0.4, 0.4], [0.1, 0.1, 0.8]])
    assert losses == pytest.approx([-np.log(0.5), -np.log(0.4), -np.log(0.8)])


def test_live_2026_27_outputs_are_valid():
    log_df = pd.read_csv(LIVE_DIR / "predictions_log.csv")
    assert len(log_df) >= 100
    assert (pd.to_datetime(log_df["Date"]) >= pd.Timestamp("2026-08-01")).all()
    for prefix in ("base", "xg", "b365"):
        probs = log_df[[f"{prefix}_prob_H", f"{prefix}_prob_D", f"{prefix}_prob_A"]].to_numpy()
        assert np.isfinite(probs).all()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    upcoming = pd.read_csv(LIVE_DIR / "upcoming_predictions.csv")
    assert len(upcoming) > 0
    for prefix in ("base", "xg"):
        probs = upcoming[[f"{prefix}_prob_H", f"{prefix}_prob_D", f"{prefix}_prob_A"]].to_numpy()
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-3)

    forecast = pd.read_csv(LIVE_DIR / "season_forecast_2026_27.csv")
    assert len(forecast) == 20
    assert np.isclose(forecast["title"].sum(), 1.0, atol=1e-2)
    assert np.isclose(forecast["top_four"].sum(), 4.0, atol=1e-2)
    assert np.isclose(forecast["relegation"].sum(), 3.0, atol=1e-2)
