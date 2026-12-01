import numpy as np
import pandas as pd
import pytest

import simulation
from features import REQUIRED_COLUMNS, build_features


def make_matches(rows):
    matches = pd.DataFrame(
        rows,
        columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    )
    matches["Date"] = pd.to_datetime(matches["Date"])
    matches["FTR"] = [
        "H" if home > away else "D" if home == away else "A"
        for home, away in zip(matches["FTHG"], matches["FTAG"])
    ]
    matches["HS"] = 10
    matches["AS"] = 8
    matches["HST"] = 4
    matches["AST"] = 3
    return matches[REQUIRED_COLUMNS]


def make_placeholder(match):
    return pd.DataFrame([{
        "Date": match["Date"],
        "HomeTeam": match["HomeTeam"],
        "AwayTeam": match["AwayTeam"],
        "FTHG": 0,
        "FTAG": 0,
        "FTR": "D",
        "HS": 0,
        "AS": 0,
        "HST": 0,
        "AST": 0
    }])


def make_feature_data():
    history = make_matches([
        ("2024-08-01", "A", "B", 2, 0),
        ("2024-08-08", "C", "D", 1, 0),
        ("2024-08-15", "A", "C", 1, 1),
        ("2024-08-22", "B", "D", 2, 1),
        ("2024-09-01", "A", "D", 0, 1),
        ("2024-09-08", "B", "C", 1, 0),
    ])
    remaining = make_matches([
        ("2025-01-03", "A", "C", 3, 0),
        ("2025-01-05", "B", "D", 1, 1),
        ("2025-01-10", "A", "B", 0, 2),
    ])
    return history, remaining


def test_simulate_match_uses_home_draw_away_probabilities(monkeypatch):
    probabilities = [0.2, 0.3, 0.5]
    captured = {}

    def choose(outcomes, p):
        captured["outcomes"] = outcomes
        captured["probabilities"] = p
        return "D"

    monkeypatch.setattr(simulation.np.random, "choice", choose)

    assert simulation.simulate_match(probabilities) == "D"
    assert captured["outcomes"] == ["H", "D", "A"]
    assert captured["probabilities"] == probabilities


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ("H", {"Home": 3, "Away": 0}),
        ("D", {"Home": 1, "Away": 1}),
        ("A", {"Home": 0, "Away": 3}),
    ]
)
def test_update_points(result, expected):
    points = {"Home": 0, "Away": 0}

    simulation.update_points(points, "Home", "Away", result)

    assert points == expected


def test_calculate_starting_points_uses_actual_results():
    matches = pd.DataFrame([
        {"HomeTeam": "A", "AwayTeam": "B", "FTR": "H"},
        {"HomeTeam": "B", "AwayTeam": "C", "FTR": "D"},
        {"HomeTeam": "C", "AwayTeam": "A", "FTR": "A"},
    ])

    points = simulation.calculate_starting_points(
        matches,
        ["A", "B", "C", "D"]
    )

    assert points == {"A": 6, "B": 1, "C": 1, "D": 0}


def test_simulate_season_applies_match_results_and_preserves_starting_points(monkeypatch):
    outcomes = iter(["H", "A"])
    monkeypatch.setattr(
        simulation,
        "simulate_match",
        lambda probabilities: next(outcomes)
    )
    starting_points = {"A": 0, "B": 1, "C": 2, "D": 3}
    fixtures = [
        ("A", "B", [1, 0, 0]),
        ("C", "D", [0, 0, 1]),
    ]

    standings = simulation.simulate_season(fixtures, starting_points)

    assert standings == ["D", "A", "C", "B"]
    assert starting_points == {"A": 0, "B": 1, "C": 2, "D": 3}


def test_monte_carlo_counts_title_top_four_and_relegation(monkeypatch):
    orders = iter([
        ["A", "B", "C", "D", "E", "F"],
        ["B", "C", "D", "E", "F", "A"],
    ])
    monkeypatch.setattr(
        simulation,
        "simulate_season",
        lambda fixtures, starting_points: next(orders)
    )

    results = simulation.monte_carlo(
        [],
        {team: 0 for team in "ABCDEF"},
        n=2
    )

    assert results["A"] == {
        "title": 0.5,
        "top_four": 0.5,
        "relegation": 0.5
    }
    assert results["E"]["top_four"] == 0.5
    assert results["E"]["relegation"] == 1.0
    assert np.isclose(sum(row["title"] for row in results.values()), 1.0)
    assert np.isclose(sum(row["top_four"] for row in results.values()), 4.0)
    assert np.isclose(sum(row["relegation"] for row in results.values()), 3.0)


def test_future_features_ignore_actual_future_results():
    history, remaining = make_feature_data()
    changed_results = remaining.copy()
    changed_results[["FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]] = [
        9, 0, "H", 50, 0, 40, 0
    ]

    generated = simulation.generate_future_features(history, remaining)
    generated_with_changed_results = simulation.generate_future_features(
        history,
        changed_results
    )

    pd.testing.assert_frame_equal(generated, generated_with_changed_results)


def test_batched_future_features_match_independent_generation():
    history, remaining = make_feature_data()
    generated = simulation.generate_future_features(history, remaining)

    expected_rows = []
    for _, match in remaining.iterrows():
        combined = pd.concat(
            [history, make_placeholder(match)],
            ignore_index=True
        )
        expected_rows.append(build_features(combined).iloc[-1])
    expected = pd.DataFrame(expected_rows).reset_index(drop=True)

    pd.testing.assert_frame_equal(generated, expected)


def test_default_season_dates_match_the_report():
    assert simulation.season_dates(2025) == ("2025-08-01", "2026-08-01", "2026-01-01")
    assert simulation.output_path(2025) == "simulation_results.csv"


def test_other_seasons_get_their_own_file():
    assert simulation.season_dates(2015, "2016-03-01") == ("2015-08-01", "2016-08-01", "2016-03-01")
    assert simulation.output_path(2015) == "simulation_results_2015.csv"


def test_cutoff_outside_season_is_rejected():
    with pytest.raises(ValueError):
        simulation.season_dates(2015, "2017-01-01")
