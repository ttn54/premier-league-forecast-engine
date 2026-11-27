import numpy as np
import pandas as pd

from logistic import (
    get_feature_columns,
    train_model,
    predict_probabilities
)
def simulate_match(probabilities):
    return np.random.choice(
        ["H", "D", "A"],
        p=probabilities
    )

def update_points(points, home_team, away_team, result):
    if result == "H":
        points[home_team] += 3

    elif result == "D":
        points[home_team] += 1
        points[away_team] += 1

    elif result == "A":
        points[away_team] += 3


def calculate_starting_points(completed_matches, teams):
    points = {team: 0 for team in teams}
    for _, match in completed_matches.iterrows():
        update_points(
            points,
            match["HomeTeam"],
            match["AwayTeam"],
            match["FTR"]
        )
    return points


def simulate_season(fixtures, starting_points):
    points = starting_points.copy()

    for home_team, away_team, probabilities in fixtures:

        result = simulate_match(probabilities)

        update_points(
            points,
            home_team,
            away_team,
            result
        )

    standings = sorted(
        points,
        key=lambda team: (points[team], np.random.random()),
        reverse=True
    )

    return standings

def monte_carlo(fixtures, starting_points, n=10000):

    title_counts = {
        team: 0 for team in starting_points
    }

    top_four_counts = {
        team: 0 for team in starting_points
    }

    relegation_counts = {
        team: 0 for team in starting_points
    }

    for i in range(n):

        standings = simulate_season(
            fixtures,
            starting_points
        )

        # Count title winners
        winner = standings[0]
        title_counts[winner] += 1

        # Count top-four finishes
        for team in standings[:4]:
            top_four_counts[team] += 1

        # Count relegations
        for team in standings[-3:]:
            relegation_counts[team] += 1

    results = {
        team: {
            "title": title_counts[team] / n,
            "top_four": top_four_counts[team] / n,
            "relegation": relegation_counts[team] / n
        }
        for team in starting_points
    }

    return results

def main():
    df = pd.read_csv("features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    season_start = "2025-08-01"
    season_end = "2026-08-01"
    cutoff = "2026-01-01"
    season = df[
        (df["Date"] >= season_start) &
        (df["Date"] < season_end)
    ]
    completed_matches = season[season["Date"] < cutoff]
    remaining_matches = season[season["Date"] >= cutoff]

    teams = sorted(
        set(season["HomeTeam"]) |
        set(season["AwayTeam"])
    )
    starting_points = calculate_starting_points(
        completed_matches,
        teams
    )
    print("Number of teams:", len(teams))
    print("Completed matches:", len(completed_matches))
    print("Remaining matches:", len(remaining_matches))

    print("\nStarting Standings")
    for team in sorted(
        starting_points,
        key=starting_points.get,
        reverse=True
    ):
        print(f"{team}: {starting_points[team]}")

    fixtures = []
    for _, match in remaining_matches.iterrows():
        fixtures.append(
            (
                match["HomeTeam"],
                match["AwayTeam"],
                [0.45, 0.25, 0.30]
            )
        )
    print("\nFixtures to simulate:", len(fixtures))

    results = monte_carlo(
        fixtures,
        starting_points,
        n=10000
    )

    print("\nSeason Simulation Results")

    for team, probabilities in results.items():
        print(team)
        print(f"  Title: {probabilities['title']:.2%}")
        print(f"  Top Four: {probabilities['top_four']:.2%}")
        print(f"  Relegation: {probabilities['relegation']:.2%}")


if __name__ == "__main__":
    main()