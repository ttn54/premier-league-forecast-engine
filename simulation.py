import numpy as np
import pandas as pd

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

fixtures = [
    ("Arsenal", "Chelsea", [0.5, 0.2, 0.3]),
    ("Liverpool", "Arsenal", [0.4, 0.3, 0.3]),
    ("Chelsea", "Liverpool", [0.3, 0.2, 0.5])
]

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
    starting_points = {
        "Arsenal": 0,
        "Chelsea": 0,
        "Liverpool": 0
    }

    results = monte_carlo(
        fixtures,
        starting_points,
        n=10000
    )

    print("Title Probabilities")

    for team, probabilities in results.items():
        print(team)
        print(f"  Title: {probabilities['title']:.2%}")
        print(f"  Top Four: {probabilities['top_four']:.2%}")
        print(f"  Relegation: {probabilities['relegation']:.2%}")


if __name__ == "__main__":
    main()