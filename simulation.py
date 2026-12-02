import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from features import drop_cold_start, build_features, REQUIRED_COLUMNS

from logistic import (
    get_feature_columns,
    train_model,
    predict_probabilities
)


# Randomly sample a match outcome using the model's H/D/A probabilities
def simulate_match(probabilities):
    return np.random.choice(
        ["H", "D", "A"],
        p=probabilities
    )


# Award points according to Premier League scoring rules:
# wins earn 3 points, draws earn 1 point, and losses earn 0 points.
def update_points(points, home_team, away_team, result):
    if result == "H":
        points[home_team] += 3

    elif result == "D":
        points[home_team] += 1
        points[away_team] += 1

    elif result == "A":
        points[away_team] += 3


# Reconstruct the league standings using actual completed matches.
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
    # Copy starting points so each simulation begins with the same standings.
    points = starting_points.copy()

    for home_team, away_team, probabilities in fixtures:

        result = simulate_match(probabilities)

        update_points(
            points,
            home_team,
            away_team,
            result
        )

    # Randomly break ties because the classification model does not predict goal difference.
    standings = sorted(
        points,
        key=lambda team: (points[team], np.random.random()),
        reverse=True
    )

    return standings


# Simulate the remaining season n times to estimate each team's outcome probabilities.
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

    # Convert outcome frequencies into probabilities.
    results = {
        team: {
            "title": title_counts[team] / n,
            "top_four": top_four_counts[team] / n,
            "relegation": relegation_counts[team] / n
        }
        for team in starting_points
    }

    return results


# Generate future fixture features from pre-cutoff information to prevent data leakage.
def generate_future_features(history, remaining_matches):
    future_rows = [None] * len(remaining_matches)
    history = history[REQUIRED_COLUMNS].copy()

    # Batch fixtures with disjoint teams so dummy results cannot affect one another's
    # features, while reducing the number of feature-pipeline executions.
    batches = []
    for position, (_, match) in enumerate(remaining_matches.iterrows()):
        teams = {match["HomeTeam"], match["AwayTeam"]}
        for batch in batches:
            # Only add a fixture when neither team already appears in this batch.
            if teams.isdisjoint(batch["teams"]):
                batch["teams"].update(teams)
                batch["fixtures"].append((position, match))
                break
        else:
            batches.append({
                "teams": teams,
                "fixtures": [(position, match)]
            })

    for batch in batches:
        batch["fixtures"].sort(key=lambda item: item[1]["Date"])
        # Use dummy results, not actual future statistics; features are computed pre-match.
        placeholders = pd.DataFrame([
            {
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
            }
            for _, match in batch["fixtures"]
        ])
        # Append placeholders to the known historical matches.
        combined = pd.concat(
            [history, placeholders],
            ignore_index=True
        )
        # Reuse the existing rolling-statistics and Elo feature pipeline.
        features = build_features(combined)
        # Restore the original fixture order after the pipeline sorts by date.
        for (position, _), (_, row) in zip(
            batch["fixtures"],
            features.tail(len(batch["fixtures"])).iterrows()
        ):
            future_rows[position] = row

    return pd.DataFrame(future_rows).reset_index(drop=True)


# Season start, end and cutoff dates; season 2025 means the 2025/26 season.
def season_dates(season, cutoff=None):
    season_start = f"{season}-08-01"
    season_end = f"{season + 1}-08-01"
    if cutoff is None:
        cutoff = f"{season + 1}-01-01"
    if not season_start <= cutoff < season_end:
        raise ValueError(f"cutoff {cutoff} is not inside the {season}/{str(season + 1)[2:]} season")
    return season_start, season_end, cutoff


# Keep the default 2025/26 file name so other seasons never overwrite it.
def output_path(season):
    if season == 2025:
        return "simulation_results.csv"
    return f"simulation_results_{season}.csv"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", type=int, default=2025, help="start year, e.g. 2015 for 2015/16")
    parser.add_argument("--cutoff", default=None, help="simulate matches from this date on (default Jan 1)")
    args = parser.parse_args(argv)

    # Set random seed for reproducible simulation results.
    np.random.seed(42)

    # Load engineered features for model training.
    df = pd.read_csv("features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    # Load raw matches to preserve the complete fixture list.
    raw = pd.read_csv(
        "merged_premier_league_data.csv",
        usecols=REQUIRED_COLUMNS
    )
    raw["Date"] = pd.to_datetime(raw["Date"])
    season_start, season_end, cutoff = season_dates(args.season, args.cutoff)
    season = raw[
        (raw["Date"] >= season_start) &
        (raw["Date"] < season_end)
    ]
    # Separate completed and remaining matches at the simulation cutoff.
    completed_matches = season[season["Date"] < cutoff]
    remaining_matches = season[season["Date"] >= cutoff]

    # Identify participating teams and reconstruct their starting standings.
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

    # Train Logistic Regression exclusively on matches before the cutoff.
    training_data = df[df["Date"] < cutoff]
    training_data = drop_cold_start(
        training_data,
        min_prior=5
    )
    feature_columns = get_feature_columns(training_data)
    x_train = training_data[feature_columns]
    y_train = training_data["FTR"]
    model = train_model(x_train, y_train)

    history = raw[raw["Date"] < cutoff]
    print("\nGenerating future match features...")
    # Freeze historical form and Elo ratings at the simulation cutoff.
    future_features = generate_future_features(
        history,
        remaining_matches
    )
    # Predict H/D/A probabilities for each remaining fixture.
    probabilities = predict_probabilities(
        model,
        future_features[feature_columns]
    )
    print("Generated probabilities:", probabilities.shape)
    # Verify every fixture has three valid probabilities summing to one.
    assert probabilities.shape == (len(remaining_matches), 3)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert np.allclose(probabilities.sum(axis=1), 1.0)

    # Compare predicted match outcomes with the actual retrospective results.
    actual_results = remaining_matches["FTR"].to_numpy()
    predicted_results = np.array(["H", "D", "A"])[
        np.argmax(probabilities, axis=1)
    ]
    match_accuracy = accuracy_score(actual_results, predicted_results)
    # sklearn log_loss uses alphabetical class order, so convert H/D/A to A/D/H.
    match_log_loss = log_loss(
        actual_results,
        probabilities[:, [2, 1, 0]],
        labels=["A", "D", "H"]
    )
    print("\nRetrospective Match Evaluation")
    print(f"Accuracy: {match_accuracy:.4f}")
    print(f"Log Loss: {match_log_loss:.4f}")

    fixtures = []
    for i, match in future_features.iterrows():
        fixtures.append(
            (
                match["HomeTeam"],
                match["AwayTeam"],
                probabilities[i]
            )
        )
    print("\nFixtures to simulate:", len(fixtures))

    results = monte_carlo(
        fixtures,
        starting_points,
        n=10000
    )
    # Verify each simulated season has one champion, four top-four teams, and three relegated teams.
    assert np.isclose(
        sum(result["title"] for result in results.values()),
        1.0
    )
    assert np.isclose(
        sum(result["top_four"] for result in results.values()),
        4.0
    )
    assert np.isclose(
        sum(result["relegation"] for result in results.values()),
        3.0
    )

    # Reconstruct actual final standings using points, goal difference, and goals scored.
    actual_points = calculate_starting_points(season, teams)
    goal_difference = {team: 0 for team in teams}
    goals_for = {team: 0 for team in teams}
    for _, match in season.iterrows():
        home_goals = match["FTHG"]
        away_goals = match["FTAG"]
        goal_difference[match["HomeTeam"]] += home_goals - away_goals
        goal_difference[match["AwayTeam"]] += away_goals - home_goals
        goals_for[match["HomeTeam"]] += home_goals
        goals_for[match["AwayTeam"]] += away_goals
    actual_standings = sorted(
        teams,
        key=lambda team: (
            actual_points[team],
            goal_difference[team],
            goals_for[team]
        ),
        reverse=True
    )
    actual_rank = {
        team: rank
        for rank, team in enumerate(actual_standings, start=1)
    }

    results_df = pd.DataFrame.from_dict(results, orient="index")
    results_df.index.name = "Team"
    results_df["actual_rank"] = pd.Series(actual_rank)
    results_df["actual_points"] = pd.Series(actual_points)
    results_df["actual_title"] = results_df.index.map(
        lambda team: actual_rank[team] == 1
    )
    results_df["actual_top_four"] = results_df.index.map(
        lambda team: actual_rank[team] <= 4
    )
    results_df["actual_relegation"] = results_df.index.map(
        lambda team: actual_rank[team] > len(teams) - 3
    )
    print("\nRetrospective Standings Brier Scores")
    # Compare predicted event probabilities with actual outcomes; lower is better.
    for event in ("title", "top_four", "relegation"):
        brier_score = (
            results_df[event] - results_df[f"actual_{event}"].astype(float)
        ).pow(2).mean()
        print(f"{event.replace('_', ' ').title()}: {brier_score:.4f}")

    print("\nSeason Simulation Results")
    results_df = results_df.sort_values(
        "title",
        ascending=False
    )
    # Export probabilities and actual outcomes for visualization and reporting.
    results_df.to_csv(output_path(args.season))
    print(results_df)


if __name__ == "__main__":
    main()