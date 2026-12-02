import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_probabilities(df, event, title, filename):
    # Sort teams by predicted probability
    data = df.sort_values(event, ascending=True)

    # Green indicates teams that actually achieved the outcome
    colors = [
        "seagreen" if actual else "steelblue"
        for actual in data[f"actual_{event}"]
    ]

    fig, ax = plt.subplots(figsize=(10, 8))

    bars = ax.barh(
        data["Team"],
        data[event] * 100,
        color=colors
    )

    # Display probability beside each bar
    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4,
        fontsize=9
    )

    ax.set_title(
        title + "\nForecast as of Jan 1, 2026 | 10,000 simulations"
    )
    ax.set_xlabel("Predicted Probability (%)")
    ax.set_xlim(0, 112)

    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

    # Explain the color scheme
    from matplotlib.patches import Patch

    ax.legend(
        handles=[
            Patch(color="seagreen", label="Actual outcome"),
            Patch(color="steelblue", label="Other teams")
        ],
        loc="lower right"
    )

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close()


def main():
    df = pd.read_csv("simulation_results.csv")

    # Create results directory if it does not exist
    Path("results").mkdir(exist_ok=True)

    plot_probabilities(
        df,
        "title",
        "2025/26 Premier League Title Probabilities",
        "results/simulation_title.png"
    )

    plot_probabilities(
        df,
        "top_four",
        "2025/26 Premier League Top Four Probabilities",
        "results/simulation_top_four.png"
    )

    plot_probabilities(
        df,
        "relegation",
        "2025/26 Premier League Relegation Probabilities",
        "results/simulation_relegation.png"
    )

    print("Saved all three simulation plots to results/")


if __name__ == "__main__":
    main()