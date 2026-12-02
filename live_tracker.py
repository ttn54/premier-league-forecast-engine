"""Live 2026/27 Premier League prediction tracker and live season forecast.

Fetches the current 2026/27 Premier League results (including HxG/AxG and Bet365 odds)
and upcoming fixtures from Football-Data.co.uk, tracks pre-match predictions across all
completed 2026/27 matches against the Always-Home baseline and Bet365 odds, generates
predictions for the upcoming matchweek, and runs a live 2026/27 Monte Carlo season
forecast for title, top-four, and relegation probabilities.

Usage:
    python3 live_tracker.py --refresh   # fetch latest 2026/27 results & fixtures
    python3 live_tracker.py             # run from saved snapshots in live_2026_27/
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import CLASSES, ODDS_COLUMNS, baseline_probs, hda_probs, odds_to_probs, predict, score
from features import REQUIRED_COLUMNS, build_features, drop_cold_start
from simulation import calculate_starting_points, monte_carlo
from xg_features import (
    XG_ERA_START,
    build_xg_features,
    merge_xg_into_matches,
    normalize_team_name,
    split_feature_sets,
)

RESULTS_2627_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
SEASON_2627_START = "2026-08-01"


def fetch_2627_results(url=RESULTS_2627_URL):
    """Download and clean completed 2026/27 Premier League matches from Football-Data.co.uk."""
    df = pd.read_csv(url, encoding="utf-8-sig")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]).copy()
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed").dt.normalize()
    df["HomeTeam"] = df["HomeTeam"].map(normalize_team_name)
    df["AwayTeam"] = df["AwayTeam"].map(normalize_team_name)
    for col in ["FTHG", "FTAG", "HS", "AS", "HST", "AST"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["HxG", "AxG"] + ODDS_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("Date", kind="stable").reset_index(drop=True)


def fetch_upcoming_epl_fixtures(url=FIXTURES_URL):
    """Download upcoming Premier League (Div == 'E0') fixtures from Football-Data.co.uk."""
    df = pd.read_csv(url, encoding="utf-8-sig")
    epl = df[df["Div"] == "E0"].dropna(subset=["Date", "HomeTeam", "AwayTeam"]).copy()
    epl["Date"] = pd.to_datetime(epl["Date"], dayfirst=True, format="mixed").dt.normalize()
    epl["HomeTeam"] = epl["HomeTeam"].map(normalize_team_name)
    epl["AwayTeam"] = epl["AwayTeam"].map(normalize_team_name)
    for col in ODDS_COLUMNS:
        if col in epl.columns:
            epl[col] = pd.to_numeric(epl[col], errors="coerce")
    keep = ["Date", "HomeTeam", "AwayTeam"] + [c for c in ["Time"] + ODDS_COLUMNS if c in epl.columns]
    return epl[keep].sort_values("Date", kind="stable").reset_index(drop=True)


def fit_live_logistic(train_df, cols):
    """Fit a CV-regularized, median-imputed Logistic Regression on pre-2026/27 history."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegressionCV(
            Cs=[0.01, 0.05, 0.1, 0.5, 1.0, 10.0],
            cv=5,
            scoring="neg_log_loss",
            max_iter=1000,
        ),
    )
    model.fit(train_df[cols], train_df["FTR"])
    return model


def build_upcoming_features(history, fixtures, use_xg=False):
    """Compute leakage-free pre-match features for upcoming fixtures using disjoint-team batches."""
    if fixtures.empty:
        return pd.DataFrame()

    cols_needed = REQUIRED_COLUMNS + (["HxG", "AxG"] if use_xg else [])
    hist = history[cols_needed].copy()
    hist["Date"] = pd.to_datetime(hist["Date"])

    batches = []
    for pos, (_, fix) in enumerate(fixtures.iterrows()):
        teams = {fix["HomeTeam"], fix["AwayTeam"]}
        for batch in batches:
            if teams.isdisjoint(batch["teams"]):
                batch["teams"].update(teams)
                batch["fixtures"].append((pos, fix))
                break
        else:
            batches.append({"teams": teams, "fixtures": [(pos, fix)]})

    rows = [None] * len(fixtures)
    for batch in batches:
        batch["fixtures"].sort(key=lambda item: pd.to_datetime(item[1]["Date"]))
        placeholders = []
        for _, fix in batch["fixtures"]:
            entry = {
                "Date": pd.to_datetime(fix["Date"]),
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
                entry["HxG"] = 0.0
                entry["AxG"] = 0.0
            placeholders.append(entry)
        combined = pd.concat([hist, pd.DataFrame(placeholders)], ignore_index=True)
        feats = build_xg_features(combined) if use_xg else build_features(combined)
        for (pos, _), (_, row) in zip(batch["fixtures"], feats.tail(len(batch["fixtures"])).iterrows()):
            rows[pos] = row

    return pd.DataFrame(rows).reset_index(drop=True)


def remaining_round_robin_fixtures(completed_2627, start_date=None):
    """Return every unplayed (HomeTeam, AwayTeam) pairing in the 20-team double round-robin."""
    teams = sorted(set(completed_2627["HomeTeam"]) | set(completed_2627["AwayTeam"]))
    played = set(zip(completed_2627["HomeTeam"], completed_2627["AwayTeam"]))
    ref_date = (
        pd.to_datetime(start_date)
        if start_date is not None
        else pd.to_datetime(completed_2627["Date"]).max() + pd.Timedelta(days=7)
    )
    remaining = [
        {"Date": ref_date, "HomeTeam": h, "AwayTeam": a}
        for h in teams
        for a in teams
        if h != a and (h, a) not in played
    ]
    return pd.DataFrame(remaining)


def per_match_log_loss(y_true, probs):
    """Return the individual negative log-likelihood for each match."""
    probs = np.asarray(probs, dtype=float)
    idx = np.array([CLASSES.index(r) for r in y_true])
    p_true = np.clip(probs[np.arange(len(y_true)), idx], 1e-15, 1.0)
    return -np.log(p_true)


def plot_live_tracking(log_df, path):
    """Plot cumulative accuracy and cumulative log loss across completed 2026/27 matches."""
    n = np.arange(1, len(log_df) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    series = [
        ("Always home (baseline)", log_df["baseline_correct"], log_df["baseline_log_loss"], "--"),
        ("Logistic regression", log_df["base_correct"], log_df["base_log_loss"], "-"),
        ("Logistic regression (+ xG)", log_df["xg_correct"], log_df["xg_log_loss"], "-"),
        ("Bookmaker (Bet365)", log_df["b365_correct"], log_df["b365_log_loss"], ":"),
    ]

    for label, correct, ll, style in series:
        axes[0].plot(n, correct.expanding().mean(), linestyle=style, linewidth=2, label=label)
        axes[1].plot(n, ll.expanding().mean(), linestyle=style, linewidth=2, label=label)

    axes[0].set_title(f"2026/27 Live Cumulative Accuracy ({len(log_df)} matches)")
    axes[0].set_xlabel("Completed 2026/27 matches")
    axes[0].set_ylabel("Cumulative accuracy")
    axes[0].set_ylim(0.25, 0.85)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8.5)

    axes[1].set_title(f"2026/27 Live Cumulative Log Loss ({len(log_df)} matches)")
    axes[1].set_xlabel("Completed 2026/27 matches")
    axes[1].set_ylabel("Cumulative log loss (lower is better)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_upcoming_predictions(upcoming_df, path, title=None):
    """Plot stacked H/D/A probability bars for upcoming 2026/27 fixtures."""
    if upcoming_df.empty:
        return
    df = upcoming_df.iloc[::-1].reset_index(drop=True)
    labels = [f"{r['HomeTeam']} vs {r['AwayTeam']} ({str(r['Date'])[:10]})" for _, r in df.iterrows()]
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(9.5, max(4.2, 0.48 * len(df) + 1.2)))
    p_h = df["xg_prob_H"].to_numpy()
    p_d = df["xg_prob_D"].to_numpy()
    p_a = df["xg_prob_A"].to_numpy()

    ax.barh(y, p_h, color="#2563eb", label="Home win (H)")
    ax.barh(y, p_d, left=p_h, color="#94a3b8", label="Draw (D)")
    ax.barh(y, p_a, left=p_h + p_d, color="#dc2626", label="Away win (A)")

    for i in range(len(df)):
        ax.text(p_h[i] / 2, i, f"{p_h[i]:.0%}", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(p_h[i] + p_d[i] / 2, i, f"{p_d[i]:.0%}", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax.text(p_h[i] + p_d[i] + p_a[i] / 2, i, f"{p_a[i]:.0%}", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Predicted outcome probability (Logistic Regression + xG)")
    if title is None:
        dates = pd.to_datetime(upcoming_df["Date"])
        title = f"2026/27 predictions made before kickoff ({dates.min():%b %d} to {dates.max():%b %d}, {dates.max():%Y})"
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_live_tracking(
    raw_path="merged_premier_league_data.csv",
    xg_matches_path="xg_matches.csv",
    live_dir="live_2026_27",
    results_dir="results",
    refresh=False,
    n_sims=10000,
):
    live = Path(live_dir)
    live.mkdir(exist_ok=True)
    results_path = live / "epl_2026_27_results.csv"
    fixtures_path = live / "upcoming_fixtures.csv"

    if refresh or not results_path.exists():
        completed_2627 = fetch_2627_results()
        completed_2627.to_csv(results_path, index=False)
        print(f"Downloaded {len(completed_2627)} completed 2026/27 matches -> {results_path}")
    else:
        completed_2627 = pd.read_csv(results_path, parse_dates=["Date"])

    if refresh or not fixtures_path.exists():
        upcoming_fixtures = fetch_upcoming_epl_fixtures()
        upcoming_fixtures.to_csv(fixtures_path, index=False)
        print(f"Downloaded {len(upcoming_fixtures)} upcoming 2026/27 fixtures -> {fixtures_path}")
    else:
        upcoming_fixtures = pd.read_csv(fixtures_path, parse_dates=["Date"])

    # Filter out any fixture that already appears in completed results
    played_pairs = set(zip(completed_2627["HomeTeam"], completed_2627["AwayTeam"]))
    upcoming_fixtures = upcoming_fixtures[
        ~upcoming_fixtures.apply(lambda r: (r["HomeTeam"], r["AwayTeam"]) in played_pairs, axis=1)
    ].reset_index(drop=True)

    # 1. Load historical data strictly before 2026/27
    hist_raw = pd.read_csv(raw_path, usecols=REQUIRED_COLUMNS)
    hist_raw["Date"] = pd.to_datetime(hist_raw["Date"])
    hist_raw = hist_raw[hist_raw["Date"] < SEASON_2627_START].copy()

    # Build combined base features (2006/07–2026/27) — strictly pre-match via shift(1)
    combined_base = pd.concat(
        [hist_raw[REQUIRED_COLUMNS], completed_2627[REQUIRED_COLUMNS]], ignore_index=True
    )
    feats_base = build_features(combined_base)
    base_cols = [c for c in feats_base.columns if c.startswith(("home_", "away_", "elo_"))]

    train_base = drop_cold_start(feats_base[feats_base["Date"] < SEASON_2627_START], min_prior=5)
    live_base = feats_base[feats_base["Date"] >= SEASON_2627_START].reset_index(drop=True)
    base_model = fit_live_logistic(train_base, base_cols)

    # 2. Build combined xG features (2014/15–2026/27)
    xg_hist = pd.read_csv(xg_matches_path, parse_dates=["Date"])
    hist_xg_era = merge_xg_into_matches(hist_raw[hist_raw["Date"] >= XG_ERA_START], xg_hist)
    hist_xg_era = hist_xg_era.dropna(subset=["HxG", "AxG"]).reset_index(drop=True)

    combined_xg = pd.concat(
        [hist_xg_era[REQUIRED_COLUMNS + ["HxG", "AxG"]], completed_2627[REQUIRED_COLUMNS + ["HxG", "AxG"]]],
        ignore_index=True,
    )
    feats_xg = build_xg_features(combined_xg)
    _, all_xg_cols = split_feature_sets(feats_xg)

    train_xg = drop_cold_start(feats_xg[feats_xg["Date"] < SEASON_2627_START], min_prior=5)
    live_xg = feats_xg[feats_xg["Date"] >= SEASON_2627_START].reset_index(drop=True)
    xg_model = fit_live_logistic(train_xg, all_xg_cols)

    # 3. Generate predictions for all completed 2026/27 matches
    p_base = hda_probs(base_model, live_base[base_cols])
    p_xg = hda_probs(xg_model, live_xg[all_xg_cols])
    p_baseline = baseline_probs(train_base["FTR"], len(live_base))
    p_b365 = odds_to_probs(completed_2627[ODDS_COLUMNS])

    actual = completed_2627["FTR"].to_numpy()
    pred_base = predict(p_base)
    pred_xg = predict(p_xg)
    pred_baseline = predict(p_baseline)
    pred_b365 = predict(p_b365)

    cold_start = (live_base["home_n_prior"] < 5) | (live_base["away_n_prior"] < 5)

    log_df = pd.DataFrame(
        {
            "Date": completed_2627["Date"].dt.strftime("%Y-%m-%d"),
            "HomeTeam": completed_2627["HomeTeam"],
            "AwayTeam": completed_2627["AwayTeam"],
            "FTHG": completed_2627["FTHG"].astype(int),
            "FTAG": completed_2627["FTAG"].astype(int),
            "actual": actual,
            "cold_start": cold_start.to_numpy(),
            "base_prob_H": p_base[:, 0],
            "base_prob_D": p_base[:, 1],
            "base_prob_A": p_base[:, 2],
            "base_pred": pred_base,
            "base_correct": (pred_base == actual).astype(int),
            "base_log_loss": per_match_log_loss(actual, p_base),
            "xg_prob_H": p_xg[:, 0],
            "xg_prob_D": p_xg[:, 1],
            "xg_prob_A": p_xg[:, 2],
            "xg_pred": pred_xg,
            "xg_correct": (pred_xg == actual).astype(int),
            "xg_log_loss": per_match_log_loss(actual, p_xg),
            "b365_prob_H": p_b365[:, 0],
            "b365_prob_D": p_b365[:, 1],
            "b365_prob_A": p_b365[:, 2],
            "b365_pred": pred_b365,
            "b365_correct": (pred_b365 == actual).astype(int),
            "b365_log_loss": per_match_log_loss(actual, p_b365),
            "baseline_correct": (pred_baseline == actual).astype(int),
            "baseline_log_loss": per_match_log_loss(actual, p_baseline),
        }
    )
    log_df.to_csv(live / "predictions_log.csv", index=False, float_format="%.4f")

    # Summary metrics across all completed 2026/27 matches and post-cold-start matches
    summary_rows = []
    for subset_name, mask in [
        ("All 2026/27 matches", np.ones(len(log_df), dtype=bool)),
        ("Post cold-start (min_prior>=5)", ~cold_start.to_numpy()),
    ]:
        y_sub = actual[mask]
        for name, probs in [
            ("Always home (baseline)", p_baseline[mask]),
            ("Logistic regression", p_base[mask]),
            ("Logistic regression (+ xG)", p_xg[mask]),
            ("Bookmaker (Bet365)", p_b365[mask]),
        ]:
            s = score(y_sub, probs)
            summary_rows.append({"subset": subset_name, "model": name, "matches": int(mask.sum()), **s})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(live / "summary.csv", index=False, float_format="%.4f")
    print("\n2026/27 Live Tracking Summary:")
    print(summary_df.to_string(index=False, float_format="%.4f"))

    # 4. Predict upcoming fixtures
    up_base_feats = build_upcoming_features(combined_base, upcoming_fixtures, use_xg=False)
    up_xg_feats = build_upcoming_features(combined_xg, upcoming_fixtures, use_xg=True)

    up_out = pd.DataFrame()
    if not upcoming_fixtures.empty:
        up_p_base = hda_probs(base_model, up_base_feats[base_cols])
        up_p_xg = hda_probs(xg_model, up_xg_feats[all_xg_cols])
        up_out = pd.DataFrame(
            {
                "Date": upcoming_fixtures["Date"].dt.strftime("%Y-%m-%d"),
                "HomeTeam": upcoming_fixtures["HomeTeam"],
                "AwayTeam": upcoming_fixtures["AwayTeam"],
                "base_prob_H": up_p_base[:, 0],
                "base_prob_D": up_p_base[:, 1],
                "base_prob_A": up_p_base[:, 2],
                "base_pred": predict(up_p_base),
                "xg_prob_H": up_p_xg[:, 0],
                "xg_prob_D": up_p_xg[:, 1],
                "xg_prob_A": up_p_xg[:, 2],
                "xg_pred": predict(up_p_xg),
            }
        )
        if all(c in upcoming_fixtures.columns for c in ODDS_COLUMNS) and upcoming_fixtures[ODDS_COLUMNS].notna().all().all():
            up_b365 = odds_to_probs(upcoming_fixtures[ODDS_COLUMNS])
            up_out["b365_prob_H"] = up_b365[:, 0]
            up_out["b365_prob_D"] = up_b365[:, 1]
            up_out["b365_prob_A"] = up_b365[:, 2]
            up_out["b365_pred"] = predict(up_b365)

        up_out.to_csv(live / "upcoming_predictions.csv", index=False, float_format="%.4f")
        print("\nUpcoming 2026/27 Fixture Predictions:")
        print(
            up_out[
                ["Date", "HomeTeam", "AwayTeam", "xg_prob_H", "xg_prob_D", "xg_prob_A", "xg_pred"]
            ].to_string(index=False, float_format="%.3f")
        )

    # 5. Live 2026/27 Monte Carlo season forecast (remaining fixtures from current standings)
    np.random.seed(42)
    teams_2627 = sorted(set(completed_2627["HomeTeam"]) | set(completed_2627["AwayTeam"]))
    starting_pts = calculate_starting_points(completed_2627, teams_2627)
    games_played = {
        t: int(((completed_2627["HomeTeam"] == t) | (completed_2627["AwayTeam"] == t)).sum())
        for t in teams_2627
    }
    rem_df = remaining_round_robin_fixtures(completed_2627)
    rem_feats = build_upcoming_features(combined_xg, rem_df, use_xg=True)
    rem_probs = hda_probs(xg_model, rem_feats[all_xg_cols])
    mc_fixtures = [
        (row["HomeTeam"], row["AwayTeam"], rem_probs[i]) for i, (_, row) in enumerate(rem_df.iterrows())
    ]
    mc_results = monte_carlo(mc_fixtures, starting_pts, n=n_sims)
    forecast_df = pd.DataFrame.from_dict(mc_results, orient="index")
    forecast_df.index.name = "Team"
    forecast_df.insert(0, "played", pd.Series(games_played))
    forecast_df.insert(1, "current_points", pd.Series(starting_pts))
    forecast_df = forecast_df.sort_values(["title", "top_four", "current_points"], ascending=False)
    forecast_df.to_csv(live / "season_forecast_2026_27.csv", float_format="%.4f")
    print(f"\nLive 2026/27 Season Forecast ({len(rem_df)} remaining fixtures, {n_sims:,} simulations):")
    print(forecast_df.to_string(float_format="%.4f"))

    # 6. Save charts to results/
    res = Path(results_dir)
    res.mkdir(exist_ok=True)
    plot_live_tracking(log_df, res / "live_2026_27_tracking.png")
    if not up_out.empty:
        plot_upcoming_predictions(up_out, res / "live_2026_27_upcoming.png")
    print(f"\nSaved live tracking logs to {live}/ and plots to {res}/")
    return log_df, summary_df, up_out, forecast_df


def main():
    parser = argparse.ArgumentParser(description="Track live 2026/27 Premier League match predictions.")
    parser.add_argument("--raw", default="merged_premier_league_data.csv")
    parser.add_argument("--xg-matches", default="xg_matches.csv")
    parser.add_argument("--live-dir", default="live_2026_27")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--refresh", action="store_true", help="Fetch latest 2026/27 data from Football-Data.co.uk.")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations.")
    args = parser.parse_args()

    run_live_tracking(
        raw_path=args.raw,
        xg_matches_path=args.xg_matches,
        live_dir=args.live_dir,
        results_dir=args.results_dir,
        refresh=args.refresh,
        n_sims=args.sims,
    )


if __name__ == "__main__":
    main()
