"""Expected goals (xG) data loader, leakage-free feature engineering, and ablation study.

Combines match-level xG from:
- 2014/15 through 2024/25: Understat EPL archive (ganendraditya/understat-data on Hugging Face)
- 2025/26: Premier League match xG archive (olbauday/FPL-Core-Insights on GitHub)

All xG features are strictly pre-match (computed with shift(1) within each team's
continuous Premier League spell, matching features.py) so no match ever sees its
own or future xG. Run `python3 xg_features.py` to build features_xg.csv and save
the without-xG vs with-xG ablation tables/plots to results/.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import (
    ODDS_COLUMNS,
    baseline_probs,
    hda_probs,
    logistic_importance,
    odds_to_probs,
    plot_importance,
    plot_table,
    score,
)
from features import (
    REQUIRED_COLUMNS,
    TEST_START,
    VAL_START,
    VENUE_WINDOW,
    WINDOWS,
    _add_spells,
    _past_mean,
    build_features,
    drop_cold_start,
    train_val_test_split,
)
from models import (
    LABEL_TO_INDEX,
    hda_log_loss,
    predict_with_model,
    reorder_probabilities,
    train_model as train_nn_model,
)

UNDERSTAT_ARCHIVE_URL = (
    "https://huggingface.co/datasets/ganendraditya/understat-data/"
    "resolve/main/processed/team_match.csv"
)
FPL_INSIGHTS_2526_BASE = (
    "https://raw.githubusercontent.com/olbauday/FPL-Core-Insights/"
    "main/data/2025-2026"
)

XG_ERA_START = "2014-08-01"
XG_STATS = {
    "xg_for": "xg_for",
    "xg_against": "xg_against",
    "xg_diff": "xg_diff",
    "xg_overperf": "xg_overperf",
}
XG_VENUE_STATS = {
    "xg_for": "xg_for",
    "xg_against": "xg_against",
}

TEAM_NAME_MAP = {
    "Manchester City": "Man City",
    "Manchester United": "Man United",
    "Man Utd": "Man United",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Queens Park Rangers": "QPR",
    "Spurs": "Tottenham",
    "Tottenham Hotspur": "Tottenham",
    "West Bromwich Albion": "West Brom",
    "West Ham United": "West Ham",
    "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton",
    "Cardiff City": "Cardiff",
    "Huddersfield Town": "Huddersfield",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Leeds United": "Leeds",
    "Leicester City": "Leicester",
    "Luton Town": "Luton",
    "Norwich City": "Norwich",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Coventry City": "Coventry",
}


def normalize_team_name(name):
    if pd.isna(name):
        return name
    cleaned = str(name).strip()
    return TEAM_NAME_MAP.get(cleaned, cleaned)


def xg_feature_columns(windows=WINDOWS, venue_window=VENUE_WINDOW):
    cols = [f"{name}_{w}" for w in windows for name in XG_STATS]
    cols += [f"venue_{name}_{venue_window}" for name in XG_VENUE_STATS]
    return cols


def fetch_understat_xg(url=UNDERSTAT_ARCHIVE_URL):
    """Fetch 2014/15–2024/25 EPL match-level xG from the Understat Hugging Face archive."""
    df = pd.read_csv(
        url,
        usecols=["league", "team", "date", "home_away", "goals_for", "goals_against", "xG", "xGA"],
    )
    epl = df[df["league"] == "EPL"].copy()
    epl["team"] = epl["team"].map(normalize_team_name)
    epl["Date"] = pd.to_datetime(epl["date"]).dt.normalize()

    home = epl[epl["home_away"] == "h"].copy()
    away = epl[epl["home_away"] == "a"].copy()

    # Pair each home team-match row with its exact away opponent on the same date & mirrored xG/goals
    home["key_xg_h"] = home["xG"].round(5)
    home["key_xg_a"] = home["xGA"].round(5)
    away["key_xg_h"] = away["xGA"].round(5)
    away["key_xg_a"] = away["xG"].round(5)

    paired = home.merge(
        away[["Date", "team", "goals_for", "goals_against", "key_xg_h", "key_xg_a"]],
        left_on=["Date", "goals_for", "goals_against", "key_xg_h", "key_xg_a"],
        right_on=["Date", "goals_against", "goals_for", "key_xg_h", "key_xg_a"],
        suffixes=("_h", "_a"),
    )
    paired = paired[paired["team_h"] != paired["team_a"]].drop_duplicates(
        subset=["Date", "team_h", "team_a"]
    )
    return pd.DataFrame(
        {
            "Date": paired["Date"],
            "HomeTeam": paired["team_h"],
            "AwayTeam": paired["team_a"],
            "FTHG_xg": paired["goals_for_h"].astype(int),
            "FTAG_xg": paired["goals_against_h"].astype(int),
            "HxG": paired["xG"].astype(float),
            "AxG": paired["xGA"].astype(float),
            "xg_source": "understat",
        }
    ).sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


def fetch_2025_26_xg(base_url=FPL_INSIGHTS_2526_BASE):
    """Fetch 2025/26 EPL match-level xG from FPL-Core-Insights (GW1–GW38)."""
    teams = pd.read_csv(f"{base_url}/teams.csv", usecols=["code", "name"])
    code_to_name = {int(c): normalize_team_name(n) for c, n in zip(teams["code"], teams["name"])}

    cols = [
        "kickoff_time",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "home_expected_goals_xg",
        "away_expected_goals_xg",
    ]

    def _load_gw(gw):
        url = f"{base_url}/By%20Tournament/Premier%20League/GW{gw}/matches.csv"
        try:
            return pd.read_csv(url, usecols=cols)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=10) as pool:
        frames = [f for f in pool.map(_load_gw, range(1, 39)) if f is not None]

    if not frames:
        raise RuntimeError("Failed to download 2025/26 xG matches from FPL-Core-Insights")

    raw = pd.concat(frames, ignore_index=True)
    raw = raw.dropna(subset=["home_expected_goals_xg", "away_expected_goals_xg"])
    raw = raw.drop_duplicates(subset=["kickoff_time", "home_team", "away_team"])
    dates = pd.to_datetime(raw["kickoff_time"], utc=True).dt.tz_localize(None).dt.normalize()
    return pd.DataFrame(
        {
            "Date": dates,
            "HomeTeam": raw["home_team"].astype(int).map(code_to_name),
            "AwayTeam": raw["away_team"].astype(int).map(code_to_name),
            "FTHG_xg": raw["home_score"].astype(int),
            "FTAG_xg": raw["away_score"].astype(int),
            "HxG": raw["home_expected_goals_xg"].astype(float),
            "AxG": raw["away_expected_goals_xg"].astype(float),
            "xg_source": "fpl_core_insights",
        }
    ).sort_values(["Date", "HomeTeam"]).reset_index(drop=True)


def merge_xg_into_matches(matches, xg_df):
    """Attach HxG and AxG onto matches by (Date, HomeTeam, AwayTeam) with +/-1 day fallback."""
    m = matches.copy()
    m["Date"] = pd.to_datetime(m["Date"]).dt.normalize()
    m["HomeTeam"] = m["HomeTeam"].map(normalize_team_name)
    m["AwayTeam"] = m["AwayTeam"].map(normalize_team_name)
    m["_orig_idx"] = np.arange(len(m))

    xg = xg_df.copy()
    xg["Date"] = pd.to_datetime(xg["Date"]).dt.normalize()
    xg["HomeTeam"] = xg["HomeTeam"].map(normalize_team_name)
    xg["AwayTeam"] = xg["AwayTeam"].map(normalize_team_name)
    xg = xg.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"])

    # Exact date match first
    merged = m.merge(
        xg[["Date", "HomeTeam", "AwayTeam", "HxG", "AxG"]],
        on=["Date", "HomeTeam", "AwayTeam"],
        how="left",
    )

    # +/- 1 day fallback for occasional UTC/UK midnight date discrepancies
    missing_mask = merged["HxG"].isna()
    if missing_mask.any():
        for delta_days in (-1, 1):
            still_missing = merged["HxG"].isna()
            if not still_missing.any():
                break
            shifted = xg[["Date", "HomeTeam", "AwayTeam", "HxG", "AxG"]].copy()
            shifted["Date"] = shifted["Date"] + pd.Timedelta(days=delta_days)
            fallback = merged.loc[still_missing, ["_orig_idx", "Date", "HomeTeam", "AwayTeam"]].merge(
                shifted, on=["Date", "HomeTeam", "AwayTeam"], how="inner"
            )
            if not fallback.empty:
                fallback = fallback.drop_duplicates(subset=["_orig_idx"]).set_index("_orig_idx")
                idx_mask = merged["_orig_idx"].isin(fallback.index)
                merged.loc[idx_mask, "HxG"] = merged.loc[idx_mask, "_orig_idx"].map(fallback["HxG"])
                merged.loc[idx_mask, "AxG"] = merged.loc[idx_mask, "_orig_idx"].map(fallback["AxG"])

    return merged.drop(columns=["_orig_idx"])


def fetch_and_save_xg_matches(raw_path="merged_premier_league_data.csv", out_path="xg_matches.csv"):
    """Download historical xG (2014/15–2025/26), align with raw matches, and save xg_matches.csv."""
    understat = fetch_understat_xg()
    season_2526 = fetch_2025_26_xg()
    combined = pd.concat([understat, season_2526], ignore_index=True)

    raw = pd.read_csv(raw_path, usecols=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    raw["Date"] = pd.to_datetime(raw["Date"]).dt.normalize()
    raw_xg_era = raw[raw["Date"] >= XG_ERA_START].copy()

    aligned = merge_xg_into_matches(raw_xg_era, combined)
    source_lookup = combined.set_index(["Date", "HomeTeam", "AwayTeam"])["xg_source"].to_dict()
    aligned["xg_source"] = [
        source_lookup.get((d, h, a), "understat" if d < pd.Timestamp("2025-08-01") else "fpl_core_insights")
        for d, h, a in zip(aligned["Date"], aligned["HomeTeam"], aligned["AwayTeam"])
    ]

    matched = aligned["HxG"].notna().sum()
    print(f"Matched xG for {matched}/{len(aligned)} xG-era matches ({matched / len(aligned):.1%}).")
    out = aligned[["Date", "HomeTeam", "AwayTeam", "HxG", "AxG", "xg_source"]].dropna(
        subset=["HxG", "AxG"]
    )
    out.to_csv(out_path, index=False, float_format="%.4f")
    print(f"Saved {len(out)} xG match rows to {out_path}")
    return out


def _team_xg_table(m):
    home = pd.DataFrame(
        {
            "match_id": m.index,
            "Date": m["Date"],
            "team": m["HomeTeam"],
            "is_home": True,
            "xg_for": m["HxG"],
            "xg_against": m["AxG"],
            "xg_diff": m["HxG"] - m["AxG"],
            "xg_overperf": m["FTHG"] - m["HxG"],
        }
    )
    away = pd.DataFrame(
        {
            "match_id": m.index,
            "Date": m["Date"],
            "team": m["AwayTeam"],
            "is_home": False,
            "xg_for": m["AxG"],
            "xg_against": m["HxG"],
            "xg_diff": m["AxG"] - m["HxG"],
            "xg_overperf": m["FTAG"] - m["AxG"],
        }
    )
    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["Date", "match_id"], kind="stable").reset_index(drop=True)


def build_xg_features(matches, windows=WINDOWS, venue_window=VENUE_WINDOW, elo_kwargs=None):
    """Build all standard pre-match features plus shifted pre-match xG rolling features."""
    missing = [c for c in REQUIRED_COLUMNS + ["HxG", "AxG"] if c not in matches.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    m = matches[REQUIRED_COLUMNS + ["HxG", "AxG"]].copy()
    m["Date"] = pd.to_datetime(m["Date"])
    m = m.sort_values("Date", kind="stable").reset_index(drop=True)

    # Reuse the exact base feature pipeline (rolling form, venue stats, rest days, Elo)
    base = build_features(m[REQUIRED_COLUMNS], windows=windows, venue_window=venue_window, elo_kwargs=elo_kwargs)

    # Compute spell-aware shifted rolling xG stats (strictly pre-match via shift(1))
    long = _team_xg_table(m)
    _add_spells(long)
    spell = ["team", "spell"]

    grouped = long.groupby(spell, sort=False)
    for w in windows:
        for name, col in XG_STATS.items():
            long[f"{name}_{w}"] = grouped[col].transform(lambda s, win=w: _past_mean(s, win))

    venue_grouped = long.groupby(spell + ["is_home"], sort=False)
    for name, col in XG_VENUE_STATS.items():
        long[f"venue_{name}_{venue_window}"] = venue_grouped[col].transform(
            lambda s: _past_mean(s, venue_window)
        )

    cols = xg_feature_columns(windows, venue_window)
    home_xg = long[long["is_home"]].set_index("match_id")[cols].add_prefix("home_")
    away_xg = long[~long["is_home"]].set_index("match_id")[cols].add_prefix("away_")

    return base.join(home_xg).join(away_xg)


def split_feature_sets(df):
    """Return (base_feature_cols, all_feature_cols_with_xg)."""
    all_cols = [c for c in df.columns if c.startswith(("home_", "away_", "elo_"))]
    xg_suffixes = tuple(xg_feature_columns())
    base_cols = [
        c
        for c in all_cols
        if not (
            (c.startswith("home_") and c[5:] in xg_suffixes)
            or (c.startswith("away_") and c[5:] in xg_suffixes)
        )
    ]
    return base_cols, all_cols


def _fit_and_score_models(train, val, test, cols, label_suffix):
    """Train Logistic, RF, GB, and PyTorch NN on `cols` and return test H/D/A probability dicts."""
    x_train, y_train = train[cols], train["FTR"]
    x_val, y_val = val[cols], val["FTR"]
    x_test = test[cols]

    preds = {}

    # 1. Logistic Regression
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=1000))
    lr.fit(x_train, y_train)
    preds[f"Logistic regression ({label_suffix})"] = hda_probs(lr, x_test)

    # 2. Logistic Regression (balanced)
    lr_bal = make_pipeline(
        StandardScaler(), LogisticRegression(C=10.0, max_iter=1000, class_weight="balanced")
    )
    lr_bal.fit(x_train, y_train)
    preds[f"Logistic regression balanced ({label_suffix})"] = hda_probs(lr_bal, x_test)

    # 3. Random Forest (validation-tuned)
    best_rf_loss, best_rf = float("inf"), None
    for depth in (6, 8, 10):
        for leaf in (15, 30, 50):
            clf = RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=leaf,
                max_features="sqrt",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(x_train, y_train)
            val_p = reorder_probabilities(clf.predict_proba(x_val), clf.classes_)
            loss = hda_log_loss(y_val, val_p)
            if loss < best_rf_loss:
                best_rf_loss, best_rf = loss, clf
    preds[f"Random forest ({label_suffix})"] = reorder_probabilities(
        best_rf.predict_proba(x_test), best_rf.classes_
    )

    # 4. Gradient Boosting (validation-tuned)
    best_gb_loss, best_gb = float("inf"), None
    for lr_rate in (0.01, 0.03, 0.05):
        for leaf in (25, 50):
            for l2 in (0.5, 2.0, 5.0):
                clf = HistGradientBoostingClassifier(
                    max_iter=200,
                    max_leaf_nodes=15,
                    min_samples_leaf=leaf,
                    learning_rate=lr_rate,
                    l2_regularization=l2,
                    early_stopping=False,
                    random_state=42,
                )
                clf.fit(x_train, y_train)
                val_p = reorder_probabilities(clf.predict_proba(x_val), clf.classes_)
                loss = hda_log_loss(y_val, val_p)
                if loss < best_gb_loss:
                    best_gb_loss, best_gb = loss, clf
    preds[f"Gradient boosting ({label_suffix})"] = reorder_probabilities(
        best_gb.predict_proba(x_test), best_gb.classes_
    )

    # 5. PyTorch Neural Network (validation-tuned)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_train)
    x_va_s = scaler.transform(x_val)
    y_tr_idx = y_train.map(LABEL_TO_INDEX).values
    y_va_idx = y_val.map(LABEL_TO_INDEX).values

    # MatchNN uses BatchNorm1d, which errors if the final mini-batch has size 1
    batch_size = 64 if len(x_tr_s) % 64 != 1 else 63
    best_nn_loss, best_nn = float("inf"), None
    for cfg in (
        {"hidden_layer": 64, "learning_rate": 1e-3, "dropout": 0.3, "weight_decay": 1e-2},
        {"hidden_layer": 64, "learning_rate": 5e-4, "dropout": 0.4, "weight_decay": 5e-2},
        {"hidden_layer": 128, "learning_rate": 5e-4, "dropout": 0.4, "weight_decay": 5e-2},
    ):
        net, val_loss = train_nn_model(x_tr_s, y_tr_idx, x_va_s, y_va_idx, batch_size=batch_size, **cfg)
        if val_loss < best_nn_loss:
            best_nn_loss, best_nn = val_loss, net
    preds[f"Neural network ({label_suffix})"] = predict_with_model(best_nn, scaler, x_test)[1]

    return preds, lr, best_rf


def run_ablation(features_xg_path, raw_path, out_dir):
    """Compare models without xG vs with xG on the same xG-era test set and save tables/plots."""
    df = pd.read_csv(features_xg_path, parse_dates=["Date"])
    df = drop_cold_start(df, min_prior=5)
    base_cols, all_cols = split_feature_sets(df)

    # Drop any row missing an xG feature (first match of a newly promoted team already dropped by min_prior=5)
    df = df.dropna(subset=all_cols).reset_index(drop=True)

    odds = pd.read_csv(raw_path, usecols=["Date", "HomeTeam", "AwayTeam"] + ODDS_COLUMNS, parse_dates=["Date"])
    df = df.merge(odds, on=["Date", "HomeTeam", "AwayTeam"], how="left", validate="one_to_one")

    train, val, test = train_val_test_split(df, VAL_START, TEST_START)
    y_test = test["FTR"]

    models = {"Always home (baseline)": baseline_probs(train["FTR"], len(test))}

    base_preds, _, _ = _fit_and_score_models(train, val, test, base_cols, "no xG")
    xg_preds, lr_xg, rf_xg = _fit_and_score_models(train, val, test, all_cols, "+ xG")

    # Interleave pairs (no xG vs + xG) so the comparison table is easy to scan
    for family in (
        "Logistic regression",
        "Logistic regression balanced",
        "Random forest",
        "Gradient boosting",
        "Neural network",
    ):
        models[f"{family} (no xG)"] = base_preds[f"{family} (no xG)"]
        models[f"{family} (+ xG)"] = xg_preds[f"{family} (+ xG)"]

    models["Bookmaker (Bet365)"] = odds_to_probs(test[ODDS_COLUMNS])

    out = Path(out_dir)
    out.mkdir(exist_ok=True)

    table = pd.DataFrame({name: score(y_test, p) for name, p in models.items()}).T
    table["draws_predicted"] = table["draws_predicted"].astype(int)
    table.to_csv(out / "xg_comparison.csv", float_format="%.4f")

    print(
        f"\nxG Ablation (train: {len(train)}, val: {len(val)}, test: {len(test)} matches from {TEST_START})\n"
    )
    print(table.to_string(float_format="%.4f"))

    plot_table(
        table,
        ["Accuracy", "Macro F1", "Log loss", "Draws predicted"],
        lambda col, v: str(int(v)) if col == "draws_predicted" else f"{v:.4f}",
        f"xG Feature Ablation: 2014/15–2025/26 Cohort ({len(test):,} test matches)",
        out / "xg_comparison_table.png",
    )

    lr_imp = logistic_importance(lr_xg, all_cols)
    lr_imp.to_csv(out / "xg_logistic_importance.csv", header=["importance"], float_format="%.4f")
    plot_importance(
        lr_imp,
        out / "xg_logistic_importance.png",
        "Logistic regression (+ xG)",
        "mean |coefficient|",
        top=15,
    )

    rf_imp = pd.Series(rf_xg.feature_importances_, index=all_cols).sort_values(ascending=False)
    rf_imp.to_csv(out / "xg_forest_importance.csv", header=["importance"], float_format="%.4f")
    plot_importance(
        rf_imp,
        out / "xg_forest_importance.png",
        "Random forest (+ xG)",
        "mean decrease in impurity",
        top=15,
    )
    print(f"\nSaved xG comparison tables and plots to {out}/")
    return table


def main():
    parser = argparse.ArgumentParser(description="Build pre-match xG features and run xG ablation.")
    parser.add_argument("--raw", default="merged_premier_league_data.csv")
    parser.add_argument("--xg-matches", default="xg_matches.csv")
    parser.add_argument("--output", default="features_xg.csv")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--fetch", action="store_true", help="Re-download historical xG sources.")
    parser.add_argument("--skip-ablation", action="store_true", help="Only build features_xg.csv.")
    args = parser.parse_args()

    xg_path = Path(args.xg_matches)
    if args.fetch or not xg_path.exists():
        xg_df = fetch_and_save_xg_matches(args.raw, args.xg_matches)
    else:
        xg_df = pd.read_csv(args.xg_matches, parse_dates=["Date"])

    raw = pd.read_csv(args.raw, usecols=REQUIRED_COLUMNS)
    raw["Date"] = pd.to_datetime(raw["Date"])
    raw_xg_era = raw[raw["Date"] >= XG_ERA_START].copy()

    merged = merge_xg_into_matches(raw_xg_era, xg_df)
    merged = merged.dropna(subset=["HxG", "AxG"]).reset_index(drop=True)

    features_xg = build_xg_features(merged)
    features_xg = drop_cold_start(features_xg, min_prior=5)
    features_xg.to_csv(args.output, index=False, float_format="%.4f")
    print(f"Wrote {len(features_xg)} rows, {features_xg.shape[1]} columns to {args.output}")

    if not args.skip_ablation:
        run_ablation(args.output, args.raw, args.out_dir)


if __name__ == "__main__":
    main()
