"""Scores every model on the test seasons and saves the tables and plots to results/."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import TEST_START, VAL_START, drop_cold_start, train_val_test_split

CLASSES = ["H", "D", "A"]
ODDS_COLUMNS = ["B365H", "B365D", "B365A"]
KEYS = ["Date", "HomeTeam", "AwayTeam"]


def feature_cols(df):
    return [c for c in df.columns if c.startswith(("home_", "away_", "elo_"))]


def load_splits(features_path, raw_path):
    df = pd.read_csv(features_path, parse_dates=["Date"])
    df = drop_cold_start(df, min_prior=5)
    # odds are only used as a benchmark, never as model inputs
    odds = pd.read_csv(raw_path, usecols=KEYS + ODDS_COLUMNS, parse_dates=["Date"])
    df = df.merge(odds, on=KEYS, how="left", validate="one_to_one")
    return train_val_test_split(df, VAL_START, TEST_START)


def odds_to_probs(odds):
    # 1/odds adds up to a bit over 1 because of the bookmaker's margin, so normalise each row
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def baseline_probs(y_train, n):
    # training set class rates for every match, so the pick is always H
    rates = pd.Series(y_train).value_counts(normalize=True).reindex(CLASSES, fill_value=0.0)
    return np.tile(rates.to_numpy(), (n, 1))


def fit_logistic(train, class_weight=None):
    # same model as logistic.py, class_weight="balanced" makes draws count more in training
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=10.0, max_iter=1000, class_weight=class_weight)
    )
    model.fit(train[feature_cols(train)], train["FTR"])
    return model


def hda_probs(model, x):
    # predict_proba columns are in alphabetical order (A, D, H)
    probs = model.predict_proba(x)
    classes = list(model.classes_)
    return probs[:, [classes.index(c) for c in CLASSES]]


def predict(probs):
    return np.array(CLASSES)[np.asarray(probs).argmax(axis=1)]


def score(y, probs):
    y = np.asarray(y)
    probs = np.asarray(probs)
    true_idx = np.array([CLASSES.index(r) for r in y])
    true_probs = np.clip(probs[np.arange(len(y)), true_idx], 1e-15, 1.0)
    preds = predict(probs)
    return {
        "accuracy": accuracy_score(y, preds),
        "macro_f1": f1_score(y, preds, labels=CLASSES, average="macro", zero_division=0),
        "log_loss": -np.mean(np.log(true_probs)),
        "draws_predicted": int((preds == "D").sum()),
    }


def per_outcome(y, probs):
    # precision, recall and f1 for H, D and A separately
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, predict(probs), labels=CLASSES, zero_division=0
    )
    row = {}
    for i, outcome in enumerate(CLASSES):
        row[f"{outcome}_precision"] = precision[i]
        row[f"{outcome}_recall"] = recall[i]
        row[f"{outcome}_f1"] = f1[i]
    return row


def plot_confusion(y, models, path):
    fig, axes = plt.subplots(1, len(models), figsize=(4.5 * len(models), 4))
    for ax, (name, probs) in zip(np.atleast_1d(axes), models.items()):
        matrix = confusion_matrix(y, predict(probs), labels=CLASSES)
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(y, models, path, n_bins=10):
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(15, 4.5))
    y = np.asarray(y)
    for i, (ax, outcome) in enumerate(zip(axes, CLASSES)):
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect")
        for name, probs in models.items():
            p = np.asarray(probs)[:, i]
            if np.ptp(p) == 0:
                continue  # the baseline gives the same number every game, nothing to plot
            frac, mean_pred = calibration_curve(y == outcome, p, n_bins=n_bins, strategy="quantile")
            ax.plot(mean_pred, frac, marker="o", label=name)
        ax.set_title(f"Outcome {outcome}")
        ax.set_xlabel("predicted probability")
        ax.set_ylabel("actual frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def logistic_importance(model, columns):
    # features are standardised, so coefficient size is comparable between features
    coefs = model.named_steps["logisticregression"].coef_
    return pd.Series(np.abs(coefs).mean(axis=0), index=columns).sort_values(ascending=False)


def plot_importance(importance, path, top=15):
    top_features = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top_features.index, top_features.values)
    ax.set_xlabel("mean |coefficient|")
    ax.set_title(f"Logistic regression: top {top} features")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.csv")
    parser.add_argument("--raw", default="merged_premier_league_data.csv")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    train, val, test = load_splits(args.features, args.raw)
    y = test["FTR"]
    x_test = test[feature_cols(test)]
    logistic = fit_logistic(train)
    weighted = fit_logistic(train, class_weight="balanced")

    # add new models here, with probabilities in H, D, A order
    models = {
        "Always home (baseline)": baseline_probs(train["FTR"], len(test)),
        "Logistic regression": hda_probs(logistic, x_test),
        "Logistic regression (balanced)": hda_probs(weighted, x_test),
        "Bookmaker (Bet365)": odds_to_probs(test[ODDS_COLUMNS]),
    }

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    table = pd.DataFrame({name: score(y, p) for name, p in models.items()}).T
    table["draws_predicted"] = table["draws_predicted"].astype(int)
    table.to_csv(out / "metrics.csv", float_format="%.4f")
    print(f"test seasons: {len(test)} matches from {TEST_START}\n")
    print(table.to_string(float_format="%.4f"))

    outcomes = pd.DataFrame({name: per_outcome(y, p) for name, p in models.items()}).T
    outcomes.to_csv(out / "per_outcome.csv", float_format="%.4f")
    print("\nper outcome")
    print(outcomes.to_string(float_format="%.3f"))

    plot_confusion(y, models, out / "confusion_matrices.png")
    plot_calibration(y, models, out / "calibration.png")
    importance = logistic_importance(logistic, feature_cols(train))
    importance.to_csv(out / "logistic_importance.csv", header=["importance"], float_format="%.4f")
    plot_importance(importance, out / "logistic_importance.png")
    print(f"\nsaved tables and plots to {out}/")


if __name__ == "__main__":
    main()
