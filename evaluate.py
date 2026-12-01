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
from models import MatchNN, predict_with_model, reorder_probabilities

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


def load_saved_models(artifacts):
    # models trained and tuned by models.py, empty if it hasn't been run yet
    import joblib
    import torch

    artifacts = Path(artifacts)
    loaded = {}
    for base, file in [("Random forest", "random_forest_model"),
                       ("Gradient boosting", "gradient_boosting_model"),
                       ("Neural network", "neural_network_model")]:
        for suffix, tag in [("", ""), ("_balanced", " (balanced)")]:
            if file.startswith("neural"):
                path = artifacts / f"{file}{suffix}.pt"
                if not path.exists():
                    continue
                saved = torch.load(path, weights_only=False)
                config = saved["config"]
                net = MatchNN(saved["scaler"].n_features_in_, hidden_layer=config["hidden_layer"],
                              dropout=config["dropout"])
                net.load_state_dict(saved["state_dict"])
                loaded[base + tag] = (net, saved["scaler"])
            elif (artifacts / f"{file}{suffix}.joblib").exists():
                loaded[base + tag] = joblib.load(artifacts / f"{file}{suffix}.joblib")
    return loaded


def saved_model_probs(model, x):
    if isinstance(model, tuple):
        net, scaler = model
        return predict_with_model(net, scaler, x)[1]
    return reorder_probabilities(model.predict_proba(x), model.classes_)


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


def plot_table(df, labels, fmt, title, path):
    cells = [[fmt(col, v) for col, v in row.items()] for _, row in df.iterrows()]
    fig, ax = plt.subplots(figsize=(1.3 * len(labels) + 3, 0.4 * len(df) + 1))
    ax.axis("off")
    table = ax.table(cellText=cells, rowLabels=df.index, colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
    ax.set_title(title, fontsize=11)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(y, models, path, cols=4, font=None):
    cols = min(len(models), cols)
    rows = -(-len(models) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows), squeeze=False)
    for ax in axes.flat[len(models):]:
        ax.axis("off")
    for ax, (name, probs) in zip(axes.flat, models.items()):
        matrix = confusion_matrix(y, predict(probs), labels=CLASSES)
        ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
            ax=ax, colorbar=False, cmap="Blues", text_kw={"fontsize": font} if font else None
        )
        ax.set_title(name, **({"fontsize": font} if font else {}))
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


def plot_importance(importance, path, title, xlabel, top=15):
    top_features = importance.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top_features.index, top_features.values)
    ax.set_xlabel(xlabel)
    ax.set_title(f"{title}: top {top} features")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.csv")
    parser.add_argument("--raw", default="merged_premier_league_data.csv")
    parser.add_argument("--out", default="results")
    parser.add_argument("--artifacts", default="artifacts")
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
    }
    saved = load_saved_models(args.artifacts)
    if not saved:
        print(f"no saved models in {args.artifacts}/, run python3 models.py first to include them\n")
    for name, model in saved.items():
        models[name] = saved_model_probs(model, x_test)
    models["Bookmaker (Bet365)"] = odds_to_probs(test[ODDS_COLUMNS])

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

    plot_table(table, ["Accuracy", "Macro F1", "Log loss", "Draws predicted"],
               lambda col, v: str(int(v)) if col == "draws_predicted" else f"{v:.4f}",
               f"Test seasons from {TEST_START[:4]}/{int(TEST_START[2:4]) + 1} ({len(test):,} matches)",
               out / "metrics_table.png")
    cols = ["H_recall", "H_f1", "D_precision", "D_recall", "D_f1", "A_recall", "A_f1"]
    plot_table(outcomes[cols], ["H recall", "H F1", "D precision", "D recall", "D F1", "A recall", "A F1"],
               lambda col, v: f"{v:.3f}", "Results per outcome (test seasons)", out / "per_outcome_table.png")

    plot_confusion(y, models, out / "confusion_matrices.png")
    # smaller version for the report, all ten matrices are too small to read at page width
    main = ["Logistic regression", "Logistic regression (balanced)", "Random forest", "Bookmaker (Bet365)"]
    plot_confusion(y, {n: models[n] for n in main if n in models}, out / "confusion_matrices_main.png", cols=2, font=14)
    # balanced models get their own calibration plot so each one stays readable
    plain = {n: p for n, p in models.items() if "balanced" not in n}
    weighted = {n: p for n, p in models.items() if "balanced" in n or n.startswith("Bookmaker")}
    plot_calibration(y, plain, out / "calibration.png")
    plot_calibration(y, weighted, out / "calibration_balanced.png")
    importance = logistic_importance(logistic, feature_cols(train))
    importance.to_csv(out / "logistic_importance.csv", header=["importance"], float_format="%.4f")
    plot_importance(importance, out / "logistic_importance.png", "Logistic regression", "mean |coefficient|")
    if "Random forest" in saved:
        forest = pd.Series(saved["Random forest"].feature_importances_, index=feature_cols(train))
        forest = forest.sort_values(ascending=False)
        forest.to_csv(out / "forest_importance.csv", header=["importance"], float_format="%.4f")
        plot_importance(forest, out / "forest_importance.png", "Random forest", "mean decrease in impurity")
    print(f"\nsaved tables and plots to {out}/")


if __name__ == "__main__":
    main()
