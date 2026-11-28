import numpy as np
import pytest
from sklearn.metrics import log_loss

from evaluate import (
    ODDS_COLUMNS,
    baseline_probs,
    feature_cols,
    fit_logistic,
    hda_probs,
    load_saved_models,
    load_splits,
    odds_to_probs,
    per_outcome,
    predict,
    score,
)


@pytest.fixture(scope="module")
def splits():
    return load_splits("features.csv", "merged_premier_league_data.csv")


def test_odds_to_probs_sums_to_one():
    probs = odds_to_probs([[2.0, 3.5, 4.0], [1.5, 4.0, 7.0]])
    assert np.allclose(probs.sum(axis=1), 1.0)
    # shortest odds should be the most likely outcome
    assert (probs.argmax(axis=1) == 0).all()


def test_baseline_always_picks_home():
    probs = baseline_probs(["H", "H", "D", "A"], 5)
    assert probs.shape == (5, 3)
    assert list(predict(probs)) == ["H"] * 5


def test_log_loss_matches_sklearn():
    y = ["H", "D", "A", "H"]
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.3, 0.3, 0.4]])
    # sklearn wants columns in sorted label order (A, D, H)
    expected = log_loss(y, probs[:, [2, 1, 0]], labels=["A", "D", "H"])
    assert score(y, probs)["log_loss"] == pytest.approx(expected)


def test_test_seasons_have_odds_but_models_dont_use_them(splits):
    train, val, test = splits
    assert test[ODDS_COLUMNS].notna().all().all()
    assert not set(ODDS_COLUMNS) & set(feature_cols(train))


def test_logistic_probs_are_in_hda_order(splits):
    train, val, test = splits
    model = fit_logistic(train)
    probs = hda_probs(model, test[feature_cols(test)])
    raw = model.predict_proba(test[feature_cols(test)])
    for i, outcome in enumerate(["H", "D", "A"]):
        assert np.allclose(probs[:, i], raw[:, list(model.classes_).index(outcome)])


def test_per_outcome_scores_each_class():
    y = ["H", "D", "A", "H"]
    probs = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7], [0.2, 0.3, 0.5]])
    row = per_outcome(y, probs)
    assert row["D_recall"] == 1.0
    assert row["H_recall"] == 0.5
    assert row["A_precision"] == 0.5


def test_balanced_weights_predict_more_draws(splits):
    train, val, test = splits
    x = test[feature_cols(test)]
    plain = predict(hda_probs(fit_logistic(train), x))
    balanced = predict(hda_probs(fit_logistic(train, class_weight="balanced"), x))
    assert (balanced == "D").sum() > (plain == "D").sum()


def test_no_saved_models_means_empty(tmp_path):
    assert load_saved_models(tmp_path) == {}
