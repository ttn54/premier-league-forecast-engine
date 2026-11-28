import numpy as np
import pandas as pd
import pytest

from models import (
    CLASSIFIERS,
    balanced_weights,
    hda_log_loss,
    reorder_probabilities,
    predict_with_model,
    train_model,
)
from sklearn.preprocessing import StandardScaler

def test_reorder_probabilities():
    #Default order: ['A', 'D', "H']
    sklearn_classes = np.array(["A", "D", "H"])
    probabilities = np.array([[0.2, 0.3, 0.5]])

    reordered = reorder_probabilities(probabilities, sklearn_classes)
    assert reordered.tolist() == [[0.5, 0.3, 0.2]]

def test_model_outputs():
    rng = np.random.default_rng(42)
    x_train = pd.DataFrame(rng.normal(size=(40, 10)), columns=[f"home_f{i}" for i in range(10)])
    y_train = np.array([i % 3 for i in range(40)])

    scaler = StandardScaler()
    x_train_scaler = scaler.fit_transform(x_train)

    model, loss = train_model(x_train_scaler, y_train, x_train_scaler[:10], y_train[:10], hidden_layer=16, epochs=2, batch_size=16)
    predictions, probabilities = predict_with_model(model, scaler, x_train[:5])

    assert loss > 0
    assert probabilities.shape == (5, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    assert set(predictions).issubset(set(CLASSIFIERS))


def test_hda_log_loss():
    y = ["H", "A"]
    probabilities = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    expected = -np.mean(np.log([0.7, 0.6]))
    assert np.isclose(hda_log_loss(y, probabilities), expected)

def test_balanced_weights_favour_rare_classes():
    y = pd.Series(["H"] * 5 + ["D"] * 2 + ["A"] * 3)
    weights = balanced_weights(y)
    assert weights[1] > weights[2] > weights[0]
    assert np.isclose(sum(w * n for w, n in zip(weights, [5, 2, 3])), len(y))
