from itertools import product
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss

from features import (
    drop_cold_start,
    train_val_test_split,
    VAL_START,
    TEST_START,
)

CLASSIFIERS = ["H", "D", "A"]
LABEL_TO_INDEX = {"H": 0, "D": 1, "A": 2}
ARTIFACTS_DIR = Path("artifacts")

def load_and_split_data(path="features.csv", val_start=VAL_START, test_start=TEST_START, min_prior=5):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = drop_cold_start(df, min_prior)

    train, val, test = train_val_test_split(df, val_start,test_start)
    feature_cols = [col for col in df.columns if col.startswith(("home_", "away_", "elo_"))]

    return (
        train[feature_cols], train["FTR"],
        val[feature_cols], val["FTR"],
        test[feature_cols], test["FTR"],
        test[["Date", "HomeTeam", "AwayTeam", "FTR"]].copy(),
    )

def reorder_probabilities(probabilities, model_classes):
    "reorder probabilities to match the order of CLASSIFIERS"
    class_order = list(model_classes)
    return probabilities[:, [class_order.index(c) for c in CLASSIFIERS]]

def hda_log_loss(y_true, probabilities):
    # sklearn expects the columns in sorted label order (A, D, H), ours are H, D, A
    return log_loss(y_true, probabilities[:, ::-1], labels=["A", "D", "H"])

def eval_predictions(name, y_true, predictions, probabilities):
    acc = accuracy_score(y_true, predictions)
    f1 = f1_score(y_true, predictions, average="macro")
    matrix = confusion_matrix(y_true, predictions, labels=CLASSIFIERS)
    loss = hda_log_loss(y_true, probabilities)

    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Log Loss: {loss:.4f}")
    print("Confusion Matrix:")
    print(matrix)

    return {"accuracy": acc, "f1": f1, "log_loss": loss, "matrix": matrix}

# -- Tune Random Forest --

def tune_random_forest(x_train, y_train, x_val, y_val, class_weight=None):
    grid = {
        "n_estimators": [300, 500],
        "max_depth": [6, 8, 10, 12],
        "min_samples_leaf": [15, 30, 50],
        "max_features": ["sqrt", 0.3],
    }

    best_score = float("inf")
    best_model = None
    best_params = None

    keys, values = zip(*grid.items())
    for combination in product(*values):
        params = dict(zip(keys, combination))
        clf = RandomForestClassifier(**params, class_weight=class_weight, random_state=42, n_jobs=-1)
        clf.fit(x_train, y_train)

        val_probabilities = reorder_probabilities(clf.predict_proba(x_val), clf.classes_)
        loss = hda_log_loss(y_val, val_probabilities)

        if loss < best_score:
            best_score = loss
            best_model = clf
            best_params = params

    return best_score, best_model, best_params

# -- Gradoient Boosting --

def tune_gradient_boosting(x_train, y_train, x_val, y_val, class_weight=None):
    grid = {
        "max_iter": [100, 200, 300],
        "max_leaf_nodes": [15, 31],
        "min_samples_leaf": [25, 50],
        "learning_rate": [0.01, 0.03, 0.05],
        "l2_regularization": [0.5, 2.0, 5.0],
    }

    best_score = float("inf")
    best_model = None
    best_params = None

    keys, values = zip(*grid.items())
    for combination in product(*values):
        params = dict(zip(keys, combination))
        clf = HistGradientBoostingClassifier(**params, class_weight=class_weight, early_stopping=False, random_state=42)
        clf.fit(x_train, y_train)

        val_probabilities = reorder_probabilities(clf.predict_proba(x_val), clf.classes_)
        loss = hda_log_loss(y_val, val_probabilities)

        if loss < best_score:
            best_score = loss
            best_model = clf
            best_params = params

    return best_score, best_model, best_params

# -- Neural Network --

class MatchNN(nn.Module):

    def __init__(self, in_features, hidden_layer=64, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_layer),
            nn.BatchNorm1d(hidden_layer),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_layer, hidden_layer // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_layer // 2, len(CLASSIFIERS))
        )

    def forward(self, x):
        return self.net(x)

def train_model(x_train, y_train, x_val, y_val, hidden_layer=64, learning_rate=1e-3, 
                dropout=0.3, weight_decay=1e-2, epochs=80, batch_size=64, class_weight=None):
    
    torch.manual_seed(42)
    train_ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = MatchNN(x_train.shape[1], hidden_layer=hidden_layer, dropout=dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    weight_tensor = (torch.tensor(class_weight, dtype=torch.float32) if class_weight is not None else None)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)

    x_val_tensor = torch.tensor(x_val, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.long)

    best_score = float("inf")
    best_state = None

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_outputs = model(x_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor).item()
            if val_loss < best_score:
                best_score = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_score

def predict_with_model(model, scaler, x):
    x_scaled = scaler.transform(x)
    model.eval()
    with torch.no_grad():
        outputs = model(torch.tensor(x_scaled, dtype=torch.float32))
        probabilities = torch.softmax(outputs, dim=1).numpy()
    predictions = np.array(CLASSIFIERS)[np.argmax(probabilities, axis=1)]

    return predictions, probabilities

def tune_nn(x_train, y_train, x_val, y_val, class_weight=None):
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    y_train_index = y_train.map(LABEL_TO_INDEX).values
    y_val_index = y_val.map(LABEL_TO_INDEX).values

    configurations = [
        {"hidden_layer": 64, "learning_rate": 1e-3, "dropout": 0.3, "weight_decay": 1e-2},
        {"hidden_layer": 64, "learning_rate": 5e-4, "dropout": 0.4, "weight_decay": 5e-2},
        {"hidden_layer": 128, "learning_rate": 1e-3, "dropout": 0.3, "weight_decay": 1e-2},
        {"hidden_layer": 128, "learning_rate": 5e-4, "dropout": 0.4, "weight_decay": 5e-2},
    ]

    best_score = float("inf")
    best_model = None
    best_congig = None

    for config in configurations:
        model, val_loss = train_model(x_train_scaled, y_train_index, x_val_scaled, y_val_index,
                                class_weight=class_weight, **config)
        if val_loss < best_score:
            best_score = val_loss
            best_model = model
            best_config = config

    return best_score, best_model, best_config, scaler

def balanced_weights(y):
    # same formula as class_weight="balanced" in sklearn, in H, D, A order
    counts = y.value_counts()
    return [len(y) / (len(CLASSIFIERS) * counts[c]) for c in CLASSIFIERS]

def train_all(x_train, y_train, x_val, y_val, x_test, y_test, balanced=False):
    tag = " (balanced)" if balanced else ""
    suffix = "_balanced" if balanced else ""
    sk_weight = "balanced" if balanced else None
    nn_weight = balanced_weights(y_train) if balanced else None

    # Random Forest
    rf_score, rf_model, rf_params = tune_random_forest(x_train, y_train, x_val, y_val, class_weight=sk_weight)
    print(f"Best Random Forest{tag} parameters: {rf_params} with log loss: {rf_score:.4f}")

    eval_predictions(f"Random Forest{tag} - Validation", y_val, rf_model.predict(x_val),
                    reorder_probabilities(rf_model.predict_proba(x_val), rf_model.classes_))

    rf_test_probabilities = reorder_probabilities(rf_model.predict_proba(x_test), rf_model.classes_)
    eval_predictions(f"Random Forest{tag} - Test", y_test, rf_model.predict(x_test), rf_test_probabilities)

    # Gradient Boosting
    gb_score, gb_model, gb_params = tune_gradient_boosting(x_train, y_train, x_val, y_val, class_weight=sk_weight)
    print(f"Best Gradient Boosting{tag} parameters: {gb_params} with log loss: {gb_score:.4f}")

    eval_predictions(f"Gradient Boosting{tag} - Validation", y_val, gb_model.predict(x_val),
                    reorder_probabilities(gb_model.predict_proba(x_val), gb_model.classes_))

    gb_test_probabilities = reorder_probabilities(gb_model.predict_proba(x_test), gb_model.classes_)
    eval_predictions(f"Gradient Boosting{tag} - Test", y_test, gb_model.predict(x_test), gb_test_probabilities)

    # Neural Network
    nn_score, nn_model, nn_config, scaler = tune_nn(x_train, y_train, x_val, y_val, class_weight=nn_weight)
    print(f"Best Neural Network{tag} configuration: {nn_config} with log loss: {nn_score:.4f}")

    nn_val_predictions, nn_val_probabilities = predict_with_model(nn_model, scaler, x_val)
    eval_predictions(f"Neural Network{tag} - Validation", y_val, nn_val_predictions, nn_val_probabilities)

    nn_test_predictions, nn_test_probabilities = predict_with_model(nn_model, scaler, x_test)
    eval_predictions(f"Neural Network{tag} - Test", y_test, nn_test_predictions, nn_test_probabilities)

    # Save models and scalers
    joblib.dump(rf_model, ARTIFACTS_DIR / f"random_forest_model{suffix}.joblib")
    joblib.dump(gb_model, ARTIFACTS_DIR / f"gradient_boosting_model{suffix}.joblib")
    torch.save({"state_dict": nn_model.state_dict(), "config": nn_config, "scaler": scaler},
               ARTIFACTS_DIR / f"neural_network_model{suffix}.pt")

    np.savez(ARTIFACTS_DIR / f"test_probabilities{suffix}.npz",
                rf=rf_test_probabilities,
                gb=gb_test_probabilities,
                nn=nn_test_probabilities,
                y_test=y_test.values,
    )

def main():
    x_train, y_train, x_val, y_val, x_test, y_test, test_info = load_and_split_data()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_all(x_train, y_train, x_val, y_val, x_test, y_test)
    # same models again with class weights, to see if they pick up more draws
    train_all(x_train, y_train, x_val, y_val, x_test, y_test, balanced=True)

if __name__ == "__main__":
    main()
