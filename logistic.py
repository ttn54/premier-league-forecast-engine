import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, log_loss

from features import (
    drop_cold_start,
    train_val_test_split,
    VAL_START,
    TEST_START,
)

# Load data
df = pd.read_csv("features.csv")
df["Date"] = pd.to_datetime(df["Date"])

df= drop_cold_start(df, min_prior=5)

train, val, test = train_val_test_split(
    df,
    VAL_START,
    TEST_START
)

feature_columns = [ 
    column for column in df.columns
    if column.startswith(("home_", "away_", "elo_"))
]


x_train = train[feature_columns]
y_train = train["FTR"]

x_val = val[feature_columns]
y_val = val["FTR"]

x_test = test[feature_columns]
y_test = test["FTR"]

# # -----------------------------------
# # TEMPORARY: choose best C using validation set
# # -----------------------------------

# c_values = [0.01, 0.1, 1.0, 10.0, 100.0]

# for c in c_values:
#     temp_model = make_pipeline(
#         StandardScaler(),
#         LogisticRegression(C=c, max_iter=1000)
#     )

#     temp_model.fit(x_train, y_train)

#     val_predictions = temp_model.predict(x_val)
#     val_probabilities = temp_model.predict_proba(x_val)

#     val_accuracy = accuracy_score(y_val, val_predictions)

#     val_f1 = f1_score(
#         y_val,
#         val_predictions,
#         average="macro",
#         zero_division=0
#     )

#     val_loss = log_loss(
#         y_val,
#         val_probabilities,
#         labels=temp_model.classes_
#     )

#     print(f"C = {c}")
#     print(f"Accuracy: {val_accuracy:.4f}")
#     print(f"Macro F1: {val_f1:.4f}")
#     print(f"Log Loss: {val_loss:.4f}")
#     print()

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(C = 10.0, max_iter=1000)
    # C gotten from validation test: best Macro F1 and lowest validation log loss
)
#train Logistic Regression on Train split
model.fit(x_train, y_train)

# Validation predictions
val_predictions = model.predict(x_val)
val_probabilities = model.predict_proba(x_val)

# Validation metrics
val_accuracy = accuracy_score(y_val, val_predictions)

val_f1 = f1_score(
    y_val,
    val_predictions,
    average="macro",
    zero_division=0
)

val_loss = log_loss(
    y_val,
    val_probabilities,
    labels=model.classes_
)

val_matrix = confusion_matrix(
    y_val,
    val_predictions,
    labels=["H", "D", "A"]
)

print("Validation Results")
print(f"Accuracy: {val_accuracy:.4f}")
print(f"Macro F1: {val_f1:.4f}")
print(f"Log Loss: {val_loss:.4f}")

print("\nValidation Confusion Matrix")
print(val_matrix)

#final test predictions
predictions = model.predict(x_test)
probabilities = model.predict_proba(x_test)

# Change probabilities class order(H,D,A) to remain consistent with rest of code
class_order = list(model.classes_)

probabilities_hda = probabilities[
    :,
    [
        class_order.index("H"),
        class_order.index("D"),
        class_order.index("A")
    ]
]

# Evaluate
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

loss = log_loss(
    y_test,
    probabilities_hda,
    labels=["H", "D", "A"]
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["H","D","A"]
)

print("\nTest Results")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {f1:.4f}")
print(f"Log Loss: {loss:.4f}")

print("\nConfusion Matrix")
print(matrix)

print("\nProbability Class Order")
print(["H","D","A"])