import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

# Load data
df = pd.read_csv("features.csv")
df["Date"] = pd.to_datetime(df["Date"])

#temp date split
# Replace dates later with Arsh's final split
test = df[df["Date"] >= "2024-08-01"]

#Actual results
y_test = test["FTR"]

# Baseline: always predict home win
predictions = ["H"] * len(y_test)

# Evaluate
accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(
    y_test,
    predictions,
    average="macro",
    zero_division=0
)

print("Always Home Win Baseline")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {f1:.4f}")