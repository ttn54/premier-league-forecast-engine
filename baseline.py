import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from features import drop_cold_start

def always_home_baseline(y):
        return ["H"] * len(y)

def main():
    # Load data
    df = pd.read_csv("features.csv")
    df["Date"] = pd.to_datetime(df["Date"])

    #temp date split
    # Replace dates later with Arsh's final split
    test = df[df["Date"] >= "2024-08-01"]

    #drop cold start rows(less than 5 games)
    df= drop_cold_start(df, min_prior=5)

    #Actual results
    y_test = test["FTR"]

    # Baseline: always predict home win
    predictions = always_home_baseline(y_test)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["H","D","A"]
    )

    print("Always Home Win Baseline")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")

    print("\nConfusion Matrix")
    print(matrix)

if __name__ == "__main__":
    main()