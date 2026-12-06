from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().with_name("student-mat.csv")
PASSING_GRADE = 10


def main() -> None:
    df = pd.read_csv(DATA_PATH, sep=";")

    y = (df["G3"] >= PASSING_GRADE).astype("int8")
    X = pd.get_dummies(
        df.drop(columns=["G3"]),
        drop_first=True,
        dtype=int,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.1,
        max_iter=1500,
        random_state=42,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("ANN Student Performance Classification")
    print(f"Dataset: {DATA_PATH.name}")
    print(f"Classification rule: G3 >= {PASSING_GRADE}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")

    print("\nConfusion Matrix:")
    print("Rows: Actual  |  Columns: Predicted")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Fail", "Pass"],
            zero_division=0,
        )
    )


if __name__ == "__main__":
    main()