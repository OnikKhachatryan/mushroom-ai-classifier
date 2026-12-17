from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "mushrooms.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "class", "cap-shape", "cap-surface", "cap-color",
    "bruises", "odor", "gill-attachment", "gill-spacing",
    "gill-size", "gill-color", "stalk-shape", "stalk-root",
    "stalk-surface-above-ring", "stalk-surface-below-ring",
    "stalk-color-above-ring", "stalk-color-below-ring",
    "veil-type", "veil-color", "ring-number", "ring-type",
    "spore-print-color", "population", "habitat"
]

FEATURES = COLUMNS[1:]


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}\n"
            "Place agaricus-lepiota.data in the data folder "
            "and rename it mushrooms.csv."
        )

    df = pd.read_csv(
        DATA_PATH,
        header=None,
        names=COLUMNS,
        dtype=str
    )

    if df.shape[1] != len(COLUMNS):
        raise ValueError("Dataset does not have the expected 23 columns.")

    df = df.dropna(subset=["class"])
    df = df[df["class"].isin(["e", "p"])].copy()

    if df.empty:
        raise ValueError("No valid edible/poisonous records found.")

    for column in FEATURES:
        df[column] = df[column].fillna("?").astype(str)

    return df


def build_pipeline(classifier):
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                FEATURES
            )
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


def main():
    print("Loading Mushroom Dataset...")
    df = load_dataset()

    X = df[FEATURES]
    y = df["class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            random_state=42,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ),
        "Support Vector Machine": SVC(
            kernel="rbf",
            C=2.0,
            class_weight="balanced"
        )
    }

    results = {}
    best_model = None
    best_name = None
    best_f1 = -1

    print(f"Dataset loaded: {len(df):,} records")
    print("Training models...\n")

    for name, classifier in models.items():
        print(f"Training {name}...")

        pipeline = build_pipeline(classifier)
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, pos_label="p", zero_division=0
        )
        recall = recall_score(
            y_test, predictions, pos_label="p", zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, pos_label="p", zero_division=0
        )

        results[name] = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "confusion_matrix": confusion_matrix(
                y_test, predictions, labels=["e", "p"]
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=["e", "p"],
                target_names=["Edible", "Poisonous"],
                output_dict=True,
                zero_division=0
            )
        }

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f}"
        )

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline
            best_name = name

    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")

    output = {
        "dataset_rows": int(len(df)),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "features": FEATURES,
        "class_distribution": {
            "edible": int((y == "e").sum()),
            "poisonous": int((y == "p").sum())
        },
        "best_model": best_name,
        "results": results
    }

    with open(MODEL_DIR / "results.json", "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n===================================")
    print("TRAINING COMPLETED")
    print("Best model:", best_name)
    print(f"Best poisonous-class F1-score: {best_f1:.4f}")
    print("Saved: models/best_model.pkl")
    print("Saved: models/results.json")
    print("===================================")


if __name__ == "__main__":
    main()
