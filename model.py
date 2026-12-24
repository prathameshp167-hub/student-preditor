"""Train the student performance model on synthetic data."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

FEATURES = ["attendance", "internal", "assignment", "study_hours", "previous"]
LABELS = ["Pass", "Needs Improvement", "Fail"]
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


def train():
    """Create the data, train, evaluate and save the model."""
    rng = np.random.default_rng(42)
    n = 2000
    ability = rng.uniform(0, 1, n)

    def marks(low, high):
        return np.clip(low + ability * (high - low) + rng.normal(0, 10, n), 0, 100).round(1)

    data = pd.DataFrame({
        "attendance": marks(40, 98),
        "internal": marks(25, 92),
        "assignment": marks(35, 98),
        "study_hours": np.clip(ability * 6 + rng.normal(0, 1, n), 0, 12).round(1),
        "previous": marks(30, 92)})

    score = (0.2 * data.attendance + 0.3 * data.internal + 0.15 * data.assignment
             + 0.15 * np.minimum(data.study_hours * 16, 100) + 0.2 * data.previous)
    data["result"] = np.select([score < 50, score < 66],
                               ["Fail", "Needs Improvement"], "Pass")

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data["result"], test_size=0.2, random_state=42,
        stratify=data["result"])

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (rows = actual, columns = predicted)")
    print(pd.DataFrame(confusion_matrix(y_test, y_pred, labels=LABELS),
                       index=LABELS, columns=LABELS))

    joblib.dump(model, MODEL_PATH)
    print("Saved", MODEL_PATH)
    return model


if __name__ == "__main__":
    train()