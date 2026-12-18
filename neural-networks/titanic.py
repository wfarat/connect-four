"""Titanic survival classification comparing two neural-network sizes.

Trains and evaluates a small Multi-Layer Perceptron ``(4,)`` against a larger
Multi-Layer Perceptron ``(64, 32)`` under identical preprocessing, split,
optimizer, and regularization settings to isolate the effect of network size
on predictions and generalization.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path(__file__).parent / "data" / "titanic.csv"
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Pclass",
    "Age",
    "SibSp",
    "Parch",
    "LogFare",
    "FamilySize",
    "IsAlone",
    "HasCabin",
]
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title"]
TARGET_NAMES = ["Did Not Survive (0)", "Survived (1)"]

# Two distinct network architectures compared under identical training settings.
NETWORK_SIZES: dict[str, tuple[int, ...]] = {
    "Small MLP (4,)": (4,),
    "Large MLP (64, 32)": (64, 32),
}


def load_data() -> pd.DataFrame:
    """Load Titanic data and add leak-free, row-level engineered features."""
    df = pd.read_csv(DATA_PATH)

    # Row-level transforms only (no cross-row stats computed before splitting)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["LogFare"] = np.log1p(df["Fare"])

    title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    df["Title"] = title.where(title.isin(["Mr", "Miss", "Mrs", "Master"]), "Rare")

    return df


def build_pipeline(hidden_layer_sizes: tuple[int, ...]) -> Pipeline:
    """Build a preprocessing + MLPClassifier pipeline for a given network size.

    All other hyperparameters (``solver='adam'``, ``alpha=0.01``,
    ``max_iter=3000``, ``random_state=42``) are held constant so differences in
    predictions come purely from changing ``hidden_layer_sizes``.

    Args:
        hidden_layer_sizes: Tuple specifying the number of neurons in each
            hidden layer, e.g. ``(4,)`` or ``(64, 32)``.

    Returns:
        Configured ``sklearn.pipeline.Pipeline`` instance.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        solver="adam",
        alpha=0.01,
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("mlp", mlp),
        ]
    )


def evaluate_network(
    name: str,
    hidden_layer_sizes: tuple[int, ...],
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> np.ndarray:
    """Train, cross-validate, and evaluate a single neural-network architecture.

    Args:
        name: Display label for the network configuration.
        hidden_layer_sizes: Hidden-layer neuron counts for ``MLPClassifier``.
        x_train: Training feature DataFrame.
        x_test: Test feature DataFrame.
        y_train: Training survival labels.
        y_test: Test survival labels.
        cv: Stratified K-fold splitter shared across models.

    Returns:
        1D array of test-set predictions ``y_pred`` for comparison.
    """
    pipeline = build_pipeline(hidden_layer_sizes=hidden_layer_sizes)
    cv_accuracy = cross_val_score(
        pipeline, x_train, y_train, cv=cv, scoring="accuracy"
    ).mean()

    pipeline.fit(x_train, y_train)
    y_train_pred = pipeline.predict(x_train)
    y_test_pred = pipeline.predict(x_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    overfit_gap = train_acc - test_acc

    print(f"=== {name} ===")
    print(
        f"Train Accuracy: {train_acc:.3f} | 5-Fold CV Accuracy: {cv_accuracy:.3f} | "
        f"Test Accuracy: {test_acc:.3f} | Train-Test Gap: {overfit_gap:+.3f}"
    )
    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred, target_names=TARGET_NAMES))
    print("Confusion Matrix (rows = true class, columns = predicted class):")
    print(confusion_matrix(y_test, y_test_pred))
    print()

    return y_test_pred


def main() -> None:
    """Compare a small and a large neural network on the Titanic dataset."""
    df = load_data()
    x = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Survived"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    predictions: dict[str, np.ndarray] = {}
    for name, hidden_sizes in NETWORK_SIZES.items():
        predictions[name] = evaluate_network(
            name=name,
            hidden_layer_sizes=hidden_sizes,
            x_train=x_train,
            x_test=x_test,
            y_train=y_train,
            y_test=y_test,
            cv=cv,
        )

    small_pred = predictions["Small MLP (4,)"]
    large_pred = predictions["Large MLP (64, 32)"]
    changed_count = int(np.sum(small_pred != large_pred))
    total_test = len(y_test)

    print("=== Prediction Comparison ===")
    print(
        f"Passengers with different predictions between Small (4,) and "
        f"Large (64, 32): {changed_count}/{total_test} "
        f"({changed_count / total_test:.1%})"
    )
    print(
        f"Predicted survivors — Small (4,): {int(np.sum(small_pred))} | "
        f"Large (64, 32): {int(np.sum(large_pred))} | "
        f"Actual survivors: {int(np.sum(y_test))}"
    )


if __name__ == "__main__":
    main()
