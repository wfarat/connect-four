"""Simple Fashion-MNIST classification pipeline using Scikit-learn and TensorFlow.

Dataset: zalandoresearch/fashion-mnist (60,000 train / 10,000 test 28x28 grayscale
clothing images across 10 categories).
"""

import numpy as np
import tensorflow as tf
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

CLASS_NAMES: list[str] = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Flatten (N, 28, 28) grayscale images into (N, 784) float32 vectors."""
    return images.reshape(len(images), -1).astype(np.float32)


class TensorFlowClassifier(ClassifierMixin, BaseEstimator):
    """Minimal Scikit-learn wrapper around a TensorFlow/Keras neural network."""

    def __init__(
        self,
        epochs: int = 10,
        batch_size: int = 128,
        random_state: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _build_model(self, input_dim: int, num_classes: int) -> tf.keras.Model:
        """Build and compile a simple feed-forward neural network."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(input_dim,)),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dropout(0.2),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TensorFlowClassifier":
        """Train the Keras model on standardized 2D feature vectors."""
        tf.keras.utils.set_random_seed(self.random_state)
        self.classes_ = np.unique(y)
        self.model_ = self._build_model(
            input_dim=x.shape[1],
            num_classes=len(self.classes_),
        )
        self.model_.fit(
            x,
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=1,
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict clothing class labels for standardized 2D inputs."""
        check_is_fitted(self, ["model_", "classes_"])
        probabilities = self.model_.predict(x, batch_size=self.batch_size, verbose=0)
        return self.classes_[np.argmax(probabilities, axis=1)]


def build_pipeline() -> Pipeline:
    """Create the Scikit-learn + TensorFlow pipeline for Fashion-MNIST."""
    return Pipeline(
        steps=[
            ("flatten", FunctionTransformer(flatten_images)),
            ("scaler", StandardScaler()),
            ("classifier", TensorFlowClassifier(epochs=10, batch_size=128)),
        ]
    )


def main() -> None:
    """Load Fashion-MNIST, fit the pipeline, and print accuracy and report."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES))


if __name__ == "__main__":
    main()
