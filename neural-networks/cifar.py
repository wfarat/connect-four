"""Animal recognition pipeline combining Scikit-learn and TensorFlow on CIFAR-10.

This module demonstrates how to integrate TensorFlow (Keras) and Scikit-learn
in a single, leak-free machine learning workflow:
1. TensorFlow loads the CIFAR-10 image dataset and defines a Convolutional
   Neural Network (CNN) tailored for RGB image recognition.
2. Scikit-learn filters/splits data, standardizes pixel values via
   ``StandardScaler`` inside a ``Pipeline``, and evaluates predictions using
   ``accuracy_score``, ``classification_report``, and ``confusion_matrix``.

Only the 6 animal classes from CIFAR-10 (bird, cat, deer, dog, frog, horse)
are kept, remapped to labels 0..5.
"""

import numpy as np
import tensorflow as tf
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

IMAGE_SHAPE: tuple[int, int, int] = (32, 32, 3)

# Mapping from original CIFAR-10 class IDs to animal names (vehicles excluded).
ANIMAL_CLASS_MAP: dict[int, str] = {
    2: "bird",
    3: "cat",
    4: "deer",
    5: "dog",
    6: "frog",
    7: "horse",
}
ANIMAL_NAMES: list[str] = list(ANIMAL_CLASS_MAP.values())


def filter_animal_samples(
    images: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only animal images from CIFAR-10 and remap labels to 0..5.

    Args:
        images: Array of RGB images with shape ``(n_samples, 32, 32, 3)``.
        labels: Array of original CIFAR-10 integer labels ``(n_samples, 1)``
            or ``(n_samples,)`` with values in ``0..9``.

    Returns:
        A tuple ``(animal_images, remapped_labels)`` where ``animal_images``
        contains only samples belonging to ``ANIMAL_CLASS_MAP`` and
        ``remapped_labels`` is a 1D integer array with values in ``0..5``.
    """
    flat_labels = labels.reshape(-1)
    animal_ids = list(ANIMAL_CLASS_MAP.keys())

    mask = np.isin(flat_labels, animal_ids)
    filtered_images = images[mask]
    filtered_labels = flat_labels[mask]

    # Map original CIFAR-10 IDs (2..7) to contiguous indices (0..5).
    id_to_index = {cifar_id: idx for idx, cifar_id in enumerate(animal_ids)}
    remapped_labels = np.array(
        [id_to_index[int(label)] for label in filtered_labels], dtype=np.int32
    )
    return filtered_images, remapped_labels


def load_animal_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load CIFAR-10 and return train/test splits restricted to animal classes.

    Returns:
        Tuple ``(x_train, y_train, x_test, y_test)`` containing 30,000 training
        and 6,000 test RGB images of shape ``(32, 32, 3)`` alongside integer
        animal labels in ``0..5``.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    x_train_animals, y_train_animals = filter_animal_samples(x_train, y_train)
    x_test_animals, y_test_animals = filter_animal_samples(x_test, y_test)
    return x_train_animals, y_train_animals, x_test_animals, y_test_animals


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Flatten 4D RGB image tensors into 2D float32 feature vectors.

    Scikit-learn preprocessors such as ``StandardScaler`` expect 2D tabular
    inputs of shape ``(n_samples, n_features)``.

    Args:
        images: Image array of shape ``(n_samples, 32, 32, 3)``.

    Returns:
        2D ``float32`` array of shape ``(n_samples, 3072)``.
    """
    n_samples = images.shape[0]
    return images.reshape(n_samples, -1).astype(np.float32)


def reshape_images(flat_images: np.ndarray) -> np.ndarray:
    """Reshape standardized 2D feature vectors back into 4D RGB images.

    Convolutional layers in TensorFlow expect spatial dimensions
    ``(n_samples, height, width, channels)``.

    Args:
        flat_images: 2D array of shape ``(n_samples, 3072)``.

    Returns:
        4D ``float32`` array of shape ``(n_samples, 32, 32, 3)``.
    """
    return flat_images.reshape(-1, *IMAGE_SHAPE).astype(np.float32)


class TensorFlowAnimalClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn compatible wrapper around a TensorFlow/Keras CNN model.

    Inheriting from ``ClassifierMixin`` and ``BaseEstimator`` allows a
    TensorFlow neural network to participate directly in a Scikit-learn
    ``Pipeline`` with standard ``.fit()``, ``.predict()``, ``.predict_proba()``,
    and ``.score()`` methods.

    Attributes:
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size used during training and inference.
        learning_rate: Step size for the Adam optimizer.
        dropout_rate: Fraction of units dropped before the dense layer to
            reduce overfitting.
        validation_split: Fraction of training samples reserved for stratified
            early-stopping validation.
        random_state: Seed for reproducible weight initialization and splits.
        verbose: Keras training verbosity (``0`` = silent, ``1`` = progress bar,
            ``2`` = one line per epoch).
    """

    def __init__(
        self,
        epochs: int = 10,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        dropout_rate: float = 0.3,
        validation_split: float = 0.1,
        random_state: int = 42,
        verbose: int = 1,
    ) -> None:
        """Initialize CNN hyperparameters for Scikit-learn compatibility."""
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.validation_split = validation_split
        self.random_state = random_state
        self.verbose = verbose

    def _build_model(self, num_classes: int) -> tf.keras.Model:
        """Construct and compile a 3-block Convolutional Neural Network.

        Args:
            num_classes: Number of target animal classes to predict.

        Returns:
            A compiled ``tf.keras.Sequential`` CNN model.
        """
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=IMAGE_SHAPE),
                # Block 1: detect low-level edges and color gradients
                tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                # Block 2: combine edges into textures and local shapes
                tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                # Block 3: capture higher-level animal parts (ears, wings, legs)
                tf.keras.layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                # Classification head
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dropout(self.dropout_rate),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TensorFlowAnimalClassifier":
        """Train the TensorFlow CNN using a stratified validation split.

        Args:
            x: Standardized training images of shape ``(n_samples, 32, 32, 3)``.
            y: Integer target labels of shape ``(n_samples,)``.

        Returns:
            ``self``, following the Scikit-learn estimator convention.
        """
        tf.keras.utils.set_random_seed(self.random_state)

        self.classes_ = np.unique(y)
        self.model_ = self._build_model(num_classes=len(self.classes_))

        # Use Scikit-learn's stratified split so every animal class is equally
        # represented in the validation set monitored by EarlyStopping.
        x_train, x_val, y_train, y_val = train_test_split(
            x,
            y,
            test_size=self.validation_split,
            random_state=self.random_state,
            stratify=y,
        )

        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        )

        self.history_ = self.model_.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stopping],
            verbose=self.verbose,
        )
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict class probability distributions for input animal images.

        Args:
            x: Standardized images of shape ``(n_samples, 32, 32, 3)``.

        Returns:
            2D probability array of shape ``(n_samples, n_classes)``.
        """
        check_is_fitted(self, ["model_", "classes_"])
        return self.model_.predict(x, batch_size=self.batch_size, verbose=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict the most likely animal class index for each image.

        Args:
            x: Standardized images of shape ``(n_samples, 32, 32, 3)``.

        Returns:
            1D array of predicted integer class labels of shape ``(n_samples,)``.
        """
        probabilities = self.predict_proba(x)
        best_class_indices = np.argmax(probabilities, axis=1)
        return self.classes_[best_class_indices]


def build_pipeline(epochs: int = 10, batch_size: int = 64) -> Pipeline:
    """Create the end-to-end Scikit-learn + TensorFlow training pipeline.

    Pipeline stages:
    1. ``flatten``: Convert ``(N, 32, 32, 3)`` images to ``(N, 3072)`` vectors.
    2. ``scaler``: Fit ``StandardScaler`` on training pixels only (no leakage).
    3. ``reshape``: Restore ``(N, 32, 32, 3)`` tensors for 2D convolutions.
    4. ``classifier``: Train and predict with the TensorFlow CNN wrapper.

    Args:
        epochs: Maximum training epochs for the CNN classifier.
        batch_size: Mini-batch size for training and inference.

    Returns:
        Configured ``sklearn.pipeline.Pipeline`` instance.
    """
    return Pipeline(
        steps=[
            ("flatten", FunctionTransformer(flatten_images)),
            ("scaler", StandardScaler()),
            ("reshape", FunctionTransformer(reshape_images)),
            (
                "classifier",
                TensorFlowAnimalClassifier(epochs=epochs, batch_size=batch_size),
            ),
        ]
    )


def main() -> None:
    """Load CIFAR-10 animals, train the pipeline, and print evaluation metrics."""
    print("Loading CIFAR-10 animal subset...")
    x_train, y_train, x_test, y_test = load_animal_data()
    print(
        f"Training samples: {len(x_train)} | Test samples: {len(x_test)} | "
        f"Classes: {', '.join(ANIMAL_NAMES)}"
    )

    pipeline = build_pipeline(epochs=10, batch_size=64)
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {accuracy:.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=ANIMAL_NAMES))
    print("Confusion Matrix (rows = true animal, columns = predicted animal):")
    print(confusion_matrix(y_test, y_pred))


if __name__ == "__main__":
    main()
