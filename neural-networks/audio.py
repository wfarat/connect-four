"""Spoken digit audio classification combining Scikit-learn and TensorFlow.

Uses the Free Spoken Digit Dataset (Jakobovski/free-spoken-digit-dataset):
3,000 mono 8 kHz WAV recordings of spoken digits 0..9 across 6 speakers.
Each recording is padded/trimmed to 1 second and converted into a 2D
log-spectrogram ("sound image") classified by a TensorFlow 2D CNN inside a
Scikit-learn Pipeline.
"""

from pathlib import Path
import urllib.request
import warnings
import zipfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import spectrogram
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted
import tensorflow as tf

FSDD_URL = (
    "https://github.com/Jakobovski/free-spoken-digit-dataset/"
    "archive/refs/heads/master.zip"
)
CACHE_DIR = Path.home() / ".keras" / "datasets" / "fsdd"

SAMPLE_RATE = 8000  # 8 kHz audio recordings
CLIP_SAMPLES = SAMPLE_RATE  # Fixed 1.0-second window (8,000 samples)
SPECTROGRAM_SHAPE = (65, 124, 1)  # (freq_bins, time_steps, channels)
DIGIT_NAMES = [str(digit) for digit in range(10)]


def download_fsdd() -> Path:
    """Download and extract the Free Spoken Digit Dataset if not cached."""
    recordings_dir = CACHE_DIR / "free-spoken-digit-dataset-master" / "recordings"
    if recordings_dir.exists():
        return recordings_dir

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = CACHE_DIR / "fsdd-master.zip"
    print("Downloading Free Spoken Digit Dataset...")
    urllib.request.urlretrieve(FSDD_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(CACHE_DIR)
    return recordings_dir


def wav_to_spectrogram(wav_path: Path) -> np.ndarray:
    """Load a WAV clip, pad/trim to 1 second, and compute a 2D log-spectrogram."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        _, samples = wavfile.read(wav_path)

    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    samples = samples.astype(np.float32)
    peak = np.max(np.abs(samples))
    if peak > 0:
        samples /= peak

    if len(samples) < CLIP_SAMPLES:
        samples = np.pad(samples, (0, CLIP_SAMPLES - len(samples)))
    else:
        samples = samples[:CLIP_SAMPLES]

    _, _, power_spec = spectrogram(samples, fs=SAMPLE_RATE, nperseg=128, noverlap=64)
    log_spec = np.log1p(power_spec)[..., np.newaxis]
    return log_spec.astype(np.float32)


def load_audio_data() -> tuple[np.ndarray, np.ndarray]:
    """Load all 3,000 FSDD spoken digit recordings as 2D log-spectrograms."""
    recordings_dir = download_fsdd()
    wav_files = sorted(recordings_dir.glob("*.wav"))

    spectrograms = []
    labels = []
    for wav_path in wav_files:
        # Filename format: {digitLabel}_{speakerName}_{index}.wav
        digit_label = int(wav_path.stem.split("_")[0])
        spectrograms.append(wav_to_spectrogram(wav_path))
        labels.append(digit_label)

    return np.array(spectrograms, dtype=np.float32), np.array(labels, dtype=np.int32)


def flatten_spectrograms(specs: np.ndarray) -> np.ndarray:
    """Flatten 4D spectrogram tensors (N, 65, 124, 1) to 2D (N, 8060) vectors."""
    return specs.reshape(len(specs), -1).astype(np.float32)


def reshape_spectrograms(flat_specs: np.ndarray) -> np.ndarray:
    """Reshape standardized 2D vectors back into (N, 65, 124, 1) spectrograms."""
    return flat_specs.reshape(-1, *SPECTROGRAM_SHAPE).astype(np.float32)


class TensorFlowAudioClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-learn wrapper around a TensorFlow 2D CNN for spectrogram inputs."""

    def __init__(
        self,
        epochs: int = 15,
        batch_size: int = 32,
        random_state: int = 42,
    ) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _build_model(self, num_classes: int) -> tf.keras.Model:
        """Build and compile a compact 2D CNN over time-frequency spectrograms."""
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=SPECTROGRAM_SHAPE),
                tf.keras.layers.Conv2D(16, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
                tf.keras.layers.MaxPooling2D((2, 2)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(64, activation="relu"),
                tf.keras.layers.Dense(num_classes, activation="softmax"),
            ]
        )
        model.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def fit(self, x: np.ndarray, y: np.ndarray) -> "TensorFlowAudioClassifier":
        """Train the 2D CNN on standardized log-spectrograms."""
        tf.keras.utils.set_random_seed(self.random_state)
        self.classes_ = np.unique(y)
        self.model_ = self._build_model(num_classes=len(self.classes_))

        x_train, x_val, y_train, y_val = train_test_split(
            x, y, test_size=0.1, random_state=self.random_state, stratify=y
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True
        )
        self.model_.fit(
            x_train,
            y_train,
            validation_data=(x_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=[early_stopping],
            verbose=1,
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict spoken digit labels (0..9) from log-spectrograms."""
        check_is_fitted(self, ["model_", "classes_"])
        probabilities = self.model_.predict(x, batch_size=self.batch_size, verbose=0)
        return self.classes_[np.argmax(probabilities, axis=1)]


def build_pipeline() -> Pipeline:
    """Create the Scikit-learn + TensorFlow audio classification pipeline."""
    return Pipeline(
        steps=[
            ("flatten", FunctionTransformer(flatten_spectrograms)),
            ("scaler", StandardScaler()),
            ("reshape", FunctionTransformer(reshape_spectrograms)),
            ("classifier", TensorFlowAudioClassifier(epochs=15, batch_size=32)),
        ]
    )


def main() -> None:
    """Download FSDD, train the spectrogram CNN pipeline, and evaluate."""
    x, y = load_audio_data()
    print(f"Loaded {len(x)} audio clips | Spectrogram shape: {x.shape[1:]}")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=DIGIT_NAMES))


if __name__ == "__main__":
    main()
