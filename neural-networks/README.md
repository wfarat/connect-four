# Neural Networks — Tabular, Image & Audio Classification

Four neural-network training pipelines built with **Scikit-learn** and **TensorFlow**:

1. **`titanic.py`** — Tabular binary classification (passenger survival) comparing two neural-network sizes in Scikit-learn.
2. **`cifar.py`** — RGB image classification (6 animal classes from CIFAR-10) combining Scikit-learn and TensorFlow.
3. **`clothes.py`** — Grayscale image classification (10 clothing categories from Fashion-MNIST) combining Scikit-learn and TensorFlow.
4. **`audio.py`** — Audio classification (10 spoken digits `0–9` from Free Spoken Digit Dataset) using 2D log-spectrograms with Scikit-learn and TensorFlow.

---

## Part 1: Titanic Survival Prediction — Network Size Comparison (`titanic.py`)

### Methods Used
- **Feature Engineering:** Adds leak-free, row-level features (`FamilySize`, `IsAlone`, `HasCabin`, `LogFare`, and extracted passenger `Title`).
- **Preprocessing (`ColumnTransformer` + `Pipeline`):**
  - Numeric features imputed with median (`SimpleImputer`) and standardized (`StandardScaler`).
  - Categorical features imputed with most frequent value and one-hot encoded (`OneHotEncoder`).
- **Controlled Architecture Comparison:** Trains two `MLPClassifier` models on the exact same 70/30 stratified split (`623` train / `268` test passengers) with identical settings (`solver='adam'`, `alpha=0.01`, `max_iter=3000`, `random_state=42`):
  - **Small MLP `(4,)`:** 1 hidden layer with 4 neurons.
  - **Large MLP `(64, 32)`:** 2 hidden layers with 64 and 32 neurons.

### Output

```text
=== Small MLP (4,) ===
Train Accuracy: 0.843 | 5-Fold CV Accuracy: 0.835 | Test Accuracy: 0.821 | Train-Test Gap: +0.022

Classification Report:
                     precision    recall  f1-score   support

Did Not Survive (0)       0.86      0.85      0.85       165
       Survived (1)       0.76      0.78      0.77       103

           accuracy                           0.82       268
          macro avg       0.81      0.81      0.81       268
       weighted avg       0.82      0.82      0.82       268

Confusion Matrix (rows = true class, columns = predicted class):
[[140  25]
 [ 23  80]]

=== Large MLP (64, 32) ===
Train Accuracy: 0.904 | 5-Fold CV Accuracy: 0.807 | Test Accuracy: 0.784 | Train-Test Gap: +0.120

Classification Report:
                     precision    recall  f1-score   support

Did Not Survive (0)       0.81      0.85      0.83       165
       Survived (1)       0.74      0.67      0.70       103

           accuracy                           0.78       268
          macro avg       0.77      0.76      0.77       268
       weighted avg       0.78      0.78      0.78       268

Confusion Matrix (rows = true class, columns = predicted class):
[[141  24]
 [ 34  69]]

=== Prediction Comparison ===
Passengers with different predictions between Small (4,) and Large (64, 32): 42/268 (15.7%)
Predicted survivors — Small (4,): 105 | Large (64, 32): 93 | Actual survivors: 103
```

### How Network Size Changes Predictions
- **Decision Boundary Complexity & Overfitting:** With only `623` training rows, `Small MLP (4,)` is constrained to learn smooth, general survival rules (such as passenger class, sex, and title), keeping its train–test gap tiny (`+0.022`) and achieving higher test accuracy (`82.1%`). `Large MLP (64, 32)` has far more trainable weights, allowing it to carve complex decision boundaries around noisy edge cases in the training data (`90.4%` train accuracy), which increases overfitting (`+0.120` gap) and drops test accuracy to `78.4%`.
- **Direct Shift in Individual Predictions:** Changing only `hidden_layer_sizes` flipped survival predictions for **`42 / 268` (`15.7%`) test passengers**. Specifically, the larger network became more conservative on borderline survivor profiles, reducing survivor recall from `0.78` (`80 / 103` survivors found) down to `0.67` (`69 / 103`).
- **Matching Capacity to Data:** Small tabular datasets favor compact architectures (or strong regularization), whereas high-dimensional inputs like `32 × 32 × 3` RGB images in `cifar.py` require much larger convolutional networks so the model does not **underfit**.

### Comparison with Classical ML ([`Classification/titanic.py`](https://github.com/wfarat/connect-four/tree/main/Classification))

Both projects evaluate on the **exact same 70/30 stratified split** (`test_size=0.3, random_state=42, stratify=y` — `268` test passengers: `165` died, `103` survived):

| Approach | Model | Train Acc. | Test Acc. | Survivor Precision | Survivor Recall | Survivor F1 | Survivors Found |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Classical ML** | Decision Tree (`Gini, depth=4`) | 0.846 | 0.799 | **0.87** | 0.56 | 0.68 | `58 / 103` |
| **Classical ML** | SVM (`RBF, default`) | — | 0.806 | 0.79 | 0.68 | 0.73 | `70 / 103` |
| **Classical ML** | SVM (`RBF, gamma=0.1`) | 0.843 | 0.810 | — | — | 0.736 | — |
| **Neural Network** | **Small MLP `(4,)`** | 0.843 | **0.821** | 0.76 | **0.78** | **0.77** | **`80 / 103`** |
| **Neural Network** | Large MLP `(64, 32)` | **0.904** | 0.784 | 0.74 | 0.67 | 0.70 | `69 / 103` |

- **Higher Recall & Best Overall F1 (`0.77` vs. `0.68–0.736`):** The depth-4 Decision Tree used rigid axis-aligned thresholds (such as `Age <= 3.5` on the male branch), achieving high precision (`0.87`) at the cost of missing nearly half of actual survivors (`58 / 103`, recall `0.56`). RBF SVM smoothed the decision boundary (`70 / 103`, recall `0.68`), while **`Small MLP (4,)`** combined non-linear hidden activations with engineered features (`Title`, `FamilySize`, `IsAlone`, `HasCabin`, `LogFare`) to catch **`80 / 103` survivors** (`0.821` test accuracy).
- **Same Overfitting Pattern Across Paradigms:** Just as unconstrained Decision Trees (`max_depth=None`: `0.976` train / `0.772` test) and high-curvature SVMs (`RBF, gamma=10`: `0.918` train / `0.720` test) overfit in `Classification`, expanding the neural network to **`Large MLP (64, 32)`** (`0.904` train / `0.784` test) memorized training noise and underperformed both RBF SVM and the 4-neuron MLP.
- **Takeaway for Tabular Data:** On small structured tables (~891 rows), neural networks do not automatically beat classical ML—an oversized MLP loses to SVM and even a shallow Decision Tree, whereas a right-sized MLP with domain feature engineering achieves the strongest balance of accuracy and survivor recall.

---

## Part 2: CIFAR-10 Animal Recognition (`cifar.py`)

### References
- [Can We Use Scikit-learn and TensorFlow Together? - GeeksforGeeks](https://www.geeksforgeeks.org/deep-learning/can-we-use-scikit-learn-and-tensorflow-together/)
- [CIFAR-10 Dataset Catalog - TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/cifar10)

### Methods Used
- **Dataset Filtering:** Loads CIFAR-10 (`32 × 32 × 3` RGB images), discards the 4 vehicle classes, and remaps the 6 animal classes (`bird`, `cat`, `deer`, `dog`, `frog`, `horse`) to labels `0..5` (30,000 training and 6,000 test images).
- **Scikit-learn `Pipeline`:** Flattens images (`FunctionTransformer`), standardizes pixel intensities using `StandardScaler` fit strictly on training data, reshapes back to `(32, 32, 3)`, and passes tensors to a custom estimator.
- **TensorFlow CNN Wrapper (`TensorFlowAnimalClassifier`):** Wraps a 3-block Keras Convolutional Neural Network (`Conv2D` + `MaxPooling2D` + `Dropout(0.3)` + `Dense`) using `ClassifierMixin` and `BaseEstimator`. Uses Scikit-learn's `train_test_split(..., stratify=y)` to create a balanced 10% validation set for Keras `EarlyStopping(patience=3, restore_best_weights=True)`.

### Output

```text
Epoch 1/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 13s 27ms/step - accuracy: 0.4866 - loss: 1.3131 - val_accuracy: 0.6093 - val_loss: 1.0513
Epoch 2/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 12s 28ms/step - accuracy: 0.6277 - loss: 0.9972 - val_accuracy: 0.6550 - val_loss: 0.9244
Epoch 3/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 14s 33ms/step - accuracy: 0.6813 - loss: 0.8595 - val_accuracy: 0.6843 - val_loss: 0.8374
Epoch 4/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 12s 29ms/step - accuracy: 0.7209 - loss: 0.7524 - val_accuracy: 0.7043 - val_loss: 0.8122
Epoch 5/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 12s 29ms/step - accuracy: 0.7528 - loss: 0.6739 - val_accuracy: 0.6987 - val_loss: 0.8237
Epoch 6/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 17s 41ms/step - accuracy: 0.7776 - loss: 0.6050 - val_accuracy: 0.6983 - val_loss: 0.8453
Epoch 7/10
422/422 ━━━━━━━━━━━━━━━━━━━━ 14s 32ms/step - accuracy: 0.8016 - loss: 0.5443 - val_accuracy: 0.7147 - val_loss: 0.8376

Test Accuracy: 0.701

Classification Report:
              precision    recall  f1-score   support

        bird       0.64      0.74      0.69      1000
         cat       0.56      0.57      0.57      1000
        deer       0.81      0.57      0.67      1000
         dog       0.67      0.65      0.66      1000
        frog       0.74      0.88      0.80      1000
       horse       0.83      0.79      0.81      1000

    accuracy                           0.70      6000
   macro avg       0.71      0.70      0.70      6000
weighted avg       0.71      0.70      0.70      6000

Confusion Matrix (rows = true animal, columns = predicted animal):
[[740  58  37  56  80  29]
 [110 575  30 158  98  29]
 [128 104 573  36  91  68]
 [ 63 189  31 647  36  34]
 [ 55  43   5  10 884   3]
 [ 60  58  32  53  11 786]]
```

### Understanding the Confusion Matrix

Each **row** is the **true animal** (1,000 test images per class) and each **column** is the **predicted animal**, ordered `[bird, cat, deer, dog, frog, horse]`:

| True \ Predicted | bird | cat | deer | dog | frog | horse |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **bird** | **740** | 58 | 37 | 56 | 80 | 29 |
| **cat** | 110 | **575** | 30 | 158 | 98 | 29 |
| **deer** | 128 | 104 | **573** | 36 | 91 | 68 |
| **dog** | 63 | 189 | 31 | **647** | 36 | 34 |
| **frog** | 55 | 43 | 5 | 10 | **884** | 3 |
| **horse** | 60 | 58 | 32 | 53 | 11 | **786** |

- **Main diagonal (`740, 575, 573, 647, 884, 786`):** Correct predictions per class (`4,205 / 6,000 = 70.1%`). Distinct silhouettes/colors like `frog` (`884`) and `horse` (`786`) are recognized most reliably.
- **Off-diagonal cells:** Specific misclassifications. The largest mutual confusion is **`cat` vs. `dog`** (`189` dogs predicted as cats; `158` cats predicted as dogs), followed by `deer` misclassified as `bird` (`128`) or `cat` (`104`) due to shared outdoor backgrounds and quadruped shapes.

### Why Test Accuracy Is ~0.70 (`70.1%`)
1. **Strong lift over random baseline:** With 6 balanced classes, random guessing yields `16.7%` (`1/6`); `70.1%` is over 4× random chance.
2. **Low image resolution (`32 × 32` pixels):** Fine facial and fur details distinguishing cats, dogs, and deer are heavily blurred at 32px resolution, dragging down those three classes (`0.57–0.67` F1) while frogs and horses reach `0.80–0.81` F1.
3. **Early stopping prevented overfitting:** Training accuracy reached `80.2%` by Epoch 7, whereas validation loss bottomed out at Epoch 4 (`val_loss: 0.8122`, `val_accuracy: 0.7043`) and then began rising. `EarlyStopping` halted after Epoch 7 and restored Epoch 4's weights so the model generalized (`0.701`) instead of memorizing training images.
4. **Lightweight CPU baseline:** The compact 3-block CNN omits data augmentation (random flips/crops), batch normalization, and deeper residual blocks to keep CPU training under ~90 seconds; adding augmentation and `BatchNormalization` typically pushes accuracy toward `80%+`.

---

## Part 3: Fashion-MNIST Clothing Classification (`clothes.py`)

### Reference
- [zalandoresearch/fashion-mnist — A MNIST-like Fashion Product Database](https://github.com/zalandoresearch/fashion-mnist)

### Methods Used
- **Dataset:** 60,000 training and 10,000 test `28 × 28` grayscale images across 10 clothing categories loaded via `tf.keras.datasets.fashion_mnist.load_data()`.
- **Scikit-learn + TensorFlow `Pipeline`:**
  1. `flatten` (`FunctionTransformer`): Converts `(N, 28, 28)` images into `(N, 784)` `float32` feature vectors.
  2. `scaler` (`StandardScaler`): Standardizes pixel intensities using training-set statistics only.
  3. `classifier` (`TensorFlowClassifier`): Minimal `ClassifierMixin` + `BaseEstimator` wrapper around a Keras feed-forward network (`Input(784) → Dense(128, relu) → Dropout(0.2) → Dense(10, softmax)`) trained for 10 epochs with `adam` and a 10% validation split.

### Output

```text
Test Accuracy: 0.882

Classification Report:
              precision    recall  f1-score   support

 T-shirt/top       0.81      0.85      0.83      1000
     Trouser       0.99      0.96      0.98      1000
    Pullover       0.81      0.80      0.80      1000
       Dress       0.88      0.90      0.89      1000
        Coat       0.79      0.82      0.81      1000
      Sandal       0.96      0.97      0.96      1000
       Shirt       0.72      0.66      0.69      1000
     Sneaker       0.94      0.95      0.94      1000
         Bag       0.97      0.96      0.97      1000
  Ankle boot       0.97      0.95      0.96      1000

    accuracy                           0.88     10000
   macro avg       0.88      0.88      0.88     10000
weighted avg       0.88      0.88      0.88     10000
```

### Results Summary
- **Overall Performance (`88.2%` test accuracy):** Even a single hidden layer (`128` ReLU neurons) with `StandardScaler` preprocessing achieves `0.882` accuracy across 10,000 test images (`10%` random baseline), because Fashion-MNIST items are centered against uniform dark backgrounds.
- **Best-Recognized Categories (`0.94–0.98` F1):** Items with distinct silhouettes—`Trouser` (`0.98`), `Bag` (`0.97`), `Sandal` (`0.96`), `Ankle boot` (`0.96`), and `Sneaker` (`0.94`)—are separated almost effortlessly.
- **Hardest Categories (`0.69–0.83` F1):** Upper-body garments (`Shirt` `0.69`, `Pullover` `0.80`, `Coat` `0.81`, and `T-shirt/top` `0.83`) share very similar outlines at `28 × 28` grayscale resolution without color cues, accounting for most remaining errors.

---

## Part 4: Spoken Digit Audio Classification (`audio.py`)

### Reference
- [Jakobovski/free-spoken-digit-dataset — A Free Audio Dataset of Spoken Digits (Audio MNIST)](https://github.com/Jakobovski/free-spoken-digit-dataset)

### Methods Used
- **Audio → 2D Log-Spectrograms:** Downloads and caches all 3,000 mono `8 kHz` `.wav` recordings (digits `0–9` spoken by 6 speakers). Normalizes peak amplitude, pads/trims each clip to a fixed 1.0-second window (`8,000` samples), and computes a `(65, 124, 1)` 2D log-magnitude spectrogram (`scipy.signal.spectrogram`), turning each sound clip into a `frequency × time` grayscale image.
- **Scikit-learn + TensorFlow `Pipeline`:** Uses an 80/20 stratified `train_test_split` (`2,400` train / `600` test clips), flattens spectrograms (`FunctionTransformer`), standardizes frequency-time bins on training data only (`StandardScaler`), reshapes back to `(65, 124, 1)`, and trains `TensorFlowAudioClassifier` (a 3-block Keras `Conv2D` + `MaxPooling2D` + `Dropout(0.3)` CNN with stratified `EarlyStopping`).

### Output

```text
Loaded 3000 audio clips | Spectrogram shape: (65, 124, 1)

Test Accuracy: 0.915

Classification Report:
              precision    recall  f1-score   support

           0       0.91      0.97      0.94        60
           1       0.98      0.78      0.87        60
           2       0.84      0.93      0.88        60
           3       0.87      0.88      0.88        60
           4       0.97      0.97      0.97        60
           5       0.89      0.97      0.93        60
           6       0.86      0.85      0.86        60
           7       0.98      0.92      0.95        60
           8       0.93      0.90      0.92        60
           9       0.95      0.98      0.97        60

    accuracy                           0.92       600
   macro avg       0.92      0.91      0.91       600
weighted avg       0.92      0.92      0.91       600
```

### Results Summary
- **Why Image CNNs Work for Sound (`91.5%` test accuracy):** Representing 1D audio waveforms as 2D time–frequency log-spectrograms lets 2D convolutional filters detect pitch contours, vowel formants, and consonant bursts just like edges in an image, achieving `0.915` accuracy across 10 classes (`10%` random baseline) in ~25 seconds on CPU.
- **Per-Digit Performance:** Digits with distinctive vowel/consonant contours or two syllables—`"four"` (`0.97` F1), `"nine"` (`0.97` F1), `"seven"` (`0.95` F1), and `"zero"` (`0.94` F1)—are recognized most accurately, whereas brief single-syllable digits (`"six"` `0.86`, `"one"` `0.87`, `"two"` `0.88`, `"three"` `0.88`) account for the small remaining error rate.
