# Classification – Decision Tree and SVM

> **Authors:** Grzegorz Piórek, Władysław Farat  
> **Course / Context:** AI Tools – data classification with a decision tree (Gini / entropy) and SVM with different kernel functions

Two Python scripts (scikit-learn) train a **decision tree** and an **SVM** on two datasets:
they predict whether a **Titanic passenger survived** and whether a **white wine is good**. The scripts print quality
metrics, draw plots, classify sample input data and compare different SVM kernel functions with different parameters.

---

## Table of Contents

- [Datasets](#datasets)
- [Problem Statement](#problem-statement)
- [Methodology](#methodology)
  - [1. Data Preparation](#1-data-preparation)
  - [2. Decision Tree – Gini and Entropy](#2-decision-tree--gini-and-entropy)
  - [3. SVM and Kernel Functions](#3-svm-and-kernel-functions)
  - [4. Quality Metrics](#4-quality-metrics)
- [Data Visualization](#data-visualization)
- [Results](#results)
- [Sample Classifier Calls](#sample-classifier-calls)
- [Summary: Impact of Kernel Functions and SVM Parameters](#summary-impact-of-kernel-functions-and-svm-parameters)
- [Decision Tree: Gini vs Entropy (Reference to the Paper)](#decision-tree-gini-vs-entropy-reference-to-the-paper)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [References](#references)

---

## Datasets

| Dataset | Samples | Features | Class | Link |
|---|---|---|---|---|
| **Wine Quality** (white wine) – dataset from the MLM list | 4898 | 11 physicochemical parameters | good (score ≥ 7) / average | https://archive.ics.uci.edu/dataset/186/wine+quality |
| **Titanic** – unique dataset | 891 | class, sex, age, family, fare, port | survived / died | https://www.kaggle.com/c/titanic/data |

Local copies of the data: `data/wine.csv`, `data/titanic.csv`.

---

## Problem Statement

Both tasks are **binary classification**:

- **Titanic** – based on passenger data we predict whether they survived. The classes are moderately balanced
  (about 38% survived).
- **Wine** – based on chemical composition we predict whether the wine is good. The classes are **highly imbalanced**:
  only about 22% of wines are "good". A model that always answers "average" already reaches 78% accuracy, so
  accuracy alone is misleading here and recall and F1 have to be considered.

---

## Methodology

### 1. Data Preparation

**Titanic:**
- sex is converted to a number (`male = 0`, `female = 1`),
- the missing port of embarkation is filled with the most frequent value `S`, and the port is split into three 0/1 columns (`Embarked_C/Q/S`),
- missing age is filled with the **median computed only on the training set** (so the test set is not peeked at).

**Wine:** all features are numeric and there are no missing values. The `quality` column is removed from the features because it contains the answer.

Both datasets are split into **70% training / 30% test**, preserving class proportions (`stratify`).
Before SVM the features are standardized (`StandardScaler`), because SVM computes distances and is sensitive to feature scale.

---

### 2. Decision Tree – Gini and Entropy

At each node the tree chooses the split that best "purifies" the child nodes from class mixing.
For a node with class proportions $p_k$, the impurity measures are:

$$
\text{Gini} = 1 - \sum_{k} p_k^2
\qquad\qquad
\text{Entropy} = -\sum_{k} p_k \log_2 p_k
$$

Both equal 0 for a pure node (a single class) and are highest when the classes are split evenly.
The main model uses **Gini with `max_depth = 4`** (depth chosen based on the diabetes paper).
In addition, the script compares Gini and entropy for depths 2, 3, 4, 5, 6, 8 and no limit.

---

### 3. SVM and Kernel Functions

SVM looks for a boundary that separates the classes with the **largest possible margin**. The kernel function $K(x, x')$
makes it possible to find a non-linear boundary without explicitly transforming the data:

| Kernel | Formula | Boundary shape |
|---|---|---|
| `linear` | $K(x, x') = x \cdot x'$ | straight line / hyperplane |
| `poly` | $K(x, x') = (\gamma\, x \cdot x' + r)^{d}$ | polynomial curve of degree $d$ |
| `rbf` | $K(x, x') = \exp(-\gamma \lVert x - x' \rVert^2)$ | arbitrarily curved, "islands" around points |
| `sigmoid` | $K(x, x') = \tanh(\gamma\, x \cdot x' + r)$ | similar to a neural network |

Parameters:
- **C** – penalty for misclassified training points. A small C gives a wide margin and a simpler model,
  while a large C gives a narrow margin and fits every point.
- **gamma** (rbf, poly, sigmoid) – the reach of a single point's influence. A small gamma gives a smooth boundary,
  while a large gamma gives a boundary "wrapped" around the training points.
- **degree** (poly) – the degree of the polynomial.
- **class_weight = "balanced"** – an error on the rarer class costs proportionally more.

---

### 4. Quality Metrics

For each model the script prints **accuracy**, the **confusion matrix** and a report with **precision**, **recall** and **F1**:

$$
\text{precision} = \frac{TP}{TP + FP}
\qquad
\text{recall} = \frac{TP}{TP + FN}
\qquad
F_1 = 2 \cdot \frac{\text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
$$

---

## Data Visualization

### Titanic: Age and Fare

![Titanic – age and fare](titanic_scatter.png)

*Plot title:* Titanic: age and fare (*Titanic: wiek i cena biletu*). *Axes:* age (*Wiek*), fare (*Cena biletu*).

Red = survived (*przeżył*), blue = died (*zginął*). Among the more expensive tickets (higher class) survivors dominate,
and children (age < 10) survived more often. Age and fare alone do not separate the classes clearly, though, because
the most important feature (sex) is not shown on the plot.

### Titanic: Decision Tree

![Titanic – decision tree](titanic_tree.png)

*Class labels in the nodes:* died (*zginął*), survived (*przeżył*).

The first split is **sex** (`Sex <= 0.5`, i.e. men go left), followed by **class** and **age**. This matches
the "women and children first" rule. Almost all women from 1st and 2nd class survived (110 out of 117 in the training set).

### Wine: Alcohol and Volatile Acidity

![Wine – alcohol and volatile acidity](wine_scatter.png)

*Plot title:* Wine: alcohol and volatile acidity (*Wino: alkohol i kwasowość lotna*). *Axes:* alcohol % (*Alkohol (%)*), volatile acidity g/l (*Kwasowość lotna (g/l)*).

Red = good (*dobre*), blue = average (*przeciętne*). Good wines cluster at **higher alcohol content** (> 11%)
and low volatile acidity, but the classes overlap heavily, which makes classification difficult.

### Wine: Decision Tree

![Wine – decision tree](wine_tree.png)

*Class labels in the nodes:* average (*przeciętne*), good (*dobre*).

The tree splits first on **alcohol** (`alcohol <= 10.625`, then `<= 12.55`). With a shallow tree most
leaves still predict "average", hence the low recall for the "good" class.

---

## Results

Results on the test set (30% of the data):

| Dataset | Model | Accuracy | Precision | Recall | F1 (positive class) |
|---|---|---|---|---|---|
| Titanic | Tree (Gini, depth 4) | 0.799 | 0.87 | 0.56 | 0.68 |
| Titanic | SVM (RBF) | **0.806** | 0.79 | **0.68** | **0.73** |
| Wine | Tree (Gini, depth 4) | 0.813 | 0.70 | 0.24 | 0.35 |
| Wine | SVM (RBF) | **0.827** | 0.73 | **0.31** | **0.44** |

Confusion matrices (rows = true class, columns = prediction):

```text
TITANIC  Tree          SVM             WINE  Tree            SVM
         [[156   9]    [[146  19]            [[1120   32]    [[1115   37]
          [ 45  58]]    [ 33  70]]            [ 243   75]]    [ 218  100]]
```

SVM performs slightly better on both datasets. Both models have high precision but **low recall for the positive class**:
they are rarely wrong when they say "survived" / "good", but they miss many such cases.
This is especially visible for wine: the tree detects only 24% of good wines.

---

## Sample Classifier Calls

At the end of each script (`predict_examples`) both models classify made-up data:

**Titanic** (`0 = died (zginął)`, `1 = survived (przeżył)`):

| Passenger | Tree | SVM |
|---|---|---|
| Woman, 28 years old, 1st class, travelling alone | 1 | 1 |
| Man, 35 years old, 3rd class, cheap ticket | 0 | 0 |
| Boy, 5 years old, 2nd class, with parents and siblings | 0 | 1 |

**Wine** (`False = average (przeciętne)`, `True = good (dobre)`):

| Wine | Tree | SVM |
|---|---|---|
| Strong (12.8%), low volatile acidity | True | True |
| Weak (9%), high volatile acidity, lots of sugar | False | False |

The models differ only for the Titanic boy. The depth-4 tree has an `Age <= 3.5` threshold on the male side,
so it treats a 5-year-old like an adult man. SVM has a "smoother" boundary and predicts that he survived.

---

## Summary: Impact of Kernel Functions and SVM Parameters

| Settings | Titanic acc. train / test / F1 | Wine acc. train / test / F1 |
|---|---|---|
| linear, C = 0.1 / 1 / 10 | 0.791 / 0.776 / 0.700 | 0.784 / 0.784 / **0.000** |
| poly, degree = 2 | 0.812 / 0.810 / 0.698 | 0.809 / 0.809 / 0.285 |
| poly, degree = 3 | 0.833 / 0.802 / 0.701 | 0.820 / 0.804 / 0.298 |
| poly, degree = 5 | 0.811 / 0.716 / 0.531 | 0.844 / 0.809 / 0.357 |
| rbf, gamma = 0.01 | 0.795 / 0.791 / 0.717 | 0.793 / 0.790 / 0.099 |
| rbf, gamma = 0.1 | 0.843 / **0.810** / **0.736** | 0.842 / 0.829 / 0.455 |
| rbf, gamma = 1 | 0.888 / 0.784 / 0.710 | 0.971 / **0.867** / **0.593** |
| rbf, gamma = 10 | 0.918 / 0.720 / 0.667 | 0.999 / 0.854 / 0.493 |
| rbf, gamma = scale, C = 0.1 | 0.817 / 0.802 / 0.723 | 0.805 / 0.803 / 0.199 |
| rbf, gamma = scale, C = 100 | 0.889 / 0.769 / 0.690 | 0.943 / 0.835 / 0.590 |
| sigmoid | 0.697 / 0.679 / 0.583 | 0.735 / 0.740 / 0.370 |
| linear, class_weight = balanced | – | 0.710 / 0.699 / 0.526 |
| rbf, class_weight = balanced | – | 0.772 / 0.754 / 0.590 |

Conclusions:

- **linear** – a straight boundary. The C parameter makes practically no difference. On Titanic it gives a decent result
  because the data is largely linearly separable (sex + class). On wine it fails completely: the model always answers
  "average" (F1 = 0).
- **poly** – degree 2–3 is better than linear. On Titanic degree 5 clearly overfits (test drops to 0.716).
  On wine a higher degree slightly improves F1, because the boundary there is more complex.
- **rbf** – the most flexible kernel and the best results on both datasets. Effect of **gamma**:
  - a small gamma (0.01) gives an almost linear boundary and **underfitting**,
  - a large gamma (10) gives training accuracy of 0.92 / 0.999, but test accuracy drops. This is typical **overfitting**,
  - optimum: gamma = 0.1 for Titanic, gamma = 1 for wine (more data allows a more complex model).
- **C** – a small C (0.1) gives a simpler model. A large C (100) raises training accuracy, but on Titanic test accuracy drops.
- **sigmoid** – the weakest on both datasets.
- **class_weight = "balanced"** (wine) – accuracy drops, but the model starts finding good wines:
  linear goes from F1 = 0 to F1 = 0.53.

> **In general:** the more flexible the kernel (and the larger gamma / C / degree), the better the fit to the training
> data, but beyond a certain point the test result drops. Training and test results must always be compared,
> and with imbalanced classes F1 should be considered, not just accuracy.

---

## Decision Tree: Gini vs Entropy (Reference to the Paper)

| max_depth | Titanic Gini (train / test) | Titanic entropy (train / test) | Wine Gini (test / F1) | Wine entropy (test / F1) |
|---|---|---|---|---|
| 2 | 0.807 / 0.769 | 0.807 / 0.769 | 0.802 / 0.305 | 0.802 / 0.305 |
| 3 | 0.830 / 0.795 | 0.830 / 0.795 | 0.801 / 0.243 | 0.801 / 0.243 |
| 4 | 0.846 / **0.799** | 0.846 / 0.799 | 0.813 / 0.353 | 0.812 / 0.361 |
| 5 | 0.864 / 0.791 | 0.859 / 0.791 | 0.817 / 0.488 | 0.818 / 0.471 |
| 6 | 0.883 / 0.780 | 0.872 / 0.799 | 0.824 / 0.494 | 0.820 / 0.463 |
| 8 | 0.917 / 0.780 | 0.899 / **0.806** | 0.820 / 0.537 | 0.817 / 0.443 |
| none | 0.976 / 0.772 | 0.976 / 0.784 | 0.835 / 0.619 | **0.844 / 0.646** |

- Gini and entropy give **almost identical results** at small depths. Differences appear only
  in deeper trees and are small (1–2 percentage points), which is consistent with the paper.
- **Titanic:** the best depth is about 4. Deeper trees memorize the training data
  (0.976 on training and less on test).
- **Wine:** a shallow tree barely recognizes good wines. Deeper trees improve F1, despite 100% training
  accuracy. So the choice of depth depends on the dataset.

---

## Project Structure

```text
Classification/
├── data/
│   ├── titanic.csv          # Titanic data (Kaggle, train.csv)
│   └── wine.csv             # White wine data (UCI, winequality-white.csv)
├── titanic.py               # Tree + SVM for Titanic
├── wine.py                  # Tree + SVM for wine
├── titanic_scatter.png      # Plot: age vs fare
├── titanic_tree.png         # Titanic decision tree diagram
├── wine_scatter.png         # Plot: alcohol vs volatile acidity
├── wine_tree.png            # Wine decision tree diagram
└── README.md                # Documentation
```

---

## Quick Start

```bash
pip install -U scikit-learn pandas matplotlib

python titanic.py
python wine.py
```

Each script:
1. prints the tree and SVM metrics,
2. saves the `*_scatter.png` and `*_tree.png` plots next to the script,
3. prints predictions for the sample data,
4. prints the Gini / entropy and SVM kernel comparison tables,
5. finally shows the plots in a window.

---

## References

- https://machinelearningmastery.com/standard-machine-learning-datasets/
- https://scikit-learn.org/stable/modules/tree.html
- https://scikit-learn.org/stable/modules/svm.html
