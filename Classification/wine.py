"""
Klasyfikacja jakości białego wina - drzewo decyzyjne i SVM.

Opis problemu:
    Przewidujemy, czy wino jest dobre (ocena 7+), na podstawie jego
    parametrów chemicznych. Używamy drzewa decyzyjnego i SVM.

Autorzy:
    - Grzegorz Piórek
    - Władysław Farat

Dane:
    Wine Quality (UCI Machine Learning Repository), plik winequality-white.csv
    (4898 próbek białego wina portugalskiego Vinho Verde)
    https://archive.ics.uci.edu/dataset/186/wine+quality
    Zbiór z listy: https://machinelearningmastery.com/standard-machine-learning-datasets/
    Lokalna kopia: data/wine.csv

Instrukcja użycia:
    pip install -U scikit-learn pandas matplotlib
    python wine.py

    Skrypt wypisuje metryki w konsoli, zapisuje wykresy wine_scatter.png
    i wine_tree.png obok skryptu oraz wyświetla je w oknie.

Referencje:
    - Dokumentacja scikit-learn: https://scikit-learn.org/stable/modules/svm.html
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree


DATA_URL = "https://archive.ics.uci.edu/dataset/186/wine+quality"
DATA_PATH = Path(__file__).parent / "data" / "wine.csv"
OUTPUT_DIR = Path(__file__).parent

KERNEL_CONFIGS = [
    {"kernel": "linear", "C": 0.1},
    {"kernel": "linear", "C": 1},
    {"kernel": "linear", "C": 10},
    {"kernel": "poly", "degree": 2, "C": 1},
    {"kernel": "poly", "degree": 3, "C": 1},
    {"kernel": "poly", "degree": 5, "C": 1},
    {"kernel": "rbf", "gamma": 0.01, "C": 1},
    {"kernel": "rbf", "gamma": 0.1, "C": 1},
    {"kernel": "rbf", "gamma": 1, "C": 1},
    {"kernel": "rbf", "gamma": 10, "C": 1},
    {"kernel": "rbf", "gamma": "scale", "C": 0.1},
    {"kernel": "rbf", "gamma": "scale", "C": 100},
    {"kernel": "sigmoid", "gamma": "scale", "C": 1},
    {"kernel": "linear", "C": 1, "class_weight": "balanced"},
    {"kernel": "rbf", "gamma": "scale", "C": 1, "class_weight": "balanced"},
    # class_weight="balanced" - błąd na rzadszej klasie "dobre" kosztuje więcej
]


def load_data():
    """
    Wczytuje dane o winie i tworzy binarną kolumnę docelową "good".

    Plik używa średników jako separatora. Wszystkie cechy są liczbowe
    i nie ma braków, więc nie trzeba przygotowywać danych.

    Returns:
        pandas.DataFrame: dane win z dodatkową kolumną "good"
        (True = ocena 7+, False = przeciętne/słabe).
    """
    wine_df = pd.read_csv(DATA_PATH, sep=";")
    wine_df["good"] = wine_df["quality"] >= 7
    # Klasa: True = dobre wino (ocena 7+), False = przeciętne/słabe
    return wine_df


def split_data(wine_df):
    """
    Dzieli dane na zbiór treningowy (70%) i testowy (30%) z zachowaniem
    proporcji klas.

    Kolumna "quality" jest usuwana z cech, bo zawiera odpowiedź (wyciek danych).

    Args:
        wine_df (pandas.DataFrame): dane zwrócone przez load_data().

    Returns:
        tuple: (x_train, x_test, y_train, y_test)
    """
    x = wine_df.drop(columns=["quality", "good"])
    y = wine_df["good"]
    # Cechy: 11 parametrów chemicznych; quality usuwamy, bo zawiera odpowiedź
    return train_test_split(x, y, test_size=0.3, random_state=42, stratify=y)


def print_metrics(title, y_true, y_pred):
    """
    Wypisuje accuracy, macierz pomyłek i raport klasyfikacji
    (precision, recall, F1) dla podanych predykcji.

    Args:
        title (str): nagłówek wypisywany nad metrykami.
        y_true (array-like): prawdziwe etykiety.
        y_pred (array-like): etykiety przewidziane przez model.
    """
    print(f"=== {title} ===")
    print("Accuracy:", metrics.accuracy_score(y_true, y_pred))
    print(metrics.confusion_matrix(y_true, y_pred))
    print(metrics.classification_report(y_true, y_pred))


# Decision Tree
def train_tree(x_train, y_train):
    """
    Uczy drzewo decyzyjne (kryterium Gini, maksymalna głębokość 4).

    Args:
        x_train (pandas.DataFrame): cechy zbioru treningowego.
        y_train (pandas.Series): etykiety zbioru treningowego.

    Returns:
        DecisionTreeClassifier: wytrenowane drzewo.
    """
    wine_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    wine_tree.fit(x_train, y_train)
    return wine_tree


# SVM
def train_svm(x_train, y_train):
    """
    Uczy SVM z jądrem RBF poprzedzony standaryzacją cech.

    Args:
        x_train (pandas.DataFrame): cechy zbioru treningowego.
        y_train (pandas.Series): etykiety zbioru treningowego.

    Returns:
        sklearn.pipeline.Pipeline: StandardScaler + SVC(kernel="rbf").
    """
    wine_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    wine_svm.fit(x_train, y_train)
    return wine_svm


def compare_tree_criteria(x_train, x_test, y_train, y_test):
    """
    Porównuje drzewa z kryterium Gini i entropią dla różnych głębokości
    (jak w artykule o cukrzycy) i wypisuje tabelę wyników.

    Args:
        x_train, x_test (pandas.DataFrame): cechy treningowe i testowe.
        y_train, y_test (pandas.Series): etykiety treningowe i testowe.

    Returns:
        pandas.DataFrame: accuracy na treningu i teście oraz F1 na teście
        dla każdej konfiguracji.
    """
    results = []
    for criterion in ["gini", "entropy"]:
        for depth in [2, 3, 4, 5, 6, 8, None]:
            tree = DecisionTreeClassifier(criterion=criterion, max_depth=depth, random_state=42)
            tree.fit(x_train, y_train)
            results.append({
                "kryterium": criterion,
                "max_depth": "brak" if depth is None else depth,
                "accuracy_trening": metrics.accuracy_score(y_train, tree.predict(x_train)),
                "accuracy_test": metrics.accuracy_score(y_test, tree.predict(x_test)),
                "f1_test": metrics.f1_score(y_test, tree.predict(x_test)),
            })
    results_df = pd.DataFrame(results).round(3)
    print("=== WINO | Drzewo: Gini vs entropia, różne głębokości ===")
    print(results_df.to_string(index=False))
    return results_df


# Kernele z różnymi parametrami
def compare_kernels(x_train, x_test, y_train, y_test):
    """
    Trenuje SVM dla każdej konfiguracji z KERNEL_CONFIGS i wypisuje tabelę
    z accuracy na treningu i teście oraz F1 na teście.

    Przy niezbalansowanych klasach F1 jest ważniejsze niż accuracy -
    model zawsze odpowiadający "przeciętne" ma accuracy ok. 0.78, ale F1 = 0.

    Args:
        x_train, x_test (pandas.DataFrame): cechy treningowe i testowe.
        y_train, y_test (pandas.Series): etykiety treningowe i testowe.

    Returns:
        pandas.DataFrame: wyniki dla każdej konfiguracji jądra.
    """
    results = []
    for params in KERNEL_CONFIGS:
        model = make_pipeline(StandardScaler(), SVC(**params))
        model.fit(x_train, y_train)
        results.append({
            "ustawienia": str(params),
            "accuracy_trening": metrics.accuracy_score(y_train, model.predict(x_train)),
            "accuracy_test": metrics.accuracy_score(y_test, model.predict(x_test)),
            "f1_test": metrics.f1_score(y_test, model.predict(x_test)),
        })
    results_df = pd.DataFrame(results).round(3)
    print("=== WINO | Porównanie kerneli SVM ===")
    print(results_df.to_string(index=False))
    return results_df


def visualize(wine_df, wine_tree, feature_names):
    """
    Rysuje i zapisuje wykres punktowy alkohol/kwasowość lotna
    (kolor = czy wino dobre) oraz schemat wytrenowanego drzewa decyzyjnego.

    Args:
        wine_df (pandas.DataFrame): dane win.
        wine_tree (DecisionTreeClassifier): wytrenowane drzewo.
        feature_names (list[str]): nazwy cech użytych do uczenia.
    """
    # Wizualizacja danych: alkohol vs kwasowość lotna, kolor = czy dobre
    plt.figure(figsize=(8, 5))
    plt.scatter(wine_df["alcohol"], wine_df["volatile acidity"], c=wine_df["good"], cmap="coolwarm", alpha=0.5)
    plt.xlabel("Alkohol (%)")
    plt.ylabel("Kwasowość lotna (g/l)")
    plt.title("Wino: alkohol i kwasowość lotna (czerwony = dobre, niebieski = przeciętne)")
    plt.savefig(OUTPUT_DIR / "wine_scatter.png")

    # Wizualizacja drzewa decyzyjnego
    plt.figure(figsize=(20, 10))
    plot_tree(wine_tree, feature_names=feature_names,
              class_names=["przeciętne", "dobre"], filled=True)
    plt.savefig(OUTPUT_DIR / "wine_tree.png")


# Przykładowe dane wejściowe
def predict_examples(wine_tree, wine_svm):
    """
    Wywołuje oba klasyfikatory dla przykładowych, wymyślonych win
    i wypisuje predykcje (False = przeciętne, True = dobre).

    Args:
        wine_tree (DecisionTreeClassifier): wytrenowane drzewo.
        wine_svm (sklearn.pipeline.Pipeline): wytrenowany SVM.
    """
    new_wines = pd.DataFrame([
        {"fixed acidity": 6.8, "volatile acidity": 0.26, "citric acid": 0.33,
         "residual sugar": 5.2, "chlorides": 0.035, "free sulfur dioxide": 34,
         "total sulfur dioxide": 120, "density": 0.9915, "pH": 3.2,
         "sulphates": 0.5, "alcohol": 12.8},
        # Mocne wino (12.8%), niska kwasowość lotna
        {"fixed acidity": 7.2, "volatile acidity": 0.45, "citric acid": 0.25,
         "residual sugar": 10.0, "chlorides": 0.055, "free sulfur dioxide": 40,
         "total sulfur dioxide": 180, "density": 0.9970, "pH": 3.1,
         "sulphates": 0.45, "alcohol": 9.0},
        # Słabe wino (9%), wysoka kwasowość lotna, dużo cukru
    ])

    print("=== WINO | Przykładowe predykcje (False = przeciętne, True = dobre) ===")
    print("Drzewo:", wine_tree.predict(new_wines))
    print("SVM:   ", wine_svm.predict(new_wines))


def main():
    """Uruchamia cały przebieg: dane, uczenie, metryki, wykresy, predykcje, porównania."""
    wine_df = load_data()
    x_train, x_test, y_train, y_test = split_data(wine_df)

    wine_tree = train_tree(x_train, y_train)
    print_metrics("WINO | Drzewo decyzyjne", y_test, wine_tree.predict(x_test))

    wine_svm = train_svm(x_train, y_train)
    print_metrics("WINO | SVM", y_test, wine_svm.predict(x_test))

    visualize(wine_df, wine_tree, list(x_train.columns))
    predict_examples(wine_tree, wine_svm)
    compare_tree_criteria(x_train, x_test, y_train, y_test)
    compare_kernels(x_train, x_test, y_train, y_test)

    plt.show()


main()
