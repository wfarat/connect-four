"""
Klasyfikacja pasażerów Titanica - drzewo decyzyjne i SVM.

Opis problemu:
    Przewidujemy, czy pasażer Titanica przeżył, na podstawie jego danych
    (klasa, płeć, wiek, cena biletu). Używamy drzewa decyzyjnego i SVM.

Autorzy:
    - Grzegorz Piórek
    - Władysław Farat

Dane:
    Titanic - Machine Learning from Disaster (Kaggle, plik train.csv, 891 pasażerów)
    https://www.kaggle.com/c/titanic/data
    Lokalna kopia: data/titanic.csv

Instrukcja użycia:
    pip install -U scikit-learn pandas matplotlib
    python titanic.py

    Skrypt wypisuje metryki w konsoli, zapisuje wykresy titanic_scatter.png
    i titanic_tree.png obok skryptu oraz wyświetla je w oknie.

Referencje:
    - M. Ulqinaku, A. Ktona, "Analysis of Depth of Entropy and GINI Index Based
      Decision Trees for Predicting Diabetes"
      https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf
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


DATA_URL = "https://www.kaggle.com/c/titanic/data"
DATA_PATH = Path(__file__).parent / "data" / "titanic.csv"
#Podaję ścieżkę do baz danych (względną)
OUTPUT_DIR = Path(__file__).parent

TITANIC_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
                    "Embarked_C", "Embarked_Q", "Embarked_S"]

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
]


def load_data():
    """
    Wczytuje dane Titanica i zamienia kolumny tekstowe na liczbowe.

    Płeć mapowana jest na 0/1, brakujący port zaokrętowania uzupełniany
    najczęstszą wartością 'S', a port rozbijany na trzy kolumny 0/1.
    Brakujący wiek NIE jest tu uzupełniany - robi to split_data() na
    podstawie samych danych treningowych.

    Returns:
        pandas.DataFrame: dane pasażerów z kolumnami z TITANIC_FEATURES
        oraz kolumną docelową "Survived".
    """
    titanic_df = pd.read_csv(DATA_PATH)

    titanic_df["Sex"] = titanic_df["Sex"].map({"male": 0, "female": 1})
    #Przypisanie liczb jako danych dla płci
    titanic_df["Embarked"] = titanic_df["Embarked"].fillna("S")
    #Uzupełnienie pustych terminali najczęstszym terminalem 'S'
    titanic_df["Embarked_C"] = titanic_df["Embarked"].map({"C": 1, "Q": 0, "S": 0})
    titanic_df["Embarked_Q"] = titanic_df["Embarked"].map({"C": 0, "Q": 1, "S": 0})
    titanic_df["Embarked_S"] = titanic_df["Embarked"].map({"C": 0, "Q": 0, "S": 1})
    #Przypisanie danych do liczb
    return titanic_df


def split_data(titanic_df):
    """
    Dzieli dane na zbiór treningowy (70%) i testowy (30%) z zachowaniem
    proporcji klas, a następnie uzupełnia brakujący wiek medianą
    policzoną na zbiorze treningowym.

    Args:
        titanic_df (pandas.DataFrame): dane zwrócone przez load_data().

    Returns:
        tuple: (x_train, x_test, y_train, y_test, age_median)
    """
    x = titanic_df[TITANIC_FEATURES]
    y = titanic_df["Survived"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42, stratify=y)

    #print (x_train.shape, x_test.shape)
    #print(y_train.value_counts())
    #print(y_test.value_counts())

    age_median = x_train["Age"].median()
    #Uzupełnienie pustych miejsc wieku medianą
    #Mediana tylko z danych treningowych - model nie "podgląda" zbioru testowego
    x_train = x_train.fillna({"Age": age_median})
    x_test = x_test.fillna({"Age": age_median})
    return x_train, x_test, y_train, y_test, age_median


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


#Decision Tree
def train_tree(x_train, y_train):
    """
    Uczy drzewo decyzyjne (kryterium Gini, maksymalna głębokość 4).

    Głębokość 4 wybrana na podstawie artykułu o cukrzycy - im większa
    głębokość, tym bardziej drzewo dopasowuje się do danych treningowych.

    Args:
        x_train (pandas.DataFrame): cechy zbioru treningowego.
        y_train (pandas.Series): etykiety zbioru treningowego.

    Returns:
        DecisionTreeClassifier: wytrenowane drzewo.
    """
    titanic_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
    #Tworzenie modelu; im większa głębokość, tym bardziej algorytm uczy się schematu i dopasowuje sie do danych treningowych
    titanic_tree.fit(x_train, y_train)
    #Uczenie drzewa na podstawie danych treningowych używając indexu Giniego
    return titanic_tree


#SVM
def train_svm(x_train, y_train):
    """
    Uczy SVM z jądrem RBF poprzedzony standaryzacją cech.

    Args:
        x_train (pandas.DataFrame): cechy zbioru treningowego.
        y_train (pandas.Series): etykiety zbioru treningowego.

    Returns:
        sklearn.pipeline.Pipeline: StandardScaler + SVC(kernel="rbf").
    """
    titanic_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    #Tworzy model ze zeskalowaną wartością oraz kernelem rbf (zakrzywiona granica)
    titanic_svm.fit(x_train, y_train)
    #Przekazanie danych pasażerów treningowych (wraz z wynikiem survived)
    return titanic_svm


def compare_tree_criteria(x_train, x_test, y_train, y_test):
    """
    Porównuje drzewa z kryterium Gini i entropią dla różnych głębokości
    i wypisuje tabelę wyników.

    Args:
        x_train, x_test (pandas.DataFrame): cechy treningowe i testowe.
        y_train, y_test (pandas.Series): etykiety treningowe i testowe.

    Returns:
        pandas.DataFrame: accuracy na treningu i teście dla każdej konfiguracji.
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
            })
    results_df = pd.DataFrame(results).round(3)
    print("=== TITANIC | Drzewo: Gini vs entropia, różne głębokości ===")
    print(results_df.to_string(index=False))
    return results_df


#Kernele z różnymi parametrami
def compare_kernels(x_train, x_test, y_train, y_test):
    """
    Trenuje SVM dla każdej konfiguracji z KERNEL_CONFIGS i wypisuje tabelę
    z accuracy na treningu i teście oraz F1 na teście.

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
    print("=== TITANIC | Porównanie kerneli SVM ===")
    print(results_df.to_string(index=False))
    return results_df


#Wizalizacja danych
def visualize(titanic_df, titanic_tree):
    """
    Rysuje i zapisuje wykres punktowy wiek/cena biletu (kolor = przeżycie)
    oraz schemat wytrenowanego drzewa decyzyjnego.

    Args:
        titanic_df (pandas.DataFrame): dane pasażerów.
        titanic_tree (DecisionTreeClassifier): wytrenowane drzewo.
    """
    plt.figure(figsize=(8, 5))
    plt.scatter(titanic_df["Age"], titanic_df["Fare"], c=titanic_df["Survived"], cmap="coolwarm", alpha=0.6)
    plt.xlabel("Wiek")
    plt.ylabel("Cena biletu")
    plt.title("Titanic: wiek i cena biletu (czerwony = przeżył, niebieski = zginął)")
    plt.savefig(OUTPUT_DIR / "titanic_scatter.png")

    plt.figure(figsize=(20, 10))
    plot_tree(titanic_tree, feature_names=TITANIC_FEATURES,
              class_names=["zginął", "przeżył"], filled=True)
    plt.savefig(OUTPUT_DIR / "titanic_tree.png")


#Przykładowe dane wejściowe
def predict_examples(titanic_tree, titanic_svm):
    """
    Wywołuje oba klasyfikatory dla kilku przykładowych, wymyślonych pasażerów
    i wypisuje predykcje (0 = zginął, 1 = przeżył).

    Args:
        titanic_tree (DecisionTreeClassifier): wytrenowane drzewo.
        titanic_svm (sklearn.pipeline.Pipeline): wytrenowany SVM.
    """
    new_passengers = pd.DataFrame([
        {"Pclass": 1, "Sex": 1, "Age": 28, "SibSp": 0, "Parch": 0, "Fare": 80.0,
         "Embarked_C": 0, "Embarked_Q": 0, "Embarked_S": 1},
        #Kobieta, 28 lat, 1. klasa, podróżuje sama, wsiadła w Southampton
        {"Pclass": 3, "Sex": 0, "Age": 35, "SibSp": 0, "Parch": 0, "Fare": 8.0,
         "Embarked_C": 0, "Embarked_Q": 0, "Embarked_S": 1},
        #Mężczyzna, 35 lat, 3. klasa, tani bilet
        {"Pclass": 2, "Sex": 0, "Age": 5, "SibSp": 1, "Parch": 2, "Fare": 30.0,
         "Embarked_C": 1, "Embarked_Q": 0, "Embarked_S": 0},
        #Chłopiec, 5 lat, 2. klasa, z rodzicami i rodzeństwem
    ])

    print("=== TITANIC | Przykładowe predykcje (0 = zginął, 1 = przeżył) ===")
    print("Drzewo:", titanic_tree.predict(new_passengers))
    print("SVM:   ", titanic_svm.predict(new_passengers))


def main():
    """Uruchamia cały przebieg: dane, uczenie, metryki, wykresy, predykcje, porównania."""
    titanic_df = load_data()
    x_train, x_test, y_train, y_test, _ = split_data(titanic_df)

    titanic_tree = train_tree(x_train, y_train)
    print_metrics("TITANIC | Drzewo decyzyjne", y_test, titanic_tree.predict(x_test))
    #Dostaje cechy 268 pasażerów testowych

    titanic_svm = train_svm(x_train, y_train)
    print_metrics("TITANIC | SVM", y_test, titanic_svm.predict(x_test))
    #Przekazanie danych pasażerów testowych (Bez wyniku survived)

    visualize(titanic_df, titanic_tree)
    predict_examples(titanic_tree, titanic_svm)
    compare_tree_criteria(x_train, x_test, y_train, y_test)
    compare_kernels(x_train, x_test, y_train, y_test)

    plt.show()


main()
