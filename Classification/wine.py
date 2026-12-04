import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn.svm import SVC
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# pip install -U scikit-learn
# pip install -U pandas
# pip install -U matplotlib

wine_df = pd.read_csv(Path(__file__).parent / "data" / "wine.csv", sep=";")
# Plik wina używa średników jako separatora kolumn

wine_df["good"] = wine_df["quality"] >= 7
# Klasa: True = dobre wino (ocena 7+), False = przeciętne/słabe
# Brak przygotowania danych - wszystkie kolumny są liczbami i nie ma braków

x = wine_df.drop(columns=["quality", "good"])
y = wine_df["good"]
# Cechy: 11 parametrów chemicznych; quality usuwamy, bo zawiera odpowiedź (wyciek danych)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42, stratify=y)

# Decision Tree
wine_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
wine_tree.fit(x_train, y_train)
y_pred = wine_tree.predict(x_test)

print("=== WINO | Drzewo decyzyjne ===")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))

# SVM
wine_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
wine_svm.fit(x_train, y_train)
y_pred = wine_svm.predict(x_test)

print("=== WINO | SVM ===")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))

# Wizualizacja danych: alkohol vs kwasowość lotna, kolor = czy dobre
plt.figure(figsize=(8, 5))
plt.scatter(wine_df["alcohol"], wine_df["volatile acidity"], c=wine_df["good"], cmap="coolwarm", alpha=0.5)
plt.xlabel("Alkohol (%)")
plt.ylabel("Kwasowość lotna (g/l)")
plt.title("Wino: alkohol i kwasowość lotna (czerwony = dobre, niebieski = przeciętne)")
plt.savefig(Path(__file__).parent / "wine_scatter.png")

# Wizualizacja drzewa decyzyjnego
plt.figure(figsize=(20, 10))
plot_tree(wine_tree, feature_names=list(x.columns),
          class_names=["przeciętne", "dobre"], filled=True)
plt.savefig(Path(__file__).parent / "wine_tree.png")

# Przykładowe dane wejściowe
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

tree_pred = wine_tree.predict(new_wines)
svm_pred = wine_svm.predict(new_wines)

print("=== WINO | Przykładowe predykcje (False = przeciętne, True = dobre) ===")
print("Drzewo:", tree_pred)
print("SVM:   ", svm_pred)

# Kernele z różnymi parametrami
kernel_configs = [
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
    {"kernel": "sigmoid", "gamma": "scale", "C": 1}, ]

results = []
for params in kernel_configs:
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

plt.show()
