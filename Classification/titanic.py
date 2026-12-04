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

#pip install -U scikit-learn
#pip install -U pandas
#pip install -U matplotlib

titanic_df = pd.read_csv(Path(__file__).parent / "data" / "titanic.csv")
#Podaję ścieżkę do baz danych (względną)

titanic_df["Sex"] = titanic_df["Sex"].map({"male": 0, "female": 1})
#Przypisanie liczb jako danych dla płci
titanic_df["Age"] = titanic_df["Age"].fillna(titanic_df["Age"].median())
titanic_df["Embarked"] = titanic_df["Embarked"].fillna("S")
#Uzupełnienie pustych miejsc wieku medianą + pustych terminali najczęstszym terminalem 'S'
titanic_df["Embarked_C"] = (titanic_df["Embarked"]).map({"C": 1, "Q" : 0, "S": 0})
titanic_df["Embarked_Q"] = (titanic_df["Embarked"]).map({"C": 0, "Q" : 1, "S": 0})
titanic_df["Embarked_S"] = (titanic_df["Embarked"]).map({"C": 0, "Q" : 0, "S": 1})
#Przypisanie danych do liczb
titanic_features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
                    "Embarked_C", "Embarked_Q", "Embarked_S"]

x = titanic_df[titanic_features]
y = titanic_df["Survived"]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3, random_state=42, stratify=y)

#print (x_train.shape, x_test.shape)
#print(y_train.value_counts())
#print(y_test.value_counts())



#Decision Tree

titanic_tree = DecisionTreeClassifier(max_depth=4, random_state=42)
#Tworzenie modelu
#Z artykułu o cukrzycy wyszło że głębokość 4 jest najskuteczniejsza :>
#Im większa głębokość, tym bardziej algorytm uczy się schematu i dopasowuje sie do danych treningowych
titanic_tree.fit(x_train, y_train)
#Uczenie drzewa na podstawie danych treningowych używając indexu Giniego
y_pred = titanic_tree.predict(x_test)
#Dostaje cechy 268 pasażerów testowych

print("=== TITANIC | Drzewo decyzyjne ===")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))



#SVM
titanic_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
#Tworzy model ze zeskalowaną wartością oraz kernelem rbf (zakrzywiona granica)
titanic_svm.fit(x_train, y_train)
#Przekazanie danych pasażerów treningowych (wraz z wynikiem survived)
y_pred = titanic_svm.predict(x_test)
#Przekazanie danych pasażerów testowych (Bez wyniku survived)

print("=== TITANIC | SVM ===")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))



#Wizalizacja danych
plt.figure(figsize=(8,5))
plt.scatter(titanic_df["Age"], titanic_df["Fare"], c=titanic_df["Survived"], cmap="coolwarm", alpha=0.6)
plt.xlabel("Wiek")
plt.ylabel("Cena biletu")
plt.title("Titanic: wiek i cena biletu (czerwony = przeżył, niebieski = zginął)")
plt.savefig(Path(__file__).parent / "titanic_scatter.png")


#Przykładowe dane wejściowe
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

tree_pred = titanic_tree.predict(new_passengers)
svm_pred = titanic_svm.predict(new_passengers)

print("=== TITANIC | Przykładowe predykcje (0 = zginął, 1 = przeżył) ===")
print("Drzewo:", tree_pred)
print("SVM:   ", svm_pred)



#Kernele z różnymi parametrami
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
    {"kernel": "sigmoid", "gamma": "scale", "C": 1},]



plt.show()