import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import metrics
from sklearn import svm
from sklearn.svm import SVC

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

#pip install -U scikit-learn
#pip install -U pandas

titanic_df = pd.read_csv(Path(__file__).parent / "data" / "titanic.csv")
wine_df = pd.read_csv(Path(__file__).parent / "data" / "wine.csv")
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
#Przekazanie danych pasażerów treningowych (wraz z wynikiem Embarked)
y_pred = titanic_svm.predict(x_test)
#Przekazanie danych pasażerów testowych (Bez wyniku Embarked)

print("=== TITANIC | SVM ===")
print("Accuracy:", metrics.accuracy_score(y_test, y_pred))
print(metrics.confusion_matrix(y_test, y_pred))
print(metrics.classification_report(y_test, y_pred))