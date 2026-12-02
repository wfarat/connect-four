import sklearn
import pandas as pd
from pathlib import Path

#pip install -U scikit-learn
#pip install -U pandas

titanic_df = pd.read_csv(Path(__file__).parent / "data" / "Titanic-Dataset.csv")
wine_df = pd.read_csv(Path(__file__).parent / "data" / "winequality-white.csv")
#Podaję ścieżkę do baz danych (względną)

titanic_df["Sex"] = titanic_df["Sex"].map({"male": 0, "female": 1})
#Przypisanie liczb jako danych dla płci
titanic_df["Age"] = titanic_df["Age"].fillna(titanic_df["Age"].median())
titanic_df["Embarked"] = titanic_df["Embarked"].fillna("S")
#Uzupełnienie pustych miejsc wieku medianą + pustych terminali najczęstszym terminalem 'S'
titanic_df["Embarked_C"] = (titanic_df["Embarked"] == "C").map({"C": 1, "Q" : 0, "S": 0})
titanic_df["Embarked_Q"] = (titanic_df["Embarked"] == "Q").map({"C": 0, "Q" : 1, "S": 0})
titanic_df["Embarked_S"] = (titanic_df["Embarked"] == "S").map({"C": 0, "Q" : 0, "S": 1})
#Przypisanie danych do liczb
