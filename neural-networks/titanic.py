from pathlib import Path

import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

DATA_PATH = Path(__file__).parent / "data" / "titanic.csv"
TITANIC_FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare",
                    "Embarked_C", "Embarked_Q", "Embarked_S"]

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
    return x_train, x_test, y_train, y_test

def main():
    """Uruchamia cały przebieg: dane, uczenie, metryki, wykresy, predykcje, porównania."""
    titanic_df = load_data()
    x_train, x_test, y_train, y_test = split_data(titanic_df)
    # Define and train the model
    clf = MLPClassifier(hidden_layer_sizes=(5,), activation='relu', solver='adam', max_iter=500)
    clf.fit(x_train, y_train)

    # Predictions and evaluation
    y_pred = clf.predict(x_test)
    print(classification_report(y_test, y_pred))

main()