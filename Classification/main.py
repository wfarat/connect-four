import sklearn
import pandas as pd
from pathlib import Path

#pip install -U scikit-learn
#pip install -U pandas

titanic_df = pd.read_csv(Path(__file__).parent / "data" / "Titanic-Dataset.csv")
wine_df = pd.read_csv(Path(__file__).parent / "data" / "winequality-white.csv")


