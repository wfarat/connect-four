from pathlib import Path


wine_df = pd.read_csv(Path(__file__).parent / "data" / "wine.csv", sep=";")