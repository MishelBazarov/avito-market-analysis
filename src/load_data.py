import pandas as pd

def load_data(path: str = "data/train.csv") -> pd.DataFrame:
    """
    Load raw Avito dataset from CSV file.
    """
    return pd.read_csv(path)