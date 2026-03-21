import pandas as pd

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean raw Avito listings data.
    """

    df_clean = df.copy()

    df_clean = df_clean[df_clean["price"].notna()]
    df_clean = df_clean[df_clean["price"] > 0]
    df_clean = df_clean[df_clean["price"] < 500_000]

    return df_clean