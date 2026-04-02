"""Repeatable data loading for the Boston Housing regression project."""

import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Read CSV, normalize column names, drop ID-like columns.

    Parameters
    ----------
    path : str
        Path to the raw CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for validation.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    id_cols = ["id", "unnamed:_0", "index"]
    df.drop(columns=[c for c in id_cols if c in df.columns], inplace=True)
    return df
