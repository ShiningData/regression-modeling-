"""Train / validation / test splitting and feature-name helpers."""

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "medv"


def split_data(df, target=TARGET, random_state=RANDOM_STATE):
    """60 / 20 / 20 split with binned-target stratification.

    Continuous targets cannot be stratified directly, so we bin
    the target into quantiles and use those bins for stratification.

    Parameters
    ----------
    df : pd.DataFrame
    target : str
    random_state : int

    Returns
    -------
    tuple
        (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    X = df.drop(columns=[target])
    y = df[target]

    y_binned = pd.qcut(y, q=5, labels=False, duplicates="drop")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y_binned, random_state=random_state,
    )

    y_temp_binned = pd.qcut(y_temp, q=5, labels=False, duplicates="drop")
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp_binned, random_state=random_state,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_feature_names_from_pipeline(pipe):
    """Extract feature names after preprocessing (including any OHE columns).

    Parameters
    ----------
    pipe : sklearn.pipeline.Pipeline
        Fitted pipeline whose first step is a ColumnTransformer.

    Returns
    -------
    list[str]
    """
    preprocessor = pipe.named_steps["preprocessor"]
    names = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "num":
            names.extend(cols)
        elif name == "cat":
            encoded = trans.named_steps["encoder"].get_feature_names_out(cols).tolist()
            names.extend(encoded)
    return names
