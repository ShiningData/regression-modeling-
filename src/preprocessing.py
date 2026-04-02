"""ColumnTransformer builder for Boston Housing features."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder


def get_feature_lists(df, target="medv"):
    """Identify numeric and categorical feature columns.

    Parameters
    ----------
    df : pd.DataFrame
    target : str
        Name of the target column to exclude.

    Returns
    -------
    tuple[list[str], list[str]]
        (numeric_features, categorical_features)
    """
    num_features = df.select_dtypes(include="number").columns.drop(target).tolist()
    cat_features = df.select_dtypes(include="object").columns.tolist()
    return num_features, cat_features


def build_preprocessor(num_features, cat_features):
    """Build a ColumnTransformer: impute + scale numerics, one-hot encode categoricals.

    Parameters
    ----------
    num_features : list[str]
    cat_features : list[str]

    Returns
    -------
    ColumnTransformer
    """
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    transformers = [("num", numeric_pipeline, num_features)]

    if cat_features:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_pipeline, cat_features))

    return ColumnTransformer(transformers)
