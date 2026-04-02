"""Data-quality validation for the Boston Housing dataset."""

import pandas as pd


REQUIRED_COLUMNS = [
    "crim", "zn", "indus", "chas", "nox", "rm", "age",
    "dis", "rad", "tax", "ptratio", "b", "lstat", "medv",
]


def validate_data(df: pd.DataFrame, target: str = "medv") -> list:
    """Run lightweight data-quality checks.

    Checks performed:
        1. Required columns present
        2. Target is numeric and positive
        3. Missing-value rates
        4. Duplicate rows
        5. Numeric sanity ranges

    Parameters
    ----------
    df : pd.DataFrame
    target : str

    Returns
    -------
    list[str]
        Issues found (empty list means all checks passed).
    """
    issues = []

    # 1. Required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        issues.append(f"CRITICAL — missing columns: {missing_cols}")

    # 2. Target must be numeric and positive
    if target in df.columns:
        if not pd.api.types.is_numeric_dtype(df[target]):
            issues.append(f"CRITICAL — target '{target}' is not numeric")
        n_neg = (df[target] <= 0).sum()
        if n_neg:
            issues.append(f"WARNING — {n_neg} rows with non-positive target")

    # 3. Missing rates
    miss = df.isnull().mean()
    high_miss = miss[miss > 0.05]
    if len(high_miss):
        issues.append(f"WARNING — >5 % missing: {dict(high_miss.round(3))}")

    # 4. Duplicate rows
    n_dup = df.duplicated().sum()
    if n_dup > 0:
        issues.append(f"INFO — {n_dup} duplicate rows ({n_dup / len(df) * 100:.1f} %)")

    # 5. Numeric sanity ranges
    if "rm" in df.columns:
        bad_rm = ((df["rm"] < 1) | (df["rm"] > 15)).sum()
        if bad_rm:
            issues.append(f"WARNING — {bad_rm} rows with rooms outside [1, 15]")
    if "crim" in df.columns:
        bad_crim = (df["crim"] < 0).sum()
        if bad_crim:
            issues.append(f"WARNING — {bad_crim} rows with negative crime rate")
    if "medv" in df.columns:
        bad_medv = (df["medv"] > 50).sum()
        if bad_medv:
            issues.append(
                f"INFO — {bad_medv} rows with medv = 50 (possible censored values)"
            )

    for issue in issues:
        print(f"  • {issue}")
    if not issues:
        print("  [OK] All validation checks passed.")
    return issues
