"""
preprocessing.py
----------------
Utility functions for data loading, cleaning, and preparation
for the Breast Cancer Wisconsin Diagnostic ML analysis.

Author: Gabriele Rapino
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath: str, id_cols: list = None) -> pd.DataFrame:
    """
    Load the WDBC dataset from CSV, drop ID columns, and return a clean DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    id_cols : list, optional
        Column names to drop (e.g., ['id']).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with ID columns removed.
    """
    df = pd.read_csv(filepath)
    # Strip trailing commas / empty columns that sometimes appear in WDBC
    df = df.loc[:, ~df.columns.str.match(r"^Unnamed")]
    if id_cols:
        df = df.drop(columns=[c for c in id_cols if c in df.columns])
    return df


def encode_target(df: pd.DataFrame, target_col: str = "diagnosis") -> pd.DataFrame:
    """
    Label-encode the binary target column: M -> 1, B -> 0.

    Parameters
    ----------
    df : pd.DataFrame
    target_col : str

    Returns
    -------
    pd.DataFrame with target column replaced by integer 0/1.
    """
    df = df.copy()
    df[target_col] = df[target_col].map({"M": 1, "B": 0})
    return df


def split_features_target(df: pd.DataFrame, target_col: str = "diagnosis"):
    """
    Separate features (X) from target (y).

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Stratified train/test split preserving class proportions.

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series
    test_size : float
    random_state : int

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def fit_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """
    Fit a StandardScaler on training data ONLY.

    Important: the scaler must be fitted exclusively on training data to prevent
    data leakage. Fitting on the full dataset would allow information about the
    test distribution to influence feature scaling, resulting in overly optimistic
    performance estimates.

    Parameters
    ----------
    X_train : pd.DataFrame

    Returns
    -------
    StandardScaler fitted on X_train.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def apply_scaler(scaler: StandardScaler, X: pd.DataFrame) -> np.ndarray:
    """
    Apply a pre-fitted scaler to a dataset (train or test).

    Parameters
    ----------
    scaler : StandardScaler (already fitted)
    X : pd.DataFrame

    Returns
    -------
    np.ndarray of scaled values.
    """
    return scaler.transform(X)


def full_preprocessing_pipeline(
    filepath: str,
    id_cols: list = None,
    target_col: str = "diagnosis",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    End-to-end preprocessing: load -> encode -> split -> scale.

    Returns
    -------
    X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names
    """
    df = load_data(filepath, id_cols=id_cols)
    df = encode_target(df, target_col=target_col)
    X, y = split_features_target(df, target_col=target_col)
    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = get_train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = fit_scaler(X_train)
    X_train_sc = apply_scaler(scaler, X_train)
    X_test_sc = apply_scaler(scaler, X_test)
    return X_train_sc, X_test_sc, y_train, y_test, scaler, feature_names
