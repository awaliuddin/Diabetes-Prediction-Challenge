"""Data preprocessing for the Kaggle diabetes dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Impute numeric/categorical features and (optionally) scale numeric features.

    Notes:
    - We fit imputers on the raw fold data.
    - We fit the scaler after feature engineering so derived numeric features are scaled too.
    """

    def __init__(self, *, id_col: str = "id", target_col: str = "diagnosed_diabetes"):
        self.id_col = id_col
        self.target_col = target_col

        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.scaled_numeric_cols_: list[str] = []

        self.numeric_imputer_ = SimpleImputer(strategy="median")
        self.categorical_imputer_ = SimpleImputer(strategy="constant", fill_value="unknown")
        self.scaler_ = StandardScaler()

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401
        df = X.copy()

        exclude = {self.id_col, self.target_col}
        self.numeric_cols_ = [
            c for c in df.select_dtypes(include=[np.number]).columns.tolist() if c not in exclude
        ]
        self.categorical_cols_ = [
            c for c in df.columns.tolist() if c not in exclude and c not in self.numeric_cols_
        ]

        if self.numeric_cols_:
            self.numeric_imputer_.fit(df[self.numeric_cols_])

        if self.categorical_cols_:
            cat_df = df[self.categorical_cols_].astype("object")
            cat_df = cat_df.where(cat_df.notna(), np.nan)
            self.categorical_imputer_.fit(cat_df)

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        if self.numeric_cols_:
            df[self.numeric_cols_] = self.numeric_imputer_.transform(df[self.numeric_cols_])

        if self.categorical_cols_:
            cat_df = df[self.categorical_cols_].astype("object")
            cat_df = cat_df.where(cat_df.notna(), np.nan)
            cat_values = self.categorical_imputer_.transform(cat_df)
            df[self.categorical_cols_] = cat_values

        return df

    def fit_scaler(self, X: pd.DataFrame) -> "DataPreprocessor":
        df = X.copy()
        exclude = {self.id_col, self.target_col}
        self.scaled_numeric_cols_ = [
            c for c in df.select_dtypes(include=[np.number]).columns.tolist() if c not in exclude
        ]
        if not self.scaled_numeric_cols_:
            return self

        values = df[self.scaled_numeric_cols_].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values found before scaling.")

        self.scaler_.fit(values)
        return self

    def scale(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        if not self.scaled_numeric_cols_:
            return df

        values = df[self.scaled_numeric_cols_].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite values found before scaling.")
        df[self.scaled_numeric_cols_] = self.scaler_.transform(values)
        return df
