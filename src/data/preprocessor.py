"""
Data Preprocessing for Diabetes Prediction
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

class DataPreprocessor(BaseEstimator, TransformerMixin):
    """
    Preprocess raw data for diabetes prediction
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.numeric_cols = []

    def fit(self, X, y=None):
        """Fit the preprocessor"""
        df = X.copy()

        # Identify numeric columns (excluding id and target)
        exclude_cols = ['id', 'diagnosed_diabetes']
        self.numeric_cols = [
            col for col in df.select_dtypes(include=[np.number]).columns
            if col not in exclude_cols
        ]

        # Fit scaler on numeric columns
        if self.numeric_cols:
            self.scaler.fit(df[self.numeric_cols])

        return self

    def transform(self, X):
        """Transform the data"""
        df = X.copy()

        # Handle missing values
        for col in self.numeric_cols:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)

        # Handle outliers (optional - cap at 99th percentile)
        # for col in self.numeric_cols:
        #     upper = df[col].quantile(0.99)
        #     lower = df[col].quantile(0.01)
        #     df[col] = df[col].clip(lower, upper)

        # Scale numeric features
        if self.numeric_cols:
            df[self.numeric_cols] = self.scaler.transform(df[self.numeric_cols])

        return df

    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
