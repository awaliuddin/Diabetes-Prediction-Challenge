"""
Feature Engineering for Diabetes Prediction
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Create engineered features for diabetes prediction
    """

    def __init__(self):
        self.feature_names = None

    def fit(self, X, y=None):
        """Fit the transformer"""
        return self

    def transform(self, X):
        """Transform the data with engineered features"""
        df = X.copy()

        # BMI categories
        if 'BMI' in df.columns:
            df['BMI_category'] = pd.cut(
                df['BMI'],
                bins=[0, 18.5, 25, 30, 100],
                labels=['underweight', 'normal', 'overweight', 'obese']
            )
            df['BMI_squared'] = df['BMI'] ** 2
            df['is_obese'] = (df['BMI'] >= 30).astype(int)

        # Age interactions
        if 'Age' in df.columns:
            df['Age_squared'] = df['Age'] ** 2

            if 'BMI' in df.columns:
                df['Age_BMI_interaction'] = df['Age'] * df['BMI']

            if 'Glucose' in df.columns:
                df['Age_Glucose_interaction'] = df['Age'] * df['Glucose']

        # Glucose features
        if 'Glucose' in df.columns:
            df['Glucose_squared'] = df['Glucose'] ** 2
            df['high_glucose'] = (df['Glucose'] > 140).astype(int)

            if 'BMI' in df.columns:
                df['Glucose_BMI_ratio'] = df['Glucose'] / (df['BMI'] + 1e-5)

        # Blood Pressure features
        if 'BloodPressure' in df.columns:
            df['high_bp'] = (df['BloodPressure'] > 80).astype(int)

            if 'Age' in df.columns:
                df['BP_Age_interaction'] = df['BloodPressure'] * df['Age']

        # Insulin features
        if 'Insulin' in df.columns:
            df['has_insulin'] = (df['Insulin'] > 0).astype(int)
            df['log_insulin'] = np.log1p(df['Insulin'])

        # Risk score (composite feature)
        risk_factors = []
        if 'BMI' in df.columns:
            risk_factors.append((df['BMI'] > 30).astype(int))
        if 'Glucose' in df.columns:
            risk_factors.append((df['Glucose'] > 140).astype(int))
        if 'BloodPressure' in df.columns:
            risk_factors.append((df['BloodPressure'] > 80).astype(int))
        if 'Age' in df.columns:
            risk_factors.append((df['Age'] > 50).astype(int))

        if risk_factors:
            df['diabetes_risk_score'] = sum(risk_factors)

        return df

    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)
