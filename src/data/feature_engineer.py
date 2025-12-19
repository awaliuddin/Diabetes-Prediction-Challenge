"""Feature engineering for the Kaggle diabetes dataset (Playground Series S5E12)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Create domain-inspired features from raw inputs.

    The intent is to add signal without leaking target information:
    - blood pressure relationships (pulse pressure, MAP)
    - lipid ratios (LDL/HDL, total/HDL)
    - lifestyle features (activity per day, sleep deviation)
    - simple risk-factor counts for interpretability
    """

    def fit(self, X: pd.DataFrame, y=None):  # noqa: D401
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        eps = 1e-9

        # BMI-derived features
        if "bmi" in df.columns:
            df["bmi_category"] = pd.cut(
                df["bmi"],
                bins=[0, 18.5, 25, 30, float("inf")],
                labels=["underweight", "normal", "overweight", "obese"],
            )
            df["bmi_squared"] = df["bmi"] ** 2
            df["is_obese"] = (df["bmi"] >= 30).astype(int)

        # Age-derived features
        if "age" in df.columns:
            df["age_squared"] = df["age"] ** 2
            df["is_age_45_plus"] = (df["age"] >= 45).astype(int)

            if "bmi" in df.columns:
                df["age_bmi_interaction"] = df["age"] * df["bmi"]

        # Physical activity features
        if "physical_activity_minutes_per_week" in df.columns:
            df["activity_minutes_per_day"] = df["physical_activity_minutes_per_week"] / 7.0
            df["meets_activity_guideline"] = (
                df["physical_activity_minutes_per_week"] >= 150
            ).astype(int)

        # Sleep features
        if "sleep_hours_per_day" in df.columns:
            df["sleep_deviation_from_7h"] = (df["sleep_hours_per_day"] - 7.0).abs()
            df["short_sleep"] = (df["sleep_hours_per_day"] < 6.0).astype(int)

        # Screen time features
        if "screen_time_hours_per_day" in df.columns:
            df["high_screen_time"] = (df["screen_time_hours_per_day"] >= 4.0).astype(int)

        # Blood pressure relationships
        if "systolic_bp" in df.columns and "diastolic_bp" in df.columns:
            df["pulse_pressure"] = df["systolic_bp"] - df["diastolic_bp"]
            df["mean_arterial_pressure"] = df["diastolic_bp"] + (df["pulse_pressure"] / 3.0)
            df["hypertension_flag"] = (
                (df["systolic_bp"] >= 130) | (df["diastolic_bp"] >= 80)
            ).astype(int)

            if "age" in df.columns:
                df["age_systolic_interaction"] = df["age"] * df["systolic_bp"]

        # Lipid ratios (avoid division by zero)
        if "cholesterol_total" in df.columns and "hdl_cholesterol" in df.columns:
            df["non_hdl_cholesterol"] = df["cholesterol_total"] - df["hdl_cholesterol"]
            df["total_hdl_ratio"] = df["cholesterol_total"] / (df["hdl_cholesterol"] + eps)

        if "ldl_cholesterol" in df.columns and "hdl_cholesterol" in df.columns:
            df["ldl_hdl_ratio"] = df["ldl_cholesterol"] / (df["hdl_cholesterol"] + eps)

        if "triglycerides" in df.columns and "hdl_cholesterol" in df.columns:
            df["triglycerides_hdl_ratio"] = df["triglycerides"] / (df["hdl_cholesterol"] + eps)
            df["log_triglycerides"] = np.log1p(df["triglycerides"].clip(lower=0))

        # Anthropometric distribution
        if "waist_to_hip_ratio" in df.columns:
            df["high_waist_to_hip"] = (df["waist_to_hip_ratio"] >= 0.9).astype(int)
            if "bmi" in df.columns:
                df["bmi_waist_ratio_interaction"] = df["bmi"] * df["waist_to_hip_ratio"]

        # Simple, interpretable risk score (count of common risk factors)
        risk_flags: list[pd.Series] = []
        if "is_age_45_plus" in df.columns:
            risk_flags.append(df["is_age_45_plus"])
        if "is_obese" in df.columns:
            risk_flags.append(df["is_obese"])
        if "hypertension_flag" in df.columns:
            risk_flags.append(df["hypertension_flag"])
        if "family_history_diabetes" in df.columns:
            fh = pd.to_numeric(df["family_history_diabetes"], errors="coerce").fillna(0.0)
            risk_flags.append((fh >= 1).astype(int))
        if "meets_activity_guideline" in df.columns:
            risk_flags.append((df["meets_activity_guideline"] == 0).astype(int))

        if risk_flags:
            df["risk_factor_count"] = sum(risk_flags)

        return df
