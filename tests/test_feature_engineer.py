import pandas as pd

from src.data.feature_engineer import FeatureEngineer


def test_feature_engineer_adds_expected_features():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "age": [30, 55, 65],
            "bmi": [22.0, 35.0, 28.0],
            "physical_activity_minutes_per_week": [200, 90, 150],
            "sleep_hours_per_day": [7.0, 5.5, 8.0],
            "screen_time_hours_per_day": [2.0, 6.0, 4.0],
            "systolic_bp": [120, 145, 132],
            "diastolic_bp": [78, 92, 85],
            "cholesterol_total": [180, 230, 200],
            "hdl_cholesterol": [60, 38, 50],
            "ldl_cholesterol": [100, 160, 120],
            "triglycerides": [100, 220, 150],
            "waist_to_hip_ratio": [0.82, 0.96, 0.90],
            "family_history_diabetes": [0, 1, 0],
            "gender": ["M", "F", "F"],
            "diagnosed_diabetes": [0, 1, 1],
        }
    )

    engineered = FeatureEngineer().fit_transform(df)

    expected_cols = {
        "bmi_category",
        "bmi_squared",
        "is_obese",
        "age_squared",
        "is_age_45_plus",
        "age_bmi_interaction",
        "activity_minutes_per_day",
        "meets_activity_guideline",
        "sleep_deviation_from_7h",
        "short_sleep",
        "high_screen_time",
        "pulse_pressure",
        "mean_arterial_pressure",
        "hypertension_flag",
        "non_hdl_cholesterol",
        "total_hdl_ratio",
        "ldl_hdl_ratio",
        "triglycerides_hdl_ratio",
        "log_triglycerides",
        "high_waist_to_hip",
        "bmi_waist_ratio_interaction",
        "risk_factor_count",
    }

    missing = expected_cols - set(engineered.columns)
    assert not missing, f"Missing engineered columns: {sorted(missing)}"

    assert engineered["risk_factor_count"].between(0, 5).all()
