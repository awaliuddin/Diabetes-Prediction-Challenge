"""
Shared feature preparation utilities for training and inference.
"""

from typing import Optional, Tuple, List

import pandas as pd

from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineer import FeatureEngineer


def prepare_features(
    df: pd.DataFrame,
    preprocessor: DataPreprocessor,
    feature_engineer: FeatureEngineer,
    *,
    id_col: str,
    target_col: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
    fit: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.Series], Optional[pd.Series], List[str]]:
    """
    Apply preprocessing, feature engineering, and one-hot encoding.

    Returns encoded features, target (if present), ids (if present), and the feature column list.
    """
    processed = preprocessor.fit_transform(df) if fit else preprocessor.transform(df)
    engineered = (
        feature_engineer.fit_transform(processed) if fit else feature_engineer.transform(processed)
    )

    if fit:
        preprocessor.fit_scaler(engineered)
    scaled = preprocessor.scale(engineered)

    target = scaled[target_col] if target_col and target_col in scaled.columns else None
    ids = scaled[id_col] if id_col in scaled.columns else None

    features = scaled.drop(
        columns=[c for c in [target_col, id_col] if c in scaled.columns], errors="ignore"
    )

    categorical_cols = features.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded = pd.get_dummies(features, columns=categorical_cols, drop_first=False)

    if fit or feature_columns is None:
        feature_columns = encoded.columns.tolist()

    encoded = encoded.reindex(columns=feature_columns, fill_value=0)
    return encoded, target, ids, feature_columns
