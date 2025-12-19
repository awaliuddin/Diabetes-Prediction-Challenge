import pandas as pd

from src.data.feature_engineer import FeatureEngineer
from src.data.pipeline import prepare_features
from src.data.preprocessor import DataPreprocessor


def test_prepare_features_is_column_stable_between_fit_and_transform():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "age": [30, 55, 65, 45, 35, 50],
            "bmi": [22.0, 35.0, 28.0, 31.0, 26.0, 33.0],
            "gender": ["M", "F", "F", "M", "M", "F"],
            "diagnosed_diabetes": [0, 1, 1, 0, 0, 1],
        }
    )

    pre = DataPreprocessor(id_col="id", target_col="diagnosed_diabetes")
    fe = FeatureEngineer()

    X_fit, y_fit, ids_fit, cols = prepare_features(
        df,
        pre,
        fe,
        id_col="id",
        target_col="diagnosed_diabetes",
        fit=True,
    )

    X_tx, y_tx, ids_tx, cols2 = prepare_features(
        df,
        pre,
        fe,
        id_col="id",
        target_col="diagnosed_diabetes",
        feature_columns=cols,
        fit=False,
    )

    assert cols2 == cols
    assert list(X_fit.columns) == cols
    assert list(X_tx.columns) == cols
    assert y_fit is not None
    assert ids_fit is not None
    assert y_tx is not None
    assert ids_tx is not None
