import numpy as np
import pandas as pd

from src.data.preprocessor import DataPreprocessor


def test_preprocessor_imputes_and_scales():
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "age": [30, 55, np.nan, 40],
            "bmi": [22.0, 35.0, 28.0, np.nan],
            "gender": ["M", "F", None, "F"],
            "diagnosed_diabetes": [0, 1, 0, 1],
        }
    )

    pre = DataPreprocessor(id_col="id", target_col="diagnosed_diabetes")
    out = pre.fit_transform(df)

    assert pre.numeric_cols_ == ["age", "bmi"]
    assert "gender" in pre.categorical_cols_

    assert not out[pre.numeric_cols_].isna().any().any()
    assert not out[pre.categorical_cols_].isna().any().any()
