import pandas as pd

from src.data.data_loader import load_csv


def test_load_csv_reads_absolute_path(tmp_path):
    df = pd.DataFrame({"id": [1, 2], "age": [30, 40], "diagnosed_diabetes": [0, 1]})
    path = tmp_path / "sample.csv"
    df.to_csv(path, index=False)

    loaded = load_csv(path)
    pd.testing.assert_frame_equal(loaded, df)
