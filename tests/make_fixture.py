"""Create a small fake transaction file for end-to-end software testing.

These rows are generated for testing only. They are not real payments and
must never be used to report model performance.
"""
from pathlib import Path
import numpy as np
import pandas as pd


def make_fixture(path, n=400):
    rng = np.random.default_rng(17)
    frame = pd.DataFrame({
        "Time": np.arange(n) * 90,
        "Amount": rng.uniform(1, 600, n).round(2),
    })
    for i in range(1, 29):
        frame[f"V{i}"] = rng.normal(size=n)
    # Ensure both classes occur in each chronological split.
    frame["Class"] = (np.arange(n) % 11 == 0).astype(int)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    print(make_fixture("test_output/fixture.csv"))
