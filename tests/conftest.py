import numpy as np
import pandas as pd
import pytest

from fakenews.model import HeadlineModel

FAKE = ["shocking secret", "you will not believe", "celebrity exposed", "miracle cure hidden"]
REAL = [
    "senate passes budget",
    "court rules on appeal",
    "minister meets leaders",
    "bank holds rates",
]


@pytest.fixture(scope="session")
def headlines() -> pd.DataFrame:
    """Small synthetic set with an obvious signal, so tests need no download."""
    rng = np.random.default_rng(0)
    filler = "after talks in the city on new plan for family and home this week".split()  # noqa: SIM905
    rows = []
    for i in range(400):
        label = i % 2
        phrase = (FAKE if label else REAL)[rng.integers(4)]
        title = f"{phrase} {' '.join(rng.choice(filler, 5))} number {i}"
        rows.append((title, f"site{i % 20}.com", "politifact" if i % 4 < 2 else "gossipcop", label))
    return pd.DataFrame(rows, columns=["title", "publisher", "source", "label"])


@pytest.fixture(scope="session")
def model(headlines) -> HeadlineModel:
    return HeadlineModel.train(
        headlines["title"], headlines["label"], headlines["publisher"], metadata={"version": "test"}
    )
