import pandas as pd
import pytest

from fakenews.data import (
    FAKENEWSNET_FILES,
    dedup_key,
    drop_duplicates,
    load_fakenewsnet,
    load_isot,
    publisher,
    strip_source_markers,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("WASHINGTON (Reuters) - The Senate voted", "The Senate voted"),
        ("Trump speaks [VIDEO]", "Trump speaks"),
        ("Watch this https://t.co/abc now", "Watch this now"),
        ("Plain headline", "Plain headline"),
    ],
)
def test_source_markers_are_removed(raw, expected):
    assert strip_source_markers(raw) == expected


@pytest.mark.parametrize(
    "url,expected",
    [
        ("www.dailymail.co.uk/news/x", "dailymail.co.uk"),
        ("https://abcnews.go.com/Politics", "go.com"),
        ("https://web.archive.org/web/20170301/http://www.nytimes.com/a", "nytimes.com"),
        ("", ""),
        (None, ""),
        ("notaurl", ""),
    ],
)
def test_publisher(url, expected):
    assert publisher(url) == expected


def test_duplicates_and_conflicts_are_dropped():
    df = pd.DataFrame(
        {
            "title": ["A big story", "a BIG story!", "Both ways", "both ways", "", "Only"],
            "label": [1, 1, 0, 1, 0, 0],
        }
    )
    assert drop_duplicates(df, "title")["title"].tolist() == ["A big story", "Only"]
    assert dedup_key("  Hello, World! ") == "hello world"


def test_loaders_use_one_label_convention(tmp_path):
    for name, title in [("Fake", "A made up story"), ("True", "A real story")]:
        pd.DataFrame({"title": [title], "text": ["Body"], "subject": ["news"]}).to_csv(
            tmp_path / f"{name}.csv", index=False
        )
    isot = load_isot(tmp_path)
    assert dict(zip(isot["title"], isot["label"], strict=True)) == {
        "A made up story": 1,
        "A real story": 0,
    }
    for name in FAKENEWSNET_FILES:
        pd.DataFrame({"id": [1], "news_url": ["www.a.com/x"], "title": [f"Story {name}"]}).to_csv(
            tmp_path / f"{name}.csv", index=False
        )
    fnn = load_fakenewsnet(tmp_path)
    assert set(fnn.loc[fnn["label"] == 1, "title"]) == {
        "Story politifact_fake",
        "Story gossipcop_fake",
    }
    assert set(fnn["publisher"]) == {"a.com"}
