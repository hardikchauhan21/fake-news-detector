import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakenews.archive import publisher_of, read_feed, verdict_of
from fakenews.search import BM25, FactCheckSearch, clean, load_search, words
from fakenews.service import create_app

CLAIMS = [
    "The moon is made of green cheese",
    "Drinking bleach cures the flu",
    "A shark swam on a flooded highway in Houston",
    "The city will ban all petrol cars next year",
]


def embed(texts):
    """Word overlap as a stand-in for meaning."""
    vocabulary = sorted({w for c in CLAIMS for w in words(c)})
    v = np.array([[w in words(t) for w in vocabulary] for t in texts], np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1)


def judge(pairs):
    """Share of the candidate's words that the claim has too."""
    return np.array([len(set(words(a)) & set(words(b))) / len(set(words(b))) for a, b in pairs])


@pytest.fixture
def search():
    archive = [
        {
            "claim": c,
            "rating": "False",
            "verdict": "false",
            "publisher": "Checker",
            "url": f"https://example.org/{i}",
            "date": "2024-01-01",
        }
        for i, c in enumerate(CLAIMS)
    ]
    settings = {"meaning_weight": 0.7, "candidates": 3, "threshold": 0.6, "query_prefix": ""}
    return FactCheckSearch(archive, embed(CLAIMS), embed, judge, settings)


def test_finds_the_same_claim(search):
    found = search("BREAKING: drinking bleach cures the flu, doctors say https://t.co/abc")
    assert [m.claim for m in found] == [CLAIMS[1]]
    assert found[0].same_claim == 1


def test_says_nothing_about_other_claims(search):
    assert search("The central bank raised interest rates again") == []
    assert search("moon cheese") == []  # too short to identify a claim


def test_the_same_article_is_shown_once(search):
    search.archive = [{**a, "url": "https://example.org/same"} for a in search.archive]
    search.settings["threshold"] = 0
    assert len(search("The moon is made of green cheese")) == 1


def test_length_mismatch_is_refused(search):
    with pytest.raises(ValueError, match="different lengths"):
        FactCheckSearch(search.archive[:2], search.vectors, embed, judge, search.settings)


def test_bm25_prefers_rare_shared_words():
    scores = BM25(["the cat sat", "the dog sat", "the the the"])("the cat")
    assert scores.argmax() == 0
    assert BM25(["one two"])("three").tolist() == [0]


def test_clean():
    assert clean("Look at #ClimateHoax &amp; this https://t.co/x") == "Look at Climate Hoax & this"


@pytest.mark.parametrize(
    ("rating", "verdict"),
    [
        ("FALSE", "false"),
        ("Pants on Fire", "false"),
        ("Partly False", "misleading"),
        ("Half True", "misleading"),
        ("Four Pinocchios", "false"),
        ("One Pinocchio", "misleading"),
        ("True", "true"),
        ("This is not true", "false"),
        ("Flip-flop", "other"),
        (None, "other"),
    ],
)
def test_verdicts(rating, verdict):
    assert verdict_of(rating) == verdict


def test_only_listed_publishers_count():
    listed = {"factly.in": "FACTLY"}
    assert publisher_of("https://www.factly.in/a", listed) == "FACTLY"
    assert publisher_of("https://english.factly.in/a", listed) == "FACTLY"
    assert publisher_of("https://notfactly.in/a", listed) is None
    assert publisher_of("https://factly.in.evil.com/a", listed) is None


def test_read_feed_filters():
    def item(claim, url="https://factly.in/1"):
        review = {"claimReviewed": claim, "url": url, "datePublished": "2024-05-06T10:00:00"}
        return {"item": [review | {"reviewRating": {"alternateName": "<b>False</b>"}}]}

    good = "The moon is made of green cheese"
    feed = [
        item(good),
        item(good),
        item(good, "https://spam.com/1"),
        item(good, "javascript:alert(1)//factly.in"),
        item("Short"),
        item("Der Mond ist aus grünem Käse gemacht worden"),
        {"item": None},
    ]
    kept, dropped = read_feed({"dataFeedElement": feed}, {"factly.in": "FACTLY"})
    assert len(kept) == 1
    assert kept[0]["rating"] == "False" and kept[0]["date"] == "2024-05-06"
    assert dropped == {
        "repeated": 1,
        "unknown publisher": 2,
        "claim too short or long": 1,
        "not English": 1,
    }


def test_service_returns_fact_checks(model, search, tmp_path):
    model.save(tmp_path)
    app = create_app(tmp_path)
    with TestClient(app) as client:
        body = {"headline": "Drinking bleach cures the flu"}
        assert client.post("/v1/predict", json=body).json()["fact_checks"] == []
        app.state.search = search
        found = client.post("/v1/predict", json=body).json()["fact_checks"]
        assert found[0]["publisher"] == "Checker"
        assert client.get("/ready").json()["fact_checks"] == len(CLAIMS)


def test_changed_model_files_are_refused(tmp_path):
    assert load_search(tmp_path) is None
    files = {n: {f"{n}.onnx": "0" * 64} for n in ("embedder", "judge")}
    (tmp_path / "search.json").write_text(json.dumps({"sha256": files}))
    (tmp_path / "embedder.onnx").write_bytes(b"changed")
    import gzip

    (tmp_path / "archive.jsonl.gz").write_bytes(gzip.compress(b""))
    with pytest.raises(ValueError, match="does not match"):
        load_search(tmp_path)
