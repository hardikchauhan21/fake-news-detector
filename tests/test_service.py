import pytest
from fastapi.testclient import TestClient

from fakenews.service import MAX_BATCH, create_app


@pytest.fixture(scope="module")
def client(model, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    model.save(folder)
    with TestClient(create_app(folder)) as c:
        yield c


def test_predict(client):
    r = client.post("/v1/predict", json={"headline": "shocking secret after talks in the city"})
    body = r.json()
    assert r.status_code == 200
    assert body["label"] == "likely_fake"
    assert 0 <= body["fake_probability"] <= 1
    assert body["explanation"][0].keys() == {"term", "effect"}


def test_batch(client):
    r = client.post("/v1/predict/batch", json={"headlines": ["a b c d e", "senate passes budget"]})
    assert r.status_code == 200 and len(r.json()) == 2


@pytest.mark.parametrize("headline", ["", "   ", "x" * 501, None, 5])
def test_bad_headlines_are_rejected(client, headline):
    assert client.post("/v1/predict", json={"headline": headline}).status_code == 422


def test_batch_limit(client):
    body = {"headlines": ["some words here now"] * (MAX_BATCH + 1)}
    assert client.post("/v1/predict/batch", json=body).status_code == 422


def test_operational_endpoints(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"
    assert "fakenews_predictions_total" in client.get("/metrics").text
    assert "Check headline" in client.get("/").text


def test_not_ready_without_a_model():
    client = TestClient(create_app("missing"))  # no startup, so no model
    assert client.get("/ready").status_code == 503
    assert client.post("/v1/predict", json={"headline": "some words here now"}).status_code == 503
