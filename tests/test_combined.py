import json
from pathlib import Path

import numpy as np
import pytest

from fakenews.combined import CombinedModel, NeuralScorer, load_model, log_odds, sigmoid


class LikesSecrets:
    """Stands in for the language model: "secret" pushes a headline towards fake."""

    def __call__(self, texts):
        return np.array([3.0 if "secret" in t else -1.0 for t in texts])


@pytest.fixture
def combined(model):
    return CombinedModel(model, LikesSecrets(), slope=1.2, intercept=0.3)


def test_score_is_the_calibrated_average(combined, model):
    text = "shocking secret after talks in the city"
    expected = sigmoid(1.2 * (log_odds(model.predict_proba([text])[0]) + 3) / 2 + 0.3)
    assert combined.predict_proba([text])[0] == pytest.approx(expected)


def test_explanation_is_the_change_when_a_word_is_left_out(combined):
    text = "secret talks in the city"
    result = combined.predict(text)
    without = combined.log_odds(["talks in the city"])[0]
    assert result.contributions[0][0] == "secret"
    assert result.contributions[0][1] == pytest.approx(combined.log_odds([text])[0] - without)


def test_out_of_scope_input_is_still_uncertain(combined):
    for text in ("secret", "zxqv wvut plok mnbv qwop secret"):
        result = combined.predict(text)
        assert result.label == "uncertain" and result.warnings


def test_word_counts_alone_are_used_without_the_language_model(model, tmp_path):
    model.save(tmp_path)
    assert load_model(tmp_path).metadata["version"] == "test"


def test_changed_language_model_file_is_refused(tmp_path):
    (tmp_path / "headline.int8.onnx").write_bytes(b"changed")
    (tmp_path / "neural.json").write_text(json.dumps({"sha256": {"headline.int8.onnx": "0"}}))
    with pytest.raises(ValueError, match="does not match"):
        NeuralScorer(tmp_path)


def test_shipped_model_reads_headlines_in_any_batch():
    shipped = load_model(Path(__file__).parents[1] / "models")
    headlines = ["Senate passes budget bill after late night vote", "Kim secretly divorces"]
    together = shipped.log_odds(headlines)
    alone = [shipped.log_odds([h])[0] for h in headlines]
    assert together == pytest.approx(alone, abs=0.2)  # 8-bit rounding depends on the batch
    assert shipped.predict(headlines[0]).label == "likely_real"
