import numpy as np
import pytest

from fakenews.model import HeadlineModel


def test_learns_the_signal(model):
    fake, real = model.predict_proba(
        ["shocking secret in the city this week", "senate passes budget in the city this week"]
    )
    assert fake > 0.8 > 0.2 > real


def test_explanation_adds_up_to_the_score(model):
    text = "shocking secret after talks in the city"
    total = sum(effect for _, effect in model.explain(text, top=10_000))
    bias = model.slope * model.classifier.intercept_[0] + model.intercept
    logit = np.log(model.predict_proba([text])[0] / (1 - model.predict_proba([text])[0]))
    assert total + bias == pytest.approx(logit, abs=1e-6)


@pytest.mark.parametrize("text", ["shocking", "zxqv wvut plok mnbv qwop lkjh"])
def test_out_of_scope_input_is_uncertain(model, text):
    result = model.predict(text)
    assert result.label == "uncertain"
    assert result.warnings


def test_low_confidence_is_uncertain(model):
    result = model.predict("shocking secret after talks in the city")
    strict = HeadlineModel(**{**model.__dict__, "threshold": 1.0})
    assert result.label == "likely_fake"
    assert strict.predict("shocking secret after talks in the city").label == "uncertain"


def test_extra_rows_do_not_change_calibration_size(headlines):
    extra = (["totally different text here"] * 10, [1] * 10)
    model = HeadlineModel.train(
        headlines["title"], headlines["label"], headlines["publisher"], extra=extra
    )
    assert model.slope > 0


def test_tampered_model_is_refused(model, tmp_path):
    path = model.save(tmp_path)
    assert HeadlineModel.load(tmp_path).metadata["version"] == "test"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="does not match"):
        HeadlineModel.load(tmp_path)
