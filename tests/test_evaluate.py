import numpy as np
import pandas as pd

from fakenews.evaluate import (
    audit_isot,
    calibration_error,
    cluster_bootstrap_auc,
    out_of_fold,
    selective,
)


def test_audit_catches_a_planted_shortcut(headlines):
    text = headlines["title"] + " body"
    text = text.where(headlines["label"] == 1, "LONDON (Reuters) - " + text)
    isot = pd.DataFrame({"title": headlines["title"], "text": text, "label": headlines["label"]})
    audit = audit_isot(isot)
    assert audit["one_word_rule_accuracy"] == 1.0
    assert audit["contains_(Reuters)"] == {"real": 1.0, "fake": 0.0}


def test_publisher_folds_never_share_a_publisher(headlines, monkeypatch):
    from fakenews import evaluate

    seen = []

    class Spy:
        @staticmethod
        def train(texts, labels, groups, extra=None):
            seen.append(set(groups))
            return Spy()

        def predict_proba(self, texts):
            assert not seen[-1] & set(headlines.loc[texts.index, "publisher"])
            return np.zeros(len(texts))

    monkeypatch.setattr(evaluate, "HeadlineModel", Spy)
    monkeypatch.setattr(evaluate, "Parallel", lambda n_jobs: list)
    monkeypatch.setattr(evaluate, "delayed", lambda f: f)
    out_of_fold(headlines, "publisher")
    assert len(seen) == 5


def test_metrics_on_known_cases():
    y = np.array([0, 0, 1, 1])
    assert calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0
    rows = selective(y, np.array([0.1, 0.6, 0.55, 0.95]), thresholds=(0.5, 0.9))
    assert rows[0]["answered"] == 1.0 and rows[0]["accuracy_when_answered"] == 0.75
    assert rows[1]["answered"] == 0.5 and rows[1]["accuracy_when_answered"] == 1.0


def test_bootstrap_interval_contains_a_perfect_score():
    y = np.tile([0, 1], 20)
    assert cluster_bootstrap_auc(y, y.astype(float), np.repeat(np.arange(10), 4), 50) == [1.0, 1.0]
