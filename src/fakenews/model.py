"""TF-IDF + logistic regression with Platt calibration, abstention and exact explanations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold

from .data import strip_source_markers

SEED = 42
MIN_WORDS = 4
MIN_KNOWN_WORDS = 0.5


def make_vectorizer(max_features: int = 50_000) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
        strip_accents="unicode",
        max_features=max_features,
    )


def make_classifier() -> LogisticRegression:
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _clean(texts) -> np.ndarray:
    return np.asarray([strip_source_markers(t) for t in texts], dtype=object)


@dataclass
class Prediction:
    label: str  # "likely_fake", "likely_real" or "uncertain"
    fake_probability: float
    contributions: list[tuple[str, float]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class HeadlineModel:
    """A linear model, so each word's contribution to the score is exact, not estimated."""

    vectorizer: TfidfVectorizer
    classifier: LogisticRegression
    slope: float = 1.0
    intercept: float = 0.0
    threshold: float = 0.7
    metadata: dict = field(default_factory=dict)

    @classmethod
    def train(
        cls,
        texts,
        labels,
        groups=None,
        *,
        extra: tuple | None = None,
        threshold: float = 0.7,
        metadata: dict | None = None,
    ) -> HeadlineModel:
        """Fit the model; calibrate on scores from folds that did not see the headline.

        With `groups`, calibration folds also hold out whole publishers. `extra` is a
        (texts, labels) pair used for fitting only, never for calibration.
        """
        texts = _clean(texts)
        labels = np.asarray(labels)
        extra_texts = _clean(extra[0]) if extra else np.empty(0, dtype=object)
        extra_labels = np.asarray(extra[1]) if extra else np.empty(0, dtype=labels.dtype)

        def fit(x, y):
            vec, clf = make_vectorizer(), make_classifier()
            x, y = np.concatenate([x, extra_texts]), np.concatenate([y, extra_labels])
            clf.fit(vec.fit_transform(x), y)
            return vec, clf

        if groups is None:
            folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(texts, labels)
        else:
            folds = GroupKFold(5).split(texts, labels, np.asarray(groups))
        scores = np.zeros(len(texts))
        for train_idx, test_idx in folds:
            vec, clf = fit(texts[train_idx], labels[train_idx])
            scores[test_idx] = clf.decision_function(vec.transform(texts[test_idx]))
        platt = LogisticRegression().fit(scores.reshape(-1, 1), labels)

        vectorizer, classifier = fit(texts, labels)
        return cls(
            vectorizer,
            classifier,
            slope=float(platt.coef_[0, 0]),
            intercept=float(platt.intercept_[0]),
            threshold=threshold,
            metadata=metadata or {},
        )

    def predict_proba(self, texts) -> np.ndarray:
        """Calibrated probability that each headline is fake."""
        x = self.vectorizer.transform(_clean(texts))
        return _sigmoid(self.slope * self.classifier.decision_function(x) + self.intercept)

    def explain(self, text: str, top: int = 8) -> list[tuple[str, float]]:
        """Words that moved the score most. Positive pushes towards fake (log-odds)."""
        row = self.vectorizer.transform([strip_source_markers(text)])
        names = self.vectorizer.get_feature_names_out()
        effect = row.data * self.classifier.coef_[0, row.indices] * self.slope
        order = np.argsort(-np.abs(effect))[:top]
        return [(str(names[row.indices[i]]), float(effect[i])) for i in order]

    def input_warnings(self, text: str) -> list[str]:
        words = self.vectorizer.build_tokenizer()(
            self.vectorizer.build_preprocessor()(strip_source_markers(text))
        )
        if len(words) < MIN_WORDS:
            return [f"Too short to judge: fewer than {MIN_WORDS} words."]
        known = np.mean([w in self.vectorizer.vocabulary_ for w in words])
        if known < MIN_KNOWN_WORDS:
            return ["Most words were never seen in training (another language or topic?)."]
        return []

    def predict(self, text: str) -> Prediction:
        """Return a label only when the model is confident and the input is in scope."""
        p = float(self.predict_proba([text])[0])
        warnings = self.input_warnings(text)
        if warnings or max(p, 1 - p) < self.threshold:
            label = "uncertain"
        else:
            label = "likely_fake" if p >= 0.5 else "likely_real"
        return Prediction(label, p, self.explain(text), warnings)

    def save(self, folder: Path) -> Path:
        """Write the model with a manifest holding its SHA-256 and training metadata."""
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "model.joblib"
        joblib.dump(self, path, compress=3)
        manifest = {**self.metadata, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return path

    @staticmethod
    def load(folder: Path) -> HeadlineModel:
        """Load a saved model, refusing a file that does not match its manifest.

        joblib files can run code when opened, so the hash is checked first.
        """
        path = folder / "model.joblib"
        expected = json.loads((folder / "manifest.json").read_text())["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{path} does not match the hash in manifest.json; not loading it.")
        return joblib.load(path)
