"""The served model: word counts and a fine-tuned language model, averaged.

The two make different mistakes. Their average ranks unseen publishers better than either one, and
the language model is much stronger on politics. The language model is stored as an 8-bit ONNX file,
so serving needs no PyTorch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import strip_source_markers
from .model import HeadlineModel, Prediction

MAX_TOKENS = 48
ONNX_FILE = "headline.int8.onnx"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def log_odds(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class NeuralScorer:
    """Log-odds of "fake" from the exported language model."""

    def __init__(self, folder: Path):
        import onnxruntime
        from tokenizers import Tokenizer

        meta = json.loads((folder / "neural.json").read_text())
        for name, expected in meta["sha256"].items():
            if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"{folder / name} does not match the hash in neural.json.")
        self.slope, self.intercept = meta["slope"], meta["intercept"]
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")  # noqa: S106
        self.session = onnxruntime.InferenceSession(
            str(folder / ONNX_FILE), providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts) -> np.ndarray:
        rows = self.tokenizer.encode_batch([str(t) for t in texts])
        inputs = {
            "input_ids": np.array([r.ids for r in rows], np.int64),
            "attention_mask": np.array([r.attention_mask for r in rows], np.int64),
        }
        raw = self.session.run(["logits"], inputs)[0][:, 0]
        return self.slope * raw.astype(float) + self.intercept


@dataclass
class CombinedModel:
    words: HeadlineModel
    neural: NeuralScorer
    slope: float
    intercept: float
    threshold: float = 0.7
    metadata: dict = field(default_factory=dict)

    @classmethod
    def load(cls, folder: Path) -> CombinedModel:
        meta = json.loads((folder / "neural.json").read_text())
        words = HeadlineModel.load(folder)
        combined = meta["combined"]
        metadata = {**words.metadata, "neural_model": meta["base_model"]}
        return cls(
            words, NeuralScorer(folder), combined["slope"], combined["intercept"], metadata=metadata
        )

    def log_odds(self, texts) -> np.ndarray:
        texts = [strip_source_markers(t) for t in texts]
        mean = (log_odds(self.words.predict_proba(texts)) + self.neural(texts)) / 2
        return self.slope * mean + self.intercept

    def predict_proba(self, texts) -> np.ndarray:
        """Calibrated probability that each headline is fake."""
        return sigmoid(self.log_odds(texts))

    def predict(self, text: str, top: int = 8) -> Prediction:
        """Label, probability, and how much the score falls when each word is left out."""
        words = strip_source_markers(text).split()
        variants = [" ".join(words)] + [
            " ".join(words[:i] + words[i + 1 :]) for i in range(len(words))
        ]
        scores = self.log_odds(variants if len(words) > 1 else variants[:1])
        effects = [(w, float(scores[0] - s)) for w, s in zip(words, scores[1:], strict=False)]
        effects.sort(key=lambda pair: -abs(pair[1]))
        p = float(sigmoid(scores[0]))
        warnings = self.words.input_warnings(text)
        if warnings or max(p, 1 - p) < self.threshold:
            label = "uncertain"
        else:
            label = "likely_fake" if p >= 0.5 else "likely_real"
        return Prediction(label, p, effects[:top], warnings)


def load_model(folder: Path) -> HeadlineModel | CombinedModel:
    """The combined model when its files are present, otherwise word counts alone."""
    return (
        CombinedModel.load(folder)
        if (folder / "neural.json").exists()
        else HeadlineModel.load(folder)
    )
