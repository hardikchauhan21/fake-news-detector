"""Find published fact checks of a claim.

The headline model judges wording. This module answers a different question: has a fact-checker
already looked at this claim? Three steps:

1. Two searches over the archive. BM25 finds shared words, sentence embeddings shared meaning.
2. A cross-encoder reads the claim next to each of the best candidates and scores "same claim".
3. Only candidates above a threshold are shown. "Nothing found" is a normal and common answer.
"""

from __future__ import annotations

import gzip
import hashlib
import html
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

MAX_TOKENS = 96
WORD = re.compile(r"\w+")


def clean(text: str) -> str:
    """Drop links and tweet signatures, and turn #ClimateHoax into two words."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+|pic\.twitter\.com/\S+", "", text)
    text = re.sub(r"—[^—]*\(@\w+\)[^—]*$", "", text)
    text = re.sub(r"[@#](\w+)", lambda m: re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m[1]), text)
    return re.sub(r"\s+", " ", text).strip()


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


class BM25:
    """Word search. Every score is worked out in advance, so a query only adds up a few columns."""

    def __init__(self, texts, k: float = 1.2, b: float = 0.6):
        counts = [Counter(words(t)) for t in texts]
        self.vocabulary: dict[str, int] = {}
        rows, columns, values = [], [], []
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        relative = k * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        for row, count in enumerate(counts):
            for word, n in count.items():
                rows.append(row)
                columns.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
                values.append(n * (k + 1) / (n + relative[row]))
        shape = (len(counts), len(self.vocabulary))
        table = sparse.csc_matrix((np.array(values, np.float32), (rows, columns)), shape)
        found_in = np.diff(table.indptr)
        rarity = np.log(1 + (len(counts) - found_in + 0.5) / (found_in + 0.5))
        self.table = (table @ sparse.diags(rarity.astype(np.float32))).tocsc()

    def __call__(self, text: str) -> np.ndarray:
        columns = [self.vocabulary[w] for w in set(words(text)) if w in self.vocabulary]
        return np.asarray(self.table[:, columns].sum(axis=1)).ravel()


class OnnxModel:
    """A tokenizer and an ONNX file, checked against the hashes saved with them."""

    def __init__(self, folder: Path, name: str, expected: dict[str, str]):
        import onnxruntime
        from tokenizers import Tokenizer

        for file, digest in expected.items():
            if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
                raise ValueError(f"{folder / file} does not match the hash in search.json.")
        self.tokenizer = Tokenizer.from_file(str(folder / f"{name}.tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.session = onnxruntime.InferenceSession(
            str(folder / f"{name}.onnx"), providers=["CPUExecutionProvider"]
        )
        self.inputs = {i.name for i in self.session.get_inputs()}

    def __call__(self, texts) -> np.ndarray:
        rows = self.tokenizer.encode_batch(list(texts))
        fields = {
            "input_ids": [r.ids for r in rows],
            "attention_mask": [r.attention_mask for r in rows],
            "token_type_ids": [r.type_ids for r in rows],
        }
        feed = {n: np.array(v, np.int64) for n, v in fields.items() if n in self.inputs}
        return self.session.run(None, feed)[0]


@dataclass
class Match:
    claim: str
    rating: str
    verdict: str
    publisher: str
    url: str
    date: str
    same_claim: float


def standard(scores: np.ndarray) -> np.ndarray:
    return (scores - scores.mean()) / (scores.std() + 1e-9)


class FactCheckSearch:
    def __init__(self, archive: list[dict], vectors: np.ndarray, embed, judge, settings: dict):
        """embed: texts -> unit vectors. judge: (claim, candidate) pairs -> chance of a match."""
        if len(archive) != len(vectors):
            raise ValueError("The archive and its vectors have different lengths.")
        self.archive, self.vectors = archive, vectors.astype(np.float32)
        self.embed, self.judge, self.settings = embed, judge, settings
        self.by_words = BM25([a["claim"] for a in archive])

    def candidates(self, text: str, limit: int) -> np.ndarray:
        meaning = self.vectors @ self.embed([self.settings["query_prefix"] + text])[0]
        weight = self.settings["meaning_weight"]
        both = weight * standard(meaning) + (1 - weight) * standard(self.by_words(text))
        limit = min(limit, len(both))
        best = np.argpartition(-both, limit - 1)[:limit]
        return best[np.argsort(-both[best])]

    def __call__(self, text: str, limit: int = 3) -> list[Match]:
        text = clean(text)
        if len(words(text)) < 3:  # too little to tell one claim from another
            return []
        rows = self.candidates(text, self.settings["candidates"])
        chance = self.judge([(text, self.archive[i]["claim"]) for i in rows])
        matches, seen = [], set()
        for i in np.argsort(-chance):
            item = self.archive[rows[i]]
            if chance[i] < self.settings["threshold"] or len(matches) == limit:
                break
            if item["url"] not in seen:
                seen.add(item["url"])
                matches.append(Match(**item, same_claim=float(chance[i])))
        return matches


def load_search(folder: Path) -> FactCheckSearch | None:
    """None when the search files were not built. The headline model works without them."""
    if not (folder / "search.json").exists():
        return None
    settings = json.loads((folder / "search.json").read_text())
    with gzip.open(folder / "archive.jsonl.gz", "rt", encoding="utf-8") as file:
        archive = [json.loads(line) for line in file]
    embedder = OnnxModel(folder, "embedder", settings["sha256"]["embedder"])
    judge = OnnxModel(folder, "judge", settings["sha256"]["judge"])

    def same_claim(pairs):
        raw = judge(pairs).reshape(len(pairs)).astype(float)
        return 1 / (1 + np.exp(-(settings["slope"] * raw + settings["intercept"])))

    return FactCheckSearch(archive, np.load(folder / "vectors.npy"), embedder, same_claim, settings)
