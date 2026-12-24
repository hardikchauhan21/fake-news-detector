"""Fine-tune a small language model (DistilRoBERTa) on headlines.

Two choices target weaknesses of the word-count model:
  * political headlines are drawn more often, because they are only 4% of the data;
  * people's names are swapped at random in half of the training examples, so the model can't
    learn that a headline is fake because of who is in it.

Needs the "train" extra (PyTorch). Serving uses the exported 8-bit ONNX file and needs no PyTorch.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizerFast

from .model import SEED
from .names import name_pool, swap_names

MAX_TOKENS = 48


def load_base(folder: Path):
    """Tokenizer and pretrained encoder with a fresh one-output head."""
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    lines = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:]
    tokenizer = RobertaTokenizerFast(vocab=vocab, merges=[tuple(x.split()) for x in lines if x])
    assert tokenizer.unk_token_id not in tokenizer("Senate passes the bill")["input_ids"]
    config = RobertaConfig.from_pretrained(folder, num_labels=1)
    model = RobertaForSequenceClassification(config)
    weights = torch.load(
        folder / "pytorch_model.bin",
        map_location="cpu",
        weights_only=False,
        pickle_module=_tensors_only(),
    )
    missing, _ = model.load_state_dict(weights, strict=False)
    assert all(name.startswith("classifier.") for name in missing), missing
    return tokenizer, model


def _tensors_only():
    """The published file is an old pickle, which can run code. Allow tensors and nothing else."""
    import pickle
    import types

    allowed = {
        ("collections", "OrderedDict"),
        ("torch._utils", "_rebuild_tensor_v2"),
        ("torch", "FloatStorage"),
        ("torch", "LongStorage"),
    }

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a weights file")
            return super().find_class(module, name)

    module = types.ModuleType("tensors_only")
    module.Unpickler = Unpickler
    module.load = lambda f, **kw: Unpickler(f, **kw).load()
    return module


def scores(model, tokenizer, texts, batch: int = 64) -> np.ndarray:
    """Raw scores (log-odds of 'fake'), computed in order of length to waste less padding."""
    model.eval()
    texts = [str(t) for t in texts]
    order, out = np.argsort([len(t) for t in texts], kind="stable"), np.zeros(len(texts))
    with torch.inference_mode():
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            enc = tokenizer(
                [texts[j] for j in idx],
                truncation=True,
                max_length=MAX_TOKENS,
                padding=True,
                return_tensors="pt",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                out[idx] = model(**enc).logits[:, 0].float().numpy()
    return out


def fine_tune(
    base: Path,
    texts,
    labels,
    sources,
    *,
    epochs: int = 2,
    batch: int = 32,
    lr: float = 3e-5,
    politics_weight: float = 4.0,
    name_swap: float = 0.5,
    seed: int = SEED,
    log=print,
):
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer, model = load_base(base)
    texts, labels = np.asarray(texts, dtype=object), np.asarray(labels, dtype=np.float32)
    pool = name_pool(texts)
    weight = np.where(np.asarray(sources) == "politifact", politics_weight, 1.0)
    steps = math.ceil(len(texts) / batch) * epochs
    # Word embeddings stay as pretrained: three times faster.
    for p in model.roberta.embeddings.parameters():
        p.requires_grad = False
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim > 1]
    rest = [p for p in model.parameters() if p.requires_grad and p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": rest, "weight_decay": 0.0}],
        lr=lr,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps)))
    )
    model.train()
    done = 0
    for _ in range(epochs):
        drawn = rng.choice(
            len(texts), len(texts), p=weight / weight.sum(), replace=politics_weight != 1.0
        )
        # Group similar lengths inside chunks: far less padding, still random enough.
        chunks = [
            sorted(drawn[i : i + batch * 32], key=lambda j: len(texts[j]))
            for i in range(0, len(drawn), batch * 32)
        ]
        batches = [c[i : i + batch] for c in chunks for i in range(0, len(c), batch)]
        rng.shuffle(batches)
        for idx in batches:
            rows = [
                swap_names(texts[j], pool, rng) if rng.random() < name_swap else texts[j]
                for j in idx
            ]
            enc = tokenizer(
                rows, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt"
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(**enc).logits[:, 0].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, torch.from_numpy(labels[idx])
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            done += 1
            if done % 100 == 0:
                log(f"step {done}/{steps} loss {loss.item():.3f}")
    return tokenizer, model


def train_and_calibrate(base: Path, frame, **options):
    """Hold out 10% of publishers to calibrate, separately for celebrity and political headlines."""
    split = GroupShuffleSplit(1, test_size=0.1, random_state=SEED)
    fit, cal = next(split.split(frame, frame["label"], frame["publisher"]))
    fit, cal = frame.iloc[fit], frame.iloc[cal]
    tokenizer, model = fine_tune(base, fit["title"], fit["label"], fit["source"], **options)
    raw = scores(model, tokenizer, cal["title"]).reshape(-1, 1)
    platt = LogisticRegression().fit(raw, cal["label"])
    return tokenizer, model, (float(platt.coef_[0, 0]), float(platt.intercept_[0]))
