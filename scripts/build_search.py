"""Train, test and build the fact-check search.

  python scripts/build_search.py train --embedder DIR --judge DIR   trains the "same claim" model on
                                                    CheckThat pairs and exports both (8 minutes)
  python scripts/build_search.py test               writes reports/search.json
  python scripts/build_search.py archive            downloads the feed and builds the archive

DIR holds the files of BAAI/bge-small-en-v1.5 and cross-encoder/ms-marco-MiniLM-L6-v2 from Hugging
Face. data/checkthat holds the CheckThat 2022 Task 2A files, see data/README.md.
"""

import argparse
import csv
import gzip
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from fakenews import archive
from fakenews.search import MAX_TOKENS, FactCheckSearch, OnnxModel, clean

CHECKTHAT, MODELS, REPORT = Path("data/checkthat"), Path("models"), Path("reports/search.json")
QUERY = "Represent this sentence for searching relevant passages: "
MEANING_WEIGHT, CANDIDATES, FALSE_MATCHES = 0.7, 20, 0.05
SPLITS = {
    "train": ("Train-Dev_Queries", "Train_QRELs"),
    "dev": ("Train-Dev_Queries", "Dev_QRELs"),
    "devtest": ("Dev-Test_Queries", "Dev-Test_QRELs"),
    "test": ("Test_Queries", "Test_Qrels_gold"),
}


def rows(name):
    with open(CHECKTHAT / f"CT2022-Task2A-EN-{name}.tsv", encoding="utf-8") as file:
        return [r for r in csv.reader(file, delimiter="\t") if not r[0].startswith("iclaim")]


def load_checkthat():
    """The verified claims, and per split a list of (tweet, positions of the right claims)."""
    claims = [json.loads(p.read_text()) for p in sorted((CHECKTHAT / "vclaims").glob("*.json"))]
    position = {c["vclaim_id"]: i for i, c in enumerate(claims)}
    splits = {}
    for split, (queries, judgments) in SPLITS.items():
        right = defaultdict(set)
        for row in rows(judgments):
            row = row if len(row) >= 4 else row[0].split()
            if row[2] in position:
                right[row[0]].add(position[row[2]])
        text = {r[0]: r[1] for r in rows(queries)}
        splits[split] = [(clean(text[q]), r) for q, r in right.items() if q in text]
    return claims, splits


def judge_on_onnx(folder, slope=1.0, intercept=0.0):
    model = OnnxModel(folder, "judge", {})
    return lambda pairs: model(pairs).reshape(len(pairs)).astype(float) * slope + intercept


def build(claims, vectors, judge, threshold=-np.inf):
    embedder = OnnxModel(MODELS, "embedder", {})
    settings = {
        "meaning_weight": MEANING_WEIGHT,
        "candidates": CANDIDATES,
        "threshold": threshold,
        "query_prefix": QUERY,
    }
    return FactCheckSearch(claims, vectors, embedder, judge, settings)


def vectors_of(texts):
    """Similar lengths together, so little time goes into padding."""
    embedder, out = OnnxModel(MODELS, "embedder", {}), [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), 64):
        chosen = order[start : start + 64]
        for i, vector in zip(chosen, embedder([texts[i] for i in chosen]), strict=True):
            out[i] = vector
    return np.stack(out).astype(np.float16)


def train(args):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    class Embedder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            first = self.model(input_ids, attention_mask, token_type_ids).last_hidden_state[:, 0]
            return torch.nn.functional.normalize(first, dim=1)

    class Judge(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids, attention_mask, token_type_ids).logits

    def export(module, tokenizer, name):
        """8-bit ONNX, so serving needs no PyTorch."""
        from onnxruntime.quantization import QuantType, quantize_dynamic

        example = tokenizer(
            ["one claim", "a second, longer claim"], padding=True, return_tensors="pt"
        )
        names = ["input_ids", "attention_mask", "token_type_ids"]
        axes, full = {0: "batch", 1: "tokens"}, Path("data") / f"{name}.onnx"
        torch.onnx.export(
            module.eval(),
            tuple(example[n] for n in names),
            str(full),
            dynamo=False,
            input_names=names,
            output_names=["out"],
            opset_version=17,
            dynamic_axes={n: axes for n in names} | {"out": {0: "batch"}},
        )
        quantize_dynamic(
            str(full), str(MODELS / f"{name}.onnx"), weight_type=QuantType.QInt8, per_channel=True
        )
        full.unlink()
        tokenizer.backend_tokenizer.save(str(MODELS / f"{name}.tokenizer.json"))

    eager = {"attn_implementation": "eager"}
    base = AutoModel.from_pretrained(args.embedder, add_pooling_layer=False, **eager)
    export(Embedder(base), AutoTokenizer.from_pretrained(args.embedder), "embedder")

    claims, splits = load_checkthat()
    claims = [{"claim": clean(c["vclaim"])} for c in claims]
    search = build(claims, vectors_of([c["claim"] for c in claims]), None)
    rng = random.Random(0)  # noqa: S311
    torch.manual_seed(0)
    pairs = []
    for tweet, right in splits["train"]:
        wrong = [int(i) for i in search.candidates(tweet, 21) if int(i) not in right]
        wrong = wrong[:3] + rng.sample(wrong[3:], 3)  # the hardest three and three others
        pairs += [(tweet, claims[i]["claim"], 1.0) for i in right for _ in range(2)]
        pairs += [(tweet, claims[i]["claim"], 0.0) for i in wrong]

    tokenizer = AutoTokenizer.from_pretrained(args.judge)
    model = AutoModelForSequenceClassification.from_pretrained(args.judge)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, fused=True)
    size, steps = 32, args.epochs * -(-len(pairs) // 32)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / 40, max(0.0, 1 - s / steps))
    )
    model.train()
    for epoch in range(args.epochs):
        rng.shuffle(pairs)
        chunks = [pairs[i : i + 20 * size] for i in range(0, len(pairs), 20 * size)]
        chunks = [sorted(c, key=lambda p: len(p[0]) + len(p[1])) for c in chunks]
        batches = [c[i : i + size] for c in chunks for i in range(0, len(c), size)]
        rng.shuffle(batches)
        for batch in batches:
            tweets, candidates, same = zip(*batch, strict=True)
            inputs = tokenizer(
                list(tweets),
                list(candidates),
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(**inputs).logits[:, 0].float()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(same))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        print(f"epoch {epoch + 1}: last loss {loss.item():.3f}", flush=True)
    model.set_attn_implementation("eager")
    export(Judge(model), tokenizer, "judge")


def average_precision(order, right, depth=5):
    hits = total = 0
    for place, i in enumerate(order[:depth], 1):
        if i in right:
            hits += 1
            total += hits / place
    return total / min(len(right), depth)


def summary(orders, right):
    return {
        "map_at_5": round(
            float(np.mean([average_precision(o, r) for o, r in zip(orders, right, strict=True)])), 4
        ),
        "first_is_right": round(
            float(np.mean([o[0] in r for o, r in zip(orders, right, strict=True)])), 4
        ),
        "in_top_20": round(
            float(np.mean([bool(set(o) & r) for o, r in zip(orders, right, strict=True)])), 4
        ),
    }


def test(_):
    """Settings come from the dev tweets. The official test tweets are only scored here, once."""
    claims, splits = load_checkthat()
    short = [{"claim": clean(c["vclaim"])} for c in claims]
    search = build(short, vectors_of([c["claim"] for c in short]), None)
    judge = judge_on_onnx(MODELS)
    report, scored = {"claims": len(claims)}, {}
    for split in ("dev", "devtest", "test"):
        tweets, right = zip(*splits[split], strict=True)
        orders = {"words (BM25)": [], "words + meaning": [], "words + meaning + judge": []}
        scored[split] = []
        for tweet, r in splits[split]:
            orders["words (BM25)"].append(np.argsort(-search.by_words(tweet))[:20].tolist())
            found = search.candidates(tweet, CANDIDATES + 5).tolist()
            orders["words + meaning"].append(found[:20])
            raw = judge([(tweet, short[i]["claim"]) for i in found])
            best = np.argsort(-raw[:20])
            orders["words + meaning + judge"].append([found[i] for i in best])
            wrong = [s for s, i in zip(raw, found, strict=True) if i not in r][:20]
            # The same tweet twice: with its fact check in the archive, and with it taken out.
            scored[split].append((raw[best[0]], found[best[0]] in r, max(wrong)))
        report[split] = {"tweets": len(tweets)} | {k: summary(o, right) for k, o in orders.items()}

    tuning = scored["dev"] + scored["devtest"]
    x = np.array([[s] for s, _, _ in tuning] + [[w] for _, _, w in tuning])
    y = [bool(ok) for _, ok, _ in tuning] + [False] * len(tuning)
    fit = LogisticRegression().fit(x, y)
    slope, intercept = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    cut = float(np.quantile([w for _, _, w in tuning], 1 - FALSE_MATCHES))
    threshold = 1 / (1 + np.exp(-(slope * cut + intercept)))
    for split, results in scored.items():
        top, ok, without = map(np.array, zip(*results, strict=True))
        report[split]["at_the_threshold"] = {
            "right_fact_check_shown_first": round(float(np.mean((top >= cut) & ok)), 4),
            "wrong_fact_check_shown_first": round(float(np.mean((top >= cut) & ~ok)), 4),
            "nothing_shown": round(float(np.mean(top < cut)), 4),
            "something_shown_when_there_is_no_fact_check": round(float(np.mean(without >= cut)), 4),
        }
    report["settings"] = {"threshold": threshold, "slope": slope, "intercept": intercept}
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def make_archive(args):
    if not args.feed.exists():
        args.feed.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(archive.FEED, args.feed)  # noqa: S310
    kept, dropped = archive.read_feed(json.loads(args.feed.read_text()), archive.load_publishers())
    with gzip.GzipFile(MODELS / "archive.jsonl.gz", "wb", mtime=0) as file:
        for item in kept:
            file.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
    np.save(MODELS / "vectors.npy", vectors_of([k["claim"] for k in kept]))
    settings = json.loads(REPORT.read_text())["settings"]
    parts = {n: (f"{n}.onnx", f"{n}.tokenizer.json") for n in ("embedder", "judge")}
    sha = {
        n: {f: hashlib.sha256((MODELS / f).read_bytes()).hexdigest() for f in files}
        for n, files in parts.items()
    }
    dates = [k["date"] for k in kept if k["date"]]
    meta = {
        "meaning_weight": MEANING_WEIGHT,
        "candidates": CANDIDATES,
        "query_prefix": QUERY,
        **settings,
        "fact_checks": len(kept),
        "newest": max(dates),
        "left_out": dict(dropped),
        "sha256": sha,
    }
    (MODELS / "search.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["train", "test", "archive"])
    ap.add_argument("--embedder", type=Path)
    ap.add_argument("--judge", type=Path)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--feed", type=Path, default=Path("data/claimreview.json"))
    args = ap.parse_args()
    {"train": train, "test": test, "archive": make_archive}[args.step](args)
