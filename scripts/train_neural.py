"""Train, test and export the language model that is averaged with the word-count model.

  python scripts/train_neural.py test  --base DIR    5 folds of unseen publishers (35 minutes on
                                                     4 CPU cores), writes reports/neural.json
  python scripts/train_neural.py final --base DIR    train the served model, export it to models/

DIR holds distilroberta-base: config.json, vocab.json, merges.txt and pytorch_model.bin.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from fakenews.combined import ONNX_FILE, NeuralScorer, log_odds, sigmoid
from fakenews.data import load_fakenewsnet
from fakenews.evaluate import cluster_bootstrap_auc, score, selective
from fakenews.model import HeadlineModel
from fakenews.names import find_names, hide_names, name_pool, swap_names

SCORES = Path("data/neural_scores.npz")
REPORT = Path("reports/neural.json")
PLAIN = {"politics_weight": 1.0, "name_swap": 0.0}


def known_publishers():
    df = load_fakenewsnet(Path("data/fakenewsnet"))
    return df[df["publisher"] != ""].reset_index(drop=True)


def cross_validate(df, base, arm):
    """Scores for every headline and for the same headline with its names swapped."""
    from fakenews.neural import scores, train_and_calibrate

    rng, pool = np.random.default_rng(7), name_pool(df["title"])
    swapped = np.array([swap_names(t, pool, rng) for t in df["title"]], dtype=object)
    if arm == "words_no_names":
        df = df.assign(title=df["title"].map(hide_names))
        swapped = np.array([hide_names(t) for t in swapped], dtype=object)
    p, p_swapped = np.zeros(len(df)), np.zeros(len(df))
    for fold, (tr, te) in enumerate(GroupKFold(5).split(df, df["label"], df["publisher"])):
        train, titles = df.iloc[tr], df["title"].iloc[te]
        if arm.startswith("words"):
            model = HeadlineModel.train(train["title"], train["label"], train["publisher"])
            p[te], p_swapped[te] = model.predict_proba(titles), model.predict_proba(swapped[te])
        else:
            options = PLAIN if arm == "plain" else {}
            tokenizer, model, (a, b) = train_and_calibrate(base, train, **options)
            p[te] = sigmoid(a * scores(model, tokenizer, titles) + b)
            p_swapped[te] = sigmoid(a * scores(model, tokenizer, swapped[te]) + b)
        print(f"{arm}: fold {fold} done", flush=True)
    return p, p_swapped


def combine(df, words, neural):
    """Average the log-odds. The calibration for each headline is fitted on other publishers."""
    (w, w_swapped), (n, n_swapped) = words, neural
    x, x_swapped = (log_odds(w) + log_odds(n)) / 2, (log_odds(w_swapped) + log_odds(n_swapped)) / 2
    p, p_swapped = np.zeros(len(df)), np.zeros(len(df))
    folds = GroupKFold(5, shuffle=True, random_state=1)
    for tr, te in folds.split(x, df["label"], df["publisher"]):
        fit = LogisticRegression().fit(x[tr, None], df["label"].iloc[tr])
        p[te] = fit.predict_proba(x[te, None])[:, 1]
        p_swapped[te] = fit.predict_proba(x_swapped[te, None])[:, 1]
    final = LogisticRegression().fit(x[:, None], df["label"])
    line = {"slope": float(final.coef_[0, 0]), "intercept": float(final.intercept_[0])}
    return (p, p_swapped), line


def describe(df, p, p_swapped):
    named = np.array([bool(find_names(t)) for t in df["title"]])
    out = {}
    for name in ("all", "gossipcop", "politifact"):
        rows = np.ones(len(df), bool) if name == "all" else (df["source"] == name).to_numpy()
        out[name] = score(df["label"][rows], p[rows])
        out[name]["abstention"] = selective(df["label"][rows], p[rows])
    out["all"]["roc_auc_95ci"] = cluster_bootstrap_auc(df["label"], p, df["publisher"])
    out["name_swap"] = {
        "headlines_with_names": int(named.sum()),
        "answers_changed": round(float(((p > 0.5) != (p_swapped > 0.5))[named].mean()), 4),
        "mean_change": round(float(np.abs(p - p_swapped)[named].mean()), 4),
        "roc_auc_before": round(float(roc_auc_score(df["label"][named], p[named])), 4),
        "roc_auc_after": round(float(roc_auc_score(df["label"][named], p_swapped[named])), 4),
    }
    return out


def test(base, ablation):
    df = known_publishers()
    saved = dict(np.load(SCORES)) if SCORES.exists() else {}
    for arm in ("words", "words_no_names", "neural") + ("plain",) * ablation:
        if arm not in saved:
            saved[arm] = np.stack(cross_validate(df, base, arm))
            np.savez(SCORES, **saved)
    both, line = combine(df, saved["words"], saved["neural"])
    no_names, _ = combine(df, saved["words_no_names"], saved["neural"])
    report = {
        "word_counts": describe(df, *saved["words"]),
        "language_model": describe(df, *saved["neural"]),
        "combined": describe(df, *both),
        "combined_with_names_hidden_from_word_counts": describe(df, *no_names),
        "combined_calibration": line,
    }
    if "plain" in saved:
        report["language_model_without_the_two_changes"] = describe(df, *saved["plain"])
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {REPORT}")


def final(base, out):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from sklearn.model_selection import GroupShuffleSplit

    from fakenews.neural import scores, train_and_calibrate

    df = load_fakenewsnet(Path("data/fakenewsnet"))
    tokenizer, model, (slope, intercept) = train_and_calibrate(base, df)
    model.eval()
    model.set_attn_implementation("eager")

    class LogitsOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    full = SCORES.parent / "headline.onnx"
    example = tokenizer(
        ["one headline", "a longer second headline"], padding=True, return_tensors="pt"
    )
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        LogitsOnly(),
        (example["input_ids"], example["attention_mask"]),
        str(full),
        dynamo=False,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
    )
    quantize_dynamic(str(full), str(out / ONNX_FILE), weight_type=QuantType.QInt8, per_channel=True)
    full.unlink()
    tokenizer.backend_tokenizer.save(str(out / "tokenizer.json"))
    files = (ONNX_FILE, "tokenizer.json")
    meta = {
        "base_model": "distilroberta-base",
        "slope": slope,
        "intercept": intercept,
        "combined": json.loads(REPORT.read_text())["combined_calibration"],
        "sha256": {f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
    }
    (out / "neural.json").write_text(json.dumps(meta, indent=2) + "\n")

    # The 8-bit file must rank the held-out publishers as well as the full model does.
    split = GroupShuffleSplit(1, test_size=0.1, random_state=42)
    _, held = next(split.split(df, df["label"], df["publisher"]))
    held = df.iloc[held]
    eight_bit = NeuralScorer(out)
    titles = held["title"]
    small = np.concatenate([eight_bit(titles[i : i + 64]) for i in range(0, len(held), 64)])
    large = slope * scores(model, tokenizer, titles) + intercept
    check = {
        "headlines": len(held),
        "roc_auc_full": round(float(roc_auc_score(held["label"], large)), 4),
        "roc_auc_8bit": round(float(roc_auc_score(held["label"], small)), 4),
        "same_side_of_half": round(float(((small > 0) == (large > 0)).mean()), 4),
    }
    print(json.dumps(check, indent=2))
    report = json.loads(REPORT.read_text())
    REPORT.write_text(json.dumps(report | {"eight_bit_check": check}, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["test", "final"])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--ablation", action="store_true", help="also test without the two changes")
    args = ap.parse_args()
    if args.step == "test":
        test(args.base, args.ablation)
    else:
        final(args.base, args.out)
