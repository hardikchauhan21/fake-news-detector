"""Evaluation protocols, from the misleading one to the honest one.

1. Reproduce the original setup: random split of ISOT articles.
2. Audit it: how far does a one-word rule get? What is left after cleaning?
3. Transfer: does the ISOT model work on headlines from other fact-checkers?
4. Publisher-held-out: test only on outlets the model never saw in training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

from .data import drop_duplicates, strip_source_markers
from .model import SEED, HeadlineModel, make_classifier, make_vectorizer


def calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error for the probability of 'fake'."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(
        sum(
            abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean() for b in np.unique(idx)
        )
    )


def score(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y)),
        "fake_share": round(float(y.mean()), 4),
        "majority_baseline": round(float(max(y.mean(), 1 - y.mean())), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
        "f1_fake": round(float(f1_score(y, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "calibration_error": round(calibration_error(y, p), 4),
    }


def cluster_bootstrap_auc(y, p, groups, n: int = 1000) -> list[float]:
    """95% interval for ROC-AUC, resampling whole publishers rather than headlines."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    rng = np.random.default_rng(SEED)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(n):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if 0 < y[idx].mean() < 1:
            values.append(roc_auc_score(y[idx], p[idx]))
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


def _isot_articles(df: pd.DataFrame) -> dict:
    """Random 80/20 split on full ISOT articles, as in the original notebook."""
    content = df["title"] + " " + df["text"]
    x_train, x_test, y_train, y_test = train_test_split(
        content, df["label"], test_size=0.2, random_state=SEED, stratify=df["label"]
    )
    vec, clf = make_vectorizer(20_000), make_classifier()
    clf.fit(vec.fit_transform(x_train), y_train)
    return score(y_test, clf.predict_proba(vec.transform(x_test))[:, 1])


def audit_isot(isot: pd.DataFrame) -> dict:
    says_reuters = isot["text"].str.contains(r"\(Reuters\)")
    one_word_rule = (~says_reuters).astype(int)
    clean = drop_duplicates(isot[isot["text"] != ""], "text")
    clean = clean.assign(
        title=clean["title"].map(strip_source_markers), text=clean["text"].map(strip_source_markers)
    )
    return {
        "articles": int(len(isot)),
        "after_deduplication": int(len(clean)),
        "contains_(Reuters)": {
            "real": round(float(says_reuters[isot["label"] == 0].mean()), 4),
            "fake": round(float(says_reuters[isot["label"] == 1].mean()), 4),
        },
        "one_word_rule_accuracy": round(float(accuracy_score(isot["label"], one_word_rule)), 4),
        "original_random_split": _isot_articles(isot),
        "deduplicated_and_cleaned_random_split": _isot_articles(clean),
    }


def _publisher_rule(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Baseline that ignores the headline and uses the outlet's past share of fakes."""
    prior = train["label"].mean()
    rates = train[train["publisher"] != ""].groupby("publisher")["label"].agg(["sum", "count"])
    smoothed = (rates["sum"] + prior) / (rates["count"] + 1)
    return test["publisher"].map(smoothed).fillna(prior).to_numpy()


def out_of_fold(df: pd.DataFrame, held_out: str, extra: pd.DataFrame | None = None) -> np.ndarray:
    """Out-of-fold calibrated probabilities. held_out is 'headline' or 'publisher'.

    `extra` rows are added to every training fold and never tested on.
    """
    if held_out == "publisher":
        folds = GroupKFold(5).split(df, df["label"], df["publisher"])
    else:
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, df["label"])
    extra_pair = None if extra is None else (extra["title"], extra["label"])

    def run(train_idx, test_idx):
        train = df.iloc[train_idx]
        groups = train["publisher"] if held_out == "publisher" else None
        model = HeadlineModel.train(train["title"], train["label"], groups, extra=extra_pair)
        return test_idx, model.predict_proba(df["title"].iloc[test_idx])

    p = np.zeros(len(df))
    for test_idx, fold_p in Parallel(n_jobs=-1)(delayed(run)(tr, te) for tr, te in folds):
        p[test_idx] = fold_p
    return p


def _per_source(df: pd.DataFrame, p: np.ndarray) -> dict:
    out = {"all": score(df["label"], p)}
    for source in sorted(df["source"].unique()):
        mask = (df["source"] == source).to_numpy()
        out[source] = score(df["label"][mask], p[mask])
    return out


def selective(y, p, thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """Accuracy on answered headlines, and how many get answered, per threshold."""
    y, p = np.asarray(y), np.asarray(p)
    confidence, correct = np.maximum(p, 1 - p), (p >= 0.5) == y
    rows = []
    for t in thresholds:
        answered = confidence >= t
        flagged = answered & (p >= 0.5)
        precision = round(float(y[flagged].mean()), 4) if flagged.any() else None
        rows.append(
            {
                "threshold": t,
                "answered": round(float(answered.mean()), 4),
                "accuracy_when_answered": round(float(correct[answered].mean()), 4),
                "precision_likely_fake": precision,
                "recall_likely_fake": round(float(flagged[y == 1].mean()), 4),
            }
        )
    return rows


def run_all(isot: pd.DataFrame, fnn: pd.DataFrame) -> dict:
    report: dict = {"isot_audit": audit_isot(isot)}

    headlines = isot.assign(title=isot["title"].map(strip_source_markers))
    headlines = drop_duplicates(headlines, "title")

    isot_model = HeadlineModel.train(headlines["title"], headlines["label"])
    isot_oof = out_of_fold(headlines, "headline")
    report["isot_headline_model"] = {
        "on_isot_random_folds": score(headlines["label"], isot_oof),
        "transfer": _per_source(fnn, isot_model.predict_proba(fnn["title"])),
    }

    transfer = {}
    for train_on, test_on in (("gossipcop", "politifact"), ("politifact", "gossipcop")):
        train, test = fnn[fnn["source"] == train_on], fnn[fnn["source"] == test_on]
        model = HeadlineModel.train(train["title"], train["label"])
        transfer[f"{train_on}_to_{test_on}"] = score(
            test["label"], model.predict_proba(test["title"])
        )
    report["fakenewsnet_transfer"] = transfer

    known = fnn[fnn["publisher"] != ""].reset_index(drop=True)
    report["fakenewsnet_publishers"] = int(known["publisher"].nunique())
    rule = np.zeros(len(known))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(known, known["label"]):
        rule[te] = _publisher_rule(known.iloc[tr], known.iloc[te])
    report["publisher_only_baseline_random_folds"] = _per_source(known, rule)
    report["random_folds"] = _per_source(known, out_of_fold(known, "headline"))

    held_out = out_of_fold(known, "publisher")
    report["publisher_held_out"] = _per_source(known, held_out)
    report["publisher_held_out"]["all"]["roc_auc_95ci"] = cluster_bootstrap_auc(
        known["label"], held_out, known["publisher"]
    )
    report["publisher_held_out_with_isot_added"] = _per_source(
        known, out_of_fold(known, "publisher", headlines)
    )
    report["abstention_publisher_held_out"] = selective(known["label"], held_out)
    return report
