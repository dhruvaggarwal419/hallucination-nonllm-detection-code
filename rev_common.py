"""Shared helpers for the revision experiments (leakage-controlled splits,
cluster bootstrap, calibration metrics)."""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, brier_score_loss

warnings.filterwarnings("ignore")
ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "results_rev")
os.makedirs(OUT, exist_ok=True)

EMBED = ["embed_cos_sim"]
NLI = ["nli_contradiction", "nli_entailment", "nli_neutral"]
LEX = ["unigram_overlap", "bigram_overlap", "novel_unigram_ratio", "entity_overlap",
       "n_claim_entities", "numeric_consistency", "has_numeric_claim", "len_ratio"]
ALL = EMBED + NLI + LEX
SOURCES = ["halueval_dialogue", "halueval_qa", "halueval_summarization", "truthfulqa"]


def load():
    feats = pd.DataFrame([json.loads(l) for l in open(os.path.join(DATA, "features.jsonl"))])
    uni = pd.DataFrame([json.loads(l) for l in open(os.path.join(DATA, "unified_dataset.jsonl"))])
    assert (feats["id"].values == uni["id"].values).all()
    df = feats.copy()
    df["context"] = uni["context"].values
    df["grp"] = df["source"] + "||" + df["context"]
    tqa = [json.loads(l) for l in open(os.path.join(DATA, "truthfulqa_generation.jsonl"))]
    cat = {r["question"]: r["category"] for r in tqa}
    df["category"] = [cat.get(c) if s == "truthfulqa" else None
                      for c, s in zip(df["context"], df["source"])]
    return df.reset_index(drop=True)


def group_split(df, test_frac, seed):
    """Split by group id so that all rows of one question/context stay together."""
    rng = np.random.RandomState(seed)
    groups = df["grp"].unique()
    rng.shuffle(groups)
    n_test = int(round(len(groups) * test_frac))
    test_g = set(groups[:n_test])
    m = df["grp"].isin(test_g).values
    return df[~m], df[m]


def auroc(y, p):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, p)


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pred = (p >= 0.5).astype(int)
    return {"auroc": auroc(y, p), "f1": f1_score(y, pred, zero_division=0),
            "acc": accuracy_score(y, pred),
            "brier": brier_score_loss(y, np.clip(p, 0, 1)), "ece": ece(y, p)}


def cluster_boot_auc(y, p, groups, n=1000, seed=0):
    """95% CI of AUROC, resampling whole groups (questions/contexts)."""
    y = np.asarray(y); p = np.asarray(p); groups = np.asarray(groups)
    rng = np.random.RandomState(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    members = [np.where(inv == i)[0] for i in range(len(ug))]
    vals = []
    for _ in range(n):
        pick = rng.randint(0, len(ug), len(ug))
        idx = np.concatenate([members[i] for i in pick])
        a = auroc(y[idx], p[idx])
        if not np.isnan(a):
            vals.append(a)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.RandomState(seed)
    m = [x[rng.randint(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def save(name, obj):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1, default=conv)
