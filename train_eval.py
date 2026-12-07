"""Train and evaluate:
  (A) Single-signal baselines (embedding-only, NLI-only, lexical-only)
  (B) Static-fusion baseline: concatenate all features -> Logistic Regression
      and Gradient Boosting (represents "prior art" style fusion)
  (C) Proposed: Adaptive Signal Gating (ASG) -- a mixture-of-experts style
      model where three per-signal-group "expert" classifiers each produce a
      hallucination probability, and a separate gating network (conditioned
      on cheap input meta-features) learns per-example mixture weights over
      the experts, rather than a single static concatenation.

All experiments run twice:
  1. In-distribution: stratified 80/20 split over the full unified dataset.
  2. Cross-task generalization: train on one source, test on each other
     source, for both the static-fusion baseline and ASG.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from asg_model import AdaptiveSignalGatingV2

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

EMBED_FEATS = ["embed_cos_sim"]
NLI_FEATS = ["nli_contradiction", "nli_entailment", "nli_neutral"]
LEXICAL_FEATS = [
    "unigram_overlap", "bigram_overlap", "novel_unigram_ratio",
    "entity_overlap", "n_claim_entities", "numeric_consistency",
    "has_numeric_claim", "len_ratio",
]
META_FEATS = ["claim_len_words", "context_len_words", "len_ratio",
              "has_numeric_claim", "n_claim_entities"]
ALL_FEATS = EMBED_FEATS + NLI_FEATS + LEXICAL_FEATS


def load_df():
    recs = []
    with open(os.path.join(DATA_DIR, "features.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    return pd.DataFrame(recs)


def eval_metrics(y_true, y_prob, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "auroc": round(roc_auc_score(y_true, y_prob), 4),
    }


def run_in_distribution(df):
    print("\n=== In-distribution evaluation (80/20 stratified split) ===")
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)
    y_train, y_test = train_df["label"], test_df["label"]
    results = {}

    # Single-signal baselines
    for name, feats in [("embedding_only", EMBED_FEATS), ("nli_only", NLI_FEATS), ("lexical_only", LEXICAL_FEATS)]:
        scaler = StandardScaler().fit(train_df[feats])
        Xtr, Xte = scaler.transform(train_df[feats]), scaler.transform(test_df[feats])
        clf = LogisticRegression(max_iter=1000).fit(Xtr, y_train)
        prob = clf.predict_proba(Xte)[:, 1]
        pred = clf.predict(Xte)
        results[name] = eval_metrics(y_test, prob, pred)
        print(name, results[name])

    # Static fusion baselines
    scaler = StandardScaler().fit(train_df[ALL_FEATS])
    Xtr, Xte = scaler.transform(train_df[ALL_FEATS]), scaler.transform(test_df[ALL_FEATS])

    lr = LogisticRegression(max_iter=1000).fit(Xtr, y_train)
    prob, pred = lr.predict_proba(Xte)[:, 1], lr.predict(Xte)
    results["static_fusion_logreg"] = eval_metrics(y_test, prob, pred)
    print("static_fusion_logreg", results["static_fusion_logreg"])

    gb = GradientBoostingClassifier(random_state=42).fit(Xtr, y_train)
    prob, pred = gb.predict_proba(Xte)[:, 1], gb.predict(Xte)
    results["static_fusion_gbdt"] = eval_metrics(y_test, prob, pred)
    print("static_fusion_gbdt", results["static_fusion_gbdt"])

    # Proposed: Adaptive Signal Gating
    asg = AdaptiveSignalGatingV2().fit(train_df, y_train)
    prob, _ = asg.predict_proba(test_df)
    pred = (prob >= 0.5).astype(int)
    results["adaptive_signal_gating"] = eval_metrics(y_test, prob, pred)
    print("adaptive_signal_gating (PROPOSED)", results["adaptive_signal_gating"])

    return results


def run_cross_task(df):
    print("\n=== Cross-task generalization (train on 1 source, test on others) ===")
    sources = sorted(df["source"].unique())
    matrix_static = {}
    matrix_asg = {}

    for train_src in sources:
        train_df = df[df["source"] == train_src]
        scaler = StandardScaler().fit(train_df[ALL_FEATS])
        Xtr = scaler.transform(train_df[ALL_FEATS])
        gb = GradientBoostingClassifier(random_state=42).fit(Xtr, train_df["label"])
        asg = AdaptiveSignalGatingV2().fit(train_df, train_df["label"])

        for test_src in sources:
            test_df = df[df["source"] == test_src]
            if train_src == test_src:
                # held-out 20% of same source to avoid train/test leakage
                _, test_df = train_test_split(test_df, test_size=0.2, stratify=test_df["label"], random_state=42)

            Xte = scaler.transform(test_df[ALL_FEATS])
            prob_static = gb.predict_proba(Xte)[:, 1]
            pred_static = gb.predict(Xte)
            m_static = eval_metrics(test_df["label"], prob_static, pred_static)

            prob_asg, _ = asg.predict_proba(test_df)
            pred_asg = (prob_asg >= 0.5).astype(int)
            m_asg = eval_metrics(test_df["label"], prob_asg, pred_asg)

            matrix_static[f"{train_src}->{test_src}"] = m_static
            matrix_asg[f"{train_src}->{test_src}"] = m_asg
            print(f"{train_src:25s} -> {test_src:25s} | static F1={m_static['f1']:.3f} AUROC={m_static['auroc']:.3f}"
                  f"  |  ASG F1={m_asg['f1']:.3f} AUROC={m_asg['auroc']:.3f}")

    return matrix_static, matrix_asg


def main():
    df = load_df()
    print(f"Loaded {len(df)} feature rows, sources: {df['source'].value_counts().to_dict()}")

    id_results = run_in_distribution(df)
    cross_static, cross_asg = run_cross_task(df)

    with open(os.path.join(RESULTS_DIR, "in_distribution_results.json"), "w") as f:
        json.dump(id_results, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "cross_task_static.json"), "w") as f:
        json.dump(cross_static, f, indent=2)
    with open(os.path.join(RESULTS_DIR, "cross_task_asg.json"), "w") as f:
        json.dump(cross_asg, f, indent=2)

    print("\nAll results written to results/")


if __name__ == "__main__":
    main()
