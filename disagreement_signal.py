"""Test a new standalone signal: cross-signal disagreement.

Instead of asking "what is the best weighted combination of the three
expert opinions" (static fusion / ASG), this asks whether the *disagreement
itself* among the three experts (embedding, NLI, lexical) -- measured as
the entropy/variance of their individual hallucination-probability
estimates -- is informative on its own, and whether adding it as a fourth
feature to static fusion improves detection. This is conceptually distinct
from fusion: it is a new derived feature, not a new way of combining
existing predictions.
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

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

EMBED_FEATS = ["embed_cos_sim"]
NLI_FEATS = ["nli_contradiction", "nli_entailment", "nli_neutral"]
LEXICAL_FEATS = [
    "unigram_overlap", "bigram_overlap", "novel_unigram_ratio",
    "entity_overlap", "n_claim_entities", "numeric_consistency",
    "has_numeric_claim", "len_ratio",
]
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


def add_disagreement_feature(df, train_idx):
    """Fit the three per-group experts on train_idx, then compute each
    expert's P(hallucination) for every row, and derive:
      - disagreement_std: std. dev. across the three expert probabilities
      - disagreement_entropy: entropy of the normalized 3-way probability
        vector (treating the three expert probabilities as a distribution)
    Returns a copy of df with these two new columns, plus the fitted
    experts (so the same experts can be reused, e.g. for held-out rows).
    """
    df = df.copy()
    expert_probs = np.zeros((len(df), 3))
    groups = [EMBED_FEATS, NLI_FEATS, LEXICAL_FEATS]

    experts = []
    for gi, feats in enumerate(groups):
        scaler = StandardScaler().fit(df.loc[train_idx, feats])
        clf = LogisticRegression(max_iter=1000).fit(
            scaler.transform(df.loc[train_idx, feats]), df.loc[train_idx, "label"]
        )
        experts.append((scaler, clf))
        expert_probs[:, gi] = clf.predict_proba(scaler.transform(df[feats]))[:, 1]

    df["disagreement_std"] = np.std(expert_probs, axis=1)
    p = expert_probs + 1e-9
    p = p / p.sum(axis=1, keepdims=True)
    df["disagreement_entropy"] = -np.sum(p * np.log(p), axis=1)
    return df, experts


def main():
    df = load_df()
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

    full_df, _ = add_disagreement_feature(df, train_df.index)
    train_full = full_df.loc[train_df.index]
    test_full = full_df.loc[test_df.index]

    results = {}

    # Baseline: static fusion (GBDT) without disagreement features
    scaler = StandardScaler().fit(train_full[ALL_FEATS])
    Xtr, Xte = scaler.transform(train_full[ALL_FEATS]), scaler.transform(test_full[ALL_FEATS])
    gb = GradientBoostingClassifier(random_state=42).fit(Xtr, train_full["label"])
    prob, pred = gb.predict_proba(Xte)[:, 1], gb.predict(Xte)
    results["static_fusion_gbdt_baseline"] = eval_metrics(test_full["label"], prob, pred)

    # With disagreement features added
    feats_plus = ALL_FEATS + ["disagreement_std", "disagreement_entropy"]
    scaler2 = StandardScaler().fit(train_full[feats_plus])
    Xtr2, Xte2 = scaler2.transform(train_full[feats_plus]), scaler2.transform(test_full[feats_plus])
    gb2 = GradientBoostingClassifier(random_state=42).fit(Xtr2, train_full["label"])
    prob2, pred2 = gb2.predict_proba(Xte2)[:, 1], gb2.predict(Xte2)
    results["static_fusion_gbdt_plus_disagreement"] = eval_metrics(test_full["label"], prob2, pred2)

    # Disagreement alone (no other features) -- is disagreement itself informative?
    feats_disagree_only = ["disagreement_std", "disagreement_entropy"]
    scaler3 = StandardScaler().fit(train_full[feats_disagree_only])
    Xtr3, Xte3 = scaler3.transform(train_full[feats_disagree_only]), scaler3.transform(test_full[feats_disagree_only])
    lr3 = LogisticRegression(max_iter=1000).fit(Xtr3, train_full["label"])
    prob3, pred3 = lr3.predict_proba(Xte3)[:, 1], lr3.predict(Xte3)
    results["disagreement_only"] = eval_metrics(test_full["label"], prob3, pred3)

    # Feature importance check: where does disagreement rank?
    importances = dict(zip(feats_plus, gb2.feature_importances_))
    importances_sorted = dict(sorted(importances.items(), key=lambda x: -x[1]))

    print(json.dumps(results, indent=2))
    print("\nFeature importances (GBDT + disagreement):")
    for k, v in importances_sorted.items():
        print(f"  {k:25s} {v:.4f}")

    out_path = os.path.join(RESULTS_DIR, "disagreement_signal.json")
    with open(out_path, "w") as f:
        json.dump({"metrics": results, "feature_importance": importances_sorted}, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
