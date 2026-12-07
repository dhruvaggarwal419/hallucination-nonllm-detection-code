"""Two additional analyses motivated by the cross-task collapse finding:

(1) Multi-stage cascade detector: a cheap lexical-only first stage handles
    "easy" (confidently classified) examples directly; only examples in an
    uncertain probability band are escalated to the full static-fusion
    detector. Tests whether staged verification -- escalate only when
    needed -- matches full-detector accuracy while only fully analyzing a
    fraction of examples, both in-distribution and cross-task.

(2) Formal task-shift diagnosis: for each feature, compute the
    distributional divergence (standardized mean difference) between each
    pair of task sources, to explain *which* signals actually shift across
    tasks and thereby ground the cross-task collapse in a measurable cause
    rather than just observing its symptom (accuracy/AUROC drop).
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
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


def cascade_experiment(df, band=(0.35, 0.65)):
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

    # Stage 1: cheap lexical-only classifier
    lex_scaler = StandardScaler().fit(train_df[LEXICAL_FEATS])
    lex_clf = LogisticRegression(max_iter=1000).fit(
        lex_scaler.transform(train_df[LEXICAL_FEATS]), train_df["label"]
    )
    stage1_prob = lex_clf.predict_proba(lex_scaler.transform(test_df[LEXICAL_FEATS]))[:, 1]

    # Stage 2: full static fusion GBDT (only computed for reference on all rows here;
    # in a real deployment this would only run on escalated rows)
    full_scaler = StandardScaler().fit(train_df[ALL_FEATS])
    full_clf = GradientBoostingClassifier(random_state=42).fit(
        full_scaler.transform(train_df[ALL_FEATS]), train_df["label"]
    )
    stage2_prob = full_clf.predict_proba(full_scaler.transform(test_df[ALL_FEATS]))[:, 1]

    escalate = (stage1_prob >= band[0]) & (stage1_prob <= band[1])
    cascade_prob = np.where(escalate, stage2_prob, stage1_prob)
    cascade_pred = (cascade_prob >= 0.5).astype(int)

    results = {
        "stage1_lexical_only": eval_metrics(test_df["label"], stage1_prob, (stage1_prob >= 0.5).astype(int)),
        "stage2_full_fusion": eval_metrics(test_df["label"], stage2_prob, (stage2_prob >= 0.5).astype(int)),
        "cascade": eval_metrics(test_df["label"], cascade_prob, cascade_pred),
        "escalation_rate": round(float(escalate.mean()), 4),
    }
    return results


def task_shift_diagnosis(df):
    """Standardized mean difference (Cohen's d) per feature, per source pair."""
    sources = sorted(df["source"].unique())
    diagnosis = {}
    for feat in ALL_FEATS:
        overall_std = df[feat].std() + 1e-9
        pair_shifts = {}
        for i, s1 in enumerate(sources):
            for s2 in sources[i + 1:]:
                m1, m2 = df[df["source"] == s1][feat].mean(), df[df["source"] == s2][feat].mean()
                d = abs(m1 - m2) / overall_std
                pair_shifts[f"{s1}_vs_{s2}"] = round(float(d), 3)
        diagnosis[feat] = pair_shifts

    # Rank features by mean shift magnitude across all source pairs
    mean_shift = {
        feat: round(float(np.mean(list(pairs.values()))), 3)
        for feat, pairs in diagnosis.items()
    }
    ranked = dict(sorted(mean_shift.items(), key=lambda x: -x[1]))
    return diagnosis, ranked


def main():
    df = load_df()

    print("=== Multi-stage cascade experiment (in-distribution) ===")
    cascade_results = cascade_experiment(df)
    print(json.dumps(cascade_results, indent=2))

    print("\n=== Task-shift diagnosis (standardized mean difference per feature) ===")
    diagnosis, ranked = task_shift_diagnosis(df)
    for feat, shift in ranked.items():
        print(f"  {feat:25s} mean |d| = {shift:.3f}")

    out = {"cascade": cascade_results, "shift_diagnosis_ranked": ranked, "shift_diagnosis_full": diagnosis}
    out_path = os.path.join(RESULTS_DIR, "cascade_and_shift.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
