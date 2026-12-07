"""New research question: do lightweight non-LLM hallucination detectors
have systematically different reliability across knowledge domains, rather
than one uniform accuracy figure?

Uses TruthfulQA's 38 topic categories (already present in the raw data but
not previously used) joined back onto the extracted features, and reports
per-category AUROC/F1 for the static-fusion GBDT detector trained on the
full unified dataset. This is a genuinely new empirical question -- not a
new benchmark -- answerable with data already collected.
"""
import json
import os

import numpy as np
import pandas as pd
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


def load_features():
    recs = []
    with open(os.path.join(DATA_DIR, "features.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    return pd.DataFrame(recs)


def load_unified():
    recs = []
    with open(os.path.join(DATA_DIR, "unified_dataset.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    return pd.DataFrame(recs)


def load_truthfulqa_categories():
    recs = []
    with open(os.path.join(DATA_DIR, "truthfulqa_generation.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    return pd.DataFrame(recs)


def eval_metrics(y_true, y_prob, y_pred):
    return {
        "n": int(len(y_true)),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4) if len(set(y_true)) > 1 else None,
        "auroc": round(roc_auc_score(y_true, y_prob), 4) if len(set(y_true)) > 1 else None,
    }


def main():
    feats_df = load_features()
    unified_df = load_unified()
    tqa_raw = load_truthfulqa_categories()

    # Recover the question text for each truthfulqa row in the unified/features
    # data (built from "context" field, which equals the raw question for
    # truthfulqa rows) so we can join back the category label.
    tqa_only = unified_df[unified_df["source"] == "truthfulqa"][["id", "context"]]
    q_to_cat = dict(zip(tqa_raw["question"], tqa_raw["category"]))
    tqa_only = tqa_only.copy()
    tqa_only["category"] = tqa_only["context"].map(q_to_cat)

    merged = feats_df.merge(tqa_only[["id", "category"]], on="id", how="left")
    tqa_features = merged[merged["source"] == "truthfulqa"].dropna(subset=["category"])
    print(f"TruthfulQA rows with recovered category: {len(tqa_features)} / "
          f"{len(merged[merged['source']=='truthfulqa'])}")

    # Train the static-fusion GBDT detector on the FULL unified dataset
    # (all 4 sources, as in Section 5), then evaluate per-category on the
    # TruthfulQA subset only (held out via the same 80/20 split used
    # throughout, restricted to rows that fall in the test split).
    train_df, test_df = train_test_split(
        feats_df, test_size=0.2, stratify=feats_df["label"], random_state=42
    )
    scaler = StandardScaler().fit(train_df[ALL_FEATS])
    clf = GradientBoostingClassifier(random_state=42).fit(
        scaler.transform(train_df[ALL_FEATS]), train_df["label"]
    )

    test_tqa = tqa_features[tqa_features["id"].isin(test_df["id"])]
    print(f"TruthfulQA test-split rows with category: {len(test_tqa)}")

    category_counts = test_tqa["category"].value_counts()
    usable_categories = category_counts[category_counts >= 8].index.tolist()
    print(f"Categories with >=8 test examples: {len(usable_categories)} / {category_counts.shape[0]}")

    results = {}
    for cat in usable_categories:
        sub = test_tqa[test_tqa["category"] == cat]
        prob = clf.predict_proba(scaler.transform(sub[ALL_FEATS]))[:, 1]
        pred = (prob >= 0.5).astype(int)
        results[cat] = eval_metrics(sub["label"], prob, pred)

    ranked = dict(sorted(
        ((k, v) for k, v in results.items() if v["auroc"] is not None),
        key=lambda x: x[1]["auroc"]
    ))
    print("\nPer-category AUROC (worst to best):")
    for cat, m in ranked.items():
        print(f"  {cat:30s} n={m['n']:3d}  acc={m['accuracy']:.3f}  f1={m['f1']}  auroc={m['auroc']}")

    aurocs = [v["auroc"] for v in results.values() if v["auroc"] is not None]
    summary = {
        "n_categories": len(results),
        "mean_auroc": round(float(np.mean(aurocs)), 4),
        "std_auroc": round(float(np.std(aurocs)), 4),
        "min_auroc": round(float(np.min(aurocs)), 4),
        "max_auroc": round(float(np.max(aurocs)), 4),
        "range_auroc": round(float(np.max(aurocs) - np.min(aurocs)), 4),
    }
    print("\nSummary:", json.dumps(summary, indent=2))

    out = {"per_category": results, "summary": summary}
    out_path = os.path.join(RESULTS_DIR, "domain_disparity.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
