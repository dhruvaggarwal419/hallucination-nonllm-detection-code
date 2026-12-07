"""Bootstrap significance testing for the paper's three headline deltas:
  1. In-distribution: ASG vs static fusion (GBDT) AUROC
  2. Cross-task: zero-shot vs k=100 recalibrated AUROC (mean over 12 pairs)
  3. Domain disparity: is the per-category AUROC spread on TruthfulQA
     larger than expected under a null of "no real per-category difference"?

All tests use nonparametric bootstrap / permutation resampling (no
distributional assumptions), appropriate given AUROC is not a simple mean.
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.dirname(__file__))
from asg_model import AdaptiveSignalGatingV2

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
N_BOOT = 2000
RNG = np.random.default_rng(42)


def load_features():
    recs = []
    with open(os.path.join(DATA_DIR, "features.jsonl")) as f:
        for line in f:
            recs.append(json.loads(line))
    return pd.DataFrame(recs)


def bootstrap_auroc_diff(y_true, prob_a, prob_b, n_boot=N_BOOT):
    """Paired bootstrap: resample test indices with replacement, compute
    AUROC_a - AUROC_b each time. Returns (observed_diff, p_value_two_sided,
    95%_CI_of_diff)."""
    y_true = np.asarray(y_true)
    prob_a = np.asarray(prob_a)
    prob_b = np.asarray(prob_b)
    n = len(y_true)
    observed = roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b)

    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = RNG.integers(0, n, n)
        yb = y_true[idx]
        if len(np.unique(yb)) < 2:
            diffs[i] = np.nan
            continue
        diffs[i] = roc_auc_score(yb, prob_a[idx]) - roc_auc_score(yb, prob_b[idx])
    diffs = diffs[~np.isnan(diffs)]

    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided bootstrap p-value: proportion of resamples on the other side of 0
    # from the observed effect direction (standard percentile-bootstrap test)
    p_value = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    p_value = min(p_value, 1.0)
    return {
        "observed_diff": round(float(observed), 4),
        "bootstrap_95ci": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(float(p_value), 5),
        "n_boot": int(len(diffs)),
    }


def test1_indistribution_asg_vs_gbdt():
    df = load_features()
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

    scaler = StandardScaler().fit(train_df[ALL_FEATS])
    gbdt = GradientBoostingClassifier(random_state=42).fit(
        scaler.transform(train_df[ALL_FEATS]), train_df["label"]
    )
    prob_gbdt = gbdt.predict_proba(scaler.transform(test_df[ALL_FEATS]))[:, 1]

    asg = AdaptiveSignalGatingV2().fit(train_df, train_df["label"])
    prob_asg, _ = asg.predict_proba(test_df)

    result = bootstrap_auroc_diff(test_df["label"], prob_asg, prob_gbdt)
    result["interpretation"] = ("ASG AUROC - GBDT AUROC; negative observed_diff confirms "
                                 "GBDT outperforms ASG in-distribution")
    return result


def test2_crosstask_zeroshot_vs_recalibrated():
    """Reuses the already-computed per-pair results from
    fewshot_recalibration.json: paired bootstrap over the 12 cross-task
    pairs' AUROC values (pair-level resampling, since per-example predictions
    for every recalibration draw were not all persisted)."""
    with open(os.path.join(RESULTS_DIR, "fewshot_recalibration.json")) as f:
        data = json.load(f)

    zero = np.array([data[k]["zero_shot"]["auroc"] for k in data])
    k100 = np.array([data[k]["recalibrated_k100"]["auroc"] for k in data])
    diffs_obs = k100 - zero
    observed = float(np.mean(diffs_obs))

    n = len(diffs_obs)
    boot_means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = RNG.integers(0, n, n)
        boot_means[i] = np.mean(diffs_obs[idx])
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    p_value = 2 * min((boot_means <= 0).mean(), (boot_means >= 0).mean())
    p_value = min(p_value, 1.0)

    return {
        "observed_diff": round(observed, 4),
        "bootstrap_95ci": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_value": round(float(p_value), 5),
        "n_pairs": int(n),
        "interpretation": "mean(AUROC_k100 - AUROC_zero_shot) over the 12 cross-task pairs",
    }


def test3_domain_disparity_significance():
    """Permutation test: is the observed spread (max-min, and std) of
    per-category AUROC larger than would arise if category labels carried
    no real information (i.e. were randomly shuffled among the same test
    examples)?"""
    with open(os.path.join(RESULTS_DIR, "domain_disparity.json")) as f:
        data = json.load(f)

    # Recompute against the underlying predictions to permute category
    # labels honestly, rather than permuting only the summary AUROC values.
    from domain_disparity import load_features as _load_feats, load_unified, load_truthfulqa_categories
    feats_df = _load_feats()
    unified_df = load_unified()
    tqa_raw = load_truthfulqa_categories()

    tqa_only = unified_df[unified_df["source"] == "truthfulqa"][["id", "context"]].copy()
    q_to_cat = dict(zip(tqa_raw["question"], tqa_raw["category"]))
    tqa_only["category"] = tqa_only["context"].map(q_to_cat)
    merged = feats_df.merge(tqa_only[["id", "category"]], on="id", how="left")

    train_df, test_df = train_test_split(feats_df, test_size=0.2, stratify=feats_df["label"], random_state=42)
    scaler = StandardScaler().fit(train_df[ALL_FEATS])
    clf = GradientBoostingClassifier(random_state=42).fit(scaler.transform(train_df[ALL_FEATS]), train_df["label"])

    tqa_test = merged[(merged["source"] == "truthfulqa") & (merged["id"].isin(test_df["id"]))].dropna(subset=["category"]).copy()
    counts = tqa_test["category"].value_counts()
    usable_cats = counts[counts >= 8].index.tolist()
    tqa_test = tqa_test[tqa_test["category"].isin(usable_cats)].reset_index(drop=True)

    probs = clf.predict_proba(scaler.transform(tqa_test[ALL_FEATS]))[:, 1]
    labels = tqa_test["label"].values
    cats = tqa_test["category"].values

    def category_auroc_range(cat_labels):
        aurocs = []
        for c in usable_cats:
            mask = cat_labels == c
            if len(np.unique(labels[mask])) < 2:
                continue
            aurocs.append(roc_auc_score(labels[mask], probs[mask]))
        return max(aurocs) - min(aurocs), np.std(aurocs)

    observed_range, observed_std = category_auroc_range(cats)

    n_perm = 2000
    perm_ranges = np.empty(n_perm)
    perm_stds = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = RNG.permutation(cats)
        perm_ranges[i], perm_stds[i] = category_auroc_range(shuffled)

    p_range = float((perm_ranges >= observed_range).mean())
    p_std = float((perm_stds >= observed_std).mean())

    return {
        "observed_auroc_range": round(float(observed_range), 4),
        "observed_auroc_std": round(float(observed_std), 4),
        "permutation_p_value_range": round(p_range, 5),
        "permutation_p_value_std": round(p_std, 5),
        "n_permutations": n_perm,
        "n_categories": len(usable_cats),
        "interpretation": ("p_value = fraction of label-shuffled permutations with an equal-or-larger "
                            "spread than observed; small p means the disparity is unlikely under a "
                            "no-real-domain-effect null"),
    }


def main():
    print("=== Test 1: In-distribution ASG vs static fusion (GBDT) ===")
    t1 = test1_indistribution_asg_vs_gbdt()
    print(json.dumps(t1, indent=2))

    print("\n=== Test 2: Cross-task zero-shot vs k=100 recalibrated ===")
    t2 = test2_crosstask_zeroshot_vs_recalibrated()
    print(json.dumps(t2, indent=2))

    print("\n=== Test 3: Domain-disparity spread vs permuted-label null ===")
    t3 = test3_domain_disparity_significance()
    print(json.dumps(t3, indent=2))

    out = {"indistribution_asg_vs_gbdt": t1, "crosstask_recalibration": t2, "domain_disparity": t3}
    out_path = os.path.join(RESULTS_DIR, "significance_tests.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
