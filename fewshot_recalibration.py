"""Experiment: does few-shot gate recalibration close the cross-task
generalization gap documented in the zero-shot cross-task experiment?

For each (train_source, test_source) off-diagonal pair:
  1. Fit ASG normally on train_source (experts + gate).
  2. Split test_source into a fixed eval_set (20%, held out, IDENTICAL
     across all conditions below for a fair comparison) and a remaining
     pool (80%) to draw calibration shots from.
  3. Evaluate zero-shot ASG (no recalibration) on eval_set.
  4. For k in {50, 100}: draw a stratified k-shot sample from the pool,
     recalibrate a copy of the gate on it (experts frozen), evaluate on
     the same eval_set. Repeat over 5 random k-shot draws and average, to
     reduce variance from which specific k examples were sampled.
"""
import copy
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from asg_model import AdaptiveSignalGatingV2

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

SHOT_COUNTS = [50, 100]
N_DRAWS = 5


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


def main():
    df = load_df()
    sources = sorted(df["source"].unique())
    results = {}

    for train_src in sources:
        train_df = df[df["source"] == train_src]
        base_asg = AdaptiveSignalGatingV2().fit(train_df, train_df["label"])

        for test_src in sources:
            if train_src == test_src:
                continue
            test_df = df[df["source"] == test_src]
            pool_df, eval_df = train_test_split(
                test_df, test_size=0.2, stratify=test_df["label"], random_state=42
            )

            # Zero-shot (no recalibration)
            prob0, _ = base_asg.predict_proba(eval_df)
            pred0 = (prob0 >= 0.5).astype(int)
            zero_shot = eval_metrics(eval_df["label"], prob0, pred0)

            pair_result = {"zero_shot": zero_shot}

            for k in SHOT_COUNTS:
                draw_metrics = []
                for draw in range(N_DRAWS):
                    rng_state = draw + k  # vary the draw seed
                    pos = pool_df[pool_df["label"] == 1]
                    neg = pool_df[pool_df["label"] == 0]
                    n_each = k // 2
                    if len(pos) < n_each or len(neg) < n_each:
                        continue
                    shot_pos = pos.sample(n=n_each, random_state=rng_state)
                    shot_neg = neg.sample(n=n_each, random_state=rng_state + 1000)
                    shot_df = pd.concat([shot_pos, shot_neg])

                    asg_copy = copy.deepcopy(base_asg)
                    asg_copy.recalibrate(shot_df, shot_df["label"])

                    prob_k, _ = asg_copy.predict_proba(eval_df)
                    pred_k = (prob_k >= 0.5).astype(int)
                    draw_metrics.append(eval_metrics(eval_df["label"], prob_k, pred_k))

                mean_metrics = {
                    m: round(float(np.mean([d[m] for d in draw_metrics])), 4)
                    for m in ["accuracy", "f1", "auroc"]
                }
                pair_result[f"recalibrated_k{k}"] = mean_metrics

            key = f"{train_src}->{test_src}"
            results[key] = pair_result
            print(f"{key:45s} zero-shot F1={zero_shot['f1']:.3f} AUROC={zero_shot['auroc']:.3f}"
                  f"  |  k=50 F1={pair_result['recalibrated_k50']['f1']:.3f} AUROC={pair_result['recalibrated_k50']['auroc']:.3f}"
                  f"  |  k=100 F1={pair_result['recalibrated_k100']['f1']:.3f} AUROC={pair_result['recalibrated_k100']['auroc']:.3f}")

    out_path = os.path.join(RESULTS_DIR, "fewshot_recalibration.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out_path}")

    # Summary averages
    zs_f1 = np.mean([results[k]["zero_shot"]["f1"] for k in results])
    zs_auroc = np.mean([results[k]["zero_shot"]["auroc"] for k in results])
    k50_f1 = np.mean([results[k]["recalibrated_k50"]["f1"] for k in results])
    k50_auroc = np.mean([results[k]["recalibrated_k50"]["auroc"] for k in results])
    k100_f1 = np.mean([results[k]["recalibrated_k100"]["f1"] for k in results])
    k100_auroc = np.mean([results[k]["recalibrated_k100"]["auroc"] for k in results])
    print(f"\nMean over {len(results)} cross-task pairs:")
    print(f"  Zero-shot:        F1={zs_f1:.4f}  AUROC={zs_auroc:.4f}")
    print(f"  Recalibrated k=50:  F1={k50_f1:.4f}  AUROC={k50_auroc:.4f}")
    print(f"  Recalibrated k=100: F1={k100_f1:.4f}  AUROC={k100_auroc:.4f}")


if __name__ == "__main__":
    main()
