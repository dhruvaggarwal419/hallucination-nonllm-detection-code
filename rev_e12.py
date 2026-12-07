"""E1: in-distribution, random vs group-controlled split, repeated seeds.
E2: cross-task matrix with fixed diagonal (train/test disjoint) + original-protocol check."""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *
from asg_model import AdaptiveSignalGatingV2


def fit_all(tr, te):
    out = {}
    ytr, yte = tr["label"].values, te["label"].values
    for name, f in [("embedding_only", EMBED), ("nli_only", NLI), ("lexical_only", LEX)]:
        sc = StandardScaler().fit(tr[f]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[f]), ytr)
        out[name] = metrics(yte, lr.predict_proba(sc.transform(te[f]))[:, 1])
    sc = StandardScaler().fit(tr[ALL]); Xtr, Xte = sc.transform(tr[ALL]), sc.transform(te[ALL])
    out["static_logreg"] = metrics(yte, LogisticRegression(max_iter=1000).fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    gb = GradientBoostingClassifier(random_state=42).fit(Xtr, ytr)
    out["static_gbdt"] = metrics(yte, gb.predict_proba(Xte)[:, 1])
    asg = AdaptiveSignalGatingV2().fit(tr, ytr)
    out["asg"] = metrics(yte, asg.predict_proba(te)[0])
    return out


def e1_seed(df, seed):
    import torch; torch.set_num_threads(1)
    res = {}
    tr, te = group_split(df, 0.2, seed)
    res["grouped"] = fit_all(tr, te)
    res["grouped_n_test"] = len(te)
    res["grouped_tqa_test_groups_in_train"] = float(te[te.source == "truthfulqa"]["grp"].isin(set(tr["grp"])).mean()) if (te.source == "truthfulqa").any() else None
    tr2, te2 = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    res["random"] = fit_all(tr2, te2)
    res["random_leak_frac"] = float(te2["grp"].isin(set(tr2["grp"])).mean())
    # TruthfulQA-only AUROC of the GBDT under each split (where leakage matters)
    for key, (a, b) in {"grouped": (tr, te), "random": (tr2, te2)}.items():
        sc = StandardScaler().fit(a[ALL])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(a[ALL]), a["label"])
        m = (b.source == "truthfulqa").values
        res[f"{key}_tqa_gbdt_auroc"] = auroc(b["label"].values[m], gb.predict_proba(sc.transform(b[ALL]))[:, 1][m])
    return res


def e2_seed(df, seed):
    import torch; torch.set_num_threads(1)
    parts = {s: group_split(df[df.source == s], 0.2, seed) for s in SOURCES}  # (train80, eval20)
    res = {}
    for a in SOURCES:
        tr = parts[a][0]
        sc = StandardScaler().fit(tr[ALL])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"])
        asg = AdaptiveSignalGatingV2().fit(tr, tr["label"])
        for b in SOURCES:
            ev = parts[b][1]
            pg = gb.predict_proba(sc.transform(ev[ALL]))[:, 1]
            pa = asg.predict_proba(ev)[0]
            res[f"{a}->{b}"] = {"gbdt": metrics(ev["label"].values, pg), "asg": metrics(ev["label"].values, pa),
                                "n_eval": len(ev)}
    return res


def original_protocol_check(df):
    """Re-run the ORIGINAL diagonal protocol: train on whole source, evaluate on a random 20% of the
    same source (i.e. on rows that were in the training set) and report AUROC."""
    out = {}
    for s in SOURCES:
        d = df[df.source == s]
        sc = StandardScaler().fit(d[ALL])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(d[ALL]), d["label"])
        _, ev = train_test_split(d, test_size=0.2, stratify=d["label"], random_state=42)
        out[s] = auroc(ev["label"].values, gb.predict_proba(sc.transform(ev[ALL]))[:, 1])
    return out


def summarize(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], float)
    lo, hi = boot_ci(v) if len(v) > 1 else (np.nan, np.nan)
    return {"mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else 0, "ci95": [lo, hi], "n": len(v)}


if __name__ == "__main__":
    df = load()
    print("loaded", df.shape, flush=True)
    # ---- E1
    r1 = Parallel(n_jobs=8)(delayed(e1_seed)(df, s) for s in range(20))
    systems = ["embedding_only", "nli_only", "lexical_only", "static_logreg", "static_gbdt", "asg"]
    e1 = {}
    for split in ["random", "grouped"]:
        e1[split] = {sy: {m: summarize([r[split][sy][m] for r in r1]) for m in ["auroc", "f1", "acc"]} for sy in systems}
    e1["paired_grouped"] = {}
    for a, b in [("static_gbdt", "static_logreg"), ("static_gbdt", "asg"), ("asg", "static_logreg")]:
        d = [r["grouped"][a]["auroc"] - r["grouped"][b]["auroc"] for r in r1]
        e1["paired_grouped"][f"{a}-{b}"] = {**summarize(d), "frac_seeds_positive": float(np.mean(np.array(d) > 0))}
    e1["leak_frac_random_split"] = summarize([r["random_leak_frac"] for r in r1])
    e1["tqa_gbdt_auroc"] = {k: summarize([r[f"{k}_tqa_gbdt_auroc"] for r in r1]) for k in ["random", "grouped"]}
    save("e1_in_distribution.json", e1)
    print("E1 done", flush=True)
    for split in ["random", "grouped"]:
        print(split, {sy: round(e1[split][sy]["auroc"]["mean"], 3) for sy in systems})
    print("tqa", {k: round(v["mean"], 3) for k, v in e1["tqa_gbdt_auroc"].items()})
    print("paired", {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in e1["paired_grouped"].items()})

    # ---- E2
    r2 = Parallel(n_jobs=8)(delayed(e2_seed)(df, s) for s in range(10))
    pairs = list(r2[0].keys())
    e2 = {"pairs": {}, "original_protocol_diag_auroc": original_protocol_check(df)}
    for p in pairs:
        e2["pairs"][p] = {mod: {m: summarize([r[p][mod][m] for r in r2]) for m in ["auroc", "f1"]} for mod in ["gbdt", "asg"]}
    for mod in ["gbdt", "asg"]:
        diag = [np.mean([r[f"{s}->{s}"][mod]["auroc"] for s in SOURCES]) for r in r2]
        off = [np.mean([r[p][mod]["auroc"] for p in pairs if p.split("->")[0] != p.split("->")[1]]) for r in r2]
        diag_f = [np.mean([r[f"{s}->{s}"][mod]["f1"] for s in SOURCES]) for r in r2]
        off_f = [np.mean([r[p][mod]["f1"] for p in pairs if p.split("->")[0] != p.split("->")[1]]) for r in r2]
        e2[f"{mod}_diag_auroc"] = summarize(diag); e2[f"{mod}_off_auroc"] = summarize(off)
        e2[f"{mod}_diag_f1"] = summarize(diag_f); e2[f"{mod}_off_f1"] = summarize(off_f)
    save("e2_cross_task.json", e2)
    print("E2 done")
    for mod in ["gbdt", "asg"]:
        print(mod, "diag", round(e2[f"{mod}_diag_auroc"]["mean"], 3), "off", round(e2[f"{mod}_off_auroc"]["mean"], 3), e2[f"{mod}_off_auroc"]["ci95"])
    print("orig-protocol diag", e2["original_protocol_diag_auroc"])
    for p in pairs:
        if p.split("->")[0] != p.split("->")[1]:
            print(p, {m: round(e2["pairs"][p][m]["auroc"]["mean"], 3) for m in ["gbdt", "asg"]})
