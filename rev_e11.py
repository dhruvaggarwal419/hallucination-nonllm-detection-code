"""E11: label-free transfer: model family x per-source standardisation x feature set (P3, full target). All 8 cells reported."""
import sys, itertools, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *
df = load()
def prep(norm):
    d = df.copy()
    if norm == "zsource":
        for f in ALL: d[f] = d.groupby("source")[f].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    return d
def cell(model, norm, drop):
    d = prep(norm); feats = [f for f in ALL if f not in drop]; preds = {}
    for a in SOURCES:
        tr = d[d.source == a]; sc = StandardScaler().fit(tr[feats])
        m = GradientBoostingClassifier(random_state=42) if model == "gbdt" else LogisticRegression(max_iter=2000)
        m.fit(sc.transform(tr[feats]), tr.label)
        for b in SOURCES:
            if a != b: preds[f"{a}->{b}"] = m.predict_proba(sc.transform(d[d.source == b][feats]))[:, 1]
    return (model, norm, tuple(drop)), preds
cells = list(itertools.product(["gbdt", "logreg"], ["raw", "zsource"], [(), ("len_ratio",)]))
res = dict(Parallel(n_jobs=8)(delayed(cell)(*c) for c in cells))
pairs = list(next(iter(res.values())).keys())
y = {p: df[df.source == p.split("->")[1]].label.values for p in pairs}; g = {p: df[df.source == p.split("->")[1]].grp.values for p in pairs}
rng = np.random.RandomState(0); idx = {}
for p in pairs:
    ug, inv = np.unique(g[p], return_inverse=True); mem = [np.where(inv == i)[0] for i in range(len(ug))]
    idx[p] = [np.concatenate([mem[i] for i in rng.randint(0, len(ug), len(ug))]) for _ in range(300)]
def boot(k): return k, np.array([[auroc(y[p][ix], res[k][p][ix]) for ix in idx[p]] for p in pairs])
bt = dict(Parallel(n_jobs=8)(delayed(boot)(k) for k in res)); base = ("gbdt", "raw", ())
out = []
for k in res:
    pt = {p: auroc(y[p], res[k][p]) for p in pairs}; mb = bt[k].mean(0); d = (bt[k] - bt[base]).mean(0)
    non_tqa = [p for p in pairs if "truthfulqa" not in p]
    out.append({"model": k[0], "norm": k[1], "dropped": list(k[2]), "mean_off_auroc": float(np.mean(list(pt.values()))), "ci95": [float(np.percentile(mb, 2.5)), float(np.percentile(mb, 97.5))],
                "diff_vs_baseline": float(np.mean(list(pt.values())) - np.mean([auroc(y[p], res[base][p]) for p in pairs])), "diff_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                "halueval_pairs_mean": float(np.mean([pt[p] for p in non_tqa])), "tqa_pairs_mean": float(np.mean([pt[p] for p in pairs if p not in non_tqa]))})
save("e11_label_free.json", out)
for o in out: print(o["model"], o["norm"], o["dropped"], f"{o['mean_off_auroc']:.3f} [{o['ci95'][0]:.3f},{o['ci95'][1]:.3f}]  diff {o['diff_vs_baseline']:+.3f} [{o['diff_ci95'][0]:+.3f},{o['diff_ci95'][1]:+.3f}]  halu {o['halueval_pairs_mean']:.3f} tqa {o['tqa_pairs_mean']:.3f}")
