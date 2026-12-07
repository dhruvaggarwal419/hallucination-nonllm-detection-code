"""E8: cascade, disagreement feature, feature importance and Cohen's d under group splits (10 seeds)."""
import sys, numpy as np, pandas as pd, itertools
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *

def one(df, seed):
    tr, te = group_split(df, 0.2, seed); ytr, yte = tr.label.values, te.label.values
    ls = StandardScaler().fit(tr[LEX]); p1 = LogisticRegression(max_iter=1000).fit(ls.transform(tr[LEX]), ytr).predict_proba(ls.transform(te[LEX]))[:, 1]
    fs = StandardScaler().fit(tr[ALL]); gb = GradientBoostingClassifier(random_state=42).fit(fs.transform(tr[ALL]), ytr)
    p2 = gb.predict_proba(fs.transform(te[ALL]))[:, 1]
    esc = (p1 >= .35) & (p1 <= .65); pc = np.where(esc, p2, p1)
    out = {"stage1": metrics(yte, p1), "stage2": metrics(yte, p2), "cascade": metrics(yte, pc), "esc_rate": esc.mean(),
           "importance": dict(zip(ALL, gb.feature_importances_))}
    # disagreement
    def expert_probs(d, fit=None):
        P = np.zeros((len(d), 3)); ex = []
        for i, f in enumerate([EMBED, NLI, LEX]):
            if fit is None:
                sc = StandardScaler().fit(tr[f]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(tr[f]), ytr); ex.append((sc, lr))
            P[:, i] = ex[i][1].predict_proba(ex[i][0].transform(d[f]))[:, 1] if fit is None else 0
        return P, ex
    ex = []
    for f in [EMBED, NLI, LEX]:
        sc = StandardScaler().fit(tr[f]); ex.append((sc, LogisticRegression(max_iter=1000).fit(sc.transform(tr[f]), ytr)))
    def dis(d):
        P = np.column_stack([e[1].predict_proba(e[0].transform(d[f]))[:, 1] for e, f in zip(ex, [EMBED, NLI, LEX])])
        q = (P + 1e-9) / (P + 1e-9).sum(1, keepdims=True)
        return np.std(P, 1), -(q * np.log(q)).sum(1)
    tr2, te2 = tr.copy(), te.copy(); tr2["d_std"], tr2["d_ent"] = dis(tr); te2["d_std"], te2["d_ent"] = dis(te)
    F2 = ALL + ["d_std", "d_ent"]; s2 = StandardScaler().fit(tr2[F2])
    p3 = GradientBoostingClassifier(random_state=42).fit(s2.transform(tr2[F2]), ytr).predict_proba(s2.transform(te2[F2]))[:, 1]
    s3 = StandardScaler().fit(tr2[["d_std", "d_ent"]]); p4 = LogisticRegression(max_iter=1000).fit(s3.transform(tr2[["d_std", "d_ent"]]), ytr).predict_proba(s3.transform(te2[["d_std", "d_ent"]]))[:, 1]
    out["fusion_plus_dis"] = metrics(yte, p3); out["dis_only"] = metrics(yte, p4)
    return out

if __name__ == "__main__":
    df = load()
    R = Parallel(n_jobs=10)(delayed(one)(df, s) for s in range(10))
    S = lambda f: (float(np.mean([f(r) for r in R])), list(boot_ci([f(r) for r in R])))
    res = {k: {m: S(lambda r, k=k, m=m: r[k][m]) for m in ["auroc", "f1", "acc"]} for k in ["stage1", "stage2", "cascade", "fusion_plus_dis", "dis_only"]}
    res["escalation_rate"] = S(lambda r: r["esc_rate"])
    res["importance"] = {f: float(np.mean([r["importance"][f] for r in R])) for f in ALL}
    res["gbdt_vs_plus_dis_diff"] = S(lambda r: r["fusion_plus_dis"]["auroc"] - r["stage2"]["auroc"])
    # Cohen's d per feature averaged over the 6 source pairs
    d = {}
    for f in ALL:
        v = []
        for a, b in itertools.combinations(SOURCES, 2):
            x, y = df[df.source == a][f], df[df.source == b][f]
            sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2); v.append(abs(x.mean() - y.mean()) / (sp + 1e-12))
        d[f] = float(np.mean(v))
    res["cohens_d"] = dict(sorted(d.items(), key=lambda kv: -kv[1]))
    save("e8_cascade_dis.json", res)
    print(json.dumps({k: v for k, v in res.items()}, indent=1) if False else "")
    import json
    print(json.dumps(res, indent=1))
