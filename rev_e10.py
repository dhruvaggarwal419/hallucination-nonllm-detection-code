"""E10: Prior-anchored few-shot fusion (PAF): logistic regression on the target shots whose weights are
anchored to the source-trained weights by an L2 penalty (L2-SP). Same protocol, shots and evaluation sets as E3."""
import sys, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *

def sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
def fit_anchor(X, y, w0, b0, lam, sc_w=None):
    """min mean BCE(sigmoid(X w + b)) + lam * ||w - w0||^2 ; bias free; w0 = source weights."""
    d = X.shape[1]
    def f(p):
        w, b = p[:d], p[d]; z = X @ w + b; pr = sig(z)
        loss = -np.mean(y * np.log(pr + 1e-9) + (1 - y) * np.log(1 - pr + 1e-9)) + lam * np.sum((w - w0) ** 2)
        g = X.T @ (pr - y) / len(y) + 2 * lam * (w - w0); return loss, np.r_[g, np.mean(pr - y)]
    r = minimize(f, np.r_[w0, b0], jac=True, method="L-BFGS-B"); return r.x[:d], r.x[d]
LAMS = [0.003, 0.03, 0.3, 3, 30]
def paf(Xs, ys, w0, b0, Xe, cv=True):
    best, bl = None, None
    sc = []
    for lam in LAMS:
        ps = np.zeros(len(ys))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xs, ys):
            w, b = fit_anchor(Xs[tr], ys[tr], w0, b0, lam); ps[te] = Xs[te] @ w + b
        sc.append(auroc(ys, ps) - 0.0)
    lam = LAMS[int(np.nanargmax(sc))]
    w, b = fit_anchor(Xs, ys, w0, b0, lam); return sig(Xe @ w + b), lam

def one(df, seed):
    parts = {s: group_split(df[df.source == s], 0.2, seed) for s in SOURCES}; rows = []
    for a in SOURCES:
        tr = parts[a][0]; sc = StandardScaler().fit(tr[ALL]); Xtr = sc.transform(tr[ALL])
        lr = LogisticRegression(max_iter=1000).fit(Xtr, tr["label"]); w0, b0 = lr.coef_[0], lr.intercept_[0]
        for b in SOURCES:
            if a == b: continue
            pool, ev = parts[b]; yev = ev["label"].values; Xev = sc.transform(ev[ALL])
            for k in [50, 100]:
                for d in range(5):
                    rs = 1000 * seed + 10 * d + k   # identical shots to E3
                    pos = pool[pool.label == 1].sample(n=k // 2, random_state=rs); neg = pool[pool.label == 0].sample(n=k // 2, random_state=rs + 1)
                    sh = pd.concat([pos, neg]); ysh = sh["label"].values; Xsh = sc.transform(sh[ALL])
                    p, lam = paf(Xsh, ysh, w0, b0, Xev)
                    rows.append(dict(seed=seed, draw=d, pair=f"{a}->{b}", k=k, method="paf_l2sp", lam=lam, **metrics(yev, p)))
                    # target-standardised anchor: features standardised with the shots' own mean/std, weights anchored to source
                    sc2 = StandardScaler().fit(sh[ALL])
                    lr2 = LogisticRegression(C=1.0, max_iter=1000).fit(sc2.transform(sh[ALL]), ysh)
                    p2 = lr2.predict_proba(sc2.transform(ev[ALL]))[:, 1]
                    rows.append(dict(seed=seed, draw=d, pair=f"{a}->{b}", k=k, method="target_only_lr", lam=np.nan, **metrics(yev, p2)))
    return rows
if __name__ == "__main__":
    df = load(); rows = sum(Parallel(n_jobs=5)(delayed(one)(df, s) for s in range(5)), [])
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/e10_raw.csv", index=False)
    out = {}
    for k in [50, 100]:
        pv = R[R.k == k].pivot_table(index=["seed", "draw", "pair"], columns="method", values="auroc"); pp = pv.groupby("pair").mean()
        d = (pp["paf_l2sp"] - pp["target_only_lr"]).values
        out[f"k={k}"] = {m: {c: float(R[(R.k == k) & (R.method == m)].groupby("pair")[c].mean().mean()) for c in ["auroc", "f1", "brier", "ece"]} for m in ["paf_l2sp", "target_only_lr"]}
        out[f"k={k}"]["paired_paf_minus_targetonly"] = {"mean": float(d.mean()), "ci95": list(boot_ci(d)), "wilcoxon_p": float(wilcoxon(d).pvalue), "pairs_paf_better": int((d > 0).sum()), "draw_win_rate": float(((pv["paf_l2sp"] - pv["target_only_lr"]) > 0).mean())}
        out[f"k={k}"]["median_lambda"] = float(R[(R.k == k) & (R.method == "paf_l2sp")].lam.median())
    save("e10_paf.json", out); print(__import__("json").dumps(out, indent=1))
