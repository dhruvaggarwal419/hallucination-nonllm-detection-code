"""E3: few-shot adaptation under MATCHED target-label budgets (k=50,100), many independent
target-sample draws, group-disjoint evaluation sets, and calibration metrics."""
import copy
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *
from asg_model import AdaptiveSignalGatingV2

N_SPLIT, N_DRAW, KS = 5, 5, [50, 100]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


def platt(z_tr, y_tr, z_ev):
    lr = LogisticRegression(C=1e4, max_iter=1000).fit(z_tr.reshape(-1, 1), y_tr)
    return lr.predict_proba(z_ev.reshape(-1, 1))[:, 1]


def intercept_only(z_tr, y_tr, z_ev):
    f = lambda b: -np.mean(y_tr * np.log(sig(z_tr + b) + 1e-9) + (1 - y_tr) * np.log(1 - sig(z_tr + b) + 1e-9))
    b = minimize_scalar(f, bounds=(-6, 6), method="bounded").x
    return sig(z_ev + b)


def temperature_only(z_tr, y_tr, z_ev):
    f = lambda t: -np.mean(y_tr * np.log(sig(z_tr * t) + 1e-9) + (1 - y_tr) * np.log(1 - sig(z_tr * t) + 1e-9))
    t = minimize_scalar(f, bounds=(0.01, 10), method="bounded").x
    return sig(z_ev * t)


def one_split(df, seed):
    import torch; torch.set_num_threads(1)
    parts = {s: group_split(df[df.source == s], 0.2, seed) for s in SOURCES}
    rows = []
    for a in SOURCES:
        tr = parts[a][0]
        sc = StandardScaler().fit(tr[ALL]); Xtr = sc.transform(tr[ALL])
        lr_src = LogisticRegression(max_iter=1000).fit(Xtr, tr["label"])
        gb_src = GradientBoostingClassifier(random_state=42).fit(Xtr, tr["label"])
        asg = AdaptiveSignalGatingV2().fit(tr, tr["label"])
        for b in SOURCES:
            if a == b:
                continue
            pool, ev = parts[b]
            yev = ev["label"].values
            Xev = sc.transform(ev[ALL])
            ev_p = {"asg_zero": asg.predict_proba(ev)[0], "lr_zero": lr_src.predict_proba(Xev)[:, 1],
                    "gbdt_zero": gb_src.predict_proba(Xev)[:, 1]}
            ev_E = logit(asg._expert_probs_transform(ev))
            for name, p in ev_p.items():
                rows.append(dict(seed=seed, draw=-1, pair=f"{a}->{b}", k=0, method=name, **metrics(yev, p)))
            for k in KS:
                for d in range(N_DRAW):
                    rs = 1000 * seed + 10 * d + k
                    pos = pool[pool.label == 1].sample(n=k // 2, random_state=rs)
                    neg = pool[pool.label == 0].sample(n=k // 2, random_state=rs + 1)
                    sh = pd.concat([pos, neg]); ysh = sh["label"].values
                    out = {}
                    g = copy.deepcopy(asg); g.recalibrate(sh, ysh)
                    out["asg_gate_recal"] = g.predict_proba(ev)[0]
                    z_asg_sh = logit(asg.predict_proba(sh)[0]); z_asg_ev = logit(ev_p["asg_zero"])
                    out["asg_platt"] = platt(z_asg_sh, ysh, z_asg_ev)
                    out["asg_intercept"] = intercept_only(z_asg_sh, ysh, z_asg_ev)
                    out["asg_temperature"] = temperature_only(z_asg_sh, ysh, z_asg_ev)
                    st = LogisticRegression(C=1.0, max_iter=1000).fit(logit(asg._expert_probs_transform(sh)), ysh)
                    out["frozen_experts_stacker"] = st.predict_proba(ev_E)[:, 1]
                    Xsh = sc.transform(sh[ALL])
                    out["static_lr_platt"] = platt(lr_src.decision_function(Xsh), ysh, lr_src.decision_function(Xev))
                    out["static_gbdt_platt"] = platt(logit(gb_src.predict_proba(Xsh)[:, 1]), ysh, logit(ev_p["gbdt_zero"]))
                    w = np.r_[np.ones(len(tr)), np.full(len(sh), 20.0)]
                    lrp = LogisticRegression(max_iter=1000).fit(np.vstack([Xtr, Xsh]), np.r_[tr["label"].values, ysh], sample_weight=w)
                    out["static_lr_pooled"] = lrp.predict_proba(Xev)[:, 1]
                    sc2 = StandardScaler().fit(sh[ALL])
                    out["target_only_lr"] = LogisticRegression(C=1.0, max_iter=1000).fit(sc2.transform(sh[ALL]), ysh).predict_proba(sc2.transform(ev[ALL]))[:, 1]
                    out["target_only_gbdt"] = GradientBoostingClassifier(random_state=0, n_estimators=50, max_depth=2).fit(sh[ALL].values, ysh).predict_proba(ev[ALL].values)[:, 1]
                    for name, p in out.items():
                        rows.append(dict(seed=seed, draw=d, pair=f"{a}->{b}", k=k, method=name, **metrics(yev, p)))
    return rows


if __name__ == "__main__":
    df = load()
    rows = sum(Parallel(n_jobs=5)(delayed(one_split)(df, s) for s in range(N_SPLIT)), [])
    R = pd.DataFrame(rows)
    R.to_csv(f"{OUT}/e3_raw.csv", index=False)
    summ = {}
    for k in [0] + KS:
        sub = R[R.k == k]
        # mean over seeds/draws per pair, then over pairs
        pp = sub.groupby(["method", "pair"])[["auroc", "f1", "brier", "ece"]].mean().reset_index()
        for m, g in pp.groupby("method"):
            summ[f"{m}|k={k}"] = {c: {"mean": g[c].mean(), "ci95_over_pairs": boot_ci(g[c].values)} for c in ["auroc", "f1", "brier", "ece"]}
    # paired comparisons against ASG gate recalibration (same pairs, same draws)
    cmp = {}
    for k in KS:
        sub = R[R.k == k].pivot_table(index=["seed", "draw", "pair"], columns="method", values="auroc")
        pp = sub.groupby("pair").mean()
        for m in sub.columns:
            if m == "asg_gate_recal":
                continue
            dpair = (pp["asg_gate_recal"] - pp[m]).values
            try:
                pw = wilcoxon(dpair).pvalue
            except Exception:
                pw = np.nan
            cmp[f"asg_gate_recal-minus-{m}|k={k}"] = {
                "mean_diff": dpair.mean(), "ci95_over_pairs": boot_ci(dpair), "wilcoxon_p": pw,
                "pairs_gate_better": int((dpair > 0).sum()), "n_pairs": len(dpair),
                "draw_level_win_rate": float(((sub["asg_gate_recal"] - sub[m]) > 0).mean())}
    # also vs zero-shot
    k0 = R[R.k == 0].pivot_table(index=["seed", "pair"], columns="method", values="auroc").groupby("pair").mean()
    for k in KS:
        sub = R[R.k == k].pivot_table(index=["seed", "draw", "pair"], columns="method", values="auroc").groupby("pair").mean()
        d = (sub["asg_gate_recal"] - k0["asg_zero"]).values
        cmp[f"asg_gate_recal-minus-asg_zero|k={k}"] = {"mean_diff": d.mean(), "ci95_over_pairs": boot_ci(d), "wilcoxon_p": wilcoxon(d).pvalue, "pairs_gate_better": int((d > 0).sum()), "n_pairs": len(d)}
    save("e3_fewshot.json", {"summary": summ, "paired_vs_gate": cmp})
    for k in [0] + KS:
        print(f"--- k={k}")
        for key, v in summ.items():
            if key.endswith(f"k={k}"):
                print(f"{key:36s} AUROC {v['auroc']['mean']:.3f} F1 {v['f1']['mean']:.3f} Brier {v['brier']['mean']:.3f} ECE {v['ece']['mean']:.3f}")
    for key, v in cmp.items():
        print(key, round(v["mean_diff"], 3), [round(x, 3) for x in v["ci95_over_pairs"]], "p=%.3f" % v["wilcoxon_p"], v["pairs_gate_better"], "/", v["n_pairs"])
