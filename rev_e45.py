"""E4: interventions on length features (cross-task) + chance test with cluster bootstrap.
E5: category analysis with question-clustered CIs, permutation heterogeneity test, Holm correction."""
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *

LEN3 = ["len_ratio", "claim_len_words", "context_len_words"]


def conditions(df):
    """name -> (feature list, dataframe with possibly-transformed columns)"""
    d = df.copy()
    c = {"full": (ALL, d)}
    c["drop_len_ratio"] = ([f for f in ALL if f != "len_ratio"], d)
    c["drop_len_ratio+n_entities"] = ([f for f in ALL if f not in ("len_ratio", "n_claim_entities")], d)
    r = d.copy(); r["len_ratio"] = r.groupby("source")["len_ratio"].rank(pct=True)
    c["len_ratio_rank_within_source"] = (ALL, r)
    z = d.copy()
    for f in ALL:
        z[f] = z.groupby("source")[f].transform(lambda x: (x - x.mean()) / (x.std() + 1e-9))
    c["all_feats_zscore_within_source"] = (ALL, z)
    c["length_only(len_ratio)"] = (["len_ratio"], d)
    c["length_only(3 len feats)"] = (LEN3, d)
    for f in ALL:
        c[f"LOFO:{f}"] = ([x for x in ALL if x != f], d)
    return c


def cross_preds(name, feats, d):
    out = {}
    for a in SOURCES:
        tr = d[d.source == a]
        sc = StandardScaler().fit(tr[feats])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[feats]), tr["label"])
        for b in SOURCES:
            if a != b:
                te = d[d.source == b]
                out[f"{a}->{b}"] = gb.predict_proba(sc.transform(te[feats]))[:, 1]
    return name, out


def e4(df):
    conds = conditions(df)
    res = Parallel(n_jobs=10)(delayed(cross_preds)(n, f, d) for n, (f, d) in conds.items())
    preds = dict(res)
    pairs = list(preds["full"].keys())
    y = {p: df[df.source == p.split("->")[1]]["label"].values for p in pairs}
    g = {p: df[df.source == p.split("->")[1]]["grp"].values for p in pairs}
    point = {n: {p: auroc(y[p], preds[n][p]) for p in pairs} for n in preds}
    # cluster bootstrap with SHARED resamples across conditions
    B = 300
    rng = np.random.RandomState(0)
    idxs = {}
    for p in pairs:
        ug, inv = np.unique(g[p], return_inverse=True)
        members = [np.where(inv == i)[0] for i in range(len(ug))]
        idxs[p] = [np.concatenate([members[i] for i in rng.randint(0, len(ug), len(ug))]) for _ in range(B)]

    def boot_cond(n):
        return n, np.array([[auroc(y[p][ix], preds[n][p][ix]) for ix in idxs[p]] for p in pairs])  # pairs x B
    bt = dict(Parallel(n_jobs=10)(delayed(boot_cond)(n) for n in preds))
    out = {"pairs": pairs, "conditions": {}}
    for n in preds:
        mean_pt = np.mean([point[n][p] for p in pairs])
        mb = bt[n].mean(0)
        dfull = (bt[n] - bt["full"]).mean(0)
        out["conditions"][n] = {"mean_off_auroc": mean_pt, "ci95": [np.percentile(mb, 2.5), np.percentile(mb, 97.5)],
                                "diff_vs_full": float(mean_pt - np.mean([point["full"][p] for p in pairs])),
                                "diff_ci95": [np.percentile(dfull, 2.5), np.percentile(dfull, 97.5)],
                                "per_pair": point[n]}
    # chance test, full model
    out["full_per_pair_ci"] = {p: [point["full"][p], float(np.percentile(bt["full"][i], 2.5)), float(np.percentile(bt["full"][i], 97.5))] for i, p in enumerate(pairs)}
    return out


def e4_indist(df):
    def run(seed, feats):
        tr, te = group_split(df, 0.2, seed)
        sc = StandardScaler().fit(tr[feats])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[feats]), tr["label"])
        return auroc(te["label"].values, gb.predict_proba(sc.transform(te[feats]))[:, 1])
    out = {}
    for name, feats in [("full", ALL), ("drop_len_ratio", [f for f in ALL if f != "len_ratio"]), ("length_only", ["len_ratio"]), ("length_3", LEN3)]:
        v = Parallel(n_jobs=10)(delayed(run)(s, feats) for s in range(10))
        out[name] = {"mean": float(np.mean(v)), "ci95": list(boot_ci(v))}
    return out


def e5(df):
    d = df.copy()
    n_rep = 3
    oof = np.zeros(len(d))
    for rep in range(n_rep):
        ug = d["grp"].unique(); rs = np.random.RandomState(rep); rs.shuffle(ug)
        fold_of = {g: i % 5 for i, g in enumerate(ug)}
        fold = d["grp"].map(fold_of).values
        for k in range(5):
            tr, te = d[fold != k], d[fold == k]
            sc = StandardScaler().fit(tr[ALL])
            gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"])
            oof[te.index] += gb.predict_proba(sc.transform(te[ALL]))[:, 1] / n_rep
    d["oof"] = oof
    t = d[d.source == "truthfulqa"].copy()
    overall = auroc(t["label"].values, t["oof"].values)
    cats = t.groupby("category").grp.nunique()
    keep = cats[cats >= 8].index.tolist()
    qs = t.groupby("grp").first()[["category"]]
    rng = np.random.RandomState(1)
    # per-question rows
    by_q = {q: g for q, g in t.groupby("grp")}
    qlist = list(by_q.keys())
    rows = []
    for c in keep:
        sub = t[t.category == c]
        a = auroc(sub["label"].values, sub["oof"].values)
        lo, hi = cluster_boot_auc(sub["label"].values, sub["oof"].values, sub["grp"].values, n=1000, seed=3)
        rows.append({"category": c, "n_questions": int(cats[c]), "n_rows": len(sub), "n_pos": int(sub.label.sum()),
                     "auroc": a, "ci95": [lo, hi]})
    R = pd.DataFrame(rows)
    # permutation: shuffle category labels across questions (sizes preserved)
    qcat = qs["category"].reindex(qlist).values
    qgrp = np.array(qlist)
    ymap = {q: by_q[q]["label"].values for q in qlist}
    sizes = R.set_index("category")["n_questions"].to_dict()
    P = 3000
    q_arr = np.array(qlist)
    yy = np.concatenate([ymap[q] for q in qlist]); pp = np.concatenate([by_q[q]["oof"].values for q in qlist])
    offs = np.cumsum([0] + [len(ymap[q]) for q in qlist])
    def rows_of(qidx):
        return np.concatenate([np.arange(offs[i], offs[i + 1]) for i in qidx])
    obs_stat = float(sum(r.n_questions * (r.auroc - overall) ** 2 for r in R.itertuples()))
    obs_spread = float(R.auroc.max() - R.auroc.min()); obs_sd = float(R.auroc.std(ddof=1))
    null_stat, null_spread, null_sd = [], [], []
    null_cat = {c: [] for c in keep}
    for _ in range(P):
        perm = rng.permutation(len(qlist)); pos = 0; aucs = []
        for c in keep:
            m = sizes[c]; qi = perm[pos:pos + m]; pos += m
            ix = rows_of(qi); a = auroc(yy[ix], pp[ix]); aucs.append(a); null_cat[c].append(a)
        aucs = np.array(aucs)
        null_stat.append(sum(sizes[c] * (a - overall) ** 2 for c, a in zip(keep, aucs)))
        null_spread.append(aucs.max() - aucs.min()); null_sd.append(aucs.std(ddof=1))
    pvals = []
    for r in R.itertuples():
        nc = np.array(null_cat[r.category]); pvals.append((1 + (np.abs(nc - overall) >= abs(r.auroc - overall)).sum()) / (P + 1))
    R["p_perm"] = pvals
    order = np.argsort(R["p_perm"].values); m = len(R); holm = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * R["p_perm"].values[i]); holm[i] = min(1, run)
    R["p_holm"] = holm
    out = {"overall_tqa_oof_auroc": overall, "overall_ci95": list(cluster_boot_auc(t["label"].values, t["oof"].values, t["grp"].values, n=1000, seed=5)),
           "n_categories_tested": m, "observed_spread": obs_spread, "null_spread_mean": float(np.mean(null_spread)),
           "p_spread": float((1 + sum(s >= obs_spread for s in null_spread)) / (P + 1)),
           "observed_sd": obs_sd, "null_sd_mean": float(np.mean(null_sd)), "p_sd": float((1 + sum(s >= obs_sd for s in null_sd)) / (P + 1)),
           "heterogeneity_stat": obs_stat, "p_heterogeneity": float((1 + sum(s >= obs_stat for s in null_stat)) / (P + 1)),
           "table": R.sort_values("auroc").to_dict("records")}
    return out


if __name__ == "__main__":
    df = load()
    r4 = e4(df); r4["in_distribution"] = e4_indist(df); save("e4_length.json", r4)
    for n, v in r4["conditions"].items():
        print(f"{n:34s} off-diag AUROC {v['mean_off_auroc']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]  diff vs full {v['diff_vs_full']:+.3f} [{v['diff_ci95'][0]:+.3f},{v['diff_ci95'][1]:+.3f}]")
    print("per-pair full", {k: [round(x, 3) for x in v] for k, v in r4["full_per_pair_ci"].items()})
    print("in-dist", r4["in_distribution"])
    r5 = e5(df); save("e5_domain.json", r5)
    print({k: v for k, v in r5.items() if k != "table"})
    for r in r5["table"]:
        print(f"{r['category']:24s} nq={r['n_questions']:3d} AUROC {r['auroc']:.3f} [{r['ci95'][0]:.2f},{r['ci95'][1]:.2f}] p={r['p_perm']:.3f} holm={r['p_holm']:.3f}")
