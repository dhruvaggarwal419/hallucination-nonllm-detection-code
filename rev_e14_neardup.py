"""E14: semantic near-duplicate audit (Reviewer 4, point 1).
Groups = questions/documents. For each seed's grouped split, find test groups that have a near-duplicate
(MiniLM cosine >= tau) among TRAIN groups, count them, and re-evaluate after REMOVING those train groups.
Also counts near-duplicate group pairs across different sources. Run with lat_venv python."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from rev_common import *
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

TAUS = [0.80, 0.90, 0.95]

if __name__ == "__main__":
    df = load()
    g = df.drop_duplicates("grp")[["grp", "source", "context"]].reset_index(drop=True)
    m = SentenceTransformer("all-MiniLM-L6-v2")
    E = m.encode([c[:2000] for c in g.context], batch_size=64, convert_to_numpy=True, normalize_embeddings=True)
    S = E @ E.T
    np.fill_diagonal(S, -1)
    out = {"n_groups": len(g), "by_source": g.source.value_counts().to_dict()}
    src = g.source.values
    out["pairs"] = {}
    for tau in TAUS:
        iu = np.triu_indices(len(g), 1)
        hit = S[iu] >= tau
        a, b = iu[0][hit], iu[1][hit]
        same = int((src[a] == src[b]).sum()); cross = int((src[a] != src[b]).sum())
        out["pairs"][str(tau)] = {"same_source_pairs": same, "cross_source_pairs": cross,
                                  "groups_with_a_neighbour": int(len(set(a) | set(b))),
                                  "frac_groups_with_neighbour": len(set(a) | set(b)) / len(g)}
    gi = {k: i for i, k in enumerate(g.grp)}
    # in-distribution grouped split with near-dup removal from TRAIN
    res = {str(t): {"auroc_full": [], "auroc_removed": [], "n_test_with_dup": [], "n_removed_train_groups": [], "tqa_full": [], "tqa_removed": []} for t in TAUS}
    for seed in range(10):
        tr, te = group_split(df, 0.2, seed)
        te_g = np.array([gi[x] for x in te.grp.unique()]); tr_g = np.array([gi[x] for x in tr.grp.unique()])
        sc = StandardScaler().fit(tr[ALL])
        gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"])
        p = gb.predict_proba(sc.transform(te[ALL]))[:, 1]
        tm = (te.source == "truthfulqa").values
        base = auroc(te.label.values, p); base_t = auroc(te.label.values[tm], p[tm])
        Ste = S[np.ix_(te_g, tr_g)]
        for tau in TAUS:
            near_tr = tr_g[(Ste >= tau).any(0)]
            n_te_dup = int((Ste >= tau).any(1).sum())
            drop = set(g.grp.values[near_tr])
            tr2 = tr[~tr.grp.isin(drop)]
            sc2 = StandardScaler().fit(tr2[ALL])
            gb2 = GradientBoostingClassifier(random_state=42).fit(sc2.transform(tr2[ALL]), tr2["label"])
            p2 = gb2.predict_proba(sc2.transform(te[ALL]))[:, 1]
            r = res[str(tau)]
            r["auroc_full"].append(base); r["auroc_removed"].append(auroc(te.label.values, p2))
            r["tqa_full"].append(base_t); r["tqa_removed"].append(auroc(te.label.values[tm], p2[tm]))
            r["n_test_with_dup"].append(n_te_dup); r["n_removed_train_groups"].append(len(drop))
    out["split_reeval"] = {t: {k: {"mean": float(np.mean(v)), "ci95": list(boot_ci(v))} for k, v in r.items()} for t, r in res.items()}
    save("e14_neardup.json", out)
    print(json.dumps(out, indent=1))
