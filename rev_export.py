"""Export split manifests (P1 seeds 0-19, P2 seeds 0-9) and out-of-fold predictions."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
df = load(); os.makedirs(f"{OUT}/splits", exist_ok=True)
for s in range(20):
    tr, te = group_split(df, 0.2, s)
    pd.DataFrame({"id": df["id"], "source": df["source"], "group": df["grp"].str.split("\\|\\|").str[0] + "||" + pd.util.hash_pandas_object(df["grp"], index=False).astype(str),
                  "partition": np.where(df["grp"].isin(set(te["grp"])), "test", "train")}).to_csv(f"{OUT}/splits/P1_group_split_seed{s}.csv", index=False)
rows = []
for s in range(10):
    for src in SOURCES:
        tr, ev = group_split(df[df.source == src], 0.2, s)
        rows += [(s, src, i, "train") for i in tr["id"]] + [(s, src, i, "eval") for i in ev["id"]]
pd.DataFrame(rows, columns=["seed", "source", "id", "partition"]).to_csv(f"{OUT}/splits/P2_per_source_split_seeds0-9.csv", index=False)
oof = np.zeros(len(df))
for rep in range(3):
    ug = df["grp"].unique(); rs = np.random.RandomState(rep); rs.shuffle(ug)
    fold = df["grp"].map({g: i % 5 for i, g in enumerate(ug)}).values
    for k in range(5):
        tr, te = df[fold != k], df[fold == k]; sc = StandardScaler().fit(tr[ALL])
        oof[te.index] += GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"]).predict_proba(sc.transform(te[ALL]))[:, 1] / 3
pd.DataFrame({"id": df["id"], "source": df["source"], "category": df["category"], "label": df["label"], "gbdt_oof_prob": oof}).to_csv(f"{OUT}/oof_predictions_gbdt.csv", index=False)
print("exported")
