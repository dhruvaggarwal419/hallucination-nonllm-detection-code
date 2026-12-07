"""E6: inference latency / cost of each pipeline stage (CPU, batch=1 and batch=32)."""
import sys, time, json, copy, platform
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import *
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import extract_features as ef  # loads models once
from asg_model import AdaptiveSignalGatingV2
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

df = load()
rng = np.random.RandomState(0)
sub = df.groupby("source", group_keys=False).apply(lambda g: g.sample(75, random_state=0)).reset_index(drop=True)
ctx = [ef.truncate(c) for c in sub["context"]]
clm_raw = [json.loads(l) for l in open(os.path.join(DATA, "unified_dataset.jsonl"))]
cm = {r["id"]: r["claim"] for r in clm_raw}
clm = [ef.truncate(cm[i], 800) for i in sub["id"]]
n = len(sub)
def t(f, reps=1):
    t0 = time.perf_counter(); [f() for _ in range(reps)]; return (time.perf_counter() - t0) / reps
res = {"hardware": platform.machine() + " Apple M4 CPU (10 cores), no GPU", "n_examples": n}
# warmup
ef.embed_model.encode(ctx[:4]); ef.nli_model.predict(list(zip(ctx[:4], clm[:4])))
res["embed_ms_per_ex_b1"] = 1000 * t(lambda: [ef.embed_model.encode([c, k]) for c, k in zip(ctx, clm)]) / n
res["embed_ms_per_ex_b32"] = 1000 * t(lambda: (ef.embed_model.encode(ctx, batch_size=32), ef.embed_model.encode(clm, batch_size=32))) / n
pairs = list(zip(ctx, clm))
res["nli_ms_per_ex_b1"] = 1000 * t(lambda: [ef.nli_model.predict([p], apply_softmax=True) for p in pairs]) / n
res["nli_ms_per_ex_b32"] = 1000 * t(lambda: ef.nli_model.predict(pairs, batch_size=32, apply_softmax=True)) / n
res["lexical_incl_spacy_ms_per_ex"] = 1000 * t(lambda: [ef.lexical_features(c, k) for c, k in zip(ctx, clm)]) / n
# classifiers
tr = df[df.source == "halueval_qa"]
sc = StandardScaler().fit(tr[ALL]); X = sc.transform(sub[ALL])
gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"])
res["gbdt_predict_ms_per_ex"] = 1000 * t(lambda: gb.predict_proba(X), 20) / n
res["gbdt_train_s_3000ex"] = t(lambda: GradientBoostingClassifier(random_state=42).fit(sc.transform(tr[ALL]), tr["label"]))
asg = AdaptiveSignalGatingV2()
res["asg_train_s_3000ex"] = t(lambda: asg.fit(tr, tr["label"]))
res["asg_predict_ms_per_ex"] = 1000 * t(lambda: asg.predict_proba(sub), 20) / n
shots = df[df.source == "truthfulqa"].sample(100, random_state=0)
def recal():
    g = copy.deepcopy(asg); g.recalibrate(shots, shots["label"])
res["gate_recalibration_s_k100"] = t(recal, 5)
res["total_ms_per_ex_b32_all_stages"] = res["embed_ms_per_ex_b32"] + res["nli_ms_per_ex_b32"] + res["lexical_incl_spacy_ms_per_ex"] + res["gbdt_predict_ms_per_ex"]
res["models"] = {"embedding": "sentence-transformers/all-MiniLM-L6-v2 (22.7M params)", "nli": "cross-encoder/nli-deberta-v3-small (~142M params)"}
save("e6_latency.json", res)
print(json.dumps(res, indent=1))
