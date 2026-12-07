"""Tier 1 (FreshQA temporal sensitivity) with the re-implemented 17 surface features."""
import sys, re, json, numpy as np, pandas as pd, spacy
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import save
import os
D = os.environ.get("PROJECT_DIR", ".") + "/drift/"
df = pd.read_csv(D + "feb2024.csv", skiprows=2); df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
nlp = spacy.load("en_core_web_sm")
ROLE = r"\b(president|prime minister|ceo|chancellor|governor|mayor|king|queen|leader|chairman|secretary|speaker|coach|manager|director|champion)\b"
SUP = r"\b(latest|current|currently|most recent|newest|recent|now|today|this year|last|upcoming|next)\b"
REC = r"\b(record|champion|reigning|richest|largest|tallest|highest|most|best|top|winner|won)\b"
def feats(q):
    d = nlp(q); ql = q.lower(); w = ql.split(); ents = [e.label_ for e in d.ents]
    return [bool(re.search(ROLE, ql)), len(re.findall(SUP, ql)), bool(re.search(REC, ql)), len(ents), ents.count("PERSON"), ents.count("ORG"), ents.count("GPE"), ents.count("DATE"),
            bool(re.search(r"\b(19|20)\d\d\b", q)), len(w), w[0] == "what", w[0] == "who", w[0] == "when", w[0] == "how", w[0] == "which", bool(re.search(r"\d", q)), bool(re.search(r"\b(this year|today|currently|now)\b", ql))]
X = np.array([feats(str(q)) for q in df.question], float)
def cv(X, y, multi=False, reps=20):
    v = []
    for r in range(reps):
        if multi:
            p = np.zeros(len(y), int)
        else:
            p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X[tr], y[tr])
            p[te] = m.predict(X[te]) if multi else m.predict_proba(X[te])[:, 1]
        v.append((p == y).mean() if multi else roc_auc_score(y, p))
    return float(np.mean(v)), [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
ft = df.fact_type.values; sens = (ft != "never-changing").astype(int); fp = (df.false_premise.astype(str).str.upper() == "TRUE").astype(int).values
out = {"n": len(df), "never_vs_sensitive": {"auroc": cv(X, sens), "majority_acc": float(max(sens.mean(), 1 - sens.mean()))},
       "three_way": {"acc": cv(X, pd.factorize(ft)[0], multi=True), "majority_acc": float(pd.Series(ft).value_counts(normalize=True).max())},
       "false_premise": {"auroc": cv(X, fp), "majority_acc": float(max(fp.mean(), 1 - fp.mean()))}}
save("e7b_tier1.json", out); print(json.dumps(out, indent=1))
