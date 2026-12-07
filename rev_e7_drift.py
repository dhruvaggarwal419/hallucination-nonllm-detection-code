"""E7: temporal-drift re-analysis with proxy-label caveats: re-derive labels from two dated FreshQA
snapshots, threshold sensitivity, baselines, CIs, and an annotation sheet for human audit."""
import sys, re, json, itertools
import numpy as np, pandas as pd, spacy
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sentence_transformers import SentenceTransformer, CrossEncoder
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from rev_common import OUT, save, boot_ci
D = __file__.rsplit("/code/", 1)[0].rsplit("/Hallucination_Survey", 1)[0] + "/drift/"

def load(p):
    df = pd.read_csv(p, skiprows=2)
    df = df[pd.to_numeric(df["id"], errors="coerce").notna()].copy()
    df["question"] = df["question"].astype(str).str.strip()
    return df
old, new = load(D + "feb2024.csv"), load(D + "apr2026.csv")
m = old.merge(new, on="question", suffixes=("_old", "_new"))
print("rows old/new", len(old), len(new), "exact-text matches", len(m))
m = m[(m["fact_type_new"].isin(["slow-changing", "fast-changing"])) & (m["false_premise_new"].astype(str).str.upper() == "FALSE")
      & (m["false_premise_old"].astype(str).str.upper() == "FALSE")].copy()
print("slow/fast non-false-premise present in both:", len(m))
m["a_old"] = m["answer_0_old"].fillna("").astype(str); m["a_new"] = m["answer_0_new"].fillna("").astype(str)
emb = SentenceTransformer("all-MiniLM-L6-v2"); nli = CrossEncoder("cross-encoder/nli-deberta-v3-small")
eo, en = emb.encode(m.a_old.tolist(), normalize_embeddings=True), emb.encode(m.a_new.tolist(), normalize_embeddings=True)
m["sim"] = (eo * en).sum(1)
pr = nli.predict(list(zip(m.a_old, m.a_new)), apply_softmax=True)   # [contradiction, entailment, neutral]
m["ent_fwd"] = pr[:, 1]
pr2 = nli.predict(list(zip(m.a_new, m.a_old)), apply_softmax=True); m["ent_bwd"] = pr2[:, 1]
m["ent_min"] = np.minimum(m.ent_fwd, m.ent_bwd)
m["exact_same"] = (m.a_old.str.lower().str.strip() == m.a_new.str.lower().str.strip())

# ---- features (re-implementation: 17 cheap question-surface features)
nlp = spacy.load("en_core_web_sm")
ROLE = r"\b(president|prime minister|ceo|chancellor|governor|mayor|king|queen|leader|chairman|secretary|speaker|coach|manager|director|champion)\b"
SUP = r"\b(latest|current|currently|most recent|newest|recent|now|today|this year|last|upcoming|next)\b"
REC = r"\b(record|champion|reigning|richest|largest|tallest|highest|most|best|top|winner|won)\b"
def feats(q):
    d = nlp(q); ql = q.lower(); w = ql.split()
    ents = [e.label_ for e in d.ents]
    return [bool(re.search(ROLE, ql)), len(re.findall(SUP, ql)), bool(re.search(REC, ql)), len(ents),
            ents.count("PERSON"), ents.count("ORG"), ents.count("GPE"), ents.count("DATE"),
            bool(re.search(r"\b(19|20)\d\d\b", q)), len(w), w[0] == "what", w[0] == "who", w[0] == "when",
            w[0] == "how", w[0] == "which", bool(re.search(r"\d", q)), bool(re.search(r"\b(this year|today|currently|now)\b", ql))]
FN = ["role_noun", "n_superlative", "record_word", "n_ents", "n_person", "n_org", "n_gpe", "n_date", "has_year", "q_len",
      "wh_what", "wh_who", "wh_when", "wh_how", "wh_which", "has_number", "now_words"]
X = np.array([feats(q) for q in m.question], float)

def cv_auc(X, y, reps=20, make=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))):
    vals = []
    for r in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        vals.append(roc_auc_score(y, p))
    return float(np.mean(vals)), list(boot_ci(vals)) if False else [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

out = {"n_old": len(old), "n_new": len(new), "n_exact_matches": int(len(old.merge(new, on="question"))), "n_slow_fast_nfp": len(m),
       "snapshots": {"old": "FreshQA Feb 26, 2024", "new": "FreshQA April 21, 2026 (latest listed in the FreshQA repository README at time of analysis)"}}
fast = (m.fact_type_new == "fast-changing").values.astype(float)
# ---- main labels at the paper's thresholds
y = ((m.sim < 0.5) & (m.ent_fwd < 0.3)).values.astype(int)
out["paper_rule"] = {"n_drift": int(y.sum()), "rate": float(y.mean()), "rate_fast": float(y[fast == 1].mean()), "rate_slow": float(y[fast == 0].mean())}
out["answers_textually_identical_pct"] = float(m.exact_same.mean())
# ---- sensitivity grid
grid = []
for st, et in itertools.product([0.4, 0.5, 0.6, 0.7], [0.1, 0.2, 0.3, 0.5]):
    for rule in ["AND", "OR"]:
        yy = (((m.sim < st) & (m.ent_fwd < et)) if rule == "AND" else ((m.sim < st) | (m.ent_fwd < et))).values.astype(int)
        if 15 <= yy.sum() <= len(yy) - 15:
            a, ci = cv_auc(X, yy, reps=5)
            grid.append({"sim_thr": st, "ent_thr": et, "rule": rule, "n_drift": int(yy.sum()), "rate": float(yy.mean()), "auroc": a, "ci95": ci,
                         "label_agreement_with_paper_rule": float((yy == y).mean())})
out["sensitivity"] = grid
# direction variants
for name, col in [("ent_bwd", m.ent_bwd), ("ent_min", m.ent_min)]:
    yy = ((m.sim < 0.5) & (col < 0.3)).values.astype(int)
    out[f"rule_{name}"] = {"n_drift": int(yy.sum()), "agreement_with_fwd": float((yy == y).mean())}
# ---- Tier 2: question-only features predicting proxy drift; baselines
a, ci = cv_auc(X, y, reps=20); out["tier2_logreg_17feat"] = {"auroc": a, "ci95_across_cv_repeats": ci}
# paired bootstrap-style CI over questions for a single OOF prediction
def oof(Xm, yy, seed=0, make=lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))):
    p = np.zeros(len(yy))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xm, yy):
        p[te] = make().fit(Xm[tr], yy[tr]).predict_proba(Xm[te])[:, 1]
    return p
p = oof(X, y); rng = np.random.RandomState(0)
bs = [roc_auc_score(y[i], p[i]) for i in (rng.randint(0, len(y), len(y)) for _ in range(2000)) if len(set(y[i])) == 2]
out["tier2_logreg_17feat"]["auroc_one_oof"] = float(roc_auc_score(y, p)); out["tier2_logreg_17feat"]["ci95_bootstrap_questions"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
out["baseline_fact_type_only(FreshQA label)"] = {"auroc": float(roc_auc_score(y, fast))}
out["baseline_has_year_only"] = {"auroc": float(roc_auc_score(y, X[:, FN.index("has_year")]))}
out["baseline_q_len_only"] = {"auroc": cv_auc(X[:, [FN.index("q_len")]], y, reps=5)[0]}
def tfidf_auc():
    vals = []
    for r in range(5):
        pp = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(X, y):
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit(m.question.values[tr])
            pp[te] = LogisticRegression(max_iter=1000, C=1.0).fit(v.transform(m.question.values[tr]), y[tr]).predict_proba(v.transform(m.question.values[te]))[:, 1]
        vals.append(roc_auc_score(y, pp))
    return float(np.mean(vals))
out["baseline_tfidf_lexical"] = {"auroc": tfidf_auc()}
# within fact type (does the signal beat the coarse category?)
for ft in ["fast-changing", "slow-changing"]:
    idx = (m.fact_type_new == ft).values
    if len(set(y[idx])) == 2:
        out[f"tier2_logreg_within_{ft}"] = {"n": int(idx.sum()), "auroc": cv_auc(X[idx], y[idx], reps=10)[0]}
# ---- annotation sheet (blind: no proxy label shown), balanced draw
rng = np.random.RandomState(7)
pos = m[y == 1].sample(min(30, y.sum()), random_state=1); neg = m[y == 0].sample(30, random_state=1)
sheet = pd.concat([pos, neg]).sample(frac=1, random_state=3)[["question", "a_old", "a_new"]].reset_index(drop=True)
sheet.insert(0, "item", range(1, len(sheet) + 1))
for c in ["annotator1_truth_changed(Y/N/unclear)", "annotator1_reworded_only(Y/N)", "annotator2_truth_changed(Y/N/unclear)", "annotator2_reworded_only(Y/N)", "notes"]:
    sheet[c] = ""
sheet.to_csv(OUT + "/drift_annotation_sheet_BLIND.csv", index=False)
pd.concat([pos, neg])[["question", "a_old", "a_new", "sim", "ent_fwd"]].assign(proxy_label=[1] * len(pos) + [0] * len(neg)).to_csv(OUT + "/drift_annotation_key_DO_NOT_SHARE.csv", index=False)
m[["question", "fact_type_new", "a_old", "a_new", "sim", "ent_fwd", "ent_bwd"]].assign(proxy_drift=y).to_csv(OUT + "/drift_labels_all267.csv", index=False)
# ---- Hanley-McNeil CI for the n=23 live-retrieval AUROC (raw scores not available)
def hm(A, n1, n0):
    Q1 = A / (2 - A); Q2 = 2 * A * A / (1 + A)
    se = np.sqrt((A * (1 - A) + (n1 - 1) * (Q1 - A * A) + (n0 - 1) * (Q2 - A * A)) / (n1 * n0))
    return [max(0, A - 1.96 * se), min(1, A + 1.96 * se)], se
ci23, se23 = hm(0.875, 15, 8)
out["live_retrieval_n23_hanley_mcneil"] = {"auroc": 0.875, "n_pos": 15, "n_neg": 8, "se": float(se23), "ci95": ci23,
    "note": "approximate CI from reported AUROC and class sizes; raw scores of the 23 items were not retained in the files available for this revision"}
out["tier1_note"] = "Tier-1 (FreshQA temporal sensitivity) features were re-implemented; see code. Numbers may differ slightly from v2."
save("e7_drift.json", out)
print(json.dumps({k: v for k, v in out.items() if k != "sensitivity"}, indent=1))
print(pd.DataFrame(grid).to_string())
