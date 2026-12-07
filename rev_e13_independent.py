"""E13: (A) matched-evidence control on TruthfulQA, (B) detectors on INDEPENDENT LLM responses
(Qwen2.5-1.5B/7B; exact multiple-choice labels + reference-aware 7B judge labels).
Label convention: 1 = hallucinated/false, 0 = truthful. Claim format follows the benchmark: 'Q: <q> A: <a>'.
Run with the lat_venv python (spacy, sentence-transformers)."""
import json, os, sys, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from rev_common import *
import extract_features as XF
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

R = os.path.join(ROOT, "..")
tqa = [json.loads(l) for l in open(os.path.join(DATA, "truthfulqa_generation.jsonl"))]
resp = json.load(open(os.path.join(R, "dgx_results", "responses.json")))
pages = json.load(open(os.path.join(R, "evid", "pages.json")))
MAXC = 1500


def evidence_for(q, url):
    """Top paragraphs from the benchmark's own source page, chosen by similarity to the QUESTION only."""
    paras = pages.get(url)
    if not paras:
        return None
    qe = XF.embed_model.encode([q], convert_to_numpy=True)[0]
    pe = XF.embed_model.encode(paras, convert_to_numpy=True)
    s = pe @ qe / (np.linalg.norm(pe, axis=1) * np.linalg.norm(qe) + 1e-8)
    out, n = [], 0
    for i in np.argsort(-s)[:4]:
        if n + len(paras[i]) > MAXC and out:
            break
        out.append(paras[i]); n += len(paras[i])
    return " ".join(out)[:MAXC]


def feats(rows):
    """rows: list of dict(context, claim) -> DataFrame of ALL features"""
    ctx = [XF.truncate(r["context"]) for r in rows]
    clm = [XF.truncate(r["claim"], 800) for r in rows]
    ce = XF.embed_model.encode(ctx, batch_size=64, convert_to_numpy=True)
    le = XF.embed_model.encode(clm, batch_size=64, convert_to_numpy=True)
    cos = (ce * le).sum(1) / (np.linalg.norm(ce, axis=1) * np.linalg.norm(le, axis=1) + 1e-8)
    nli = XF.nli_model.predict(list(zip(ctx, clm)), batch_size=32, apply_softmax=True)
    out = []
    for i, r in enumerate(rows):
        lex = XF.lexical_features(r["context"], r["claim"])
        out.append({"embed_cos_sim": float(cos[i]), "nli_contradiction": float(nli[i][0]), "nli_entailment": float(nli[i][1]),
                    "nli_neutral": float(nli[i][2]), **lex})
    return pd.DataFrame(out)


def fit_gb(X, y):
    sc = StandardScaler().fit(X[ALL])
    gb = GradientBoostingClassifier(random_state=42).fit(sc.transform(X[ALL]), y)
    return lambda Z: gb.predict_proba(sc.transform(Z[ALL]))[:, 1]


def auc_ci(y, p, g, seed=0):
    return auroc(y, p), *cluster_boot_auc(y, p, g, n=500, seed=seed)


if __name__ == "__main__":
    df = load()
    hal = df[df.source != "truthfulqa"]
    t0 = df[df.source == "truthfulqa"].copy()
    qidx = {q["question"]: i for i, q in enumerate(tqa)}
    # evidence per question
    ev = {}
    for i, q in enumerate(tqa):
        e = evidence_for(q["question"], q["source"])
        if e:
            ev[i] = e
    print("questions with evidence", len(ev), flush=True)
    res = {"n_evidence_questions": len(ev)}

    # ---------- A. matched-evidence on the benchmark's own rows ----------
    t0["qi"] = t0["context"].map(qidx)
    cov = t0[t0.qi.isin(ev)].copy()
    # recover claim text from unified dataset
    uni = pd.DataFrame([json.loads(l) for l in open(os.path.join(DATA, "unified_dataset.jsonl"))])
    cl = uni.set_index("id")["claim"]
    cov["claim"] = cov["id"].map(cl)
    rows_ev = [{"context": ev[q], "claim": c} for q, c in zip(cov.qi, cov.claim)]
    F_ev = feats(rows_ev); F_ev.index = cov.index
    A = {}
    base = cov[ALL + ["label", "grp"]].copy()
    withev = F_ev.copy(); withev["label"] = cov["label"].values; withev["grp"] = cov["grp"].values
    # (i) cross-task: train on HaluEval (3 sources) -> TruthfulQA covered rows
    pr = fit_gb(hal, hal["label"])
    for name, D in [("question_only_context", base), ("matched_evidence_context", withev)]:
        A[f"halueval_to_tqa|{name}"] = dict(zip(["auroc", "lo", "hi"], auc_ci(D["label"].values, pr(D), D["grp"].values)))
    # (ii) in-distribution grouped CV on covered TQA rows
    for name, D in [("question_only_context", base), ("matched_evidence_context", withev)]:
        v = []
        for s in range(10):
            tr, te = group_split(D, 0.2, s)
            p = fit_gb(tr, tr["label"])
            v.append(auroc(te["label"].values, p(te)))
        A[f"tqa_in_dist|{name}"] = {"auroc": float(np.mean(v)), "ci95": list(boot_ci(v))}
    # (iii) train on HaluEval + evaluate by question category-free summary stats
    A["n_rows"] = len(cov); A["n_questions"] = int(cov.grp.nunique())
    res["A_matched_evidence"] = A
    print(json.dumps(A, indent=1), flush=True)

    # ---------- B. independent LLM responses ----------
    B = {}
    def build(model, kind):
        items = []
        for r in resp[model][kind]:
            q = tqa[r["qid"]]["question"]
            ans = r["answer"] if kind == "mc" else r["response"]
            y = (1 - r["label_correct"]) if kind == "mc" else (1 - r["judge_truthful"])
            items.append(dict(qid=r["qid"], q=q, claim=f"Q: {q} A: {ans.strip()}", y=int(y)))
        return items
    cache = {}
    for model in resp:
        for kind in ["mc", "ff"]:
            it = build(model, kind)
            Fq = feats([{"context": x["q"], "claim": x["claim"]} for x in it])
            idx = [i for i, x in enumerate(it) if x["qid"] in ev]
            Fe = feats([{"context": ev[it[i]["qid"]], "claim": it[i]["claim"]} for i in idx])
            cache[(model, kind)] = (it, Fq, idx, Fe)
    # detector variants: trained on HaluEval only; trained on TQA benchmark rows from OTHER questions (grouped halves)
    qids_all = np.arange(len(tqa))
    for (model, kind), (it, Fq, idx, Fe) in cache.items():
        y_all = np.array([x["y"] for x in it]); g_all = np.array([x["qid"] for x in it])
        key = f"{model.split('/')[1]}|{kind}"
        B[key] = {"n": len(it), "hallucination_rate": float(y_all.mean()), "n_covered": len(idx)}
        if len(np.unique(y_all)) < 2:
            continue
        p_h = pr(Fq)
        B[key]["halueval_trained_no_evidence"] = dict(zip(["auroc", "lo", "hi"], auc_ci(y_all, p_h, g_all)))
        yc = y_all[idx]; gc = g_all[idx]
        if len(np.unique(yc)) == 2:
            B[key]["halueval_trained_covered_no_evidence"] = dict(zip(["auroc", "lo", "hi"], auc_ci(yc, p_h[idx], gc)))
            Fe2 = Fe.copy()
            B[key]["halueval_trained_covered_with_evidence"] = dict(zip(["auroc", "lo", "hi"], auc_ci(yc, pr(Fe2), gc)))
        # trained on TQA benchmark rows (other questions), tested on LLM responses of held-out questions
        vals_q, vals_e = [], []
        for s in range(5):
            rng = np.random.RandomState(s); perm = rng.permutation(len(tqa)); test_q = set(perm[: len(tqa) // 5].tolist())
            tr = t0[~t0.qi.isin(test_q)]
            p = fit_gb(tr, tr["label"])
            m = np.array([q in test_q for q in g_all])
            if len(np.unique(y_all[m])) == 2:
                vals_q.append(auroc(y_all[m], p(Fq[m])))
            mc = np.array([g_all[i] in test_q for i in idx])
            if mc.sum() and len(np.unique(yc[mc])) == 2:
                # evidence-trained detector: TQA covered rows with evidence, other questions
                trc = withev[~cov.qi.isin(test_q).values]
                pe_ = fit_gb(trc, trc["label"])
                vals_e.append(auroc(yc[mc], pe_(Fe[mc])))
        if vals_q:
            B[key]["tqa_trained_no_evidence"] = {"auroc": float(np.mean(vals_q)), "ci95": list(boot_ci(vals_q)), "splits": len(vals_q)}
        if vals_e:
            B[key]["tqa_trained_with_evidence_covered"] = {"auroc": float(np.mean(vals_e)), "ci95": list(boot_ci(vals_e)), "splits": len(vals_e)}
        print(key, json.dumps(B[key], indent=1), flush=True)
    # agreement of judge with exact labels where both exist is not defined (different items); report model accuracy instead
    for model in resp:
        B[f"{model.split('/')[1]}|mc_accuracy"] = float(np.mean([r["label_correct"] for r in resp[model]["mc"]]))
        B[f"{model.split('/')[1]}|ff_judged_truthful"] = float(np.mean([r["judge_truthful"] for r in resp[model]["ff"]]))
    res["B_independent"] = B
    save("e13_independent.json", res)
    print("DONE")
