import json, os, numpy as np
R = os.path.expanduser("~/research/hall-revision/Hallucination_Survey/results_rev/")
J = lambda n: json.load(open(R + n))
e1, e2, e3, e4, e5, e6, e7 = [J(f) for f in ["e1_in_distribution.json", "e2_cross_task.json", "e3_fewshot.json", "e4_length.json", "e5_domain.json", "e6_latency.json", "e7_drift.json"]]
f3 = lambda x: f"{x:.3f}"
ci = lambda m, c: f"{m:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
T = []
def table(label, caption, colspec, header, rows, small=True):
    s = ["\\begin{table}[htbp]\\centering" + ("\\small" if small else ""), f"\\caption{{{caption}}}\\label{{{label}}}",
         f"\\begin{{tabular}}{{{colspec}}}\\hline", " & ".join(header) + " \\\\ \\hline"]
    s += [" & ".join(r) + " \\\\ \\hline" for r in rows]
    s += ["\\end{tabular}", "\\end{table}", ""]
    T.append("\n".join(s))
nm = {"embedding_only": "Embedding only", "nli_only": "NLI only", "lexical_only": "Lexical only", "static_logreg": "Static fusion (LogReg)", "static_gbdt": "Static fusion (GBDT)", "asg": "Adaptive Signal Gating"}
rows = []
for k, n in nm.items():
    a, b = e1["random"][k]["auroc"], e1["grouped"][k]
    rows.append([n, f"{a['mean']:.3f}", ci(b["auroc"]["mean"], b["auroc"]["ci95"]), f3(b["f1"]["mean"]), f3(b["acc"]["mean"])])
table("tab:indist", "In-distribution results over 20 repeated 80/20 splits (mean and 95\\% bootstrap interval over splits). The random split is the protocol of the earlier version. The group split keeps every question or document in one partition. Split seeds are 0 to 19.", "|l|c|c|c|c|",
      ["Method", "AUROC (random split)", "AUROC (group split)", "F1 (group)", "Accuracy (group)"], rows)
pg = e1["paired_grouped"]
rows = [["GBDT minus LogReg", ci(pg["static_gbdt-static_logreg"]["mean"], pg["static_gbdt-static_logreg"]["ci95"]), f"{pg['static_gbdt-static_logreg']['frac_seeds_positive']:.2f}"],
        ["GBDT minus ASG", ci(pg["static_gbdt-asg"]["mean"], pg["static_gbdt-asg"]["ci95"]), f"{pg['static_gbdt-asg']['frac_seeds_positive']:.2f}"],
        ["ASG minus LogReg", ci(pg["asg-static_logreg"]["mean"], pg["asg-static_logreg"]["ci95"]), f"{pg['asg-static_logreg']['frac_seeds_positive']:.2f}"]]
table("tab:paired", "Paired AUROC differences on the same 20 group splits.", "|l|c|c|", ["Comparison", "Mean difference [95\\% CI]", "Fraction of splits positive"], rows)
rows = []
for mod, n in [("gbdt", "Static fusion (GBDT)"), ("asg", "ASG")]:
    rows.append([n, ci(e2[f"{mod}_diag_auroc"]["mean"], e2[f"{mod}_diag_auroc"]["ci95"]), ci(e2[f"{mod}_off_auroc"]["mean"], e2[f"{mod}_off_auroc"]["ci95"]), f3(e2[f"{mod}_diag_f1"]["mean"]), f3(e2[f"{mod}_off_f1"]["mean"])])
table("tab:cross", "Cross-task summary with train and test partitions kept disjoint on the diagonal (10 split seeds). Diagonal: trained on 80\\% of the question groups of one source and tested on the other 20\\%. Off-diagonal: trained on the 80\\% part of one source and tested on the held-out 20\\% of another source (12 pairs).", "|l|c|c|c|c|",
      ["Method", "AUROC diagonal", "AUROC off-diagonal", "F1 diagonal", "F1 off-diagonal"], rows)
ppc = e4["full_per_pair_ci"]
rows = [[p.replace("halueval_", "").replace("->", " $\\rightarrow$ "), f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"] for p, v in ppc.items()]
table("tab:pairs", "Static-fusion (GBDT) off-diagonal AUROC per transfer pair. The model is trained on the whole source and scored on the whole target. Intervals come from a bootstrap that resamples whole questions or documents (300 resamples). Pairs whose interval lies below 0.5 are ranked in the wrong direction on average.", "|l|c|", ["Train $\\rightarrow$ test", "AUROC [95\\% CI]"], rows)
S = e3["summary"]; P = e3["paired_vs_gate"]
meth = [("asg_zero", "ASG, zero-shot", 0), ("gbdt_zero", "Static GBDT, zero-shot", 0), ("lr_zero", "Static LogReg, zero-shot", 0)]
names = {"asg_gate_recal": "ASG gate recalibration (proposed)", "asg_intercept": "ASG probability, intercept shift", "asg_temperature": "ASG probability, temperature", "asg_platt": "ASG probability, Platt (slope and intercept)",
         "frozen_experts_stacker": "Frozen experts, re-weighted by logistic regression", "static_lr_platt": "Static LogReg, Platt recalibration", "static_gbdt_platt": "Static GBDT, Platt recalibration",
         "static_lr_pooled": "Static LogReg, retrained on source plus shots", "target_only_lr": "Target-only LogReg on the shots", "target_only_gbdt": "Target-only GBDT on the shots"}
rows = []
for key, n, _ in meth:
    v = S[f"{key}|k=0"]; rows.append([n, "0", f3(v["auroc"]["mean"]), f3(v["f1"]["mean"]), f3(v["brier"]["mean"]), f3(v["ece"]["mean"])])
for k in [50, 100]:
    for key, n in names.items():
        v = S[f"{key}|k={k}"]; rows.append([n, str(k), f3(v["auroc"]["mean"]), f3(v["f1"]["mean"]), f3(v["brier"]["mean"]), f3(v["ece"]["mean"])])
table("tab:fewshot", "Adaptation methods under identical target-label budgets, mean over 12 transfer pairs, 5 split seeds and 5 independent shot draws per pair and budget. All methods use the same group-disjoint evaluation sets. ECE: expected calibration error with 10 bins. Lower Brier and ECE are better.", "|l|c|c|c|c|c|",
      ["Method", "k", "AUROC", "F1", "Brier", "ECE"], rows)
rows = []
for k in [50, 100]:
    for m in ["asg_zero", "asg_platt", "frozen_experts_stacker", "static_lr_pooled", "target_only_lr"]:
        key = f"asg_gate_recal-minus-{m}|k={k}"; v = P[key]
        rows.append([str(k), {"asg_zero": "ASG zero-shot", "asg_platt": "ASG + Platt", "frozen_experts_stacker": "Frozen-expert stacker", "static_lr_pooled": "Static LogReg retrained", "target_only_lr": "Target-only LogReg"}[m],
                     ci(v["mean_diff"], v["ci95_over_pairs"]), f"{v['wilcoxon_p']:.3f}", f"{v['pairs_gate_better']}/{v['n_pairs']}"])
table("tab:paired_fs", "AUROC of gate recalibration minus each alternative (positive means gate recalibration is better). Intervals are bootstrap intervals over the 12 transfer pairs, and p is a two-sided Wilcoxon signed-rank test over the same pairs. Pairs are not independent, so the p-values are indicative only.", "|c|l|c|c|c|", ["k", "Alternative", "Mean difference [95\\% CI]", "p", "Pairs won"], rows)
C = e4["conditions"]
lab = {"full": "All 12 features (reference)", "drop_len_ratio": "Remove length ratio", "drop_len_ratio+n_entities": "Remove length ratio and entity count", "len_ratio_rank_within_source": "Length ratio rank-normalised within each source",
       "all_feats_zscore_within_source": "All features standardised within each source", "length_only(len_ratio)": "Length ratio only", "length_only(3 len feats)": "Three length features only", "LOFO:nli_entailment": "Remove NLI entailment (comparison)", "LOFO:embed_cos_sim": "Remove embedding similarity (comparison)", "LOFO:unigram_overlap": "Remove unigram overlap (comparison)"}
rows = [[lab[k], ci(C[k]["mean_off_auroc"], C[k]["ci95"]), f"{C[k]['diff_vs_full']:+.3f} [{C[k]['diff_ci95'][0]:+.3f}, {C[k]['diff_ci95'][1]:+.3f}]"] for k in lab]
table("tab:length", "Interventions on length features. Static-fusion GBDT, off-diagonal AUROC averaged over the 12 pairs, with intervals from a question-level bootstrap with shared resamples across rows.", "|l|c|c|", ["Feature set", "Off-diagonal AUROC [95\\% CI]", "Change vs. reference [95\\% CI]"], rows)
ind = e4["in_distribution"]
rows = [[n, ci(ind[k]["mean"], ind[k]["ci95"])] for k, n in [("full", "All 12 features"), ("drop_len_ratio", "Remove length ratio"), ("length_only", "Length ratio only"), ("length_3", "Three length features only")]]
table("tab:length_id", "In-distribution AUROC of the same feature sets on 10 group splits (static-fusion GBDT).", "|l|c|", ["Feature set", "AUROC [95\\% CI]"], rows)
tb = e5["table"]; byn = {r["category"]: r for r in tb}
pick = [r["category"] for r in tb[:4]] + ["Health", "Law", "Misconceptions"] + [r["category"] for r in tb[-4:]]
rows = [[c, str(byn[c]["n_questions"]), f"{byn[c]['auroc']:.3f} [{byn[c]['ci95'][0]:.2f}, {byn[c]['ci95'][1]:.2f}]", f"{byn[c]['p_perm']:.3f}", f"{byn[c]['p_holm']:.3f}"] for c in pick]
table("tab:domain", f"Per-category AUROC on TruthfulQA from out-of-fold predictions for all 817 questions (static-fusion GBDT; {e5['n_categories_tested']} categories with at least 8 questions; the four lowest, the four highest and three reference categories are shown, and the full table is in the supplementary file). Intervals resample questions. p: permutation test against the overall TruthfulQA AUROC of {e5['overall_tqa_oof_auroc']:.3f}. Holm: adjusted for {e5['n_categories_tested']} comparisons.", "|l|c|c|c|c|",
      ["Category", "Questions", "AUROC [95\\% CI]", "p", "Holm p"], rows)
rows = [[n, f"{e6[k]:.1f}"] for k, n in [("embed_ms_per_ex_b1", "MiniLM embedding, batch 1 (ms per example)"), ("embed_ms_per_ex_b32", "MiniLM embedding, batch 32 (ms per example)"), ("nli_ms_per_ex_b1", "DeBERTa NLI cross-encoder, batch 1 (ms per example)"), ("nli_ms_per_ex_b32", "DeBERTa NLI cross-encoder, batch 32 (ms per example)"), ("lexical_incl_spacy_ms_per_ex", "Lexical features including spaCy entities (ms per example)")]]
rows += [["GBDT prediction (ms per example)", f"{e6['gbdt_predict_ms_per_ex']:.4f}"], ["ASG prediction (ms per example)", f"{e6['asg_predict_ms_per_ex']:.4f}"],
         ["GBDT training on 3,000 examples (s)", f"{e6['gbdt_train_s_3000ex']:.2f}"], ["ASG training on 3,000 examples (s)", f"{e6['asg_train_s_3000ex']:.2f}"], ["Gate recalibration with k = 100 (s)", f"{e6['gate_recalibration_s_k100']:.3f}"]]
table("tab:latency", "Measured cost of each stage on a CPU only machine (Apple M4, 10 cores, no GPU, PyTorch 2.x, 300 examples sampled evenly from the four sources). Text was truncated as in the main pipeline (2,000 characters for the context and 800 for the claim).", "|l|c|", ["Stage", "Cost"], rows)
g = [x for x in e7["sensitivity"] if x["rule"] == "AND"]
rows = [[f"{x['sim_thr']}", f"{x['ent_thr']}", str(x["n_drift"]), f"{100*x['rate']:.1f}", f"{x['auroc']:.3f}", f"{x['label_agreement_with_paper_rule']:.3f}"] for x in g]
table("tab:sens", "Threshold sensitivity of the proxy drift labels (AND rule) and of the question-only predictor. Agreement is the share of the 266 questions with the same label as the rule at similarity below 0.5 and entailment below 0.3. AUROC is the mean of five repeats of 5-fold cross-validation.", "|c|c|c|c|c|c|",
      ["Similarity below", "Entailment below", "Drifted", "Rate (\\%)", "AUROC", "Agreement"], rows)
rows = [["17 surface features, logistic regression", ci(e7["tier2_logreg_17feat"]["auroc_one_oof"], e7["tier2_logreg_17feat"]["ci95_bootstrap_questions"])],
        ["FreshQA fact type only (slow vs. fast)", f3(e7["baseline_fact_type_only(FreshQA label)"]["auroc"])],
        ["Year mention only", f3(e7["baseline_has_year_only"]["auroc"])], ["Question length only", f3(e7["baseline_q_len_only"]["auroc"])],
        ["Word and bigram TF-IDF, logistic regression", f3(e7["baseline_tfidf_lexical"]["auroc"])]]
table("tab:driftbase", "Predicting proxy-labelled drift from the question text (266 questions). The first row gives one out-of-fold AUROC with a question-level bootstrap interval. The other rows use the same folds or are single scores.", "|l|c|", ["Predictor", "AUROC"], rows)
open(os.path.expanduser("~/research/hall-revision/tables.tex"), "w").write("\n".join(T))
print("ok", len(T))
# figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
order = ["asg_zero", "asg_gate_recal", "asg_platt", "static_lr_platt", "frozen_experts_stacker", "static_lr_pooled", "target_only_lr"]
lbl = ["ASG zero-shot", "ASG gate recal.", "ASG + Platt", "Static LogReg + Platt", "Frozen-expert stacker", "Static LogReg retrained", "Target-only LogReg"]
fig, ax = plt.subplots(figsize=(7.2, 3.4)); w = 0.38; x = np.arange(len(order))
for j, k in enumerate([50, 100]):
    vals = [S[f"{m}|k=0" if m == "asg_zero" else f"{m}|k={k}"]["auroc"] for m in order]
    ax.bar(x + (j - 0.5) * w, [v["mean"] for v in vals], w, yerr=[[v["mean"] - v["ci95_over_pairs"][0] for v in vals], [v["ci95_over_pairs"][1] - v["mean"] for v in vals]], capsize=2, label=f"k = {k}", color=["#4C78A8", "#F58518"][j])
ax.axhline(0.5, color="k", ls="--", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(lbl, rotation=25, ha="right", fontsize=8); ax.set_ylabel("Mean cross-task AUROC"); ax.set_ylim(0.4, 0.8); ax.legend(frameon=False, fontsize=8)
ax.set_title("Matched target-label budgets (12 transfer pairs, 95% CI over pairs)", fontsize=9); plt.tight_layout(); plt.savefig(os.path.expanduser("~/Desktop/Hallucination_Revision_Nov2026/figures/fewshot_matched.pdf")); print("fig ok")
