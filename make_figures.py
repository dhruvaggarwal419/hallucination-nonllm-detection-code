"""Generate figures from real experiment results: in-distribution comparison
bar chart and cross-task generalization heatmaps (static fusion vs ASG)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(RESULTS_DIR, "in_distribution_results.json")) as f:
    id_results = json.load(f)
with open(os.path.join(RESULTS_DIR, "cross_task_static.json")) as f:
    cross_static = json.load(f)
with open(os.path.join(RESULTS_DIR, "cross_task_asg.json")) as f:
    cross_asg = json.load(f)

# ---- Figure 1: in-distribution comparison bar chart ----
methods = ["embedding_only", "nli_only", "lexical_only", "static_fusion_logreg",
           "static_fusion_gbdt", "adaptive_signal_gating"]
labels = ["Embedding\nonly", "NLI\nonly", "Lexical\nonly", "Static fusion\n(LogReg)",
          "Static fusion\n(GBDT)", "Adaptive\nSignal Gating"]
auroc = [id_results[m]["auroc"] for m in methods]
f1 = [id_results[m]["f1"] for m in methods]

x = np.arange(len(methods))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - width/2, auroc, width, label="AUROC", color="#2d5f8a")
b2 = ax.bar(x + width/2, f1, width, label="F1", color="#c48a3a")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Score")
ax.set_title("In-distribution performance: single signals vs. fusion methods")
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
ax.legend()
for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h),
                    ha="center", va="bottom", fontsize=7)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "in_distribution_comparison.png"), dpi=200)
plt.close()
print("Saved in_distribution_comparison.png")

# ---- Figure 2: cross-task F1 heatmaps (static fusion vs ASG) ----
sources = sorted(set(k.split("->")[0] for k in cross_static.keys()))
short = {"halueval_qa": "QA", "halueval_summarization": "Summ.",
         "halueval_dialogue": "Dialogue", "truthfulqa": "TruthfulQA"}

def build_matrix(d, metric):
    m = np.zeros((len(sources), len(sources)))
    for i, s in enumerate(sources):
        for j, t in enumerate(sources):
            m[i, j] = d[f"{s}->{t}"][metric]
    return m

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, d, title in zip(axes, [cross_static, cross_asg], ["Static fusion (GBDT)", "Adaptive Signal Gating"]):
    mat = build_matrix(d, "f1")
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(sources)))
    ax.set_yticks(range(len(sources)))
    ax.set_xticklabels([short[s] for s in sources], rotation=45, ha="right")
    ax.set_yticklabels([short[s] for s in sources])
    ax.set_xlabel("Test source")
    ax.set_ylabel("Train source")
    ax.set_title(title)
    for i in range(len(sources)):
        for j in range(len(sources)):
            ax.text(j, i, f"{mat[i,j]:.2f}", ha="center", va="center", fontsize=8,
                     color="black")
fig.colorbar(im, ax=axes, shrink=0.8, label="F1 score")
plt.savefig(os.path.join(FIG_DIR, "cross_task_f1_heatmap.png"), dpi=200, bbox_inches="tight")
plt.close()
print("Saved cross_task_f1_heatmap.png")

print("Done.")
