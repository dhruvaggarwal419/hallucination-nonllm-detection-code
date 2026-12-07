"""Figure: mean cross-task AUROC/F1, zero-shot vs. few-shot gate recalibration."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

with open(os.path.join(RESULTS_DIR, "fewshot_recalibration.json")) as f:
    results = json.load(f)

conditions = ["zero_shot", "recalibrated_k50", "recalibrated_k100"]
labels = ["Zero-shot\n(k=0)", "Recalibrated\n(k=50)", "Recalibrated\n(k=100)"]

auroc = [np.mean([results[p][c]["auroc"] for p in results]) for c in conditions]
f1 = [np.mean([results[p][c]["f1"] for p in results]) for c in conditions]

x = np.arange(len(conditions))
width = 0.35
fig, ax = plt.subplots(figsize=(6, 4.2))
b1 = ax.bar(x - width/2, auroc, width, label="AUROC", color="#2d5f8a")
b2 = ax.bar(x + width/2, f1, width, label="F1", color="#c48a3a")
ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Random (AUROC=0.5)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Score (mean over 12 cross-task pairs)")
ax.set_title("Effect of few-shot gate recalibration on cross-task transfer")
ax.legend(fontsize=8)
for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.3f}", (bar.get_x() + bar.get_width()/2, h),
                    ha="center", va="bottom", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "fewshot_recalibration.png"), dpi=200)
print("Saved fewshot_recalibration.png")
