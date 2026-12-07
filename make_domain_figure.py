import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")

with open(os.path.join(RESULTS_DIR, "domain_disparity.json")) as f:
    data = json.load(f)

items = sorted(data["per_category"].items(), key=lambda x: x[1]["auroc"])
cats = [k for k, v in items]
aurocs = [v["auroc"] for k, v in items]
ns = [v["n"] for k, v in items]

colors = ["#b03a3a" if a < 0.5 else ("#c48a3a" if a < 0.7 else "#2d8a6a") for a in aurocs]

fig, ax = plt.subplots(figsize=(7, 6))
bars = ax.barh(range(len(cats)), aurocs, color=colors)
ax.set_yticks(range(len(cats)))
ax.set_yticklabels([f"{c} (n={n})" for c, n in zip(cats, ns)], fontsize=8)
ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Random (AUROC=0.5)")
ax.set_xlabel("AUROC")
ax.set_title("Per-category detector reliability (TruthfulQA test split)")
ax.set_xlim(0, 1)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "domain_disparity.png"), dpi=200)
print("Saved domain_disparity.png")
