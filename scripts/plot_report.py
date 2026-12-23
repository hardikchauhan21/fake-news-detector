"""Draw docs/results.png from reports/metrics.json."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

r = json.loads(Path("reports/metrics.json").read_text())
rows = [
    ("Original test: random split of ISOT articles", r["isot_audit"]["original_random_split"]),
    ("ISOT headlines, random folds", r["isot_headline_model"]["on_isot_random_folds"]),
    ("Same headline model on PolitiFact", r["isot_headline_model"]["transfer"]["politifact"]),
    ("Same headline model on GossipCop", r["isot_headline_model"]["transfer"]["gossipcop"]),
    ("New model, publishers it never saw", r["publisher_held_out"]["all"]),
]
colors = ["#a9a79f", "#a9a79f", "#b3402a", "#b3402a", "#2b4c7e"]
fig, ax = plt.subplots(figsize=(9, 3.6))
values = [m["roc_auc"] for _, m in rows]
ax.barh([name for name, _ in rows], values, color=colors, height=0.62)
for i, v in enumerate(values):
    ax.text(v + 0.01 if v > 0.5 else 0.51, i, f"{v:.2f}", va="center")
ax.axvline(0.5, color="#444", lw=1, ls="--")
ax.text(0.5, -0.75, "coin flip", ha="center", fontsize=9, color="#444")
ax.invert_yaxis()
ax.set_xlim(0, 1.08)
ax.set_xlabel("ROC-AUC (1.0 is perfect)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("docs/results.png", dpi=160)
