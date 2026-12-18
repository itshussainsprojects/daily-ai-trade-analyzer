"""Render a compact decision audit screenshot from a generated local CSV."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", type=Path, default=Path("output"))
args = p.parse_args()
data = pd.read_csv(args.out / "decisions.csv").tail(9).copy()
data["probability"] = data.probability.map("{:.1%}".format)
data["signed_logit_contribution"] = data.signed_logit_contribution.map("{:+.2f}".format)
cols = ["date", "probability", "paper_target", "largest_logit_driver",
        "signed_logit_contribution", "latest_training_label_known_on"]
fig, ax = plt.subplots(figsize=(13.2, 4.35), facecolor="#f3f6fc")
ax.axis("off")
table = ax.table(cellText=data[cols].values, colLabels=[
    "Decision date", "P(up)", "Paper target", "Largest feature",
    "Logit impact", "Latest training label date",
], colWidths=[.14,.10,.15,.19,.13,.25], loc="center", cellLoc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.65)
for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("#d7e0ed")
    cell.set_facecolor("#185abd" if row == 0 else "#ffffff" if row % 2 else "#edf3fb")
    cell.set_text_props(color="white" if row == 0 else "#132943", weight="bold" if row == 0 else "normal")
fig.text(.055, .94, "DECISION AUDIT | WHAT THE MODEL KNEW", fontsize=18, weight="bold", color="#10213d")
fig.text(.055, .88, "Last nine scored sessions | Model-score contribution is not price causation", fontsize=10, color="#263f61")
fig.savefig(args.out / "decision-audit.png", dpi=135, bbox_inches="tight", pad_inches=.26)
