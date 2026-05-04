import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
from wandas import WandbProject, set_style

set_style(font_size=11, dpi=150)

OUT = Path(__file__).parent / "plots"
OUT.mkdir(exist_ok=True)

project = WandbProject("saibo-geng", "zip2zip")
rdf = project.runs(filters={"state": "finished"})
print(rdf)

# --- training loss curves ---
print("Plotting training loss curves...")
fig, ax = rdf.plot_line("train_CLM_loss")
ax.set_title("Training CLM Loss")
fig.savefig(OUT / "train_loss.png")
plt.close(fig)

# --- final val loss bar chart ---
print("Plotting summary bar chart...")
fig, ax = rdf.plot_summary("val_CLM_loss")
ax.set_title("Final Val CLM Loss by Run")
fig.savefig(OUT / "val_summary.png")
plt.close(fig)

# --- summary correlation heatmap ---
print("Plotting correlation heatmap...")
fig, ax = rdf.plot_correlation()
ax.set_title("Summary Metric Correlations")
fig.savefig(OUT / "correlation.png")
plt.close(fig)

print(f"\nPlots saved to {OUT}/")
