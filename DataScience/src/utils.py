"""Small helpers shared by every module: where results go and how they are saved."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no screen needed
matplotlib.rcdefaults()  # ignore personal chart settings
# Set explicitly because some installations ship different defaults. DejaVu comes with Matplotlib.
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 100, "text.hinting": "default"})
import matplotlib.pyplot as plt

SEED = 42
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
FOOTNOTE = "Practice dataset: retail sample data, 2011-2014. Not real business results."


def save_table(table, name):
    """Write a DataFrame to results/tables with a fixed number format (reproducible)."""
    folder = RESULTS_DIR / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")


def save_figure(fig, name):
    """Add the practice-data footnote, save to results/figures and close the figure."""
    folder = RESULTS_DIR / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.text(0.01, 0.01, FOOTNOTE, fontsize=8, color="dimgray")
    fig.savefig(folder / f"{name}.png", dpi=130)
    plt.close(fig)
