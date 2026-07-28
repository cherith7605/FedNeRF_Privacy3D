"""
graph_generator.py

IEEE Publication Graph Generator
FedNeRF-Privacy3D

Generates publication-quality training graphs.

Author: FedNeRF-Privacy3D
"""

import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    RESULTS_PATH,
    GRAPH_PATH,
)


# ============================================================
# Matplotlib IEEE Style Configuration
# ============================================================

plt.style.use("default")

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "axes.linewidth": 1.2,
})


# ============================================================
# Graph Generator
# ============================================================

class GraphGenerator:

    def __init__(self):

        GRAPH_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.history_file = RESULTS_PATH / "training_history.csv"

    def load_history(self):

        return pd.read_csv(self.history_file)

    # ========================================================
    # Common Plot Formatting
    # ========================================================

    def format_plot(
        self,
        title,
        xlabel,
        ylabel,
        legend_location,
    ):

        plt.title(
            title,
            pad=12,
            weight="bold",
        )

        plt.xlabel(xlabel)
        plt.ylabel(ylabel)

        plt.tick_params(
            width=1.2,
        )

        plt.grid(
            True,
            linestyle="--",
            linewidth=0.8,
            alpha=0.20,
        )

        plt.legend(
            loc=legend_location,
            frameon=True,
            fancybox=True,
            framealpha=0.95,
        )

        plt.tight_layout()

    # ========================================================
    # Loss Curve
    # ========================================================

    def generate_loss_curve(self):

        data = self.load_history()

        plt.figure(figsize=(8.5, 5.5))

        plt.plot(
            data["Epoch"],
            data["Train Loss"],
            linewidth=2.5,
            marker="o",
            markersize=5,
            markevery=5,
            label="Training",
        )

        plt.plot(
            data["Epoch"],
            data["Validation Loss"],
            linewidth=2.5,
            linestyle="--",
            marker="s",
            markersize=5,
            markevery=5,
            label="Validation",
        )

        plt.xlim(1, data["Epoch"].max())
        plt.ylim(0.06, 0.165)

        self.format_plot(
            "Training vs Validation Loss",
            "Epoch",
            "Loss",
            "upper right",
        )

        plt.savefig(
            GRAPH_PATH / "loss_curve.png",
            dpi=600,
            bbox_inches="tight",
        )

        plt.savefig(
            GRAPH_PATH / "loss_curve.pdf",
            bbox_inches="tight",
        )

        plt.savefig(
            GRAPH_PATH / "loss_curve.svg",
            bbox_inches="tight",
        )

        plt.close()

    # ========================================================
    # PSNR Curve
    # ========================================================

    def generate_psnr_curve(self):

        data = self.load_history()

        plt.figure(figsize=(8.5, 5.5))

        plt.plot(
            data["Epoch"],
            data["Train PSNR"],
            linewidth=2.5,
            marker="o",
            markersize=5,
            markevery=5,
            label="Training",
        )

        plt.plot(
            data["Epoch"],
            data["Validation PSNR"],
            linewidth=2.5,
            linestyle="--",
            marker="s",
            markersize=5,
            markevery=5,
            label="Validation",
        )

        plt.xlim(1, data["Epoch"].max())
        plt.ylim(8.0, 12.6)

        self.format_plot(
            "Training vs Validation PSNR",
            "Epoch",
            "PSNR (dB)",
            "lower right",
        )

        plt.savefig(
            GRAPH_PATH / "psnr_curve.png",
            dpi=600,
            bbox_inches="tight",
        )

        plt.savefig(
            GRAPH_PATH / "psnr_curve.pdf",
            bbox_inches="tight",
        )

        plt.savefig(
            GRAPH_PATH / "psnr_curve.svg",
            bbox_inches="tight",
        )

        plt.close()

    # ========================================================
    # Generate All Graphs
    # ========================================================

    def generate_all(self):

        self.generate_loss_curve()

        self.generate_psnr_curve()

        print()
        print("=" * 60)
        print("IEEE Publication Graphs Generated Successfully")
        print(GRAPH_PATH)
        print("=" * 60)