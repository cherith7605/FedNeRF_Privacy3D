"""
graph_generator.py

Research-grade IEEE Graph Generator
FedNeRF-Privacy3D

Generates publication-quality training graphs.

Author: FedNeRF-Privacy3D
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    GRAPH_PATH,
    RESULTS_PATH,
)


class GraphGenerator:

    def __init__(self):

        GRAPH_PATH.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.history_file = RESULTS_PATH / "training_history.csv"

        self.setup_style()

    # ==========================================================
    # IEEE Style
    # ==========================================================

    def setup_style(self):

        plt.style.use("default")

        plt.rcParams.update({

            "font.family": "Times New Roman",

            "font.size": 12,

            "axes.titlesize": 15,

            "axes.labelsize": 13,

            "xtick.labelsize": 11,

            "ytick.labelsize": 11,

            "legend.fontsize": 11,

            "axes.linewidth": 1.2,

            "figure.dpi": 600,

        })

    # ==========================================================
    # Load CSV
    # ==========================================================

    def load_history(self):

        if not self.history_file.exists():

            raise FileNotFoundError(
                f"Training history not found:\n{self.history_file}"
            )

        return pd.read_csv(self.history_file)

    # ==========================================================
    # Dynamic Axis Limits
    # ==========================================================

    def compute_ylim(
        self,
        train,
        validation,
    ):

        ymin = min(train.min(), validation.min())

        ymax = max(train.max(), validation.max())

        margin = max(
            (ymax - ymin) * 0.08,
            1e-6,
        )

        return (

            ymin - margin,

            ymax + margin,

        )

    # ==========================================================
    # Save Figure
    # ==========================================================

    def save_figure(
        self,
        filename,
    ):

        for extension in [

            "png",

            "pdf",

            "svg",

        ]:

            plt.savefig(

                GRAPH_PATH / f"{filename}.{extension}",

                dpi=600,

                bbox_inches="tight",

            )

    # ==========================================================
    # IEEE Formatting
    # ==========================================================

    def format_plot(

        self,

        title,

        xlabel,

        ylabel,

        legend_location,

    ):

        plt.title(

            title,

            weight="bold",

            pad=10,

        )

        plt.xlabel(xlabel)

        plt.ylabel(ylabel)

        plt.grid(

            True,

            linestyle="--",

            alpha=0.25,

            linewidth=0.8,

        )

        plt.legend(

            loc=legend_location,

            frameon=True,

            fancybox=True,

        )

        plt.tight_layout()

    # ==========================================================
    # Highlight Best Validation Point
    # ==========================================================

    def annotate_best(

        self,

        epochs,

        validation,

        maximize=True,

    ):

        if maximize:

            index = validation.idxmax()

        else:

            index = validation.idxmin()

        best_epoch = epochs.iloc[index]

        best_value = validation.iloc[index]

        plt.scatter(

            best_epoch,

            best_value,

            s=70,

            marker="*",

            zorder=5,

            label="Best",

        )

        plt.annotate(

            f"{best_value:.3f}",

            (

                best_epoch,

                best_value,

            ),

            xytext=(8, 8),

            textcoords="offset points",

        )

    # ==========================================================
    # Generic Plot Function
    # ==========================================================

    def plot_metric(

        self,

        train_column,

        validation_column,

        title,

        ylabel,

        filename,

        maximize=True,

        legend_location="best",

    ):

        data = self.load_history()

        epochs = data["Epoch"]

        train = data[train_column]

        validation = data[validation_column]

        plt.figure(

            figsize=(7.2, 4.5)

        )

        plt.plot(

            epochs,

            train,

            linewidth=2.2,

            label="Training",

        )

        plt.plot(

            epochs,

            validation,

            linewidth=2.2,

            linestyle="--",

            label="Validation",

        )

        ymin, ymax = self.compute_ylim(

            train,

            validation,

        )

        plt.xlim(

            1,

            epochs.max(),

        )

        plt.ylim(

            ymin,

            ymax,

        )

        self.annotate_best(

            epochs,

            validation,

            maximize,

        )

        self.format_plot(

            title,

            "Epoch",

            ylabel,

            legend_location,

        )

        self.save_figure(filename)

        plt.close()

    # ==========================================================
    # Loss Curve
    # ==========================================================

    def generate_loss_curve(self):

        self.plot_metric(

            train_column="Train Loss",

            validation_column="Validation Loss",

            title="Training vs Validation Loss",

            ylabel="Loss",

            filename="loss_curve",

            maximize=False,

            legend_location="upper right",

        )

    # ==========================================================
    # PSNR Curve
    # ==========================================================

    def generate_psnr_curve(self):

        self.plot_metric(

            train_column="Train PSNR",

            validation_column="Validation PSNR",

            title="Training vs Validation PSNR",

            ylabel="PSNR (dB)",

            filename="psnr_curve",

            maximize=True,

            legend_location="lower right",

        )

    # ==========================================================
    # Generate Everything
    # ==========================================================

    def generate_all(self):

        self.generate_loss_curve()

        self.generate_psnr_curve()

        print()

        print("=" * 60)

        print("Research Graph Generation Complete")

        print(f"Saved to: {GRAPH_PATH}")

        print("=" * 60)