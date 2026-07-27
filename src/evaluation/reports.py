"""
reports.py

Experiment Reporting Utilities for FedNeRF-Privacy3D

Generates CSV and text reports for
training, validation, and final evaluation.

Author: FedNeRF-Privacy3D
"""

from pathlib import Path
import csv

from src.config import RESULTS_PATH


class ExperimentReporter:

    def __init__(self):

        RESULTS_PATH.mkdir(parents=True, exist_ok=True)

        self.training_file = RESULTS_PATH / "training_history.csv"
        self.summary_file = RESULTS_PATH / "experiment_summary.txt"
        self.metrics_file = RESULTS_PATH / "final_metrics.csv"

        if not self.training_file.exists():

            with open(self.training_file, "w", newline="") as f:

                writer = csv.writer(f)

                writer.writerow([
                    "Epoch",
                    "Train Loss",
                    "Train PSNR",
                    "Validation Loss",
                    "Validation PSNR",
                ])

    def log_epoch(
        self,
        epoch,
        train_loss,
        train_psnr,
        val_loss,
        val_psnr,
    ):

        with open(self.training_file, "a", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch,
                train_loss,
                train_psnr,
                val_loss,
                val_psnr,
            ])

    def save_summary(
        self,
        total_epochs,
        final_train_loss,
        final_train_psnr,
        final_val_loss,
        final_val_psnr,
    ):

        with open(self.summary_file, "w") as f:

            f.write("FedNeRF-Privacy3D Experiment Summary\n")
            f.write("=" * 50 + "\n\n")

            f.write(f"Total Epochs        : {total_epochs}\n")
            f.write(f"Final Train Loss    : {final_train_loss:.6f}\n")
            f.write(f"Final Train PSNR    : {final_train_psnr:.2f}\n")
            f.write(f"Final Val Loss      : {final_val_loss:.6f}\n")
            f.write(f"Final Val PSNR      : {final_val_psnr:.2f}\n")

    def save_final_metrics(
        self,
        psnr,
        ssim,
        lpips,
    ):

        with open(self.metrics_file, "w", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                "PSNR",
                "SSIM",
                "LPIPS",
            ])

            writer.writerow([
                psnr,
                ssim,
                lpips,
            ])