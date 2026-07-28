"""
experiment_report.py

Generates experiment statistics and reports from training_history.csv.
"""

import pandas as pd

from src.config import RESULTS_PATH


class ExperimentReport:

    def __init__(self):

        self.history_file = RESULTS_PATH / "training_history.csv"

        self.data = pd.read_csv(self.history_file)

    # --------------------------------------------------------

    def generate_performance_table(self):

        final = self.data.iloc[-1]

        metrics = pd.DataFrame({
            "Metric": [
                "Epoch",
                "Train Loss",
                "Validation Loss",
                "Train PSNR",
                "Validation PSNR",
            ],
            "Value": [
                int(final["Epoch"]),
                round(final["Train Loss"], 6),
                round(final["Validation Loss"], 6),
                round(final["Train PSNR"], 4),
                round(final["Validation PSNR"], 4),
            ],
        })

        metrics.to_csv(
            RESULTS_PATH / "performance_table.csv",
            index=False,
        )

        return metrics

    # --------------------------------------------------------

    def generate_statistics(self):

        statistics = {
            "Total Epochs":
                int(self.data["Epoch"].max()),

            "Best Training Loss":
                round(self.data["Train Loss"].min(), 6),

            "Best Validation Loss":
                round(self.data["Validation Loss"].min(), 6),

            "Best Training PSNR":
                round(self.data["Train PSNR"].max(), 4),

            "Best Validation PSNR":
                round(self.data["Validation PSNR"].max(), 4),

            "Average Training Loss":
                round(self.data["Train Loss"].mean(), 6),

            "Average Validation Loss":
                round(self.data["Validation Loss"].mean(), 6),

            "Average Training PSNR":
                round(self.data["Train PSNR"].mean(), 4),

            "Average Validation PSNR":
                round(self.data["Validation PSNR"].mean(), 4),
        }

        df = pd.DataFrame(
            statistics.items(),
            columns=[
                "Statistic",
                "Value",
            ],
        )

        df.to_csv(
            RESULTS_PATH / "experiment_statistics.csv",
            index=False,
        )

        return df

    # --------------------------------------------------------

    def generate_summary(self):

        final = self.data.iloc[-1]

        summary = f"""
============================================================
FedNeRF-Privacy3D Experiment Summary
============================================================

Total Epochs          : {int(final["Epoch"])}

Final Train Loss      : {final["Train Loss"]:.6f}

Final Validation Loss : {final["Validation Loss"]:.6f}

Final Train PSNR      : {final["Train PSNR"]:.4f}

Final Validation PSNR : {final["Validation PSNR"]:.4f}

Best Validation Loss  : {self.data["Validation Loss"].min():.6f}

Best Validation PSNR  : {self.data["Validation PSNR"].max():.4f}

============================================================
"""

        with open(
            RESULTS_PATH / "experiment_summary.txt",
            "w",
        ) as f:
            f.write(summary)

        return summary

    # --------------------------------------------------------


    def generate_latex_table(self):
    
        final = self.data.iloc[-1]

        latex = rf"""
    \begin{{table}}[ht]
    \centering
    \caption{{FedNeRF-Privacy3D Performance}}
    \label{{tab:performance}}
    \begin{{tabular}}{{lc}}
    \hline
    Metric & Value \\
    \hline
    Epoch & {int(final["Epoch"])} \\
    Train Loss & {final["Train Loss"]:.6f} \\
    Validation Loss & {final["Validation Loss"]:.6f} \\
    Train PSNR & {final["Train PSNR"]:.4f} \\
    Validation PSNR & {final["Validation PSNR"]:.4f} \\
    \hline
    \end{{tabular}}
    \end{{table}}
    """

        with open(
            RESULTS_PATH / "performance_table.tex",
            "w",
        ) as f:
            f.write(latex)

        return latex
    
    def generate_all(self):
    
        self.generate_performance_table()

        self.generate_statistics()

        self.generate_summary()

        self.generate_latex_table()

        print("=" * 60)
        print("Experiment Report Generated Successfully")
        print(RESULTS_PATH)
        print("=" * 60)