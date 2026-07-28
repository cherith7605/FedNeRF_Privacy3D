"""
evaluation_summary.py

Generates summary reports from evaluation_results.csv.
"""

import pandas as pd

from src.config import RESULTS_PATH


class EvaluationSummary:

    def __init__(self):

        self.file = RESULTS_PATH / "evaluation_results.csv"

        self.data = pd.read_csv(self.file)

    # --------------------------------------------------------

    def get_average_metrics(self):

        average = self.data.iloc[-1]

        return {
            "PSNR": round(float(average["PSNR"]), 4),
            "SSIM": round(float(average["SSIM"]), 4),
            "LPIPS": round(float(average["LPIPS"]), 4),
        }

    # --------------------------------------------------------

    def save_csv(self):

        metrics = self.get_average_metrics()

        df = pd.DataFrame({
            "Metric": [
                "Average PSNR",
                "Average SSIM",
                "Average LPIPS",
            ],
            "Value": [
                metrics["PSNR"],
                metrics["SSIM"],
                metrics["LPIPS"],
            ]
        })

        df.to_csv(
            RESULTS_PATH / "evaluation_summary.csv",
            index=False,
        )

        return df

    # --------------------------------------------------------

    def save_latex(self):

        metrics = self.get_average_metrics()

        latex = rf"""
\begin{{table}}[ht]
\centering
\caption{{Dataset Evaluation Results}}
\label{{tab:evaluation}}
\begin{{tabular}}{{lc}}
\hline
Metric & Value \\
\hline
Average PSNR & {metrics["PSNR"]:.4f} \\
Average SSIM & {metrics["SSIM"]:.4f} \\
Average LPIPS & {metrics["LPIPS"]:.4f} \\
\hline
\end{{tabular}}
\end{{table}}
"""

        with open(
            RESULTS_PATH / "evaluation_summary.tex",
            "w",
        ) as f:
            f.write(latex)

    # --------------------------------------------------------

    def save_summary(self):

        metrics = self.get_average_metrics()

        summary = f"""
==================================================
Dataset Evaluation Summary
==================================================

Average PSNR  : {metrics['PSNR']:.4f} dB
Average SSIM  : {metrics['SSIM']:.4f}
Average LPIPS : {metrics['LPIPS']:.4f}

==================================================
"""

        with open(
            RESULTS_PATH / "evaluation_summary.txt",
            "w",
        ) as f:
            f.write(summary)

    # --------------------------------------------------------

    def generate_all(self):

        self.save_csv()

        self.save_latex()

        self.save_summary()

        print("=" * 60)
        print("Evaluation Summary Generated Successfully")
        print(RESULTS_PATH)
        print("=" * 60)