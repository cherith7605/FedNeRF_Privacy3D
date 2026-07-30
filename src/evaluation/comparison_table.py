"""
comparison_table.py

Research-grade comparison table generator for IEEE papers.

Generates:
    - comparison_table.csv
    - comparison_table.tex
"""

from pathlib import Path

import pandas as pd

from src.config import RESULTS_PATH


class ComparisonTable:

    def __init__(self):

        self.summary_file = RESULTS_PATH / "evaluation_summary.csv"

        if not self.summary_file.exists():
            raise FileNotFoundError(
                f"Evaluation summary not found:\n{self.summary_file}"
            )

        evaluation = pd.read_csv(self.summary_file)

        self.metrics = {
            "PSNR": self._get_metric(evaluation, "Average PSNR"),
            "SSIM": self._get_metric(evaluation, "Average SSIM"),
            "LPIPS": self._get_metric(evaluation, "Average LPIPS"),
        }

    # ==========================================================
    # Helper
    # ==========================================================

    def _get_metric(self, dataframe, metric_name):

        row = dataframe.loc[
            dataframe["Metric"] == metric_name,
            "Value",
        ]

        if row.empty:
            return None

        return float(row.iloc[0])

    # ==========================================================
    # Build Comparison Table
    # ==========================================================

    def build_dataframe(self):

        experiments = [

            {
                "Method": "Baseline 1",
                "PSNR": None,
                "SSIM": None,
                "LPIPS": None,
            },

            {
                "Method": "Baseline 2",
                "PSNR": None,
                "SSIM": None,
                "LPIPS": None,
            },

            {
                "Method": "FedNeRF-Privacy3D",
                "PSNR": self.metrics["PSNR"],
                "SSIM": self.metrics["SSIM"],
                "LPIPS": self.metrics["LPIPS"],
            },

        ]

        return pd.DataFrame(experiments)

    # ==========================================================
    # CSV
    # ==========================================================

    def generate_csv(self):

        df = self.build_dataframe()

        df.to_csv(
            RESULTS_PATH / "comparison_table.csv",
            index=False,
        )

        return df

    # ==========================================================
    # Markdown
    # ==========================================================

    def generate_markdown(self):

        df = self.build_dataframe()

        try:
            markdown = df.to_markdown(
                index=False,
                floatfmt=".4f",
            )
        except ImportError:
            markdown = df.to_string(index=False)


        with open(
            RESULTS_PATH / "comparison_table.md",
            "w",
            encoding="utf-8",
        ) as file:

            file.write(markdown)

    # ==========================================================
    # LaTeX
    # ==========================================================

    def generate_latex(self):

        df = self.build_dataframe()

        rows = ""

        for _, row in df.iterrows():

            psnr = (
                "-"
                if pd.isna(row["PSNR"])
                else f"{row['PSNR']:.4f}"
            )

            ssim = (
                "-"
                if pd.isna(row["SSIM"])
                else f"{row['SSIM']:.4f}"
            )

            lpips = (
                "-"
                if pd.isna(row["LPIPS"])
                else f"{row['LPIPS']:.4f}"
            )

            rows += (
                f"{row['Method']} & "
                f"{psnr} & "
                f"{ssim} & "
                f"{lpips}\\\\\n"
            )

        latex = rf"""
\begin{{table}}[ht]

\centering

\caption{{Comparison with Baseline Methods}}

\label{{tab:comparison}}

\begin{{tabular}}{{lccc}}

\hline

Method &
PSNR $\uparrow$ &
SSIM $\uparrow$ &
LPIPS $\downarrow$\\

\hline

{rows}

\hline

\end{{tabular}}

\end{{table}}
"""

        with open(
            RESULTS_PATH / "comparison_table.tex",
            "w",
            encoding="utf-8",
        ) as file:

            file.write(latex.strip())

    # ==========================================================
    # Generate Everything
    # ==========================================================

    def generate_all(self):

        self.generate_csv()

        self.generate_markdown()

        self.generate_latex()

        print()
        print("=" * 60)
        print("Comparison Table Generation Complete")
        print(f"Saved to: {RESULTS_PATH}")
        print("=" * 60)