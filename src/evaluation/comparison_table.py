"""
comparison_table.py

Generates comparison tables for IEEE papers.
"""

import pandas as pd

from src.config import RESULTS_PATH


class ComparisonTable:

    def __init__(self):

        evaluation = pd.read_csv(
            RESULTS_PATH / "evaluation_summary.csv"
        )

        self.psnr = float(
            evaluation.loc[evaluation["Metric"] == "Average PSNR", "Value"].iloc[0]
        )

        self.ssim = float(
            evaluation.loc[evaluation["Metric"] == "Average SSIM", "Value"].iloc[0]
        )

        self.lpips = float(
            evaluation.loc[evaluation["Metric"] == "Average LPIPS", "Value"].iloc[0]
        )

    # ---------------------------------------------------------

    def generate_csv(self):

        df = pd.DataFrame({

            "Method": [
                "Baseline 1",
                "Baseline 2",
                "FedNeRF-Privacy3D",
            ],

            "PSNR": [
                "-",
                "-",
                round(self.psnr, 4),
            ],

            "SSIM": [
                "-",
                "-",
                round(self.ssim, 4),
            ],

            "LPIPS": [
                "-",
                "-",
                round(self.lpips, 4),
            ],

        })

        df.to_csv(
            RESULTS_PATH / "comparison_table.csv",
            index=False,
        )

        return df

    # ---------------------------------------------------------

    def generate_latex(self):

        latex = f"""
\\begin{{table}}[ht]
\\centering
\\caption{{Comparison with Baseline Methods}}
\\label{{tab:comparison}}

\\begin{{tabular}}{{lccc}}

\\hline

Method & PSNR $\\uparrow$ & SSIM $\\uparrow$ & LPIPS $\\downarrow$\\\\

\\hline

Baseline 1 & - & - & -\\\\

Baseline 2 & - & - & -\\\\

FedNeRF-Privacy3D & {self.psnr:.4f} & {self.ssim:.4f} & {self.lpips:.4f}\\\\

\\hline

\\end{{tabular}}

\\end{{table}}
"""

        with open(
            RESULTS_PATH / "comparison_table.tex",
            "w",
        ) as f:
            f.write(latex)

    # ---------------------------------------------------------

    def generate_all(self):

        self.generate_csv()

        self.generate_latex()

        print("=" * 60)
        print("Comparison Table Generated Successfully")
        print(RESULTS_PATH)
        print("=" * 60)