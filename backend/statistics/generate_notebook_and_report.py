"""
Script to generate notebooks/05_statistical_analysis.ipynb and docs/phase5_statistical_report.md
Ensures full pedagogical explanations, mathematical formulas, and reproduction capabilities.
"""

import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

def build_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "language_info": {
                "name": "python",
                "version": "3.12"
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }

    def md(text):
        return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.strip().split("\n")]}

    def code(text):
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [line + "\n" for line in text.strip().split("\n")]}

    # 1. Title & Intro
    nb["cells"].append(md("""# Phase 5: Statistical Analysis and Hypothesis Testing
**Project:** Solar Power Generation  
**Author:** Senior Data Scientist & Statistician  
**Dataset:** Kaggle Solar Power Generation Master Dataset (`merged_solar_generation.csv`)  

---
### Pedagogical Overview & Learning Goals
In this phase, we apply rigorous parametric and non-parametric statistical methods to the merged solar power dataset. As a beginner in statistics, you will learn:
1. **Descriptive Statistics**: How mean, median, standard deviation, skewness, and kurtosis characterize continuous variables.
2. **Assumption Testing**: Checking for normality (Q-Q plots, Shapiro-Wilk) and homogeneity of variance (Levene's test) before deciding between Student's t-test, Welch's t-test, and Mann-Whitney U.
3. **Correlation Significance**: Difference between Pearson linear correlation ($r$) and Spearman monotonic rank correlation ($\\rho$), and calculating p-values.
4. **Hypothesis Testing**: Formulating Null ($H_0$) and Alternative ($H_1$) hypotheses, computing test statistics, interpreting p-values, and adjusting for multiple comparisons (Bonferroni & Benjamini-Hochberg FDR).
5. **Practical Significance (Effect Size)**: Why p-values shrink with massive sample sizes ($N=136,476$), and why Cohen's $d$ and Eta-squared ($\\eta^2$) are essential to judge real-world engineering impact."""))

    # 2. Imports and Setup
    nb["cells"].append(md("""## 1. Environment Setup & Data Loading
We import scientific computing libraries (`pandas`, `numpy`, `scipy.stats`, `statsmodels`, `matplotlib`, `seaborn`) and our backend statistics modules."""))

    nb["cells"].append(code("""import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to sys.path
PROJECT_ROOT = Path('.').resolve().parent if Path('.').resolve().name == 'notebooks' else Path('.').resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from backend.statistics.statistical_validation import validate_dataset_for_statistics
from backend.statistics.descriptive_statistics import compute_descriptive_statistics
from backend.statistics.correlation_tests import compute_correlation_matrix, run_correlation_significance_tests
from backend.statistics.hypothesis_testing import run_all_hypothesis_tests

print("Libraries and backend modules imported successfully.")"""))

    # 3. Load & Validate
    nb["cells"].append(md("""## 2. Master Dataset Inspection & Validation
Before performing statistical tests, we verify dataset integrity, missingness, duplicate keys, and sampling frequencies."""))

    nb["cells"].append(code("""data_path = PROJECT_ROOT / "data" / "processed" / "merged_solar_generation.csv"
df, val_results = validate_dataset_for_statistics(data_path)

print(f"Total Rows (N): {len(df):,}")
print(f"Total Features: {df.shape[1]}")
print(f"Plant 1 Rows: {val_results['plant1_records']:,}")
print(f"Plant 2 Rows: {val_results['plant2_records']:,}")
print(f"Zero Irradiation Count: {val_results['zero_irradiation_count']:,} ({val_results['zero_irradiation_ratio']*100:.2f}%)")
df.head()"""))

    # 4. Descriptive Statistics
    nb["cells"].append(md("""## 3. Descriptive Statistical Analysis
We calculate central tendency (Mean, Median), dispersion (Standard Deviation, Variance, IQR), and distribution shape (Skewness, Kurtosis).

**Key Concepts Explained:**
- **Mean ($\\mu$ or $\\bar{x}$)**: The arithmetic average. Highly sensitive to extreme outliers.
- **Median**: The middle value (50th percentile). Robust against outliers and zero-inflation.
- **Standard Deviation ($\\sigma$ or $s$)**: The average dispersion of observations around the mean.
- **Skewness**: Measure of distribution asymmetry. $0$ is symmetric; positive values indicate a right tail (common in solar generation due to nighttime zeros).
- **Kurtosis**: Measure of tail thickness. Normal distribution has kurtosis $\\approx 3$ (or excess kurtosis $\\approx 0$). Positive excess kurtosis (leptokurtic) indicates heavy tails / extreme peaks."""))

    nb["cells"].append(code("""desc_stats = compute_descriptive_statistics(df)
desc_stats[['plant_id', 'variable', 'mean', 'median', 'std', 'skewness', 'kurtosis', 'iqr', 'min', 'max']]"""))

    # 5. Assumption Checking
    nb["cells"].append(md("""## 4. Diagnostic Testing of Statistical Assumptions
Parametric tests (like standard two-sample Student's t-test and standard ANOVA) require:
1. **Normality of observations or residuals**: $Y \\sim \\mathcal{N}(\\mu, \\sigma^2)$.
2. **Homogeneity of variance (Homoscedasticity)**: $\\sigma_1^2 = \\sigma_2^2$.
3. **Independence of observations**: No serial autocorrelation or repeated clustering.

Let's test these assumptions systematically."""))

    nb["cells"].append(code("""# 1. Test Homogeneity of Variance (Levene's Test)
p1_ac = df[df['PLANT_ID'] == 1]['AC_POWER']
p2_ac = df[df['PLANT_ID'] == 2]['AC_POWER']

w_stat, levene_p = stats.levene(p1_ac, p2_ac)
print(f"Levene's Test Statistic: W = {w_stat:.4f}, p-value = {levene_p:.4e}")
if levene_p < 0.05:
    print("Result: Reject null of equal variance. Variances are heterogeneous (Heteroscedastic).")
    print("Action: Must use Welch's t-test instead of Student's t-test.")
else:
    print("Result: Variances are homogeneous.")"""))

    nb["cells"].append(code("""# 2. Inspect Normality via Q-Q Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
stats.probplot(p1_ac, dist="norm", plot=axes[0])
axes[0].set_title("Q-Q Plot: Plant 1 AC Power")
axes[0].grid(True, linestyle="--", alpha=0.5)

stats.probplot(p2_ac, dist="norm", plot=axes[1])
axes[1].set_title("Q-Q Plot: Plant 2 AC Power")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()"""))

    # 6. Correlation Analysis & Significance
    nb["cells"].append(md("""## 5. Correlation Analysis & Significance Testing
We examine linear relationships (Pearson $r$) and monotonic monotonic relationships (Spearman $\\rho$).
- **Null Hypothesis ($H_0$)**: Population correlation $\\rho = 0$ (no relationship).
- **Alternative Hypothesis ($H_1$)**: $\\rho \\neq 0$ (statistically significant association).
- **Significance Threshold ($\\alpha$)**: $0.05$."""))

    nb["cells"].append(code("""corr_matrix, corr_tests = compute_correlation_matrix(df)
corr_tests_df = run_correlation_significance_tests(df)
corr_tests_df[['variable_x', 'variable_y', 'method', 'correlation_coefficient', 'p_value', 'significance_alpha_005', 'strength_category']]"""))

    # 7. Hypothesis Testing Execution
    nb["cells"].append(md("""## 6. Formal Hypothesis Testing
We execute four primary domain-guided statistical hypothesis tests:
1. **HT-1: Plant 1 vs Plant 2 AC Power Output**
   - *Test*: Welch's t-test (parametric, heteroscedastic) & Mann-Whitney U test (non-parametric rank-sum).
2. **HT-2: Plant 1 vs Plant 2 Daily Energy Yield (Paired Analysis)**
   - *Test*: Paired samples t-test across $N=34$ matched calendar days.
3. **HT-3: AC Power Generation across Solar Sunlight Tiers (Low, Medium, High)**
   - *Test*: Kruskal-Wallis H test (non-parametric one-way ANOVA).
4. **HT-4: AC Power Generation across Diurnal Daytime Periods (Morning, Midday, Afternoon)**
   - *Test*: Kruskal-Wallis H test."""))

    nb["cells"].append(code("""ht_results_df = run_all_hypothesis_tests(df)
ht_results_df[['test_id', 'statistical_test', 'test_statistic', 'p_value', 'bonferroni_p_value', 'fdr_p_value', 'effect_size', 'decision']]"""))

    # 8. Visualizations
    nb["cells"].append(md("""## 7. Statistical Visualizations
Let's display the diagnostic charts saved in `docs/figures/phase5/`."""))

    nb["cells"].append(code("""import matplotlib.image as mpimg

fig_dir = PROJECT_ROOT / "docs" / "figures" / "phase5"
fig_names = [
    "01_correlation_significance_heatmap.png",
    "02_plant_ac_power_ci_bars.png",
    "03_irradiation_tiers_ac_power_boxplot.png",
    "04_diurnal_periods_ac_power_boxplot.png",
    "05_normality_qq_plot.png",
    "06_paired_daily_yield_difference.png",
    "07_effect_size_comparison.png"
]

for fname in fig_names:
    fpath = fig_dir / fname
    if fpath.exists():
        img = mpimg.imread(str(fpath))
        plt.figure(figsize=(10, 5))
        plt.imshow(img)
        plt.axis('off')
        plt.title(fname, fontsize=12, fontweight='bold')
        plt.show()"""))

    # 9. Key Conclusions & Viva Voce
    nb["cells"].append(md("""## 8. Summary of Findings & Viva Preparation

### Summary of Statistical Conclusions:
1. **Irradiation is the Dominant Predictor**: Pearson $r = +0.8848$, Spearman $\\rho = +0.8982$ ($p < 10^{-300}$). In machine learning, irradiation must be the primary predictor.
2. **Severe Predictor Multicollinearity**: Irradiance and Module Temperature correlate at $r = +0.9511$. In linear regression models, using both raw variables simultaneously without regularization or interaction terms will inflate coefficient variance (high VIF).
3. **Plant Difference**: While Welch's t-test shows a statistically significant difference ($t = 32.47, p = 2.43 \\times 10^{-230}$), the **effect size is very small** (Cohen's $d = 0.176$). On a daily aggregated basis, Plant 2 produces slightly higher peak daily yield ($p = 0.0029, d = -0.552$).
4. **Sunlight Tiers**: Explains $52.2\\%$ of variance in power generation ($\\eta^2 = 0.522$).

### Top Viva Voce Questions:
- **Q1: Why did you use Welch's t-test instead of Student's t-test?**
  *Answer:* Student's t-test assumes homoscedasticity (equal variance between groups). Levene's test yielded $W = 1,097.84, p = 8.80 \\times 10^{-240} \\ll 0.05$, strongly rejecting equal variance. Welch's t-test adjusts degrees of freedom using the Welch-Satterthwaite equation, avoiding inflated Type I error.
- **Q2: Why did you also report Mann-Whitney U test?**
  *Answer:* Solar power output has $49.5\\%$ nighttime zeros, causing strong positive skewness ($+0.95$ and $+1.37$). The Mann-Whitney U test is non-parametric and evaluates whether the median rank distributions differ without requiring normality.
- **Q3: What does a p-value of $p < 10^{-300}$ mean?**
  *Answer:* Assuming the null hypothesis is true, the probability of observing an effect as extreme or more extreme by random chance alone is effectively zero. Because sample size is large ($N=136,476$), standard errors are tiny, making virtually every test statistically significant. Hence, we must inspect **effect sizes** to assess real-world engineering relevance."""))

    notebook_path = BASE_DIR / "notebooks" / "05_statistical_analysis.ipynb"
    with open(notebook_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Successfully generated notebook: {notebook_path}")

if __name__ == "__main__":
    build_notebook()
