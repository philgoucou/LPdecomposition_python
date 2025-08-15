# Dual_LP – Dual Interpretation of Local Projections

This repository implements a local projection (LP) framework with dual interpretation for macroeconomic shock analysis. It estimates impulse response functions (IRFs) using OLS and decomposes them into observation-level weights and contributions, both in-sample and out-of-sample.

---

1) Repository structure

.
├── 00_Main.py              # Main script – runs OLS LP estimation and dual decomposition
├── auxiliaries.py          # Helper functions for data preparation, transformations, metrics
├── RRMP_shock.xlsx         # Monetary policy shock series (instrument)
├── current_monthly.csv     # Monthly macroeconomic dataset (FRED-style format)
├── plot/                   # Folder where generated figures are saved
├── README_dual_LP.txt      # This documentation

---

2) Requirements

- Python 3.9+
- Required Python packages:
pip install numpy pandas matplotlib statsmodels scipy seaborn scikit-learn openpyxl

---

3) Usage

-> 1. Data preparation
The framework expects:
- RRMP_shock.xlsx containing the shock series (sheet "shocks", with date column and instrument column, e.g., RRMP).
- current_monthly.csv in wide monthly format with:
  - First row = transformation codes (FRED-MD style).
  - Column "sasdate" as date column.
  - Remaining columns = macroeconomic series.

By default:
- Target variables: CPIAUCSL, UNRATE
- Instrument: RRMP
- Start date: earliest available
- End date: latest available
- In-sample/out-of-sample split: last available date before 2020-01-01 is in-sample.

-> 2. Running the main pipeline
Run:
python 00_Main.py

This will:
- Load and transform the dataset (data_prep_MP in auxiliaries.py)
- Estimate OLS local projections for each target and horizon
- Compute dual interpretation:
  - Observation weights (proximity between shock and predictors)
  - Contributions (impact of each observation on the estimated IRF)
- Save plots in the plot/ folder

-> 3. Output
For each target variable:
- IRF plot with confidence intervals at selected horizons (h_slct)
- Cumulative contributions plot (in-sample vs out-of-sample)
- Observation weight plot (in %)

Results are stored in dictionaries in memory (dict_lp, dict_weights, dict_contrib, dict_stat) and plots are saved in PNG format.

---

4) Model and method details

- Model: OLS local projections 
- Instrument: Standardized before estimation.
- Horizons: default h = 60 months.
- Selected horizons for display and decomposition: h_slct = [24, 48, 60].
- Dual interpretation:
  - Weights computed from the difference in fitted values between perturbed design matrices (instrument set to 1 vs 0).
  - Contributions = weight × (target cumulative response or predicted response) at each date.
- Summary metrics (e.g., forecast concentration ratio) are computed via FC_CR.
