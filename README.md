# House Price Prediction

An end-to-end regression project on the **Kaggle House Prices (Ames, Iowa)** dataset: from exploratory analysis and leak-free preprocessing pipelines to a cross-validated **Lasso + LightGBM blend** that predicts sale prices to within a median of about 5% of the true value.

## Problem Statement

Given 79 explanatory variables describing almost every aspect of a residential home, predict its final sale price (`SalePrice`). Models are trained on `log1p(SalePrice)` and evaluated with RMSE on the log scale (the Kaggle competition metric), then translated back into dollar and percentage errors.

## Dataset

- **Source:** [Kaggle: House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- **Train samples:** 1,460 (1,458 after outlier removal)
- **Test samples:** 1,459
- **Features:** 79 (plus `Id`)

| Feature group | Count | How it is handled |
|---|---|---|
| Numerical (areas, years, counts) | 34 | Median imputation + `StandardScaler` |
| Ordinal quality ratings (`ExterQual`, `KitchenQual`, ...) | 10 | Custom `QualityEncoder` (Ex=5 ... Po=1, missing=0) |
| Nominal categories (`Neighborhood`, `MSZoning`, ...) | 34 | Most-frequent imputation + `OneHotEncoder` |
| `LotFrontage` | 1 | Custom `NeighborhoodMedianImputer` + scaling |
| **Total after encoding** | **266** | **One `ColumnTransformer` reused by every model** |

## Project Structure

```
HousePrice/
├── HousePricey.ipynb   # Full workflow: EDA, preprocessing, modelling, error analysis, submission
├── submission.csv      # Final Kaggle predictions (1,459 houses)
├── requirements.txt    # Python dependencies
└── README.md
```

The raw data (`train.csv`, `test.csv`, `data_description.txt`) is not committed. Download it from the Kaggle link above and place it next to the notebook.

## Results

Every model below was scored with the same 10-fold `KFold` (shuffled, `random_state=42`), with all preprocessing inside the pipeline so that no fold sees another fold's statistics.

| Model | CV RMSE (log scale) | Notes |
|---|---|---|
| Baseline (predict the mean) | 0.3994 | Standard deviation of `log1p(SalePrice)` |
| Linear Regression (numerical only) | 0.1284 | |
| + ordinal quality encoding | 0.1270 | |
| + one-hot nominal features | 0.1251 | |
| + neighbourhood-aware `LotFrontage` | 0.1252 | No meaningful change |
| Random Forest (300 / tuned 500 trees) | 0.1351 / 0.1350 | Tuning did not help |
| LightGBM (default / tuned) | 0.1227 / 0.1214 | |
| RidgeCV | 0.1121 | `alpha ≈ 14.56` |
| LassoCV | 0.1105 | `alpha ≈ 0.00052`, keeps 98 of 266 features |
| **Blend: 0.8 × Lasso + 0.2 × LightGBM** | **0.1084** | **Beats Lasso alone in 8 of 10 folds** |

Out-of-fold error of the final blend, converted back to dollars:

| Metric | Value |
|---|---|
| Median absolute error | $8,698 |
| Mean absolute error | $13,137 |
| Median % error | 5.34% |
| Mean % error | 7.75% |

Final LightGBM settings: `n_estimators=1000, learning_rate=0.03, num_leaves=20, min_child_samples=10`.

## Key Findings

- **Log-transforming the target is essential.** `SalePrice` has a skew of 1.88, and `log1p` brings it down to 0.12, which the Q-Q plots confirm is close to normal.
- **Two outliers were removed on purpose.** Two partial sales had more than 4,000 sq ft of living area but sold for under $300k. Two other houses that were just as large but priced to match were kept.
- **Regularised linear models beat tree models on this data.** Lasso (0.1105) beat both Random Forest (0.135) and LightGBM (0.121). Lasso also did its own feature selection, setting 168 one-hot and numeric columns to zero.
- **Blending works because the errors differ.** Lasso and LightGBM residuals have a correlation of 0.81, which is high but not perfect. An 80/20 weighting, chosen on a hold-out split and confirmed with 10-fold CV, lowered RMSE to 0.1084.
- **Engineered features added nothing.** `TotalSF`, house and remodel age, `GrLivArea × OverallQual`, and has-pool, has-garage and similar flags all left the Lasso CV score between 0.1105 and 0.1107. The linear model already captures these relationships.
- **What drives price:** permutation importance on the blend ranks `GrLivArea`, `OverallQual`, `YearBuilt`, `OverallCond` and `MSZoning` highest.
- **Where the model fails:** 9 of the 20 worst predictions are `Abnorml` sales (foreclosures, short sales), and the model overestimates them by 40–119%. The listed features don't capture the reason for these low prices.
- **Watch out for extrapolation:** the highest test prediction (about $1.43M) is for a 5,095 sq ft house, larger than any house in training (max 4,476 sq ft).

## Tech Stack

- pandas, numpy
- matplotlib, seaborn, scipy
- scikit-learn (Pipelines, `ColumnTransformer`, custom transformers, `RidgeCV`, `LassoCV`, permutation importance)
- LightGBM

## Getting Started

```bash
pip install -r requirements.txt
jupyter notebook HousePricey.ipynb
```
