# House Price Prediction

Predicting the sale prices of houses in Ames, Iowa from 79 variables that describe each house.

## Business problem

What is a house worth? The goal is a model that estimates the sale price from the house's size, quality, age, location and features. This is the Kaggle competition [House Prices – Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

## Data

The Ames Housing dataset (De Cock, 2011): **1,460 houses** sold in Ames, Iowa between 2006 and 2010, with 79 explanatory variables, such as living area, overall quality, neighbourhood, year built, basement, garage and pool. Prices range from \$34,900 to \$755,000, with a median of \$163,000.

> The data are not included in this repository. Download `train.csv` from Kaggle and save it in the `data/` folder.

## Exploratory findings

- **Price drivers:** overall quality (correlation 0.79), above-ground living area (0.71), garage size (0.64) and basement area (0.61) are most strongly related to the price.
- **Missing values that are not really missing:** for 15 columns such as `PoolQC`, `Alley` or `GarageType`, an empty value means that the house has no pool, alley access or garage. These are filled with "None".
- Prices are right-skewed, so the models predict log(price).

## Method

1. **Feature engineering:** total floor area, house age, years since remodelling, total bathrooms, total porch area, quality × living area, and indicators for garage, basement, pool and remodelling.
2. **Train–test split:** 80% training, 20% test (292 houses). Two very large houses that sold for a very low price (partial sales noted by the dataset author) are removed from the **training** data only.
3. **Preprocessing inside the model pipeline:** median and most-frequent imputation, grouping of categories that occur in less than 1% of the houses, one-hot encoding and scaling. These steps are learned from the training data only.
4. **Models:** ridge regression and LightGBM (tuned with 5-fold cross-validation), and the average of the two.

## Results

Test set (292 houses):

| Model | RMSE (\$) | MAE (\$) | RMSE (log) |
|---|---:|---:|---:|
| **Average of ridge and LightGBM** | **21,889** | **14,169** | **0.129** |
| Ridge regression | 22,226 | 14,908 | 0.130 |
| LightGBM | 25,567 | 15,036 | 0.134 |
| Baseline (median price) | 88,667 | 59,568 | 0.432 |

**Takeaways**

- The average of the two models predicts the price with a typical error of about **\$14,000** (MAE), which is about 8% of the median price.
- A well-regularised **linear model** (ridge) is as good as gradient boosting here, and averaging the two models is better than either one.
- The original project's goal of an RMSE below \$22,222 is reached on **all** test houses. The earlier version reached it only after removing every house above \$400,000 from the data.

<img src="images/predicted_vs_actual.png" width="420" alt="Predicted vs actual prices on the test set">

## How to run

```bash
pip install -r requirements.txt
python house_price_prediction.py --data data/train.csv          # models only
python house_price_prediction.py --data data/train.csv --eda    # with exploratory analysis
```

The full run takes under a minute.

## Tech stack

Python, pandas, scikit-learn, LightGBM, matplotlib
