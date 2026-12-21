"""
House Price Prediction (Ames, Iowa)
===================================

Predicts house sale prices from 79 descriptions of each house
(Kaggle: House Prices - Advanced Regression Techniques).

Steps
    1. Exploratory data analysis (optional, --eda)
    2. Missing values that mean "the house has no ..." are filled with "None"
    3. Feature engineering: total area, age, bathrooms, quality x size, ...
    4. Ridge regression and LightGBM on log(price), compared with cross-validation
       on the training set and evaluated once on a held-out test set.
       Imputation, rare-category grouping, one-hot encoding and scaling are part of the
       model pipeline, so they are learned from the training data only.

Usage:
    python house_price_prediction.py --data data/train.csv
    python house_price_prediction.py --data data/train.csv --eda
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", None)

SEED = 42
TARGET = "SalePrice"
# For these columns a missing value means that the house does not have the feature.
NONE_COLS = ["Alley", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
             "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", "GarageCond",
             "PoolQC", "Fence", "MiscFeature", "MasVnrType"]
# Codes that are stored as numbers but are categories
NUMERIC_CODES = ["MSSubClass", "MoSold", "YrSold"]


# -----------------------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------------------
def load_data(path):
    df = pd.read_csv(path).set_index("Id")
    df[NONE_COLS] = df[NONE_COLS].fillna("None")
    df[NUMERIC_CODES] = df[NUMERIC_CODES].astype(str)
    return df


def explore(df, output):
    print(f"Houses: {len(df)}, columns: {df.shape[1]}")
    print(df[TARGET].describe().round(0).to_string(), "\n")
    missing = df.isna().mean().sort_values(ascending=False)
    print("Share of missing values (after filling 'no feature' columns):")
    print(missing[missing > 0].round(3).to_string(), "\n")
    corr = df.select_dtypes("number").corr()[TARGET].drop(TARGET).sort_values(ascending=False)
    print("Numeric variables most correlated with the price:")
    print(corr.head(10).round(2).to_string(), "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df[TARGET].plot.hist(bins=50, ax=axes[0], title="Sale price")
    np.log1p(df[TARGET]).plot.hist(bins=50, ax=axes[1], title="log(1 + sale price)")
    fig.tight_layout()
    fig.savefig(output / "price_distribution.png", dpi=120)
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2. Feature engineering
# -----------------------------------------------------------------------------
def add_features(df):
    df = df.copy()
    df["total_sf"] = df["TotalBsmtSF"].fillna(0) + df["1stFlrSF"] + df["2ndFlrSF"]
    df["house_age"] = df["YrSold"].astype(int) - df["YearBuilt"]
    df["years_since_remodel"] = df["YrSold"].astype(int) - df["YearRemodAdd"]
    df["total_bathrooms"] = (df["FullBath"] + 0.5 * df["HalfBath"]
                             + df["BsmtFullBath"].fillna(0) + 0.5 * df["BsmtHalfBath"].fillna(0))
    df["total_porch_sf"] = df[["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]].sum(axis=1)
    df["quality_x_living_area"] = df["OverallQual"] * df["GrLivArea"]
    df["garage_x_living_area"] = df["GarageArea"] * df["GrLivArea"]
    df["has_garage"] = (df["GarageArea"] > 0).astype(int)
    df["has_basement"] = (df["TotalBsmtSF"].fillna(0) > 0).astype(int)
    df["has_pool"] = (df["PoolArea"] > 0).astype(int)
    df["was_remodelled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    return df


def preprocessor(X):
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            # Categories in less than 1% of the houses are grouped together ("rare encoding")
            OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False),
        ), categorical),
    ])


# -----------------------------------------------------------------------------
# 3. Models
# -----------------------------------------------------------------------------
def log_price(model):
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def main():
    parser = argparse.ArgumentParser(description="House price prediction")
    parser.add_argument("--data", default="data/train.csv", help="Path to the Kaggle train.csv")
    parser.add_argument("--output", default="output", help="Folder for results and figures")
    parser.add_argument("--eda", action="store_true", help="Print the exploratory analysis")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(exist_ok=True)
    df = load_data(args.data)
    if args.eda:
        explore(df, output)

    data = add_features(df)
    X, y = data.drop(columns=TARGET), data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)

    # Two very large houses sold for a very low price (partial sales, noted by the
    # dataset author). They are removed from the TRAINING data only.
    odd = (X_train["GrLivArea"] > 4000) & (y_train < 300_000)
    X_train, y_train = X_train[~odd], y_train[~odd]
    print(f"Training houses: {len(X_train)} ({odd.sum()} unusual sales removed), test houses: {len(X_test)}")

    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    ridge = log_price(make_pipeline(preprocessor(X), RidgeCV(alphas=np.logspace(-1, 3, 30))))
    lgbm = GridSearchCV(
        log_price(make_pipeline(preprocessor(X), LGBMRegressor(random_state=SEED, n_jobs=1, verbose=-1))),
        {"regressor__lgbmregressor__n_estimators": [500, 1500],
         "regressor__lgbmregressor__learning_rate": [0.01, 0.05],
         "regressor__lgbmregressor__num_leaves": [7, 15],
         "regressor__lgbmregressor__colsample_bytree": [0.3, 0.6]},
        cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1,
    )

    print("\nTraining set (5-fold CV RMSE, dollars):")
    score = -cross_val_score(ridge, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error").mean()
    print(f"  Ridge regression  {score:,.0f}")
    ridge.fit(X_train, y_train)
    lgbm.fit(X_train, y_train)
    print(f"  LightGBM          {-lgbm.best_score_:,.0f}  {lgbm.best_params_}")

    models = {"Ridge regression": ridge, "LightGBM": lgbm.best_estimator_}
    preds = {name: m.predict(X_test) for name, m in models.items()}
    preds["Average of both"] = (preds["Ridge regression"] + preds["LightGBM"]) / 2
    preds["Baseline (median price)"] = np.full(len(y_test), y_train.median())

    up_to_400k = (y_test <= 400_000).values
    results = pd.DataFrame({
        name: {
            "RMSE": rmse(y_test, p),
            "MAE": mean_absolute_error(y_test, p),
            "RMSE (log)": rmse(np.log(y_test), np.log(p)),
            "RMSE (houses <= $400K)": rmse(y_test[up_to_400k], p[up_to_400k]),
        } for name, p in preds.items()
    }).T.round(3).sort_values("RMSE")
    print(f"\nTest set performance ({len(y_test)} houses, dollars):")
    print(results)
    results.to_csv(output / "test_results.csv")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, preds["Average of both"], s=10, alpha=0.6)
    lims = [y_test.min(), y_test.max()]
    ax.plot(lims, lims, color="grey", linestyle="--")
    ax.set_xlabel("Actual price ($)")
    ax.set_ylabel("Predicted price ($)")
    ax.set_title("Test set: predicted vs actual")
    fig.tight_layout()
    fig.savefig(output / "predicted_vs_actual.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
