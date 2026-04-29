import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from config import (TEST_SIZE, RANDOM_STATE, RF_N_ESTIMATORS,
                    LR_MODEL_FILE, RF_MODEL_FILE, FEATURE_NAMES_FILE,
                    FEATURE_IMPORTANCE_PLOT)


# --- EDA HELPERS ---
def _clean_for_eda(df):
    df = df.copy()
    df = df.dropna(subset=["price", "year", "odometer"])
    return df


# --- PLOTS ---
def plot_price_distribution(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.hist(df["price"], bins=50, edgecolor='black')
    plt.title("Price Distribution of Used Cars")
    plt.xlabel("Price (USD)")
    plt.ylabel("Count")
    plt.grid(axis='y')
    if not notebook_plot:
        plt.savefig(f"{result_dir}/01_price_dist.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 01_price_dist.png")
    else:
        plt.show()


def plot_correlation_heatmap(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    numeric_cols = ["price", "year", "odometer", "comb08"]
    corr = df[numeric_cols].dropna().corr()
    plt.figure(figsize=(10, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1)
    plt.title("Correlation Between Numeric Features")
    if not notebook_plot:
        plt.savefig(f"{result_dir}/02_correlation.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 02_correlation.png")
    else:
        plt.show()


def plot_price_by_year(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    df = df.copy()
    bins = [1994, 1999, 2004, 2009, 2014, 2019, 2022]
    labels = ["1995-1999", "2000-2004", "2005-2009",
              "2010-2014", "2015-2019", "2020-2022"]
    df["year_bin"] = pd.cut(df["year"], bins=bins, labels=labels)
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="year_bin", y="price", data=df)
    plt.title("Price by Year Range")
    plt.xlabel("Year Range")
    plt.ylabel("Price (USD)")
    plt.ylim(0, 60000)
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    if not notebook_plot:
        plt.savefig(f"{result_dir}/03_price_by_year.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 03_price_by_year.png")
    else:
        plt.show()


def plot_price_vs_odometer(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.scatter(df["odometer"], df["price"], alpha=0.15, s=5)
    plt.title("Price vs Odometer Reading")
    plt.xlabel("Odometer (miles)")
    plt.ylabel("Price (USD)")
    plt.xlim(0, 300000)
    plt.grid(True)
    if not notebook_plot:
        plt.savefig(f"{result_dir}/04_price_vs_odometer.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 04_price_vs_odometer.png")
    else:
        plt.show()


def plot_price_by_make(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    top_makes = df["make"].value_counts().head(10).index
    sub = df[df["make"].isin(top_makes)]
    order = sub.groupby("make")["price"].median().sort_values(ascending=False).index
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="make", y="price", data=sub, order=list(order))
    plt.title("Price Distribution by Top 10 Makes")
    plt.xlabel("Make")
    plt.ylabel("Price (USD)")
    plt.ylim(0, 60000)
    plt.xticks(rotation=45)
    plt.grid(axis='y')
    if not notebook_plot:
        plt.savefig(f"{result_dir}/05_price_by_make.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 05_price_by_make.png")
    else:
        plt.show()


def plot_price_by_vclass(df, result_dir, notebook_plot=False):
    os.makedirs(result_dir, exist_ok=True)
    sub = df.dropna(subset=["VClass"])
    counts = sub["VClass"].value_counts()
    keep = counts[counts >= 100].index
    sub = sub[sub["VClass"].isin(keep)]
    order = sub.groupby("VClass")["price"].median().sort_values(ascending=False).index
    plt.figure(figsize=(14, 7))
    sns.boxplot(x="VClass", y="price", data=sub, order=list(order))
    plt.title("Price Distribution by Vehicle Class")
    plt.xlabel("Vehicle Class")
    plt.ylabel("Price (USD)")
    plt.ylim(0, 60000)
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y')
    if not notebook_plot:
        plt.savefig(f"{result_dir}/06_price_by_vclass.png", dpi=100, bbox_inches='tight')
        plt.close()
        print("Saved 06_price_by_vclass.png")
    else:
        plt.show()


# --- ORCHESTRATION ---
def run_eda(df, result_dir="../results", notebook_plot=False):
    print(f"--- Running EDA ---")
    os.makedirs(result_dir, exist_ok=True)
    df = _clean_for_eda(df)
    print(f"After EDA cleaning: {len(df)} rows")

    plot_price_distribution(df, result_dir, notebook_plot)
    plot_correlation_heatmap(df, result_dir, notebook_plot)
    plot_price_by_year(df, result_dir, notebook_plot)
    plot_price_vs_odometer(df, result_dir, notebook_plot)
    plot_price_by_make(df, result_dir, notebook_plot)
    plot_price_by_vclass(df, result_dir, notebook_plot)

    if notebook_plot:
        print("EDA complete.")
    else:
        print(f"EDA complete. Plots saved to {result_dir}")


# --- MODELING ---
# AI generated: build the model-ready feature matrix by filling missing values
# and one-hot encoding categorical columns.
def prepare_features(df):
    """Convert df into X, y with NaN filled and categoricals one-hot encoded."""
    df = df.dropna(subset=["price", "year", "odometer"]).copy()

    numeric_cols = ["year", "odometer", "comb08"]
    categorical_cols = ["make", "fuel", "transmission", "drive", "type", "VClass"]

    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in categorical_cols:
        df[col] = df[col].fillna("unknown")

    X = pd.get_dummies(df[numeric_cols + categorical_cols],
                       columns=categorical_cols, drop_first=True)
    y = df["price"]
    feature_names = list(X.columns)

    print(f"Prepared features: {X.shape[0]} rows, {X.shape[1]} features")
    return X, y, feature_names


def train(df, result_dir="../results"):
    """Train Linear Regression + Random Forest. Save models to joblib."""
    os.makedirs(result_dir, exist_ok=True)

    X, y, feature_names = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    lr = LinearRegression()
    lr.fit(X_train, y_train)

    rf = RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)

    joblib.dump(lr, f"{result_dir}/{LR_MODEL_FILE}")
    joblib.dump(rf, f"{result_dir}/{RF_MODEL_FILE}")
    joblib.dump(feature_names, f"{result_dir}/{FEATURE_NAMES_FILE}")
    print(f"Saved models to {result_dir}")

    return {
        "lr": lr,
        "rf": rf,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_names,
    }


# AI generated: compute train/test RMSE and R^2 for both models, print a
# summary table, and plot the top 15 RF feature importances.
def evaluate(artifacts, result_dir="../results", notebook_plot=False):
    """Print train/test metrics for both models and plot RF feature importance."""
    lr = artifacts["lr"]
    rf = artifacts["rf"]
    X_train, X_test = artifacts["X_train"], artifacts["X_test"]
    y_train, y_test = artifacts["y_train"], artifacts["y_test"]
    feature_names = artifacts["feature_names"]

    def _metrics(model, X_tr, y_tr, X_te, y_te):
        train_pred = model.predict(X_tr)
        test_pred = model.predict(X_te)
        train_rmse = np.sqrt(mean_squared_error(y_tr, train_pred))
        test_rmse = np.sqrt(mean_squared_error(y_te, test_pred))
        train_r2 = r2_score(y_tr, train_pred)
        test_r2 = r2_score(y_te, test_pred)
        return train_rmse, test_rmse, train_r2, test_r2

    lr_tr_rmse, lr_te_rmse, lr_tr_r2, lr_te_r2 = _metrics(lr, X_train, y_train, X_test, y_test)
    rf_tr_rmse, rf_te_rmse, rf_tr_r2, rf_te_r2 = _metrics(rf, X_train, y_train, X_test, y_test)

    print("--- Model Evaluation ---")
    print(f"{'Model':<20}{'Train RMSE':<13}{'Test RMSE':<12}{'Train R²':<11}{'Test R²':<8}")
    print(f"{'Linear Regression':<20}{f'${lr_tr_rmse:,.0f}':<13}{f'${lr_te_rmse:,.0f}':<12}{lr_tr_r2:<11.3f}{lr_te_r2:<8.3f}")
    print(f"{'Random Forest':<20}{f'${rf_tr_rmse:,.0f}':<13}{f'${rf_te_rmse:,.0f}':<12}{rf_tr_r2:<11.3f}{rf_te_r2:<8.3f}")

    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:15]
    top_names = [feature_names[i] for i in idx]
    top_values = importances[idx]

    plt.figure(figsize=(10, 8))
    plt.barh(top_names, top_values)
    plt.title("Top 15 Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.gca().invert_yaxis()
    if not notebook_plot:
        plt.savefig(f"{result_dir}/{FEATURE_IMPORTANCE_PLOT}", dpi=100, bbox_inches='tight')
        plt.close()
        print(f"Saved {FEATURE_IMPORTANCE_PLOT}")
    else:
        plt.show()


def evaluate_from_disk(df, result_dir="../results", notebook_plot=False):
    """Load saved models from disk and evaluate. Used by --evaluation mode."""
    print(f"--- Loading saved models from {result_dir} ---")
    lr = joblib.load(f"{result_dir}/{LR_MODEL_FILE}")
    rf = joblib.load(f"{result_dir}/{RF_MODEL_FILE}")
    feature_names = joblib.load(f"{result_dir}/{FEATURE_NAMES_FILE}")
    print(f"Loaded models: LR, RF, feature_names ({len(feature_names)} features)")

    # Rebuild the same train/test split using fixed RANDOM_STATE
    X, y, _ = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    artifacts = {
        "lr": lr, "rf": rf,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "feature_names": feature_names,
    }
    evaluate(artifacts, result_dir, notebook_plot)


def train_and_evaluate(df, result_dir="../results", notebook_plot=False):
    """Default pipeline: train both models, evaluate, save everything."""
    print(f"--- Running Model Training ---")
    artifacts = train(df, result_dir)
    evaluate(artifacts, result_dir, notebook_plot)
