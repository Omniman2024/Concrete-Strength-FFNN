import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from src.data_loader import RAW_FEATURE_COLS

ENGINEERED_COLS = ["Log Age","Water to Binder Ratio"]
ENGINEERED_FEATURE_COLS = RAW_FEATURE_COLS + ENGINEERED_COLS


def add_engineered_features(df):
    """Adds domain-informed Log Age and Water to Binder Ratio columns"""
    out = df.copy()
    if (out["Age"] <= 0).any():
        raise ValueError("Age must be strictly positive to compute log(Age).")
    binder = out["Cement"] + out["Blast Furnace Slag"] + out["Fly Ash"]
    if (binder <= 0).any():
        raise ValueError("Total binder mass must be strictly positive.")
    out["Log Age"] = np.log(out["Age"])
    out["Water to Binder Ratio"] = out["Water"] / binder
    return out

def fit_regression_baseline(X_train, y_train, X_test, y_test):
    """Fits a classical OLS regression baseline"""
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    metrics = {"train_mae": float(mean_absolute_error(y_train, y_train_pred)),"test_mae": float(mean_absolute_error(y_test, y_test_pred)),"train_r2": float(r2_score(y_train, y_train_pred)),"test_r2": float(r2_score(y_test, y_test_pred))}
    return model, y_train_pred, y_test_pred, metrics