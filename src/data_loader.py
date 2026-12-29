import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

RAW_FEATURE_COLS = ["Cement","Blast Furnace Slag","Fly Ash","Water","Superplasticizer","Coarse Aggregate","Fine Aggregate","Age"]
TARGET_COL = "Compressive Strength"
FEATURE_LABELS = {"Cement": "Cement (kg/m³)","Blast Furnace Slag": "Blast Furnace Slag (kg/m³)","Fly Ash": "Fly Ash (kg/m³)","Water": "Water (kg/m³)","Superplasticizer": "Superplasticizer (kg/m³)","Coarse Aggregate": "Coarse Aggregate (kg/m³)","Fine Aggregate": "Fine Aggregate (kg/m³)","Age": "Age (days)","Log Age": "log(Age in days)","Water to Binder Ratio": "Water to Binder Ratio","Compressive Strength": "Compressive Strength (MPa)"}


def _save_csv_fresh(df, filepath):
    """Deletes any existing CSV at filepath and writes the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def _standardize_columns(df):
    """Maps raw UCI Concrete column names to standardized feature and target names"""
    mapping = {}
    for col in df.columns:
        low = col.lower()
        if "cement" in low:
            mapping[col] = "Cement"
        elif "slag" in low:
            mapping[col] = "Blast Furnace Slag"
        elif "ash" in low:
            mapping[col] = "Fly Ash"
        elif "water" in low:
            mapping[col] = "Water"
        elif "superplasticizer" in low:
            mapping[col] = "Superplasticizer"
        elif "coarse" in low:
            mapping[col] = "Coarse Aggregate"
        elif "fine" in low:
            mapping[col] = "Fine Aggregate"
        elif "age" in low:
            mapping[col] = "Age"
        elif "strength" in low:
            mapping[col] = TARGET_COL
    return df.rename(columns=mapping)

def fetch_and_save_raw(raw_path):
    """Downloads the UCI Concrete dataset (ID 165) and saves"""
    dataset = fetch_ucirepo(id=165)
    raw_df = pd.concat([dataset.data.features, dataset.data.targets], axis=1)
    _save_csv_fresh(raw_df, raw_path)
    return raw_df

def clean_and_save_data(raw_df, processed_path):
    """Standardizes columns and saves to processed_path"""
    df = _standardize_columns(raw_df.copy())
    ordered_cols = RAW_FEATURE_COLS + [TARGET_COL]
    df = df[ordered_cols].astype(float)
    if df.isna().any().any():
        raise ValueError("Unexpected missing values found in Concrete dataset.")
    _save_csv_fresh(df, processed_path)
    return df

def load_processed_data(processed_path):
    """Loads the cleaned Concrete dataset CSV from disk"""
    if not os.path.exists(processed_path):
        raise FileNotFoundError(f"Processed dataset not found at {processed_path}. Run `python scripts/prepare_data.py` first.")
    return pd.read_csv(processed_path)

def split_and_scale(df, feature_cols=None, target_col=TARGET_COL, test_size=0.2, random_state=42):
    """Splits data into train/test sets and applies train-only z-score normalization"""
    if feature_cols is None:
        feature_cols = RAW_FEATURE_COLS
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[target_col].to_numpy(dtype=np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler