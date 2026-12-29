import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from src import (RAW_FEATURE_COLS,TARGET_COL,clean_and_save_data,fetch_and_save_raw,plot_eda_scatter)

RAW_PATH = os.path.join("data", "raw", "concrete_raw.csv")
PROCESSED_PATH = os.path.join("data", "processed", "concrete_clean.csv")
PLOT_PATH = os.path.join("results", "plots", "fig5_10_eda_scatter.png")


def main():
    """Fetches and cleans the UCI Concrete dataset and generates Fig. 5.10"""
    raw_df = fetch_and_save_raw(RAW_PATH)
    clean_df = clean_and_save_data(raw_df, PROCESSED_PATH)
    plot_eda_scatter(clean_df, PLOT_PATH)
    strength = clean_df[TARGET_COL].to_numpy()
    print(f"Dataset shape         : {clean_df.shape}")
    print(f"Feature columns ({len(RAW_FEATURE_COLS)})   : {', '.join(RAW_FEATURE_COLS)}")
    print(f"Missing values        : {int(clean_df.isna().sum().sum())}")
    print(f"Strength mean ± std   : {np.mean(strength):.3f} ± {np.std(strength):.3f} MPa")
    print(f"Strength range        : {np.min(strength):.2f} to {np.max(strength):.2f} MPa")
    print(f"Saved raw data        : {RAW_PATH}")
    print(f"Saved cleaned data    : {PROCESSED_PATH}")
    print(f"Saved EDA plot        : {PLOT_PATH}")


if __name__ == "__main__":
    main()