import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src import (ENGINEERED_FEATURE_COLS,add_engineered_features,build_ffnn,fit_regression_baseline,load_processed_data,plot_engineered_features,plot_engineered_ffnn_training,save_model_fresh,set_seeds,split_and_scale,train_ffnn,warm_start_model)

PROCESSED_PATH = os.path.join("data", "processed", "concrete_clean.csv")
MODELS_DIR = os.path.join("results", "models")
METRICS_PATH = os.path.join("results", "metrics_engineered.csv")
PLOT_512_PATH = os.path.join("results", "plots", "fig5_12_engineered_features.png")
PLOT_513_PATH = os.path.join("results", "plots", "fig5_13_engineered_ffnn_training.png")

SEED = 42
HIDDEN_UNITS = 8
L2_REG = 5e-4
LEARNING_RATE = 3e-3
EPOCHS = 1500
BATCH_SIZE = 64


def _save_csv_fresh(df, filepath):
    """Deletes any existing CSV at filepath and writes the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def main():
    """Fits OLS baseline and 1-/2-layer engineered-feature FFNNs and generates Figs. 5.12–5.13"""
    set_seeds(SEED)
    raw_df = load_processed_data(PROCESSED_PATH)
    df = add_engineered_features(raw_df)
    X_train, X_test, y_train, y_test, _ = split_and_scale(df, feature_cols=ENGINEERED_FEATURE_COLS, test_size=0.2, random_state=SEED)
    # 1. Classical OLS Regression Baseline (Fig. 5.12)
    t0 = time.time()
    _, _, y_test_pred, baseline_metrics = fit_regression_baseline(X_train, y_train, X_test, y_test)
    ols_time = time.time() - t0
    plot_engineered_features(df, y_test, y_test_pred, baseline_metrics, PLOT_512_PATH)
    rows = [{"Model": "OLS Regression (10 features)","Warm Started": "N/A","Train MAE (MPa)": round(baseline_metrics["train_mae"], 3),"Test MAE (MPa)": round(baseline_metrics["test_mae"], 3),"Train R2": round(baseline_metrics["train_r2"], 3),"Test R2": round(baseline_metrics["test_r2"], 3),"Time (s)": round(ols_time, 2),}]

    # 2. 1-Layer & Warm-Started 2-Layer Engineered-Feature FFNNs (Fig. 5.13)
    input_dim = X_train.shape[1]
    histories = []
    labels = []
    prev_model = None
    for depth in (1, 2):
        set_seeds(SEED + depth)
        model = build_ffnn(input_dim=input_dim,n_hidden_layers=depth,hidden_units=HIDDEN_UNITS,l2_reg=L2_REG,learning_rate=LEARNING_RATE)
        copied = []
        if prev_model is not None:
            copied = warm_start_model(model, prev_model)
        arch_str = ",".join([str(HIDDEN_UNITS)] * depth)
        warm_tag = ", warm" if copied else ""
        panel_label = f"({chr(96 + depth)}) {depth}-Layer FFNN ({arch_str}{warm_tag})"
        print(f"Training {panel_label} on {input_dim} engineered features for {EPOCHS} epochs...")
        t0 = time.time()
        hist, metrics = train_ffnn(model,X_train,y_train,X_test,y_test,epochs=EPOCHS,batch_size=BATCH_SIZE,verbose=0)
        elapsed = time.time() - t0
        model_path = os.path.join(MODELS_DIR, f"engineered_ffnn_{depth}layer.keras")
        save_model_fresh(model, model_path)
        rows.append({"Model": f"{depth}-Layer FFNN ({arch_str})","Warm Started": ", ".join(copied) if copied else "None","Train MAE (MPa)": round(metrics["train_mae"], 3),"Test MAE (MPa)": round(metrics["test_mae"], 3),"Train R2": round(metrics["train_r2"], 3),"Test R2": round(metrics["test_r2"], 3),"Time (s)": round(elapsed, 1),})
        histories.append(hist)
        labels.append(panel_label)
        prev_model = model

    metrics_df = pd.DataFrame(rows)
    _save_csv_fresh(metrics_df, METRICS_PATH)
    plot_engineered_ffnn_training(histories,PLOT_513_PATH,labels=labels,baseline_mae=baseline_metrics["test_mae"])
    print("\nSection 5.5.2 — Engineered-Feature Results (Raw + Log Age + Water/Binder):")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics : {METRICS_PATH}")
    print(f"Saved plots   : {PLOT_512_PATH}, {PLOT_513_PATH}")


if __name__ == "__main__":
    main()