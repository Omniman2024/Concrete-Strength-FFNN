import os
import sys
import time

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
from src import (RAW_FEATURE_COLS,build_ffnn,load_processed_data,plot_raw_ffnn_training,save_model_fresh,set_seeds,split_and_scale,train_ffnn,warm_start_model)

PROCESSED_PATH = os.path.join("data", "processed", "concrete_clean.csv")
MODELS_DIR = os.path.join("results", "models")
METRICS_PATH = os.path.join("results", "metrics_raw.csv")
PLOT_PATH = os.path.join("results", "plots", "fig5_11_raw_ffnn_training.png")

SEED = 42
HIDDEN_UNITS = 8
L2_REG = 5e-4
LEARNING_RATE = 3e-3
EPOCHS = 1500
BATCH_SIZE = 64

BOOK_BENCHMARKS = {1: (5.52, 0.800),2: (4.96, 0.831),3: (None, None)}

def _save_csv_fresh(df, filepath):
    """Deletes any existing CSV at filepath and writes the DataFrame"""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)
    df.to_csv(filepath, index=False)

def main():
    """Trains 1-, 2-, and 3-layer raw-feature FFNNs with warm-starting and generates Fig. 5.11"""
    set_seeds(SEED)
    df = load_processed_data(PROCESSED_PATH)
    X_train, X_test, y_train, y_test, _ = split_and_scale(df, feature_cols=RAW_FEATURE_COLS, test_size=0.2, random_state=SEED)
    input_dim = X_train.shape[1]
    histories = []
    labels = []
    rows = []
    prev_model = None
    for depth in (1, 2, 3):
        set_seeds(SEED + depth)
        model = build_ffnn(input_dim=input_dim,n_hidden_layers=depth,hidden_units=HIDDEN_UNITS,l2_reg=L2_REG,learning_rate=LEARNING_RATE)
        copied = []
        if prev_model is not None:
            copied = warm_start_model(model, prev_model)
        arch_str = ",".join([str(HIDDEN_UNITS)] * depth)
        warm_tag = ", warm" if copied else ""
        panel_label = f"({chr(96 + depth)}) {depth}-Layer FFNN ({arch_str}{warm_tag})"
        print(f"Training {panel_label} for {EPOCHS} epochs...")
        t0 = time.time()
        hist, metrics = train_ffnn(model,X_train,y_train,X_test,y_test,epochs=EPOCHS,batch_size=BATCH_SIZE,verbose=0)
        elapsed = time.time() - t0
        model_path = os.path.join(MODELS_DIR, f"raw_ffnn_{depth}layer.keras")
        save_model_fresh(model, model_path)
        book_mae, book_r2 = BOOK_BENCHMARKS[depth]
        rows.append({"Model": f"{depth}-Layer FFNN ({arch_str})","Warm Started": ", ".join(copied) if copied else "None","Train MAE (MPa)": round(metrics["train_mae"], 3),"Test MAE (MPa)": round(metrics["test_mae"], 3),"Train R2": round(metrics["train_r2"], 3),"Test R2": round(metrics["test_r2"], 3),"Book Test MAE": book_mae,"Book Test R2": book_r2,"Time (s)": round(elapsed, 1)})
        histories.append(hist)
        labels.append(panel_label)
        prev_model = model

    metrics_df = pd.DataFrame(rows)
    _save_csv_fresh(metrics_df, METRICS_PATH)
    plot_raw_ffnn_training(histories, PLOT_PATH, labels=labels, ref_mae=5.52)

    print("\nSection 5.5.1 — Raw-Feature FFNN Results:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved metrics : {METRICS_PATH}")
    print(f"Saved plot    : {PLOT_PATH}")


if __name__ == "__main__":
    main()