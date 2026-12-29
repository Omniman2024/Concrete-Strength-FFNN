import os
import numpy as np
import matplotlib.pyplot as plt

from src.data_loader import FEATURE_LABELS, RAW_FEATURE_COLS, TARGET_COL


def _prepare_plot_path(filepath):
    """Creates parent directories"""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    if os.path.exists(filepath):
        os.remove(filepath)

def _clean_axes(ax):
    """Applies clean styling"""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)

def plot_eda_scatter(df, save_path, feature_cols=None, target_col=TARGET_COL):
    """Plots the 2x4 EDA scatter grid (Fig. 5.10)"""
    if feature_cols is None:
        feature_cols = RAW_FEATURE_COLS
    _prepare_plot_path(save_path)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2), sharey=True)
    for idx, (ax, col) in enumerate(zip(axes.ravel(), feature_cols)):
        ax.scatter(df[col],df[target_col],s=12,alpha=0.45,color="#1f77b4",edgecolors="none")
        ax.set_xlabel(FEATURE_LABELS.get(col, col), fontsize=9.5)
        if idx % 4 == 0:
            ax.set_ylabel(FEATURE_LABELS.get(target_col, target_col), fontsize=9.5)
        _clean_axes(ax)
    fig.suptitle("Fig. 5.10: Concrete Compressive Strength vs. Raw Input Features",fontsize=13,fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_raw_ffnn_training(histories, save_path, labels=None, ref_mae=None):
    """Plots train vs. test MAE convergence curves(Fig. 5.11)"""
    if not histories:
        raise ValueError("histories must contain at least one Keras history dict.")
    n_panels = len(histories)
    if labels is None:
        labels = [f"{i + 1}-Layer FFNN" for i in range(n_panels)]
    elif len(labels) != n_panels:
        raise ValueError("labels length must match histories length.")
    _prepare_plot_path(save_path)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.3), sharey=True, squeeze=False)
    for i, (hist, label) in enumerate(zip(histories, labels)):
        ax = axes[0, i]
        epochs = np.arange(1, len(hist["mae"]) + 1)
        ax.plot(epochs, hist["mae"], color="#1f77b4", linewidth=1.6, label="Train MAE")
        ax.plot(epochs,hist["val_mae"],color="#d95f02",linewidth=1.6,linestyle="--",label=f"Test MAE ({hist['val_mae'][-1]:.2f} MPa)")
        if ref_mae is not None and i == 0:
            ax.axhline(ref_mae,color="#555555",linewidth=1.1,linestyle=":",label=f"Book 1-Layer ({ref_mae:.2f} MPa)")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Epoch", fontsize=10)
        if i == 0:
            ax.set_ylabel("MAE (MPa)", fontsize=10)
        ax.legend(fontsize=8.5, frameon=False)
        _clean_axes(ax)
    fig.suptitle("Fig. 5.11: Raw-Feature FFNN Training Convergence",fontsize=13,fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def plot_engineered_features(df, y_test, y_test_pred, baseline_metrics, save_path):
    """Plots engineered features vs. strength and the linear regression baseline parity plot (Fig. 5.12)"""
    _prepare_plot_path(save_path)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    # Panel (a): Strength vs. log(Age)
    axes[0].scatter(df["Log Age"],df[TARGET_COL],s=14,alpha=0.45,color="#2ca02c",edgecolors="none")
    axes[0].set_xlabel(FEATURE_LABELS["Log Age"], fontsize=10)
    axes[0].set_ylabel(FEATURE_LABELS[TARGET_COL], fontsize=10)
    axes[0].set_title("(a) Strength vs. log(Age)", fontsize=11)
    _clean_axes(axes[0])
    # Panel (b): Strength vs. Water to Binder Ratio
    axes[1].scatter(df["Water to Binder Ratio"],df[TARGET_COL],s=14,alpha=0.45,color="#9467bd",edgecolors="none")
    axes[1].set_xlabel(FEATURE_LABELS["Water to Binder Ratio"], fontsize=10)
    axes[1].set_ylabel(FEATURE_LABELS[TARGET_COL], fontsize=10)
    axes[1].set_title("(b) Strength vs. Water-to-Binder Ratio", fontsize=11)
    _clean_axes(axes[1])
    # Panel (c): Linear Regression Baseline Parity Plot
    min_val = min(float(np.min(y_test)), float(np.min(y_test_pred)))
    max_val = max(float(np.max(y_test)), float(np.max(y_test_pred)))
    axes[2].scatter(y_test,y_test_pred,s=18,alpha=0.6,color="#1f77b4",edgecolors="none",label=f"MAE = {baseline_metrics['test_mae']:.2f} MPa\nR² = {baseline_metrics['test_r2']:.3f}")
    axes[2].plot([min_val, max_val],[min_val, max_val],color="#333333",linewidth=1.2,linestyle="--",label="Ideal (y = x)")
    axes[2].set_xlabel("Actual Strength (MPa)", fontsize=10)
    axes[2].set_ylabel("Predicted Strength (MPa)", fontsize=10)
    axes[2].set_title("(c) OLS Baseline (Engineered Features)", fontsize=11)
    axes[2].legend(fontsize=8.5, frameon=False, loc="upper left")
    _clean_axes(axes[2])
    fig.suptitle("Fig. 5.12: Engineered Features & Classical Regression Baseline",fontsize=13,fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_engineered_ffnn_training(histories, save_path, labels=None, baseline_mae=None):
    """Plots log-log train vs. test MAE convergence curves (Fig. 5.13)"""
    if not histories:
        raise ValueError("histories must contain at least one Keras history dict.")
    n_panels = len(histories)
    if labels is None:
        labels = [f"{i + 1}-Layer FFNN (Engineered)" for i in range(n_panels)]
    elif len(labels) != n_panels:
        raise ValueError("labels length must match histories length.")
    _prepare_plot_path(save_path)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels, 4.4), sharey=True, squeeze=False)
    for i, (hist, label) in enumerate(zip(histories, labels)):
        ax = axes[0, i]
        epochs = np.arange(1, len(hist["mae"]) + 1)
        ax.loglog(epochs, hist["mae"], color="#1f77b4", linewidth=1.6, label="Train MAE")
        ax.loglog(epochs,hist["val_mae"],color="#d95f02",linewidth=1.6,linestyle="--",label=f"Test MAE ({hist['val_mae'][-1]:.2f} MPa)")
        if baseline_mae is not None:
            ax.axhline(baseline_mae,color="#555555",linewidth=1.1,linestyle=":",label=f"OLS Baseline ({baseline_mae:.2f} MPa)")
        ax.set_title(label, fontsize=11)
        ax.set_xlabel("Epoch (log scale)", fontsize=10)
        if i == 0:
            ax.set_ylabel("MAE [MPa] (log scale)", fontsize=10)
        ax.set_xlim(1, epochs[-1])
        ax.legend(fontsize=8.5, frameon=False)
        _clean_axes(ax)
    fig.suptitle("Fig. 5.13: Engineered-Feature FFNN Convergence (Log-Log)",fontsize=13,fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)