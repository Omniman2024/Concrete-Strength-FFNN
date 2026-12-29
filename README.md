# Concrete Compressive Strength — Feed-Forward Neural Networks (Ch. 5)

A modular TensorFlow/Keras reproduction of the **Section 5.5 Concrete Compressive Strength** case study from Ryan G. McClarren’s *Machine Learning for Engineers* (Chapter 5: Feed-Forward Neural Networks).

The project evaluates how **network depth**, **progressive layer warm-starting**, and **civil-engineering feature engineering** (`log(Age)` and `Water-to-Binder Ratio`) impact predictive accuracy on Yeh's UCI Concrete Compressive Strength dataset (1,030 samples, $\sigma = 16.698\text{ MPa}$).

---

## Key Results

All models share the same fixed 80/20 train/test split (`824` train / `206` test, `random_state=42`) with train-only z-score normalization (`StandardScaler`), `tanh` hidden activations, $L_2 = 5 \times 10^{-4}$ weight decay, and Adam (`lr = 3e-3`, `batch_size = 64`, `1,500` epochs).

### Section 5.5.1 — Raw Independent Variables (8 Features)

| Model | Warm Started | Train MAE (MPa) | Test MAE (MPa) | Train $R^2$ | Test $R^2$ | Textbook Test MAE | Textbook Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1-Layer FFNN (8)** | None | 3.840 | 4.552 | 0.907 | 0.863 | 5.52 | 0.800 |
| **2-Layer FFNN (8, 8)** | `hidden_1` | 2.925 | **3.849** | 0.942 | **0.883** | 4.96 *(8, 2)* | 0.831 *(8, 2)* |
| **3-Layer FFNN (8, 8, 8)** | `hidden_1`, `hidden_2` | 2.806 | 4.219 | 0.947 | 0.870 | 5.05 *(8, 2, 2)* | 0.830 *(8, 2, 2)* |

### Section 5.5.2 — Engineered Features (8 Raw + `Log Age` + `Water to Binder Ratio`)

| Model | Warm Started | Train MAE (MPa) | Test MAE (MPa) | Train $R^2$ | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **OLS Regression (10 features)** | N/A | 5.482 | 5.244 | 0.826 | 0.832 |
| **1-Layer FFNN (8)** | None | 3.493 | 4.417 | 0.922 | 0.870 |
| **2-Layer FFNN (8, 8)** | `hidden_1` | 2.761 | 3.962 | 0.949 | **0.890** |

### Takeaways

* **Depth & Overfitting Turning Point:** Progressive warm-starting from 1 to 2 hidden layers improves test MAE and $R^2$ sharply; adding a 3rd hidden layer continues lowering train MAE (`2.925 -> 2.806 MPa`) while degrading test MAE (`3.849 -> 4.219 MPa`), reproducing the exact overfitting threshold observed in Section 5.5.1.
* **Domain Features Boost Both Classical & Neural Models:** Adding $\ln(\text{Age})$ and $\text{Water} / (\text{Cement} + \text{Slag} + \text{Fly Ash})$ raises plain OLS regression (`5.244 MPa`, $R^2 = 0.832$) above the textbook's 1-layer raw neural network (`5.52 MPa`, $R^2 = 0.800$), improves the 1-layer FFNN (`4.552 -> 4.417 MPa`), and lifts the 2-layer FFNN to the highest overall $R^2$ (`0.890`).
* **Implementation Note:** Lower test MAEs relative to the printed textbook reflect mini-batch Adam optimization (`batch_size = 64`, `lr = 3e-3`) and uniform 8-unit hidden layers rather than the textbook's narrower `(8, 2)` and `(8, 2, 2)` bottlenecks.

---

## Figures

### Fig. 5.10 — Exploratory Data Analysis (Raw Features)
![Fig. 5.10 EDA Scatter](results/plots/fig5_10_eda_scatter.png)

### Fig. 5.11 — Raw-Feature FFNN Training Convergence
![Fig. 5.11 Raw FFNN Training](results/plots/fig5_11_raw_ffnn_training.png)

### Fig. 5.12 — Engineered Features & OLS Baseline
![Fig. 5.12 Engineered Features](results/plots/fig5_12_engineered_features.png)

### Fig. 5.13 — Engineered-Feature FFNN Convergence (Log-Log)
![Fig. 5.13 Engineered FFNN Training](results/plots/fig5_13_engineered_ffnn_training.png)

---

## Repository Structure

```text
concrete-strength-ffnn/
├── data/
│   ├── raw/                     # Auto-downloaded UCI dataset (gitignored)
│   └── processed/               # Cleaned CSV (gitignored)
├── results/
│   ├── models/                  # Saved .keras weights (gitignored)
│   └── plots/                   # Generated Matplotlib figures (tracked)
├── scripts/
│   ├── prepare_data.py          # Step 1: Fetch/clean dataset + Fig. 5.10
│   ├── train_raw_ffnn.py        # Step 2: Sec. 5.5.1 models + Fig. 5.11
│   └── train_engineered_ffnn.py # Step 3: Sec. 5.5.2 baseline/models + Figs. 5.12–5.13
├── src/
│   ├── __init__.py              # Package exports
│   ├── data_loader.py           # UCI fetch, cleaning, split & z-score scaling
│   ├── features.py              # Domain features (log Age, Water/Binder) & OLS baseline
│   ├── models.py                # Keras FFNN builder, warm-start transfer & training loop
│   └── visualizer.py            # Pure-Matplotlib plotting for Figs. 5.10–5.13
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup & Execution

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the full reproducible pipeline
python scripts/prepare_data.py && python scripts/train_raw_ffnn.py && python scripts/train_engineered_ffnn.py
```

---

## Reference

* McClarren, R. G. (2021). *Machine Learning for Engineers: Using Data to Solve Problems for Physical Systems* (Chapter 5, Section 5.5). Springer.
* Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808. UCI Machine Learning Repository (Dataset ID: 165).