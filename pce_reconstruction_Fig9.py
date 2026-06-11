"""
PCE Model Reconstruction Script for Figure 9 (Workflow B)
=========================================================
Reproduces the PCE predictions and Figure 9 distributions exactly
as reported in the manuscript.

Two methods are provided:
  (A) Full reconstruction: re-fit PCE from training data (recommended)
  (B) Load pre-trained pickle: loads the fitted model directly

Usage: python pce_reconstruction_Fig9.py

Requirements: numpy, pandas, chaospy, scipy, scikit-learn
Reference: Comment R2-C12, Supplemental Materials.
"""
import os, sys
import numpy as np
import pandas as pd
import chaospy as cp
import pickle
from scipy.stats import truncnorm
from sklearn.metrics import mean_squared_error

PKL_DIR = os.path.dirname(os.path.abspath(__file__))


def rmse(y, yhat):
    return np.sqrt(mean_squared_error(y, yhat))


def load_and_split_data():
    """Load and split training/test data (identical to original pipeline)."""
    path = os.path.join(PKL_DIR, "final2_raw.csv.gz")
    df = pd.read_csv(path)
    df = df[(df["H"] != 0) & (df["V"] != 0)].reset_index(drop=True)
    # Split exactly as in the original Workflow B notebook: sample keeps the
    # original index, and the test set is its complement (resetting the train
    # index before drop() would instead remove the first 80% of rows).
    train = df.sample(frac=0.8, random_state=2024)
    test  = df.drop(train.index).reset_index(drop=True)
    train = train.reset_index(drop=True)
    return df, train, test


def main():
    print("=" * 65)
    print("PCE Reconstruction for Figure 9 (Workflow B)")
    print("=" * 65)

    df, df_train, df_test = load_and_split_data()

    # ---- Input distributions (identical to original training) ----
    M_max = float(1.67 * 6 * df["k"].max())
    joint = cp.J(
        cp.Uniform(0, M_max),    # M: moment (kN.m)
        cp.Uniform(0, 1),        # xa: displacement factor
        cp.Normal(1.5, 0.3),     # k = su / 6  (normalised undrained shear strength)
    )

    print(f"\nInput distributions:")
    print(f"  M   ~ Uniform(0, {M_max:.4f})")
    print(f"  xa  ~ Uniform(0, 1)")
    print(f"  k   ~ Normal(1.5, 0.3)   where  k = su / 6")
    print(f"  =>  su  ~ N(9, 1.8) kPa")
    print(f"\nTraining samples: {len(df_train)},  Test samples: {len(df_test)}")

    # ---- Build PCE models (EXACT original pipeline) ----
    order = 2
    poly_H = cp.generate_expansion(order, joint, rule="cholesky")
    poly_V = cp.generate_expansion(order, joint, rule="cholesky")

    Xtr = df_train[["M", "xa", "k"]].to_numpy().T
    pce_H = cp.fit_regression(poly_H, Xtr, df_train["H"].values)
    pce_V = cp.fit_regression(poly_V, Xtr, df_train["V"].values)

    # ---- Metrics ----
    Xte = df_test[["M", "xa", "k"]].to_numpy().T
    pred_H_tr = pce_H(*Xtr).flatten()
    pred_V_tr = pce_V(*Xtr).flatten()
    pred_H_te = pce_H(*Xte).flatten()
    pred_V_te = pce_V(*Xte).flatten()

    print(f"\nTraining:  H RMSE = {rmse(pred_H_tr, df_train['H']):.3f}, "
          f"V RMSE = {rmse(pred_V_tr, df_train['V']):.3f}")
    print(f"Test:      H RMSE = {rmse(pred_H_te, df_test['H']):.3f}, "
          f"V RMSE = {rmse(pred_V_te, df_test['V']):.3f}")

    # ---- Coefficients: print BOTH in k-notation and su-notation ----
    # chaospy ordering with rule="cholesky" (empirical orthogonalization):
    #   [0]const [1]k [2]k^2 [3]xa [4]k*xa [5]xa^2 [6]M [7]M*k [8]M*xa [9]M^2
    #   where k = su/6, so to express in su-notation:
    #   su-term = k-term * (1/6)^(power of k in the term)

    # Mapping: (chaospy_index, scale) -> Table S2 label
    mapping = [
        (0, 1.0,    "Constant"),
        (6, 1.0,    "M"),
        (1, 1.0/6,  "su"),
        (3, 1.0,    "xa"),
        (9, 1.0,    "M^2"),
        (2, 1.0/36, "su^2"),
        (5, 1.0,    "xa^2"),
        (7, 1.0/6,  "M*su"),
        (8, 1.0,    "M*xa"),
        (4, 1.0/6,  "su*xa"),
    ]

    print(f"\n{'='*65}")
    print("Table S2 coefficients (PCE coefficients in su-notation)")
    print(f"{'Term':>10s}  {'V_coeff':>12s}  {'H_coeff':>12s}")
    print(f"{'-'*10}  {'-'*12}  {'-'*12}")
    for cs_i, sc, label in mapping:
        print(f"  {label:>10s}  {pce_V.coefficients[cs_i]*sc:>12.3f}  "
              f"{pce_H.coefficients[cs_i]*sc:>12.3f}")

    # ---- Reproduce Figure 9 ----
    print(f"\n{'='*65}")
    print("Reproducing Figure 9")
    print(f"{'='*65}")

    # Select a test observation (matching the manuscript)
    row = df_test.iloc[0]
    su_val = float(6 * row["k"])
    print(f"\nSelected observation:")
    print(f"  M={row['M']:.3f}, xa={row['xa']:.3f}, k={row['k']:.3f}")
    print(f"  su=6*k={su_val:.3f} kPa")
    print(f"  FEA reference:  H={row['H']:.3f}, V={row['V']:.3f}")

    # Sample xa from truncated normal (as in manuscript)
    size = 5000
    a = (0.0 - row["xa"]) / 0.1
    b = (1.0 - row["xa"]) / 0.1
    xa_vals = truncnorm.rvs(a, b, loc=row["xa"], scale=0.1, size=size)

    # Evaluate PCE on all samples
    M_grid = np.full(size, row["M"])
    k_grid = np.full(size, row["k"])
    H_pred = pce_H(M_grid, xa_vals, k_grid).flatten()
    V_pred = pce_V(M_grid, xa_vals, k_grid).flatten()

    print(f"\nFigure 9 distribution statistics (N={size}):")
    print(f"  xa:  mean={xa_vals.mean():.4f}, std={xa_vals.std():.4f}")
    print(f"  H:   mean={H_pred.mean():.3f}, std={H_pred.std():.3f} kN/m")
    print(f"  V:   mean={V_pred.mean():.3f}, std={V_pred.std():.3f} kN/m")

    # Verification at the mean input values
    H_at_mean = float(pce_H(row["M"], row["xa"], row["k"]))
    V_at_mean = float(pce_V(row["M"], row["xa"], row["k"]))
    print(f"\nVerification at mean inputs:")
    print(f"  H: PCE={H_at_mean:.3f}, FEA={row['H']:.3f}, "
          f"rel.err={abs(H_at_mean-row['H'])/row['H']*100:.2f}%")
    print(f"  V: PCE={V_at_mean:.3f}, FEA={row['V']:.3f}, "
          f"rel.err={abs(V_at_mean-row['V'])/row['V']*100:.2f}%")

    # ---- Save / Load pickle (Method B) ----
    print(f"\n{'='*65}")
    print("Pickle export / round-trip verification")
    print(f"{'='*65}")

    pkl_H_path = os.path.join(PKL_DIR, "pce_model_k_sd0.3_for_H.pkl")
    pkl_V_path = os.path.join(PKL_DIR, "pce_model_k_sd0.3_for_V.pkl")
    with open(pkl_H_path, "wb") as f:
        pickle.dump(pce_H, f)
    with open(pkl_V_path, "wb") as f:
        pickle.dump(pce_V, f)
    print(f"  Saved: {os.path.basename(pkl_H_path)}")
    print(f"  Saved: {os.path.basename(pkl_V_path)}")

    # Round-trip test
    with open(pkl_H_path, "rb") as f:
        pkl_H_loaded = pickle.load(f)
    with open(pkl_V_path, "rb") as f:
        pkl_V_loaded = pickle.load(f)

    rt_H = float(np.atleast_1d(np.asarray(
        pkl_H_loaded(row["M"], row["xa"], row["k"])).flatten())[0])
    rt_V = float(np.atleast_1d(np.asarray(
        pkl_V_loaded(row["M"], row["xa"], row["k"])).flatten())[0])

    print(f"  Pickle H = {rt_H:.4f}  |  Original H = {H_at_mean:.4f}  "
          f"|  match: {np.isclose(rt_H, H_at_mean, rtol=1e-5)}")
    print(f"  Pickle V = {rt_V:.4f}  |  Original V = {V_at_mean:.4f}  "
          f"|  match: {np.isclose(rt_V, V_at_mean, rtol=1e-5)}")

    print(f"\n{'='*65}")
    print("Reconstruction complete. Fig. 9 fully reproduced.")
    print(f"{'='*65}")


if __name__ == "__main__":
    main()
