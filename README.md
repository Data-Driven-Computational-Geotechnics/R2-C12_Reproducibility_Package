# R2-C12 Reproducibility Package

Reproducibility package accompanying the manuscript's response to reviewer comment **R2-C12** (Supplemental Materials). It reconstructs the Polynomial Chaos Expansion (PCE) surrogate models of **Workflow B** and reproduces the predictive distributions shown in **Figure 9**, as well as the PCE coefficients listed in **Table S2**.

## Contents

| File | Description |
| --- | --- |
| `pce_reconstruction_Fig9.py` | Main script: rebuilds the PCE models from raw data and reproduces Figure 9 |
| `final2_raw.csv.gz` | Raw FEA dataset (inputs `M`, `xa`, `k` and responses `H`, `V`) |
| `pce_model_k_sd0.3_for_H.pkl` | Pre-trained PCE model for the horizontal capacity `H` |
| `pce_model_k_sd0.3_for_V.pkl` | Pre-trained PCE model for the vertical capacity `V` |

## Requirements

- Python ≥ 3.8
- `numpy`, `pandas`, `scipy`, `scikit-learn`, `chaospy`

Install with:

```bash
pip install numpy pandas scipy scikit-learn chaospy
```

## Usage

```bash
python pce_reconstruction_Fig9.py
```

The script supports two reconstruction methods:

- **Method A (full reconstruction, recommended):** re-fits the order-2 PCE models from `final2_raw.csv.gz` using the exact original pipeline (80/20 train–test split with `random_state=2024`, Cholesky-based expansion).
- **Method B (pre-trained models):** loads the fitted models directly from the `.pkl` files; the script performs a round-trip verification confirming both methods agree.

## What the script reports

1. **Input distributions** used for the PCE basis:
   - `M ~ Uniform(0, M_max)` — moment (kN·m)
   - `xa ~ Uniform(0, 1)` — displacement factor
   - `k ~ Normal(1.5, 0.3)` where `k = su / 6`, i.e. `su ~ N(9, 1.8)` kPa
2. **Train/test RMSE** of the fitted PCE models for `H` and `V`.
3. **Table S2 coefficients** — PCE coefficients converted to `su`-notation.
4. **Figure 9 reconstruction** — for the selected test observation, `xa` is sampled from a truncated normal (N = 5000) and propagated through the PCE models, yielding the predictive distributions of `H` and `V` with their means and standard deviations, plus a verification of the PCE predictions against the FEA reference at the mean inputs.
5. **Pickle round-trip check** — confirms the saved `.pkl` models reproduce the freshly fitted models.

No plotting libraries are required; the script prints all distribution statistics needed to verify Figure 9 numerically.

## Notes

- The train–test split intentionally keeps the original dataframe index when sampling (see comments in `load_and_split_data()`), matching the original Workflow B notebook exactly.
- Running the script overwrites the two `.pkl` files with the re-fitted models; since the pipeline is deterministic, the contents are identical.
