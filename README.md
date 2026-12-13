# PI-DeepCFD in MATLAB

This project implements a Physics-Informed Neural Network (PI-DeepCFD) in MATLAB using the Deep Learning Toolbox to predict steady-state 2D laminar incompressible flow (horizontal velocity $U_x$, vertical velocity $U_y$, and kinematic pressure $p$) around unseen 2D obstacle geometries.

---

## Dataset Setup

This project uses the **DeepCFD** steady-state 2D laminar flow dataset (Ribeiro et al., 2020; $79 \times 172$ uniform grid with signed distance fields and OpenFOAM `simpleFOAM` velocity/pressure solutions):

1. **Automatic download (recommended):** Running `prepareDeepCFD` from the repository root in MATLAB automatically downloads `data.zip` from [Zenodo Record 3666056](https://zenodo.org/records/3666056) into `data/raw/`, extracts `dataX.pkl` and `dataY.pkl`, removes 8 diverged OpenFOAM cases (`981 -> 973` clean geometries), clamps negative obstacle SDF sentinel values to `0`, constructs `physCfg`, and writes `deepcfd_clean.mat` to the repository root.
2. **Manual download (offline alternative):** Download `data.zip` from [Zenodo Record 3666056](https://zenodo.org/records/3666056), extract `dataX.pkl` and `dataY.pkl` into `data/raw/`, and run `prepareDeepCFD`.

> **Held-out sample provenance:** The included demo file (`data/sample/deepcfd_sample.mat`) contains 5 geometries drawn strictly from the deterministic held-out **test split** (the final 15% / 146 shapes of the 70/15/15 split recorded in `split`), exported via `prepareDeepCFD('data/raw', 'deepcfd_clean.mat', true)`.

---

## How to Run

### Requirements
- **MATLAB R2024a or newer** (tested on **MATLAB R2026b**)
- **Deep Learning Toolbox**
- **Parallel Computing Toolbox** *(optional — automatically falls back to CPU if no GPU is available)*
- **Python + NumPy configured via `pyenv`** *(only required for `prepareDeepCFD` to read raw Zenodo `.pkl` files; **not** required for the quick demo)*

### 1. Quick Demo (No Dataset Download Required)
From the repository root in MATLAB, run:
```matlab
run_all
```
This loads the pre-trained checkpoints (`models/deepcfd_data_best.mat` and `models/deepcfd_pinn_best.mat`) and the 5-shape held-out test sample (`data/sample/deepcfd_sample.mat`), prints accuracy, PDE residual, and inference timing metrics alongside the OpenFOAM ground-truth reference, and saves `field_comparison.png` and `physics_ablation.png` to `results/`. GPU is optional.

### 2. Full Preprocessing, Training & Evaluation Pipeline
From the repository root in MATLAB:
```matlab
addpath('src');

% 1. Download/preprocess raw Zenodo data -> saves deepcfd_clean.mat in repository root
prepareDeepCFD();

% 2. Train Data-Only baseline and Physics-Informed U-Net
%    Note: Checkpoints (deepcfd_data_best.mat, deepcfd_pinn_best.mat) are saved
%    to the current working directory (repository root), not models/.
trainPIDeepCFD('data');
trainPIDeepCFD('pinn');

% 3. Evaluate on the full 146-shape held-out test set
evaluatePIDeepCFD('deepcfd_data_best.mat', 1);
evaluatePIDeepCFD('deepcfd_pinn_best.mat', 1);
```
To update the quick-demo weights, copy the newly saved `.mat` checkpoints from the repository root into `models/`.

---

## Results & Physical Residual Context (146 Unseen Test Shapes)

Both models share the exact same 4-level multi-head U-Net architecture (`src/buildPIUNet.m`) and deterministic split (`681` train / `146` validation / `146` unseen test shapes):
- **Data-Only U-Net:** Trained with supervised field loss against OpenFOAM ground truth.
- **PI-DeepCFD (PINN):** Trained with supervised field loss plus a ramped-in 2D steady Navier-Stokes PDE loss (continuity and momentum residuals evaluated via second-order central finite differences on interior fluid cells).

| Metric (146 Unseen Shapes) | OpenFOAM Ground Truth\* | Data-Only U-Net | PI-DeepCFD (PINN) | PI-DeepCFD vs. Data-Only |
| :--- | :---: | :---: | :---: | :--- |
| **$U_x$ RMSE / $R^2$** | `0.00000` / `1.00000` | `0.00206` / `0.99844` | `0.00215` / `0.99830` | Comparable ($R^2 \ge 0.998$) |
| **$U_y$ RMSE / $R^2$** | `0.00000` / `1.00000` | `0.00084` / `0.99762` | `0.00092` / `0.99715` | Comparable ($R^2 \ge 0.997$) |
| **Pressure $p$ RMSE / $R^2$** | `0.00000` / `1.00000` | `0.00036` / `0.99824` | `0.00041` / `0.99773` | Comparable ($R^2 \ge 0.997$) |
| **Continuity Residual (RMS)** | `0.05641` *(sample: `0.05966`)* | `0.03462` | **`0.00822`** | **76.3% lower discrete residual** |
| **Momentum Residual (RMS)** | `0.01612` *(sample: `0.01729`)* | `0.01395` | **`0.00787`** | **43.6% lower discrete residual** |

Adding the Navier-Stokes conservation loss achieves a **76.3% lower discrete continuity residual** and **43.6% lower discrete momentum residual** on the uniform grid stencil than the data-only baseline while maintaining $R^2 \ge 0.997$ across all three flow fields.

*\*Note on OpenFOAM reference residuals:* When evaluated on the uniform $79 \times 172$ grid stencil, the OpenFOAM `simpleFOAM` ground truth has a non-zero discrete residual (`0.05641` continuity RMS and `0.01612` momentum RMS across the 146 test cases; `0.05966` and `0.01729` on the 5-shape sample). This reflects finite-volume-to-uniform-grid interpolation and finite-difference discretization error on the resampled mesh rather than solver non-convergence, and explains why a network trained directly with the discrete stencil residual attains lower discrete residuals than both the data-only model and the interpolated reference.

![Flow Field Comparison](results/field_comparison.png)
![Physics Ablation](results/physics_ablation.png)

---

## Computational Cost: Traditional CFD vs. Neural Surrogates

Timings below were measured in **MATLAB R2026b** on an **NVIDIA GeForce RTX 4050 Laptop GPU (6.4 GB)** (warmed-up forward passes averaged over 20 runs on the held-out sample batch):

| Method | One-Time Training Cost | Per-Shape Solve / Inference Time | Relative Speedup vs. OpenFOAM |
| :--- | :---: | :---: | :--- |
| **OpenFOAM (`simpleFOAM`, Ribeiro et al. 2020)** | None | `~10–60 s` *(CPU, per 2D laminar case)* | `1×` (Baseline) |
| **Data-Only U-Net (MATLAB)** | `~3 min` *(GPU)* | **`~5.0 ms / shape`** *(GPU)* | **$\sim 2\times 10^3$–$10^4\times$** |
| **PI-DeepCFD (MATLAB)** | `~5 min` *(GPU)* | **`~5.0 ms / shape`** *(GPU)* | **$\sim 2\times 10^3$–$10^4\times$ (equivalent)** |

Because **Data-Only U-Net** and **PI-DeepCFD** share an identical inference architecture (the physics loss is evaluated only during training), their inference runtimes are **equivalent** (`~4.96 ms/shape` average; sub-millisecond variations between individual runs are timing noise). Consistent with the DeepCFD benchmark (Ribeiro et al., 2020), once the one-time offline training cost is amortized across parametric geometry sweeps, neural inference predicts full 2D velocity and pressure fields roughly **three to four orders of magnitude faster** than solving `simpleFOAM` from scratch for each new shape.

---

## How It Works

1. **Data Preprocessing (`src/prepareDeepCFD.m`):** Downloads/reads the raw Zenodo DeepCFD archive, removes diverged OpenFOAM runs (retaining 973 clean simulations), clamps negative obstacle SDF sentinel values to `0`, verifies grid spacing and effective viscosity, and saves `deepcfd_clean.mat`.
2. **Multi-Head U-Net (`src/buildPIUNet.m`):** A 4-level encoder-decoder built directly on `dlnetwork` with ELU activations and three dedicated output heads ($U_x$, $U_y$, $p$) taking only the geometry channels (obstacle SDF, flow region mask, wall SDF) as input.
3. **Physics-Informed Training (`src/trainPIDeepCFD.m`):** Trains on normalized data with hard solid-cell masking (`dlfeval`/`dlgradient`, `adamupdate`, gradient clipping, and validation checkpointing), smoothly ramping in the Navier-Stokes continuity and momentum residuals over epochs 15–30.