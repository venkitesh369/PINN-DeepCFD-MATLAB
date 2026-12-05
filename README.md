# PI-DeepCFD in MATLAB

This project uses a Physics-Informed Neural Network (PINN) in MATLAB to predict 2D steady fluid flow (horizontal velocity Ux, vertical velocity Uy, and pressure P) around new, unseen obstacle shapes.

---

## Results (146 Unseen Test Shapes)

Trained two identical U-Net models on the same dataset split (681 train, 146 validation, 146 unseen test shapes):
- **Data-Only U-Net:** Trained only to match the OpenFOAM simulation data.
- **PI-DeepCFD (PINN):** Trained to match the data while also obeying the 2D Navier-Stokes physics equations (mass and momentum conservation).

| Metric (146 Unseen Shapes) | Data-Only U-Net | PI-DeepCFD (PINN) | Difference |
| :--- | :---: | :---: | :--- |
| **Ux Error (RMSE) / Accuracy (R2)** | 0.00206 / 0.99844 | 0.00215 / 0.99830 | Almost identical |
| **Uy Error (RMSE) / Accuracy (R2)** | 0.00084 / 0.99762 | 0.00092 / 0.99715 | Almost identical |
| **Pressure Error (RMSE) / Accuracy (R2)** | 0.00036 / 0.99824 | 0.00041 / 0.99773 | Almost identical |
| **Mass Conservation Error (Continuity RMS)** | 0.03462 | **0.00822** | **76.3% lower (4.2x better)** |
| **Momentum Error (Navier-Stokes RMS)** | 0.01395 | **0.00787** | **43.6% lower (1.8x better)** |
| **Prediction Speed** | 10.79 ms / shape | **8.44 ms / shape** | ~118 shapes per second |

Adding the physics equations made the predictions much more physically accurate without losing field accuracy.

![Flow Field Comparison](results/field_comparison.png)
![Physics Ablation](results/physics_ablation.png)

---

## How It Works

1. **Data Cleaning (`src/prepareDeepCFD.m`):** Removes broken/diverged OpenFOAM runs from the raw DeepCFD dataset (keeping 973 clean simulations), fixes negative placeholder values inside the solid obstacle distance map, and verifies the grid spacing and fluid viscosity.
2. **Model (`src/buildPIUNet.m`):** A 4-level U-Net built natively in MATLAB (`dlnetwork`) with smooth ELU activations and three separate output heads for Ux, Uy, and Pressure. It takes only the shape geometry (distance maps and region mask) as input.
3. **Physics-Informed Training (`src/trainPIDeepCFD.m`):** For the first 15 epochs, the model learns from the simulation data. Over the next 15 epochs, the mass and momentum conservation losses are smoothly turned on using finite differences on interior fluid cells.

---

### Requirements
- MATLAB R2023b or newer
- Deep Learning Toolbox
- Parallel Computing Toolbox *(optional — runs on CPU if no GPU is found)*
## References
- **DeepCFD Dataset & U-Net:** M. D. Ribeiro et al., *"DeepCFD: Efficient Steady-State Laminar Flow Approximation with Deep Convolutional Neural Networks,"* arXiv:2004.08826 (2020). [Zenodo Dataset](https://zenodo.org/records/3666056)
- **Physics-Informed Neural Networks:** M. Raissi, P. Perdikaris, and G. E. Karniadakis, *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations,"* Journal of Computational Physics, 378, 686–707 (2019).
