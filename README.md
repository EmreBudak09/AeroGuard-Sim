# AeroGuard-Sim

**AeroGuard-Sim** is a deep learning-based 2D jet and rocket aerodynamic & structural stress simulation room. The project is designed as a modular multi-phase engineering pipeline that synthesizes parametric aerospace flight scenarios, trains a fast neural surrogate model to predict pressure, thermal, and structural stress fields, and presents interactive real-time diagnostics in a desktop GUI.

![AeroGuard-Sim Synthetic Sample Preview](data/exports/sample_preview.png)

---

## Project Status: Phase 2 Complete

- [x] **Phase 1 — Data Factory & Core Physics Heuristics**
  - Centralized configuration and material library (`config/settings.py`)
  - Parametric 2D airframe geometry builder supporting `rocket`, `delta_jet`, and `swept_jet` (`core/geometry_builder.py`)
  - Vectorized synthetic physics engine computing normalized pressure, thermal, and structural stress heatmaps (`core/physics_generator.py`)
  - Compressed dataset generator CLI with progress bar and preview export (`generate_dataset.py`)
- [x] **Phase 2 — PyTorch Surrogate U-Net Model & CUDA Training Pipeline**
  - Reproducible 80/20 PyTorch `Dataset` / `DataLoader` pipeline (`ml/dataset.py`)
  - Lightweight 4-level 2D U-Net surrogate (`AeroGuardUNet`, ~7.76M params) tailored for `128 × 128` grids (`ml/model_unet.py`)
  - Mixed-precision (AMP) CUDA training pipeline with `AdamW`, `ReduceLROnPlateau`, and combined MSE + L1 loss (`ml/train.py`)
  - Reusable low-latency inference engine (`AeroGuardPredictor`, `ml/inference.py`)
- [ ] **Phase 3 — Interactive Simulation Room UI (Planned)**
  - PySide6 desktop interface with live Mach, Angle of Attack, material, and geometry controls
  - Real-time heatmap rendering and structural margin warnings

---

## Phase 2 Training Results

Trained on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** with `torch 2.6.0+cu124` and automatic mixed precision (`torch.amp`):

| Metric | Value |
| --- | :---: |
| Architecture | `AeroGuardUNet` (4 → 3 channels, base width 32) |
| Trainable Parameters | `7,763,395` |
| Dataset Split | `1,600` train / `400` validation (`batch_size = 32`) |
| Loss Function | `MSE + 0.20 × L1` |
| Epochs / Training Time | `25` epochs in `96.5 s` (~`3.8 s` / epoch) |
| Best Validation Loss | `0.00130` (Epoch 25) |
| Best Validation MAE | `0.00587` (~0.59% mean error on `[0, 1]`) |
| Single-Sample GPU Latency | `4.63 ms` (via `AeroGuardPredictor`) |

### Loss Curve

![AeroGuardUNet Training and Validation Loss](data/exports/training_curve.png)

### Validation Predictions (Ground Truth vs. U-Net vs. Absolute Error)

![AeroGuardUNet Validation Prediction Preview](data/exports/prediction_preview.png)

---

## Multi-Layer Architecture

```mermaid
flowchart LR
    A["Config Layer<br/>(config/settings.py)"] --> B["Geometry Builder<br/>(core/geometry_builder.py)"]
    B --> C["Synthetic Physics Engine<br/>(core/physics_generator.py)"]
    C --> D["Dataset Archive<br/>(data/synthetic/*.npz)"]
    D --> E["Phase 2: AeroGuardUNet<br/>(ml/train.py & inference.py)"]
    E --> F["Phase 3: PySide6 Simulation Room<br/>(Planned)"]
```

---

## Tensor Specification

Each generated scenario produces two `float32` tensors at resolution `128 × 128`:

| Tensor | Shape | Channels | Description |
| --- | --- | --- | --- |
| `X` (Input) | `(4, 128, 128)` | `0`: Body Mask<br/>`1`: Normalized Mach<br/>`2`: Normalized AoA<br/>`3`: Normalized Material Strength | `mask ∈ {0, 1}`; Mach `[0.5, 5.0]`, AoA `[-15°, +15°]`, and material strength `[0.5, 1.5]` scaled to `[0.0, 1.0]` |
| `Y` (Target) | `(3, 128, 128)` | `0`: `pressure_map`<br/>`1`: `thermal_map`<br/>`2`: `stress_map` | Normalized `[0.0, 1.0]` aerodynamic pressure/shockwave, aerodynamic heating, and internal structural stress fields |

### Included Material Profiles

| Material | Strength Factor | Thermal Limit | Max Service Temp (K) | Density (kg/m³) |
| --- | :---: | :---: | :---: | :---: |
| Aluminum | `0.65` | `0.55` | `500` | `2700` |
| Titanium | `1.15` | `1.10` | `900` | `4500` |
| Carbon Composite | `1.40` | `1.35` | `1400` | `1600` |

---

## Repository Structure

```text
AeroGuard-Sim/
├── config/
│   ├── __init__.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── geometry_builder.py
│   └── physics_generator.py
├── ml/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model_unet.py
│   ├── train.py
│   ├── inference.py
│   └── weights/             # Local checkpoints (*.pt ignored by Git)
├── data/
│   ├── synthetic/           # Local compressed datasets (*.npz ignored by Git)
│   └── exports/
│       ├── sample_preview.png
│       ├── training_curve.png
│       └── prediction_preview.png
├── .gitignore
├── README.md
├── generate_dataset.py
└── requirements.txt
```

---

## Setup & Usage

1. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```
   > For NVIDIA CUDA GPU acceleration, install the matching CUDA build of PyTorch (e.g., `pip install torch --index-url https://download.pytorch.org/whl/cu124`).

2. **Phase 1 — Generate the synthetic dataset (default: 2000 samples):**
   ```bash
   python generate_dataset.py
   ```
   Optional flags: `python generate_dataset.py --num-samples 500 --seed 123`

3. **Phase 2 — Train the PyTorch U-Net surrogate model:**
   ```bash
   python -m ml.train --epochs 25 --batch-size 32
   ```
   Saves the best checkpoint to `ml/weights/best_aeroguard.pt` and exports `training_curve.png` and `prediction_preview.png` to `data/exports/`.

4. **Run single-sample inference:**
   ```python
   from ml.inference import AeroGuardPredictor

   predictor = AeroGuardPredictor()
   pred_maps, latency_ms = predictor.predict(x_tensor)  # pred_maps: (3, 128, 128)
   ```

---

## License

Developed as part of the AeroGuard-Sim engineering project.
