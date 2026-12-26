# AeroGuard-Sim

**AeroGuard-Sim** is a deep learning-based 2D jet and rocket aerodynamic & structural stress simulation room. The project combines a parametric synthetic physics factory, a CUDA-trained PyTorch U-Net surrogate model, and a clean light-themed PySide6 desktop GUI for real-time stress evaluation, SQLite run tracking, and report export.

![AeroGuard-Sim Synthetic Sample Preview](data/exports/sample_preview.png)

---

## Project Status: Phase 4 Complete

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
- [x] **Phase 3 — Light-Themed PySide6 Simulation Room UI**
  - Material-aware critical stress evaluator & hotspot detector (`core/evaluator.py`)
  - SQLite persistence manager for simulation run history (`storage/db_manager.py`)
  - High-resolution light-themed PNG report exporter (`storage/report_exporter.py`)
  - High-contrast light-themed PySide6 desktop app with live EN/TR toggle, non-blocking `QThread` inference, interactive 2×2 heatmap viewer, safety diagnostics card, and Run History tab (`ui/`, `main.py`)
- [x] **Phase 4 — Altitude & Atmospheric Density Integration (5-Channel U-Net)**
  - Exponential atmospheric density model $\rho(h) / \rho_0 = e^{-h / H}$ (`H = 8.5 km`, `h ∈ [0, 50] km`)
  - Expanded 5-channel input tensor `[mask, Mach, AoA, material, altitude]`
  - Altitude slider in the UI, automatic SQLite schema migration (`altitude_km`), and altitude reporting in Run History & PNG reports

---

## Latest Training Results (Phase 4 — 5-Channel U-Net)

Trained on an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)** with `torch 2.6.0+cu124` and automatic mixed precision (`torch.amp`):

| Metric | Value |
| --- | :---: |
| Architecture | `AeroGuardUNet` (5 → 3 channels, base width 32) |
| Trainable Parameters | `7,763,683` |
| Dataset Split | `8,000` train / `2,000` validation (`10,000` total, `batch_size = 32`) |
| Loss Function | `MSE + 0.20 × L1` |
| Epochs / Training Time | `50` epochs in `925.4 s` (~`18.5 s` / epoch) |
| Best Validation Loss | `0.00012` (Epoch 47) |
| Best Validation MAE | `0.00058` (~0.058% mean error on `[0, 1]`) |
| Single-Sample GPU Latency | `~4–5 ms` (via `AeroGuardPredictor`) |

### Loss Curve

![AeroGuardUNet Training and Validation Loss](data/exports/training_curve.png)

### Validation Predictions (Ground Truth vs. U-Net vs. Absolute Error)

![AeroGuardUNet Validation Prediction Preview](data/exports/prediction_preview.png)

---

## Desktop Application (Phase 3)

Launch the light-themed Simulation Room with:

```bash
python main.py
```

Key features:
- **Simulation Room tab**
  - **Left Control Panel:** Select airframe type (`rocket`, `delta_jet`, `swept_jet`), material (`Aluminum`, `Titanium`, `Carbon Composite`), Mach (`0.50–5.00`), Angle of Attack (`-15°` to `+15°`), and nose/thickness/wing geometry sliders.
  - **Center 2×2 Heatmap Viewer:** Live Geometry Mask, Pressure/Shockwave (`turbo`), Thermal Load (`inferno`), and Structural Stress (`turbo`) with red hotspot markers.
  - **Right Diagnostics Panel:** Structural Safety Score (`0–100%`), Risk badge (`LOW` / `MODERATE` / `CRITICAL`), peak metrics, critical pixel count, engineering alerts, and inference latency (`ms`).
- **Run History tab**
  - SQLite-backed table (`data/aeroguard_history.db`) with risk-colored badges, refresh, and delete controls.
- **High-Res Report Export**
  - Saves publication-ready PNG reports to `data/exports/report_<timestamp>.png`.

### Live Application Screenshots

**Simulation Room (English — Sea-Level Mach 4.80, Aluminum → `CRITICAL`)**

![AeroGuard-Sim Simulation Room EN](data/exports/ui_simulation_en.png)

**Simulation Room (Turkish — 38 km High-Altitude Mach 4.80, Titanium → `LOW`)**

![AeroGuard-Sim Simulation Room TR](data/exports/ui_simulation_tr.png)

**Run History Tab (SQLite Persistence with Altitude & Risk Badges)**

![AeroGuard-Sim Run History](data/exports/ui_history.png)

---

## Multi-Layer Architecture

```mermaid
flowchart LR
    A["Config Layer<br/>(config/settings.py)"] --> B["Geometry & Physics<br/>(core/)"]
    B --> C["PyTorch Surrogate<br/>(ml/model_unet.py & inference.py)"]
    C --> D["Critical Evaluator<br/>(core/evaluator.py)"]
    D --> E["Storage & Reports<br/>(storage/)"]
    D --> F["PySide6 Light UI<br/>(ui/ & main.py)"]
```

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
│   ├── physics_generator.py
│   └── evaluator.py
├── ml/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model_unet.py
│   ├── train.py
│   ├── inference.py
│   └── weights/                 # Local checkpoints (*.pt ignored by Git)
├── storage/
│   ├── __init__.py
│   ├── db_manager.py
│   └── report_exporter.py
├── ui/
│   ├── __init__.py
│   ├── theme.py
│   ├── workers.py
│   ├── main_window.py
│   └── widgets/
│       ├── __init__.py
│       ├── control_panel.py
│       ├── canvas_viewer.py
│       └── metrics_panel.py
├── data/
│   ├── synthetic/               # Local datasets (*.npz ignored by Git)
│   └── exports/
│       ├── sample_preview.png
│       ├── training_curve.png
│       └── prediction_preview.png
├── main.py
├── generate_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Full Setup & Workflow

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

2. **Phase 1 — Generate synthetic dataset (default: 2000 samples):**
   ```bash
   python generate_dataset.py
   ```

3. **Phase 2 — Train the U-Net surrogate model:**
   ```bash
   python -m ml.train --epochs 25 --batch-size 32
   ```

4. **Phase 3 — Launch the Simulation Room GUI:**
   ```bash
   python main.py
   ```

---

## License

Developed as part of the AeroGuard-Sim engineering project.
