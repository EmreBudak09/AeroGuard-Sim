# AeroGuard-Sim

**AeroGuard-Sim** is a deep learning-based 2D jet and rocket aerodynamic & structural stress simulation room. The project is designed as a modular multi-phase engineering pipeline that synthesizes parametric aerospace flight scenarios, trains a fast neural surrogate model to predict pressure, thermal, and structural stress fields, and presents interactive real-time diagnostics in a desktop GUI.

![AeroGuard-Sim Synthetic Sample Preview](data/exports/sample_preview.png)

---

## Project Status: Phase 1 Complete

Phase 1 delivers the **Data Factory**, **layered project skeleton**, and **documentation**:

- [x] **Phase 1 — Data Factory & Core Physics Heuristics**
  - Centralized configuration and material library (`config/settings.py`)
  - Parametric 2D airframe geometry builder supporting `rocket`, `delta_jet`, and `swept_jet` (`core/geometry_builder.py`)
  - Vectorized synthetic physics engine computing normalized pressure, thermal, and structural stress heatmaps (`core/physics_generator.py`)
  - Compressed dataset generator CLI with progress bar and preview export (`generate_dataset.py`)
- [ ] **Phase 2 — Deep Learning Surrogate Model (Planned)**
  - PyTorch U-Net / FNO-inspired encoder-decoder trained on `aeroguard_dataset.npz`
  - Validation metrics, loss curves, and checkpoint export
- [ ] **Phase 3 — Interactive Simulation Room UI (Planned)**
  - PySide6 desktop interface with live Mach, Angle of Attack, material, and geometry controls
  - Real-time heatmap rendering and structural margin warnings

---

## Planned Multi-Layer Architecture

```mermaid
flowchart LR
    A["Config Layer<br/>(config/settings.py)"] --> B["Geometry Builder<br/>(core/geometry_builder.py)"]
    B --> C["Synthetic Physics Engine<br/>(core/physics_generator.py)"]
    C --> D["Dataset Archive<br/>(data/synthetic/*.npz)"]
    D --> E["Phase 2: PyTorch Surrogate<br/>(Planned)"]
    E --> F["Phase 3: PySide6 Simulation Room<br/>(Planned)"]
```

---

## Tensor Specification (Phase 1 Output)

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
├── data/
│   ├── synthetic/           # Local compressed datasets (*.npz ignored by Git)
│   └── exports/
│       └── sample_preview.png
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

2. **Generate the synthetic dataset (default: 2000 samples):**
   ```bash
   python generate_dataset.py
   ```

3. **Optional CLI flags:**
   ```bash
   python generate_dataset.py --num-samples 500 --seed 123
   ```

Outputs:
- `data/synthetic/aeroguard_dataset.npz` — compressed archive containing `X`, `Y`, `mach`, `aoa`, `material_strength`, `body_types`, and `material_names`
- `data/exports/sample_preview.png` — side-by-side preview of representative `rocket`, `delta_jet`, and `swept_jet` scenarios

---

## License

Developed as part of the AeroGuard-Sim engineering project.
