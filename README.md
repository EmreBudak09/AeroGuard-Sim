# AeroGuard-Sim v2.0

**AeroGuard-Sim** is a Scientific Machine Learning (SciML) desktop simulation room for real-time 2D aerodynamic CFD surrogate modeling. Starting from a parametric synthetic physics baseline (`v1.0-synthetic` tag), **v2.0** upgrades the entire data, modeling, and UI pipeline to real **OpenFOAM RANS CFD simulations** from the NeurIPS **AirfRANS** benchmark dataset — predicting physical **velocity (`m/s`)** and **static pressure (`Pa`)** fields in milliseconds on a consumer GPU.

![AeroGuard-Sim v2.0 Real AirfRANS CFD UI](data/exports/v2_ui_en.png)

---

## Evolution: `v1.0-synthetic` → `v2.0-airfrans`

| Aspect | `v1.0-synthetic` (tag) | **`v2.0-airfrans` (current branch)** |
| --- | --- | --- |
| **Physics Source** | Synthetic NumPy/SciPy heuristics | **Real OpenFOAM RANS CFD (NeurIPS AirfRANS)** |
| **Geometry** | Parametric rocket / jet binary masks | **Real AirfRANS airfoil meshes (`x ∈ [-0.5, 1.5] m`)** |
| **Target Units** | Normalized `[0.0, 1.0]` heatmaps | **Physical `u_x`, `u_y`, `|U|` (`m/s`) & static pressure `p` (`Pa`)** |
| **Model Output Head** | `Sigmoid` | **Linear head + global z-score standardization (`norm_stats.json`)** |
| **Loss Function** | `MSE + 0.20 × L1` | **Fluid-masked `MSE + 0.25 × SmoothL1`** |
| **Quantitative Validation** | Heuristic sanity checks | **`MAE`, `RMSE`, `R²`, and `SSIM` on held-out OpenFOAM test set** |

---

## Real OpenFOAM Dataset Preview (`128 × 128`)

Unstructured AirfRANS OpenFOAM point clouds are interpolated onto a uniform `128 × 128` grid focusing on the airfoil bounding box (`x ∈ [-0.5, 1.5] m`, `y ∈ [-0.75, 0.75] m`), with interior solid cells masked out cleanly and kinematic pressure (`p/ρ`) converted to static pressure (`Pa`).

![AirfRANS Real OpenFOAM Sample Preview](data/exports/airfrans_sample_preview.png)

---

## v2.0 Quantitative Validation (Held-Out OpenFOAM Test Set)

Evaluated across **60 held-out OpenFOAM simulations** (`AeroGuardUNet`, `7,763,395` params, `40` epochs trained in `29.2 s` on an **NVIDIA GeForce RTX 4060 Laptop GPU**):

| Field | Unit | MAE | RMSE | R² | SSIM |
| --- | :---: | :---: | :---: | :---: | :---: |
| `u_x` | `m/s` | `1.1200` | `1.8593` | **`0.98913`** | **`0.96417`** |
| `u_y` | `m/s` | `0.5332` | `0.7942` | **`0.99055`** | **`0.93627`** |
| `velocity_magnitude` (`\|U\|`) | `m/s` | `1.1132` | `1.8464` | **`0.98944`** | **`0.96591`** |
| `pressure` (`p`) | `Pa` | `42.8594` | `69.3164` | **`0.98759`** | **`0.90482`** |

### Pure CUDA Inference Latency Benchmark (RTX 4060 Laptop GPU, AMP)

Measured on a single `(1, 4, 128, 128)` tensor over **200 timed runs** after **20 warm-up iterations** via `torch.cuda.Event` (`scripts/benchmark_cuda.py`):

| Metric | Value |
| --- | :---: |
| Mean Latency | **`3.709 ms ± 0.325 ms`** |
| Min / Max Latency | `3.099 ms` / `5.091 ms` |
| Throughput | **`269.6 FPS`** |

### Loss Curve & Test Set Predictions

![AeroGuard-Sim v2.0 Training Curve](data/exports/v2_training_curve.png)

![AeroGuard-Sim v2.0 Test Set Predictions](data/exports/v2_prediction_preview.png)

---

## Desktop Application Features (Light Theme + Live EN / TR)

- **Real AirfRANS Test Case Selector:** Browse held-out OpenFOAM simulations and optionally toggle **Compare with OpenFOAM Ground Truth**.
- **Two-Way Synchronized `QSlider` + `QDoubleSpinBox`:** Drag sliders or type exact free-stream velocity `U∞` (`m/s`) and Angle of Attack `AoA` (`°`).
- **4-Panel Real-Unit Canvas:** Airfoil Mask, Velocity Magnitude `|U|` (`m/s`), Static Pressure `p` (`Pa`), and Error `|Pred − OpenFOAM|` (`m/s`) or `u_x` (`m/s`).
- **Diagnostics Panel:** Pure CUDA inference latency (`ms`), velocity/pressure extrema, and live `MAE`, `RMSE`, and `SSIM`.
- **SQLite Run History & PNG Report Export:** Stores v2.0 runs in `cfd_runs` (`data/aeroguard_history.db`) and exports publication-ready reports (`data/exports/report_v2_*.png`).
- **Instant Bilingual Toggle (`EN • TR`):** Switches all headers, plots, tables, tooltips, and status messages between English and Turkish.

![AeroGuard-Sim v2.0 Turkish Mode](data/exports/v2_ui_tr.png)

---

## Quickstart

```bash
# 1. Install v2.0 dependencies (use CUDA PyTorch wheel for GPU acceleration)
pip install -r requirements-v2.txt
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Download & interpolate the AirfRANS OpenFOAM dataset (scarce split)
python scripts/prepare_airfrans.py --task scarce --grid-size 128

# 3. Train the v2.0 linear-head U-Net surrogate
python -m ml.train_v2 --epochs 40

# 4. Evaluate metrics (MAE, RMSE, R², SSIM) & run strict CUDA latency benchmark
python -m ml.evaluate_v2
python scripts/benchmark_cuda.py

# 5. Launch the light-themed bilingual desktop app
python main.py

# 6. Run CPU-only core unit tests
python -m pytest -v tests/
```

---

## Key Repository Layout

```text
AeroGuard-Sim/
├── config/
│   └── settings.py
├── core/
│   ├── airfrans_loader.py       # v2.0 OpenFOAM AirfRANS loader & 128x128 interpolation
│   ├── geometry_builder.py      # v1.0 synthetic geometry builder
│   ├── physics_generator.py     # v1.0 synthetic physics engine
│   └── evaluator.py             # v1.0 structural stress evaluator
├── ml/
│   ├── model_unet.py            # Shared 2D U-Net (Sigmoid for v1, Linear for v2)
│   ├── train_v2.py              # v2.0 fluid-masked training pipeline
│   ├── evaluate_v2.py           # v2.0 MAE / RMSE / R² / SSIM evaluator
│   └── inference_v2.py          # v2.0 cached predictor with CUDA Event timing
├── scripts/
│   ├── prepare_airfrans.py      # AirfRANS download & preprocessing CLI
│   └── benchmark_cuda.py        # Pure GPU forward-pass latency benchmark
├── storage/
│   ├── db_manager.py            # SQLite persistence (v1 simulations + v2 cfd_runs)
│   └── report_exporter_v2.py    # High-res real-unit PNG report exporter
├── ui/
│   ├── i18n.py                  # Full EN / TR dictionary
│   ├── theme.py                 # High-contrast LIGHT theme QSS
│   ├── workers_v2.py            # Non-blocking QThread CFD worker
│   ├── main_window.py           # v2.0 CFD Simulation Room & Run History
│   └── widgets/
│       ├── control_panel_v2.py  # Synchronized QSlider + QDoubleSpinBox
│       ├── plot_canvas_v2.py    # Real m/s & Pa 2x2 Matplotlib canvas
│       └── metrics_panel_v2.py  # Extrema, latency & live GT metrics
├── tests/
│   └── test_simulation_core.py  # CPU-only pytest suite (CI)
├── data/
│   ├── airfrans/
│   │   ├── norm_stats.json      # Tracked global mean/std & unit metadata
│   │   └── v2_metrics.json      # Tracked test metrics & CUDA benchmark
│   └── exports/                 # Tracked README preview & UI screenshots
├── main.py
├── requirements.txt
└── requirements-v2.txt
```

---

## License

Developed as part of the AeroGuard-Sim engineering project.
