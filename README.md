# AeroGuard-Sim v2.1

**AeroGuard-Sim** is a Scientific Machine Learning (SciML) desktop simulation room for real-time 2D aerodynamic CFD surrogate modeling. Starting from a parametric synthetic physics baseline (`v1.0-synthetic` tag), **v2.0** (`v2.0-scarce-128` tag) introduced real **OpenFOAM RANS CFD simulations** from the NeurIPS **AirfRANS** benchmark dataset (`400` sims, `128×128`), and **v2.1** (`v2.1-airfrans-full-256`) scales up to the **`full` split (`1,000` OpenFOAM simulations) at `256×256` resolution** — predicting physical **velocity (`m/s`)** and **static pressure (`Pa`)** fields in **`3.73 ms`** (`267.9 FPS`) on a consumer RTX 4060 GPU.

![AeroGuard-Sim v2.0 Real AirfRANS CFD UI](data/exports/v2_ui_en.png)

---

## Benchmark Comparison: `v2.0` (`128×128` Scarce) vs. `v2.1` (`256×256` Full)

| Metric | `v2.0-scarce-128` | **`v2.1-airfrans-full-256`** |
| --- | :---: | :---: |
| **OpenFOAM Simulations** | `400` (`scarce`, `60` test) | **`1,000` (`full`, `150` test)** |
| **Grid Resolution** | `128 × 128` | **`256 × 256` (4× pixels)** |
| **Epochs / Train Time (RTX 4060 AMP)** | `40` ep / `29.2 s` | `60` ep / `390.3 s` |
| **Loss Function** | Masked `MSE + 0.25 SL1` | **Gradient-weighted wall-focused masked `MSE + 0.25 SL1`** |
| **`u_x` R² / SSIM** | `0.98913` / `0.96417` | **`0.99222` / `0.98058`** |
| **`u_y` R² / SSIM** | `0.99055` / `0.93627` | **`0.99151` / `0.93907`** |
| **`\|U\|` RMSE (`m/s`)** | `1.8464 m/s` | **`1.7020 m/s`** |
| **`\|U\|` R² / SSIM** | `0.98944` / `0.96591` | **`0.99244` / `0.98138`** |
| **`p` R² / MAE (`Pa`)** | `0.98759` / `42.86 Pa` | **`0.98942` / `48.35 Pa`** |
| **Pure CUDA Latency (200 runs, AMP)** | `3.709 ms` (`269.6 FPS`) | **`3.733 ms` (`267.9 FPS`)** |

---

## Real OpenFOAM Dataset Preview (`v2.1` — `256 × 256`)

Unstructured AirfRANS OpenFOAM point clouds (`full` split, `1,000` simulations) are interpolated via multi-core `ProcessPoolExecutor` onto a uniform `256 × 256` grid (`x ∈ [-0.5, 1.5] m`, `y ∈ [-0.75, 0.75] m`), with interior solid cells masked out cleanly and kinematic pressure (`p/ρ`) converted to static pressure (`Pa`).

![AirfRANS Full 256x256 Sample Preview](data/exports/airfrans_256_sample_preview.png)

---

## v2.1 Training Curve & Test Set Predictions (`150` Held-Out OpenFOAM Sims)

![AeroGuard-Sim v2.1 Training Curve](data/exports/v2_1_training_curve.png)

![AeroGuard-Sim v2.1 256x256 Test Set Predictions](data/exports/v2_1_prediction_preview.png)

---

## Desktop Application Features (Light Theme + Live EN / TR)

- **Real AirfRANS Test Case Selector:** Browse held-out OpenFOAM simulations and optionally toggle **Compare with OpenFOAM Ground Truth**.
- **Two-Way Synchronized `QSlider` + `QDoubleSpinBox`:** Drag sliders or type exact free-stream velocity `U∞` (`m/s`) and Angle of Attack `AoA` (`°`).
- **4-Panel Real-Unit Canvas:** Airfoil Mask, Velocity Magnitude `|U|` (`m/s`), Static Pressure `p` (`Pa`), and Error `|Pred − OpenFOAM|` (`m/s`) or `u_x` (`m/s`), plus an optional **Show Flow Streamlines** (`streamplot`) overlay routed cleanly around the solid airfoil.
- **Aerodynamic Coefficients & Diagnostics:** Pure CUDA inference latency (`ms`), velocity/pressure extrema, live `MAE`/`RMSE`/`SSIM`, and zero-retraining surface-pressure integration for **Lift (`C_L`)**, **Pressure Drag (`C_D`)**, and **Glide Ratio (`L/D`)** (`ml/aero_metrics.py`).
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
