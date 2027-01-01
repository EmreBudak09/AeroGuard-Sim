"""Background QThread worker for non-blocking AirfRANS v2.0 CFD inference."""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from ml.aero_metrics import compute_aero_coefficients
from ml.inference_v2 import AirfRANSPredictor, AirfRANSTestCase, compute_live_metrics


class CFDWorker(QThread):
    """Runs AirfRANS U-Net prediction and optional GT comparison off the UI thread."""

    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        predictor: AirfRANSPredictor,
        case: AirfRANSTestCase,
        u_inf: float,
        aoa_deg: float,
        compare_gt: bool,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.predictor = predictor
        self.case = case
        self.u_inf = u_inf
        self.aoa_deg = aoa_deg
        self.compare_gt = compare_gt

    def run(self) -> None:
        try:
            result = self.predictor.predict_cfd(
                mask=self.case.mask,
                sdf_norm=self.case.sdf_norm,
                u_inf=self.u_inf,
                aoa_deg=self.aoa_deg,
            )

            fluid = self.case.mask < 0.5
            vel_fluid = result.velocity_magnitude[fluid]
            p_fluid = result.pressure[fluid]

            # Compute surface-pressure aerodynamic coefficients (excluded from CUDA latency)
            x_min, x_max, y_min, y_max = self.predictor.bbox
            h, w = self.case.mask.shape
            dx = (x_max - x_min) / max(w - 1, 1)
            dy = (y_max - y_min) / max(h - 1, 1)
            rho = float(self.predictor.norm_stats.get("rho_kg_m3", 1.225))
            aero = compute_aero_coefficients(
                pressure=result.pressure,
                airfoil_mask=self.case.mask,
                u_inf=self.u_inf,
                aoa_deg=self.aoa_deg,
                rho=rho,
                chord=1.0,
                dx=dx,
                dy=dy,
                y_axis_down=True,
            )

            metrics = None
            vel_err = None
            if self.compare_gt:
                metrics = compute_live_metrics(
                    gt_speed=self.case.gt_speed,
                    pred_speed=result.velocity_magnitude,
                    gt_pressure=self.case.gt_pressure,
                    pred_pressure=result.pressure,
                    fluid_mask=fluid,
                )
                vel_err = abs(result.velocity_magnitude - self.case.gt_speed)
                vel_err[~fluid] = 0.0

            self.finished_ok.emit(
                {
                    "case": self.case,
                    "u_inf": self.u_inf,
                    "aoa_deg": self.aoa_deg,
                    "compare_gt": self.compare_gt,
                    "result": result,
                    "aero": aero,
                    "metrics": metrics,
                    "vel_err": vel_err,
                    "max_vel": float(vel_fluid.max()),
                    "min_vel": float(vel_fluid.min()),
                    "max_p": float(p_fluid.max()),
                    "min_p": float(p_fluid.min()),
                }
            )
        except Exception as exc:  # pragma: no cover - surfaced to UI
            self.failed.emit(str(exc))
