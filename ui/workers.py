"""Background QThread worker for non-blocking U-Net inference."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QThread, Signal

from config.settings import (
    ALTITUDE_RANGE,
    AOA_RANGE,
    MACH_RANGE,
    MATERIAL_STRENGTH_RANGE,
    MATERIALS,
)
from core.evaluator import CriticalStressEvaluator, EvaluationResult
from core.geometry_builder import GeometryBuilder, GeometryParams
from ml.inference import AeroGuardPredictor


def _norm_scalar(value: float, bounds: tuple[float, float]) -> float:
    low, high = bounds
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


class SimulationWorker(QThread):
    """Runs geometry generation, U-Net prediction, and safety evaluation off the UI thread."""

    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        predictor: AeroGuardPredictor,
        geometry_builder: GeometryBuilder,
        evaluator: CriticalStressEvaluator,
        params: dict[str, object],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.predictor = predictor
        self.geometry_builder = geometry_builder
        self.evaluator = evaluator
        self.params = params

    def run(self) -> None:
        try:
            body_type = str(self.params["body_type"])
            mach = float(self.params["mach"])
            aoa = float(self.params["aoa"])
            altitude_km = float(self.params.get("altitude_km", 0.0))
            material = str(self.params["material"])
            nose_sharpness = float(self.params["nose_sharpness"])
            fuselage_thickness = float(self.params["fuselage_thickness"])
            wing_span = float(self.params["wing_span"])

            geom_params = GeometryParams(
                body_type=body_type,
                nose_sharpness=nose_sharpness,
                fuselage_thickness=fuselage_thickness,
                wing_span=wing_span,
            )
            mask = self.geometry_builder.generate(geom_params)

            strength_factor = float(MATERIALS[material]["strength_factor"])
            h, w = mask.shape
            x_tensor = np.stack(
                [
                    mask.astype(np.float32),
                    np.full((h, w), _norm_scalar(mach, MACH_RANGE), dtype=np.float32),
                    np.full((h, w), _norm_scalar(aoa, AOA_RANGE), dtype=np.float32),
                    np.full(
                        (h, w),
                        _norm_scalar(strength_factor, MATERIAL_STRENGTH_RANGE),
                        dtype=np.float32,
                    ),
                    np.full(
                        (h, w),
                        _norm_scalar(altitude_km, ALTITUDE_RANGE),
                        dtype=np.float32,
                    ),
                ],
                axis=0,
            )

            pred_maps, latency_ms = self.predictor.predict(x_tensor)
            evaluation: EvaluationResult = self.evaluator.evaluate(
                pred_maps=pred_maps,
                mask=mask,
                material_name=material,
                mach=mach,
            )

            self.finished_ok.emit(
                {
                    "mask": mask,
                    "pred_maps": pred_maps,
                    "evaluation": evaluation,
                    "latency_ms": latency_ms,
                    "body_type": body_type,
                    "mach": mach,
                    "aoa": aoa,
                    "altitude_km": altitude_km,
                    "material": material,
                }
            )
        except Exception as exc:  # pragma: no cover - surfaced to UI status
            self.failed.emit(str(exc))
