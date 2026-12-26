"""Critical stress, thermal, and safety evaluator for AeroGuard-Sim.

Analyzes predicted 2D aerodynamic and structural heatmaps inside the airframe
mask to produce safety margins, risk classifications, and critical hotspot
coordinates for visualization and reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config.settings import MATERIALS


@dataclass(frozen=True)
class EvaluationResult:
    """Summary metrics and hotspot coordinates from a single simulation run."""

    max_pressure: float
    max_thermal: float
    max_stress: float
    safety_score: float
    risk_level: str
    hotspot_coords: np.ndarray  # Shape: (K, 2) with (y, x) integer coordinates
    hotspot_count: int
    stress_threshold: float
    thermal_threshold: float


class CriticalStressEvaluator:
    """Computes safety metrics and detects critical hotspots inside the body mask."""

    def __init__(self, max_reported_hotspots: int = 24) -> None:
        self.max_reported_hotspots = max_reported_hotspots

    def evaluate(
        self,
        pred_maps: np.ndarray,
        mask: np.ndarray,
        material_name: str,
        mach: float | None = None,
    ) -> EvaluationResult:
        """Evaluate predicted ``(3, H, W)`` maps against material limits.

        Args:
            pred_maps: Array of shape ``(3, H, W)`` containing
                ``[pressure_map, thermal_map, stress_map]`` normalized to ``[0, 1]``.
            mask: 2D binary array (``0``: air, ``1``: solid body).
            material_name: Key in ``config.settings.MATERIALS``.
            mach: Optional freestream Mach number used to scale thermal risk sensitivity.

        Returns:
            ``EvaluationResult`` containing scalar metrics, risk level, and hotspots.
        """
        maps = np.asarray(pred_maps, dtype=np.float32)
        if maps.ndim != 3 or maps.shape[0] != 3:
            raise ValueError(f"Expected pred_maps of shape (3, H, W), got {maps.shape}.")

        body = np.asarray(mask) > 0
        if body.shape != maps.shape[1:]:
            raise ValueError(
                f"Mask shape {body.shape} does not match prediction grid {maps.shape[1:]}."
            )
        if not np.any(body):
            raise ValueError("Body mask must contain at least one solid pixel.")

        material = MATERIALS.get(material_name, MATERIALS["Titanium"])
        strength_factor = float(material["strength_factor"])
        thermal_limit = float(material["thermal_limit"])

        pressure = np.clip(maps[0], 0.0, 1.0)
        thermal = np.clip(maps[1], 0.0, 1.0)
        stress = np.clip(maps[2], 0.0, 1.0)

        max_pressure = float(pressure.max())
        max_thermal = float(thermal[body].max()) if np.any(body) else float(thermal.max())
        max_stress = float(stress[body].max())

        # Material-aware thresholds for flagging critical hotspots
        stress_threshold = float(np.clip(0.50 + 0.22 * strength_factor, 0.58, 0.85))
        thermal_threshold = float(np.clip(0.42 + 0.24 * thermal_limit, 0.50, 0.82))

        # Combined load index relative to material capabilities
        mach_factor = 1.0 if mach is None else float(np.clip(0.80 + 0.05 * mach, 0.82, 1.08))
        stress_ratio = (max_stress / max(stress_threshold, 1e-4)) * 0.62
        thermal_ratio = (max_thermal / max(thermal_threshold, 1e-4)) * 0.28 * mach_factor
        pressure_ratio = max_pressure * 0.10
        load_index = stress_ratio + thermal_ratio + pressure_ratio

        # Map load index smoothly to 0-100% safety score (avoids pinning low Mach at 100%)
        safety_score = float(np.clip(100.0 * (1.12 - 0.72 * load_index), 0.0, 100.0))

        # Detect hotspots inside solid body exceeding stress or thermal threshold
        critical_mask = body & ((stress >= stress_threshold) | (thermal >= thermal_threshold))
        ys, xs = np.where(critical_mask)
        total_hotspots = int(len(ys))

        if total_hotspots > 0:
            scores = np.maximum(
                stress[ys, xs] / max(stress_threshold, 1e-4),
                thermal[ys, xs] / max(thermal_threshold, 1e-4),
            )
            order = np.argsort(-scores)
            selected = self._suppress_nearby(
                ys[order],
                xs[order],
                min_dist=5.0,
                limit=self.max_reported_hotspots,
            )
            hotspot_coords = np.array(selected, dtype=np.int32)
        else:
            hotspot_coords = np.empty((0, 2), dtype=np.int32)

        if safety_score < 40.0 or total_hotspots >= 25 or max_stress >= 0.90:
            risk_level = "CRITICAL"
        elif safety_score < 70.0 or total_hotspots > 0:
            risk_level = "MODERATE"
        else:
            risk_level = "LOW"

        return EvaluationResult(
            max_pressure=max_pressure,
            max_thermal=max_thermal,
            max_stress=max_stress,
            safety_score=safety_score,
            risk_level=risk_level,
            hotspot_coords=hotspot_coords,
            hotspot_count=total_hotspots,
            stress_threshold=stress_threshold,
            thermal_threshold=thermal_threshold,
        )

    @staticmethod
    def _suppress_nearby(
        ys: np.ndarray,
        xs: np.ndarray,
        min_dist: float,
        limit: int,
    ) -> list[tuple[int, int]]:
        """Greedy non-maximum suppression so plotted markers stay clean and readable."""
        kept: list[tuple[int, int]] = []
        min_dist_sq = min_dist * min_dist
        for y, x in zip(ys.tolist(), xs.tolist()):
            if all((y - ky) ** 2 + (x - kx) ** 2 >= min_dist_sq for ky, kx in kept):
                kept.append((y, x))
                if len(kept) >= limit:
                    break
        return kept
