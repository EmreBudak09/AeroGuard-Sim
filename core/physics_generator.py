"""Vectorized synthetic aerodynamic and structural physics generator.

Computes fast, physically motivated 2D target heatmaps (pressure, thermal load,
and structural stress) from an airframe binary mask and flight-envelope scalars.
These synthetic fields serve as Phase 1 surrogate training targets before
integrating higher-fidelity CFD/FEA solvers in later phases.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

from config.settings import (
    ALTITUDE_RANGE,
    AOA_RANGE,
    MACH_RANGE,
    MATERIAL_STRENGTH_RANGE,
    SCALE_HEIGHT_KM,
)


# Global physics-based reference scales (shared across all samples so Mach,
# AoA, and material strength produce true absolute magnitude changes).
_PRESSURE_GLOBAL_SCALE: float = 1.65
_THERMAL_GLOBAL_SCALE: float = 1.32
_STRESS_GLOBAL_SCALE: float = 1.05


def _clip_unit(field: np.ndarray) -> np.ndarray:
    """Clip a field strictly into ``[0.0, 1.0]`` without per-sample rescaling."""
    return np.clip(np.asarray(field, dtype=np.float32), 0.0, 1.0).astype(np.float32)


def _normalize_scalar(value: float, bounds: tuple[float, float]) -> float:
    """Clamp and linearly normalize a scalar into ``[0.0, 1.0]``."""
    low, high = bounds
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


class PhysicsGenerator:
    """Generates normalized input/target tensors for aerodynamic surrogate modeling.

    Input tensor ``X`` has shape ``(5, H, W)`` (``float32``):
        - ``X[0]``: Binary body mask (``0.0`` air, ``1.0`` solid body)
        - ``X[1]``: Normalized Mach number channel
        - ``X[2]``: Normalized Angle of Attack (AoA) channel
        - ``X[3]``: Normalized material strength factor channel
        - ``X[4]``: Normalized altitude channel (``0.0``–``50.0`` km)

    Target tensor ``Y`` has shape ``(3, H, W)`` (``float32``), each in ``[0.0, 1.0]``:
        - ``Y[0]``: ``pressure_map`` (stagnation + windward + bow shockwave envelope)
        - ``Y[1]``: ``thermal_map`` (aerodynamic heating at nose and leading edges)
        - ``Y[2]``: ``stress_map`` (structural stress combining pressure, thermal, and
          wing-body junction concentrations, inversely scaled by material strength)
    """

    def generate(
        self,
        mask: np.ndarray,
        mach: float,
        aoa_deg: float,
        material_strength: float,
        altitude_km: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute input tensor ``X`` and target heatmaps ``Y`` for one scenario.

        Args:
            mask: 2D binary array (``0``: air, ``1``: solid body).
            mach: Freestream Mach number (expected in ``[0.5, 5.0]``).
            aoa_deg: Angle of attack in degrees (expected in ``[-15.0, 15.0]``).
            material_strength: Relative strength factor (expected in ``[0.5, 1.5]``).
            altitude_km: Flight altitude in km (expected in ``[0.0, 50.0]``).

        Returns:
            Tuple ``(X, Y)`` with shapes ``(5, H, W)`` and ``(3, H, W)``, dtype ``float32``.
        """
        body = (np.asarray(mask) > 0).astype(np.float32)
        if body.ndim != 2:
            raise ValueError(f"mask must be a 2D array, got shape {body.shape}.")
        if not np.any(body):
            raise ValueError("mask must contain at least one solid pixel.")

        h, w = body.shape
        mach_c = float(np.clip(mach, *MACH_RANGE))
        aoa_c = float(np.clip(aoa_deg, *AOA_RANGE))
        mat_c = float(np.clip(material_strength, *MATERIAL_STRENGTH_RANGE))
        alt_c = float(np.clip(altitude_km, *ALTITUDE_RANGE))

        mach_norm = _normalize_scalar(mach_c, MACH_RANGE)
        aoa_norm = _normalize_scalar(aoa_c, AOA_RANGE)
        mat_norm = _normalize_scalar(mat_c, MATERIAL_STRENGTH_RANGE)
        alt_norm = _normalize_scalar(alt_c, ALTITUDE_RANGE)

        # Standard exponential atmosphere density ratio: rho / rho_0 = exp(-h / H)
        density_factor = float(np.exp(-alt_c / SCALE_HEIGHT_KM))
        # Aerodynamic pressure scales strongly with density (smooth floor keeps thin-air structure visible)
        pressure_density_scale = 0.08 + 0.92 * (density_factor ** 0.55)
        # Convective stagnation heating scales ~ sqrt(rho) (Sutton-Graves approximation)
        thermal_density_scale = 0.14 + 0.86 * (density_factor ** 0.45)

        # Coordinate grids
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Signed-distance proxies
        dist_out = distance_transform_edt(body == 0).astype(np.float32)
        dist_in = distance_transform_edt(body > 0).astype(np.float32)

        # Smooth outward surface normals derived from the body mask gradient
        smooth_body = gaussian_filter(body, sigma=1.6)
        grad_x = sobel(smooth_body, axis=1)
        grad_y = sobel(smooth_body, axis=0)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2) + 1e-6
        # Gradient of solid mask points inward; negate for outward normal
        nx = -grad_x / grad_mag
        ny = -grad_y / grad_mag

        # Incoming freestream direction (airflow travels left-to-right, +x).
        # Positive AoA pitches the nose UP, so relative airflow tilts upward (-y).
        aoa_rad = np.deg2rad(aoa_c)
        flow_x = np.cos(aoa_rad)
        flow_y = -np.sin(aoa_rad)

        # Windward facing factor: highest where outward normal opposes airflow
        windward = np.clip(-(nx * flow_x + ny * flow_y), 0.0, 1.0)
        leading_edge = np.clip(-nx, 0.0, 1.0)

        # Locate the nose tip (leftmost solid column, median y of leftmost pixels)
        ys_body, xs_body = np.where(body > 0)
        nose_x = float(xs_body.min())
        nose_y = float(np.median(ys_body[xs_body <= nose_x + 2]))
        nose_dist = np.sqrt((xx - nose_x) ** 2 + (yy - nose_y) ** 2)

        # ------------------------------------------------------------------
        # 1. Pressure / Shockwave Map (scaled by atmospheric density)
        # ------------------------------------------------------------------
        pressure_map = self._compute_pressure_map(
            body=body,
            dist_out=dist_out,
            windward=windward,
            nose_x=nose_x,
            nose_y=nose_y,
            nose_dist=nose_dist,
            xx=xx,
            yy=yy,
            mach=mach_c,
            mach_norm=mach_norm,
            aoa_rad=aoa_rad,
            density_scale=pressure_density_scale,
        )

        # ------------------------------------------------------------------
        # 2. Aerodynamic Thermal Map (Sutton-Graves density scaling)
        # ------------------------------------------------------------------
        thermal_map = self._compute_thermal_map(
            body=body,
            dist_out=dist_out,
            dist_in=dist_in,
            windward=windward,
            leading_edge=leading_edge,
            nose_dist=nose_dist,
            mach=mach_c,
            mach_norm=mach_norm,
            density_scale=thermal_density_scale,
        )

        # ------------------------------------------------------------------
        # 3. Structural Stress Map (inside solid airframe)
        # ------------------------------------------------------------------
        stress_map = self._compute_stress_map(
            body=body,
            dist_in=dist_in,
            pressure_map=pressure_map,
            thermal_map=thermal_map,
            material_strength=mat_c,
            mach=mach_c,
            aoa_rad=aoa_rad,
            density_scale=pressure_density_scale,
        )

        # Assemble input tensor X: (5, H, W)
        x_tensor = np.stack(
            [
                body,
                np.full((h, w), mach_norm, dtype=np.float32),
                np.full((h, w), aoa_norm, dtype=np.float32),
                np.full((h, w), mat_norm, dtype=np.float32),
                np.full((h, w), alt_norm, dtype=np.float32),
            ],
            axis=0,
        ).astype(np.float32)

        # Assemble target tensor Y: (3, H, W)
        y_tensor = np.stack([pressure_map, thermal_map, stress_map], axis=0).astype(
            np.float32
        )

        return x_tensor, y_tensor

    def _compute_pressure_map(
        self,
        body: np.ndarray,
        dist_out: np.ndarray,
        windward: np.ndarray,
        nose_x: float,
        nose_y: float,
        nose_dist: np.ndarray,
        xx: np.ndarray,
        yy: np.ndarray,
        mach: float,
        mach_norm: float,
        aoa_rad: float,
        density_scale: float,
    ) -> np.ndarray:
        """Compute normalized aerodynamic pressure and bow-shock concentration."""
        # Near-wall surface pressure envelope driven by windward inclination
        windward_blurred = gaussian_filter(windward * (1.0 - body), sigma=2.2)
        surface_decay = np.exp(-dist_out / (4.5 + 3.0 * (1.0 - mach_norm)))
        surface_pressure = (0.35 + 1.45 * windward_blurred) * surface_decay

        # Stagnation peak at the nose tip
        stagnation = np.exp(-(nose_dist**2) / (2.0 * (7.5 - 2.0 * mach_norm) ** 2))

        # Mach-dependent bow shockwave cone trailing downstream from nose tip
        dx = xx - nose_x
        dy = yy - nose_y
        # Rotate downstream axis slightly opposite AoA to mimic flow deflection
        dx_rot = dx * np.cos(-aoa_rad * 0.45) - dy * np.sin(-aoa_rad * 0.45)
        dy_rot = dx * np.sin(-aoa_rad * 0.45) + dy * np.cos(-aoa_rad * 0.45)

        shock_angle = np.arcsin(1.0 / max(mach, 1.05))
        shock_slope = np.tan(shock_angle)
        cone_radius = np.maximum(0.0, dx_rot + 2.0) * shock_slope
        radial_err = np.abs(np.abs(dy_rot) - cone_radius)
        shock_band = np.exp(-(radial_err**2) / (2.0 * (3.2 + 2.5 * (1.0 - mach_norm)) ** 2))
        downstream_mask = np.clip((dx_rot + 6.0) / 10.0, 0.0, 1.0)
        downstream_fade = np.exp(-np.maximum(0.0, dx_rot) / 88.0)

        shock_strength = np.clip((mach - 0.8) / 1.4, 0.0, 1.0) * (0.45 + 0.55 * mach_norm)
        bow_shock = shock_strength * shock_band * downstream_mask * downstream_fade

        # Global dynamic-pressure / compressibility scaling (M^1.35 + AoA load)
        aoa_factor = 1.0 + 0.18 * (abs(np.sin(aoa_rad)) / np.sin(np.deg2rad(15.0)))
        mach_pressure = (0.10 + 0.90 * ((mach / 5.0) ** 1.35)) * aoa_factor * density_scale

        # Combine aerodynamic contributions with global reference scaling
        raw_pressure = mach_pressure * (
            0.85 * stagnation + 0.72 * surface_pressure + 0.65 * bow_shock
        )
        raw_pressure = gaussian_filter(raw_pressure, sigma=1.1)
        # Keep slight footprint on the body skin while emphasizing exterior field
        skin_mask = 1.0 - 0.80 * body
        return _clip_unit((raw_pressure * skin_mask) / _PRESSURE_GLOBAL_SCALE)

    def _compute_thermal_map(
        self,
        body: np.ndarray,
        dist_out: np.ndarray,
        dist_in: np.ndarray,
        windward: np.ndarray,
        leading_edge: np.ndarray,
        nose_dist: np.ndarray,
        mach: float,
        mach_norm: float,
        density_scale: float,
    ) -> np.ndarray:
        """Compute globally scaled aerodynamic heating peaking at nose and leading edges."""
        # Stagnation heating scales sharply with Mach number (proxy ~ M^1.65) and sqrt(rho)
        mach_heat = (0.08 + 0.92 * ((mach / 5.0) ** 1.65)) * density_scale

        # Focused nose-tip thermal plume
        nose_heat = np.exp(-(nose_dist**2) / (2.0 * (6.2 + 2.2 * mach_norm) ** 2))

        # Leading-edge and windward boundary-layer heating
        edge_heat = 0.65 * leading_edge + 0.45 * windward
        boundary_band = np.exp(-dist_out / 3.4) * np.exp(-dist_in / 4.2)
        leading_thermal = gaussian_filter(edge_heat * boundary_band, sigma=1.6)

        # Diffuse heat slightly onto the immediate airframe skin
        skin_glow = np.exp(-dist_out / 2.6) * np.exp(-dist_in / 2.8)

        raw_thermal = mach_heat * (
            1.15 * nose_heat + 0.95 * leading_thermal + 0.16 * skin_glow
        )
        raw_thermal = gaussian_filter(raw_thermal, sigma=1.0)
        return _clip_unit(raw_thermal / _THERMAL_GLOBAL_SCALE)

    def _compute_stress_map(
        self,
        body: np.ndarray,
        dist_in: np.ndarray,
        pressure_map: np.ndarray,
        thermal_map: np.ndarray,
        material_strength: float,
        mach: float,
        aoa_rad: float,
        density_scale: float,
    ) -> np.ndarray:
        """Compute globally scaled internal structural stress inversely proportional to strength."""
        # Transmit exterior aerodynamic pressure & thermal loads inward into the skin
        coupled_pressure = gaussian_filter(pressure_map, sigma=3.0)
        coupled_thermal = gaussian_filter(thermal_map, sigma=2.2)

        # Detect wing-body junctions / concave corners using local smoothing contrast
        wide_blur = gaussian_filter(body, sigma=4.2)
        narrow_blur = gaussian_filter(body, sigma=1.2)
        junction_proxy = np.clip(wide_blur - 0.55 * narrow_blur, 0.0, 1.0) * body
        junction_stress = gaussian_filter(junction_proxy, sigma=2.0)

        # Scale bending/junction load with flight dynamic pressure, AoA, and density
        aoa_norm = abs(np.sin(aoa_rad)) / np.sin(np.deg2rad(15.0))
        load_factor = (
            (0.28 + 0.72 * ((mach / 5.0) ** 1.3))
            * (1.0 + 0.30 * aoa_norm)
            * density_scale
        )

        # Internal skin concentration (shell bending peaks near outer surface & roots)
        skin_factor = 0.55 + 0.45 * np.exp(-dist_in / 3.5)

        raw_stress = (
            0.78 * coupled_pressure * skin_factor
            + 0.58 * coupled_thermal
            + 0.52 * junction_stress * load_factor
        )
        # Scale strictly inversely by material strength factor (no per-sample peak division)
        raw_stress = (raw_stress / max(material_strength, 0.25)) * body
        raw_stress = gaussian_filter(raw_stress, sigma=1.0) * body

        return _clip_unit((raw_stress / _STRESS_GLOBAL_SCALE) * body)
