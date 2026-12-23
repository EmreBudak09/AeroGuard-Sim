"""2D airframe geometry builder generating binary masks for AeroGuard-Sim.

Produces symmetric 2D masks (0: air, 1: solid body) for rockets, delta-wing
jets, and swept-wing jets. Airflow travels left-to-right (+x), so the nose tip
faces the left side of the grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import BODY_TYPES, GRID_SIZE


@dataclass(frozen=True)
class GeometryParams:
    """Parametric definition for a 2D airframe silhouette.

    Attributes:
        body_type: One of ``"rocket"``, ``"delta_jet"``, or ``"swept_jet"``.
        nose_sharpness: Normalized sharpness in ``[0.0, 1.0]`` (0: blunt, 1: sharp).
        fuselage_thickness: Half-width of the main fuselage as a fraction of grid size.
        wing_span: Half-span of the main wing or fins as a fraction of grid size.
        body_length: Total vehicle length as a fraction of grid size.
        tail_span: Half-span of aft stabilizers (used by ``swept_jet`` and ``rocket``).
    """

    body_type: str
    nose_sharpness: float = 0.65
    fuselage_thickness: float = 0.055
    wing_span: float = 0.24
    body_length: float = 0.72
    tail_span: float = 0.14


class GeometryBuilder:
    """Generates 2D binary masks for parameterized aerospace vehicles."""

    def __init__(self, grid_size: int = GRID_SIZE) -> None:
        if grid_size < 32:
            raise ValueError(f"grid_size must be >= 32, got {grid_size}.")
        self.grid_size = grid_size
        self.cy = grid_size / 2.0

    def generate(self, params: GeometryParams) -> np.ndarray:
        """Render a binary mask for the given geometry parameters.

        Args:
            params: Airframe shape parameters.

        Returns:
            Binary array of shape ``(grid_size, grid_size)`` with dtype ``uint8``
            where ``0`` represents air and ``1`` represents solid body.
        """
        if params.body_type not in BODY_TYPES:
            raise ValueError(
                f"Unsupported body_type '{params.body_type}'. "
                f"Expected one of {BODY_TYPES}."
            )

        canvas = np.zeros((self.grid_size, self.grid_size), dtype=np.uint8)

        if params.body_type == "rocket":
            self._draw_rocket(canvas, params)
        elif params.body_type == "delta_jet":
            self._draw_delta_jet(canvas, params)
        elif params.body_type == "swept_jet":
            self._draw_swept_jet(canvas, params)

        return (canvas > 0).astype(np.uint8)

    def generate_random(
        self,
        body_type: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, GeometryParams]:
        """Generate a randomized airframe mask and its corresponding parameters.

        Args:
            body_type: Optional archetype override. When ``None``, selects uniformly
                from ``BODY_TYPES``.
            rng: Optional NumPy random generator for reproducibility.

        Returns:
            Tuple of ``(mask, params)``.
        """
        if rng is None:
            rng = np.random.default_rng()

        chosen_type = (
            body_type if body_type is not None else str(rng.choice(BODY_TYPES))
        )

        if chosen_type == "rocket":
            params = GeometryParams(
                body_type="rocket",
                nose_sharpness=float(rng.uniform(0.35, 0.98)),
                fuselage_thickness=float(rng.uniform(0.038, 0.068)),
                wing_span=float(rng.uniform(0.11, 0.19)),
                body_length=float(rng.uniform(0.68, 0.78)),
                tail_span=float(rng.uniform(0.11, 0.19)),
            )
        elif chosen_type == "delta_jet":
            params = GeometryParams(
                body_type="delta_jet",
                nose_sharpness=float(rng.uniform(0.45, 0.98)),
                fuselage_thickness=float(rng.uniform(0.042, 0.072)),
                wing_span=float(rng.uniform(0.24, 0.36)),
                body_length=float(rng.uniform(0.64, 0.76)),
                tail_span=float(rng.uniform(0.10, 0.16)),
            )
        elif chosen_type == "swept_jet":
            params = GeometryParams(
                body_type="swept_jet",
                nose_sharpness=float(rng.uniform(0.40, 0.95)),
                fuselage_thickness=float(rng.uniform(0.040, 0.068)),
                wing_span=float(rng.uniform(0.25, 0.38)),
                body_length=float(rng.uniform(0.65, 0.77)),
                tail_span=float(rng.uniform(0.12, 0.20)),
            )
        else:
            raise ValueError(
                f"Unsupported body_type '{chosen_type}'. "
                f"Expected one of {BODY_TYPES}."
            )

        mask = self.generate(params)
        return mask, params

    def _build_nose_profile(
        self,
        nose_x: float,
        nose_end_x: float,
        half_width: float,
        sharpness: float,
        num_points: int = 20,
    ) -> list[tuple[float, float]]:
        """Create upper nose-cone contour points using a power-law profile."""
        t = np.linspace(0.0, 1.0, num_points)
        # exponent ~0.35 (blunt/parabolic) to ~1.0 (sharp/conical)
        exponent = 0.35 + 0.65 * float(np.clip(sharpness, 0.0, 1.0))
        xs = nose_x + t * (nose_end_x - nose_x)
        ys = self.cy - half_width * (t**exponent)
        return list(zip(xs.tolist(), ys.tolist()))

    def _fill_symmetric_polygon(
        self,
        canvas: np.ndarray,
        upper_points: list[tuple[float, float]],
    ) -> None:
        """Mirror an upper contour across the centerline and fill it on the canvas."""
        lower_points = [(x, 2.0 * self.cy - y) for x, y in reversed(upper_points)]
        pts = np.round(np.array(upper_points + lower_points, dtype=np.float32)).astype(
            np.int32
        )
        pts[:, 0] = np.clip(pts[:, 0], 1, self.grid_size - 2)
        pts[:, 1] = np.clip(pts[:, 1], 1, self.grid_size - 2)
        cv2.fillPoly(canvas, [pts], color=1)

    def _draw_rocket(self, canvas: np.ndarray, params: GeometryParams) -> None:
        """Draw a sounding/orbital rocket with ogive nose cone and tail fins."""
        s = self.grid_size
        nose_x = s * 0.12
        length = s * float(np.clip(params.body_length, 0.50, 0.80))
        tail_x = nose_x + length
        half_w = max(3.0, s * float(np.clip(params.fuselage_thickness, 0.03, 0.09)))
        nose_len = length * (0.20 + 0.16 * float(np.clip(params.nose_sharpness, 0.0, 1.0)))
        fin_span = max(half_w + 4.0, s * float(np.clip(params.wing_span, 0.09, 0.24)))

        # Fuselage + nose cone
        nose_pts = self._build_nose_profile(
            nose_x=nose_x,
            nose_end_x=nose_x + nose_len,
            half_width=half_w,
            sharpness=params.nose_sharpness,
        )
        upper_body = nose_pts + [
            (tail_x - s * 0.03, self.cy - half_w),
            (tail_x, self.cy - half_w * 0.82),  # slight boat-tail / nozzle
        ]
        self._fill_symmetric_polygon(canvas, upper_body)

        # Swept trapezoidal tail fins
        fin_root_front = tail_x - length * 0.24
        fin_root_back = tail_x - s * 0.02
        fin_tip_front = tail_x - length * 0.10
        fin_tip_back = tail_x - s * 0.01

        upper_fin = np.round(
            [
                [fin_root_front, self.cy - half_w * 0.85],
                [fin_tip_front, self.cy - fin_span],
                [fin_tip_back, self.cy - fin_span],
                [fin_root_back, self.cy - half_w * 0.85],
            ]
        ).astype(np.int32)
        lower_fin = np.array(
            [[x, int(round(2.0 * self.cy - y))] for x, y in upper_fin], dtype=np.int32
        )
        cv2.fillPoly(canvas, [upper_fin], color=1)
        cv2.fillPoly(canvas, [lower_fin], color=1)

    def _draw_delta_jet(self, canvas: np.ndarray, params: GeometryParams) -> None:
        """Draw a supersonic delta-wing jet aircraft."""
        s = self.grid_size
        nose_x = s * 0.13
        length = s * float(np.clip(params.body_length, 0.50, 0.80))
        tail_x = nose_x + length
        half_w = max(3.0, s * float(np.clip(params.fuselage_thickness, 0.03, 0.09)))
        nose_len = length * (0.24 + 0.14 * float(np.clip(params.nose_sharpness, 0.0, 1.0)))
        span = max(half_w + 8.0, s * float(np.clip(params.wing_span, 0.18, 0.40)))

        # Pointed nose + blended fuselage
        nose_pts = self._build_nose_profile(
            nose_x=nose_x,
            nose_end_x=nose_x + nose_len,
            half_width=half_w,
            sharpness=params.nose_sharpness,
        )
        upper_body = nose_pts + [
            (tail_x - s * 0.04, self.cy - half_w * 0.95),
            (tail_x, self.cy - half_w * 0.65),
        ]
        self._fill_symmetric_polygon(canvas, upper_body)

        # Large swept delta wing
        wing_root_front = nose_x + length * 0.30
        wing_root_back = tail_x - length * 0.09
        wing_tip_front = tail_x - length * 0.21
        wing_tip_back = tail_x - length * 0.11

        upper_wing = np.round(
            [
                [wing_root_front, self.cy - half_w * 0.70],
                [wing_tip_front, self.cy - span],
                [wing_tip_back, self.cy - span],
                [wing_root_back, self.cy - half_w * 0.70],
            ]
        ).astype(np.int32)
        lower_wing = np.array(
            [[x, int(round(2.0 * self.cy - y))] for x, y in upper_wing], dtype=np.int32
        )
        cv2.fillPoly(canvas, [upper_wing], color=1)
        cv2.fillPoly(canvas, [lower_wing], color=1)

    def _draw_swept_jet(self, canvas: np.ndarray, params: GeometryParams) -> None:
        """Draw a swept-wing fighter jet with distinct aft horizontal stabilizers."""
        s = self.grid_size
        nose_x = s * 0.13
        length = s * float(np.clip(params.body_length, 0.50, 0.80))
        tail_x = nose_x + length
        half_w = max(3.0, s * float(np.clip(params.fuselage_thickness, 0.03, 0.09)))
        nose_len = length * (0.22 + 0.12 * float(np.clip(params.nose_sharpness, 0.0, 1.0)))
        span = max(half_w + 8.0, s * float(np.clip(params.wing_span, 0.18, 0.41)))
        tail_span = max(
            half_w + 4.0,
            min(span * 0.65, s * float(np.clip(params.tail_span, 0.10, 0.22))),
        )

        # Fuselage
        nose_pts = self._build_nose_profile(
            nose_x=nose_x,
            nose_end_x=nose_x + nose_len,
            half_width=half_w,
            sharpness=params.nose_sharpness,
        )
        upper_body = nose_pts + [
            (tail_x - s * 0.05, self.cy - half_w * 0.90),
            (tail_x, self.cy - half_w * 0.58),
        ]
        self._fill_symmetric_polygon(canvas, upper_body)

        # Swept-back main wings
        w_root_f = nose_x + length * 0.34
        w_root_b = nose_x + length * 0.56
        w_tip_f = nose_x + length * 0.54
        w_tip_b = nose_x + length * 0.66

        upper_wing = np.round(
            [
                [w_root_f, self.cy - half_w * 0.75],
                [w_tip_f, self.cy - span],
                [w_tip_b, self.cy - span],
                [w_root_b, self.cy - half_w * 0.75],
            ]
        ).astype(np.int32)
        lower_wing = np.array(
            [[x, int(round(2.0 * self.cy - y))] for x, y in upper_wing], dtype=np.int32
        )
        cv2.fillPoly(canvas, [upper_wing], color=1)
        cv2.fillPoly(canvas, [lower_wing], color=1)

        # Aft horizontal stabilizers (tailplanes)
        t_root_f = tail_x - length * 0.22
        t_root_b = tail_x - length * 0.06
        t_tip_f = tail_x - length * 0.12
        t_tip_b = tail_x - length * 0.02

        upper_tail = np.round(
            [
                [t_root_f, self.cy - half_w * 0.70],
                [t_tip_f, self.cy - tail_span],
                [t_tip_b, self.cy - tail_span],
                [t_root_b, self.cy - half_w * 0.70],
            ]
        ).astype(np.int32)
        lower_tail = np.array(
            [[x, int(round(2.0 * self.cy - y))] for x, y in upper_tail], dtype=np.int32
        )
        cv2.fillPoly(canvas, [upper_tail], color=1)
        cv2.fillPoly(canvas, [lower_tail], color=1)
