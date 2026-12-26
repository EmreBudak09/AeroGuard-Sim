"""Reusable low-latency inference engine for AeroGuardUNet.

Loads ``ml/weights/best_aeroguard.pt`` once and exposes a single ``predict()``
method suitable for real-time integration with the Phase 3 PySide6 UI.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from config.settings import PROJECT_ROOT
from ml.model_unet import AeroGuardUNet

DEFAULT_CHECKPOINT_PATH: Path = PROJECT_ROOT / "ml" / "weights" / "best_aeroguard.pt"


class AeroGuardPredictor:
    """Loads a trained AeroGuardUNet checkpoint and runs single-sample inference."""

    def __init__(
        self,
        checkpoint_path: Path | str = DEFAULT_CHECKPOINT_PATH,
        device: str | torch.device | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at '{self.checkpoint_path}'. "
                "Run 'python -m ml.train' first to train and save the model."
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(
            self.checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )
        base_channels = int(checkpoint.get("base_channels", 32))
        in_channels = int(checkpoint.get("in_channels", 5))
        self.in_channels = in_channels

        self.model = AeroGuardUNet(
            in_channels=in_channels,
            out_channels=3,
            base_channels=base_channels,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict(
        self,
        x_input: np.ndarray | torch.Tensor,
    ) -> tuple[np.ndarray, float]:
        """Predict pressure, thermal, and stress maps for one input scenario.

        Args:
            x_input: Input tensor or array of shape ``(4, 128, 128)`` (or batched
                ``(1, 4, 128, 128)``) with dtype convertible to ``float32``.

        Returns:
            Tuple ``(maps, latency_ms)`` where ``maps`` is a ``float32`` NumPy array
            of shape ``(3, 128, 128)`` containing ``[pressure, thermal, stress]``
            and ``latency_ms`` is the forward-pass latency in milliseconds.
        """
        if isinstance(x_input, np.ndarray):
            tensor = torch.from_numpy(x_input.astype(np.float32, copy=False))
        elif isinstance(x_input, torch.Tensor):
            tensor = x_input.detach().to(dtype=torch.float32)
        else:
            raise TypeError(
                f"Expected numpy.ndarray or torch.Tensor, got {type(x_input).__name__}."
            )

        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim != 4 or tensor.size(0) != 1:
            raise ValueError(
                f"Expected shape ({self.in_channels}, 128, 128) or (1, {self.in_channels}, 128, 128), "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.size(1) != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {tensor.size(1)}."
            )

        tensor = tensor.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
            output = self.model(tensor)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1000.0

        maps = output.squeeze(0).float().cpu().numpy()
        return maps, latency_ms
