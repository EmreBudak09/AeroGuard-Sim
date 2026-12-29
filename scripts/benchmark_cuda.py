"""Strict pure-model CUDA latency benchmark for AeroGuard-Sim v2.0.

Performs 20 warm-up forward passes, then measures 200 single-sample
``(1, 4, 128, 128)`` forward passes using ``torch.cuda.Event`` timing
and saves the summary into ``data/airfrans/v2_metrics.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.evaluate_v2 import V2_METRICS_PATH  # noqa: E402
from ml.model_unet import AeroGuardUNet  # noqa: E402
from ml.train_v2 import V2_CHECKPOINT_PATH  # noqa: E402


def run_benchmark(
    warmup: int = 20,
    runs: int = 200,
    checkpoint_path: Path = V2_CHECKPOINT_PATH,
    metrics_path: Path = V2_METRICS_PATH,
) -> dict[str, object]:
    """Measure pure single-sample GPU/CPU forward-pass latency."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model = AeroGuardUNet(
        in_channels=int(ckpt.get("in_channels", 4)),
        out_channels=int(ckpt.get("out_channels", 3)),
        base_channels=int(ckpt.get("base_channels", 32)),
        use_sigmoid=bool(ckpt.get("use_sigmoid", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x = torch.randn(1, 4, 128, 128, device=device, dtype=torch.float32)

    with torch.no_grad():
        # Warm-up passes
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        timings_ms: list[float] = []
        if device.type == "cuda":
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            for _ in range(runs):
                start_ev.record()
                with torch.amp.autocast("cuda", enabled=True):
                    _ = model(x)
                end_ev.record()
                torch.cuda.synchronize()
                timings_ms.append(float(start_ev.elapsed_time(end_ev)))
        else:
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(x)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    std_ms = float(np.std(arr))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))
    fps = float(1000.0 / max(mean_ms, 1e-6))

    summary = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "warmup_runs": warmup,
        "timed_runs": runs,
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(std_ms, 3),
        "min_ms": round(min_ms, 3),
        "max_ms": round(max_ms, 3),
        "estimated_fps": round(fps, 1),
        "precision": "AMP (FP16/FP32)" if device.type == "cuda" else "FP32",
    }

    print(
        f"[CUDA Benchmark] {summary['device']} ({summary['precision']}) | "
        f"{runs} runs after {warmup} warmup"
    )
    print(
        f"  Mean: {mean_ms:.3f} ms ± {std_ms:.3f} ms | "
        f"Min: {min_ms:.3f} ms | Max: {max_ms:.3f} ms | "
        f"Throughput: {fps:.1f} FPS"
    )

    existing: dict[str, object] = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing["latency_benchmark"] = summary
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"[CUDA Benchmark] Updated {metrics_path}")
    return summary


if __name__ == "__main__":
    run_benchmark()
