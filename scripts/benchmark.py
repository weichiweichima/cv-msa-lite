"""Measure parameter counts and inference latency on the current GPU."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import MODEL_SPECS, build_model, count_parameters


def measure(model: torch.nn.Module, device: torch.device, batch_size: int,
            warmup: int, iterations: int) -> float:
    model.eval()
    x = torch.randn(batch_size, 3, 32, 32, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            model(x)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / iterations


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for name in MODEL_SPECS:
        torch.manual_seed(0)
        model, _ = build_model(name)
        model.to(device)
        params = count_parameters(model)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            latency_ms = measure(model, device, batch_size=1, warmup=50, iterations=300)
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        else:
            model.eval()
            x = torch.randn(1, 3, 32, 32, device=device)
            with torch.inference_mode():
                for _ in range(10):
                    model(x)
                start = time.perf_counter()
                for _ in range(100):
                    model(x)
                latency_ms = (time.perf_counter() - start) * 1000 / 100
            peak_mb = None
        results[name] = {
            "parameters": params,
            "model_size_mb_fp32": params * 4 / (1024 ** 2),
            "latency_ms_batch1": latency_ms,
            "peak_inference_memory_mb": peak_mb,
        }
        print(f"{name:12s} params={params:>9,d} latency={latency_ms:.3f} ms")
    payload = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }
    out = ROOT / "experiments" / "results" / "benchmark.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
