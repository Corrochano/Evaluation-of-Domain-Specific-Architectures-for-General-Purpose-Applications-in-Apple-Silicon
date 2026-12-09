"""
Copyright 2024 Álvaro Corrochano López

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import argparse
import os
import time
from typing import Optional

import numpy as np
import torch

from model import create_nbody_model

DT = 0.01
WARMUP_STEPS = 5


def _make_state(n_bodies: int, device: torch.device, dtype: torch.dtype):
    generator = torch.Generator().manual_seed(42)
    pos = torch.randn(n_bodies, 3, generator=generator).to(
        device=device,
        dtype=dtype,
    )
    vel = torch.zeros(n_bodies, 3, device=device, dtype=dtype)
    mass = torch.ones(n_bodies, 1, device=device, dtype=dtype)
    dt = torch.tensor([DT], device=device, dtype=dtype)
    return pos, vel, mass, dt


def _sync(device_name: str):
    if device_name == "mps":
        torch.mps.synchronize()


def _report_timing(
    n_bodies: int,
    steps: int,
    runtimes: int,
    datatype: str,
    device_name: str,
    run_times: list[float],
    results_dir: str,
):
    mean_time_s = sum(run_times) / runtimes
    best_time_s = min(run_times)
    mean_step_ms = mean_time_s / steps * 1000
    best_step_ms = best_time_s / steps * 1000
    throughput = n_bodies / mean_step_ms * 1000 / 1e6

    print(f"[{device_name}] Mean time ({steps} steps): {mean_time_s:.6f} s")
    print(f"[{device_name}] Best time ({steps} steps): {best_time_s:.6f} s")
    print(f"[{device_name}] Mean step time: {mean_step_ms:.3f} ms")
    print(f"[{device_name}] Best step time: {best_step_ms:.3f} ms")
    print(f"[{device_name}] Throughput: {throughput:.2f} M-particle-steps/s")

    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(
        results_dir,
        f"nbody_{n_bodies}_{device_name}.csv",
    )
    with open(results_path, "a", encoding="utf-8") as results_file:
        if results_file.tell() == 0:
            results_file.write(
                "datatype;steps;runtimes;MeanTime_s;BestTime_s;"
                "MeanStepTime_ms;BestStepTime_ms\n"
            )
        results_file.write(
            f"{datatype};{steps};{runtimes};{mean_time_s:.6f};"
            f"{best_time_s:.6f};{mean_step_ms:.6f};{best_step_ms:.6f}\n"
        )
    print(f"[{device_name}] Timing results appended to {results_path}")


def run_torch(
    n_bodies: int,
    steps: int,
    runtimes: int,
    model_path: str,
    device_name: str,
    datatype: Optional[str] = None,
    results_dir: str = ".",
):
    device = torch.device(device_name)
    if datatype is None:
        datatype = "fp32" if device_name == "cpu" else "fp16"
    torch_dtypes = {"fp16": torch.float16, "fp32": torch.float32}
    dtype = torch_dtypes[datatype]
    device_label = "Apple CPU" if device_name == "cpu" else "Apple GPU (MPS)"
    label = f"{device_label} {datatype.upper()}"
    print(f"\n--- [{label}] N={n_bodies}, {steps} steps ---")

    model = create_nbody_model()
    if os.path.isfile(model_path):
        model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )
        print(f"[{label}] Loaded weights from '{model_path}'")
    else:
        print(
            f"[{label}] Weights not found at '{model_path}'; "
            "using the parameter-free model."
        )
    model = model.to(device=device, dtype=dtype).eval()
    mass = torch.ones(n_bodies, 1, device=device, dtype=dtype)
    dt = torch.tensor([DT], device=device, dtype=dtype)
    warmup_pos, warmup_vel, _, _ = _make_state(n_bodies, device, dtype)

    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            model(warmup_pos, warmup_vel, mass, dt)
    _sync(device_name)

    run_times = []
    with torch.inference_mode():
        for _ in range(runtimes):
            pos, vel, _, _ = _make_state(n_bodies, device, dtype)
            start = time.perf_counter()
            for _ in range(steps):
                pos, vel = model(pos, vel, mass, dt)
            _sync(device_name)
            run_times.append(time.perf_counter() - start)

    _report_timing(
        n_bodies,
        steps,
        runtimes,
        "fp32" if device_name == "cpu" else "fp16",
        "cpu" if device_name == "cpu" else "gpu",
        run_times,
        results_dir,
    )


def run_ane(
    n_bodies: int,
    steps: int,
    runtimes: int,
    model_dir: str,
    results_dir: str = ".",
):
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "Core ML inference requires coremltools; install it with "
            "'pip install coremltools'."
        ) from exc

    model_path = os.path.join(model_dir, f"nbody_coreml_{n_bodies}.mlpackage")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Core ML model not found at '{model_path}'. Generate it with "
            f"'python convert_coreml.py -n {n_bodies} -m {model_dir}'."
        )

    print(f"\n--- [Apple Neural Engine] N={n_bodies}, {steps} steps ---")
    mlmodel = ct.models.MLModel(
        model_path,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )
    def make_inputs():
        generator = np.random.default_rng(42)
        return {
            "pos": generator.standard_normal((n_bodies, 3)).astype(np.float32),
            "vel": np.zeros((n_bodies, 3), dtype=np.float32),
            "mass": np.ones((n_bodies, 1), dtype=np.float32),
            "dt": np.array([DT], dtype=np.float32),
        }

    warmup_inputs = make_inputs()
    for _ in range(WARMUP_STEPS):
        outputs = mlmodel.predict(warmup_inputs)
        warmup_inputs["pos"] = outputs["new_pos"]
        warmup_inputs["vel"] = outputs["new_vel"]

    run_times = []
    for _ in range(runtimes):
        inputs = make_inputs()
        start = time.perf_counter()
        for _ in range(steps):
            outputs = mlmodel.predict(inputs)
            inputs["pos"] = outputs["new_pos"]
            inputs["vel"] = outputs["new_vel"]
        run_times.append(time.perf_counter() - start)

    _report_timing(
        n_bodies,
        steps,
        runtimes,
        "fp16",
        "ane",
        run_times,
        results_dir,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run N-Body on Apple CPU, GPU (MPS), or Neural Engine."
    )
    parser.add_argument(
        "-n", "--n_bodies", type=int, default=4096,
        help="number of particles",
    )
    parser.add_argument(
        "-s", "--steps", type=int, default=100,
        help="number of simulation steps",
    )
    parser.add_argument(
        "-r", "--runtimes", type=int, default=1,
        help="number of timed runs",
    )
    parser.add_argument(
        "-d", "--device", choices=("cpu", "gpu", "ane", "all"), default="all",
        help="execution device",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default=None,
        help=(
            "precision for CPU/GPU runs (default: FP32 on CPU, FP16 on GPU; "
            "ANE always uses FP16)"
        ),
    )
    parser.add_argument(
        "-m", "--model_dir", default="ML_models",
        help="directory containing generated model files",
    )
    parser.add_argument(
        "--results_dir",
        default=".",
        help="directory for timing CSV files (default: current directory)",
    )
    args = parser.parse_args()
    if args.n_bodies <= 0 or args.steps <= 0 or args.runtimes <= 0:
        parser.error("n_bodies, steps, and runtimes must be positive")
    if args.device == "ane" and args.dtype is not None:
        parser.error("--dtype applies to CPU/GPU runs; ANE uses FP16")

    weights_path = os.path.join(
        args.model_dir,
        f"nbody_weights_{args.n_bodies}.pt",
    )
    if args.device in ("cpu", "all"):
        run_torch(
            args.n_bodies,
            args.steps,
            args.runtimes,
            weights_path,
            "cpu",
            args.dtype,
            args.results_dir,
        )

    if args.device in ("gpu", "all"):
        if not torch.backends.mps.is_available():
            print("\n[Apple GPU] MPS is unavailable; skipping.")
        else:
            run_torch(
                args.n_bodies,
                args.steps,
                args.runtimes,
                weights_path,
                "mps",
                args.dtype,
                args.results_dir,
            )

    if args.device in ("ane", "all"):
        run_ane(
            args.n_bodies,
            args.steps,
            args.runtimes,
            args.model_dir,
            args.results_dir,
        )


if __name__ == "__main__":
    main()
