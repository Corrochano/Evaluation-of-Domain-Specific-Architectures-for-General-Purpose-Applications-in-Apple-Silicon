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


def run_torch(
    n_bodies: int,
    steps: int,
    model_path: str,
    device_name: str,
):
    device = torch.device(device_name)
    dtype = torch.float32 if device_name == "cpu" else torch.float16
    label = "Apple CPU" if device_name == "cpu" else "Apple GPU (MPS)"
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
    pos, vel, mass, dt = _make_state(n_bodies, device, dtype)

    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            model(pos, vel, mass, dt)
    _sync(device_name)

    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(steps):
            pos, vel = model(pos, vel, mass, dt)
    _sync(device_name)
    elapsed = time.perf_counter() - start

    avg_step_ms = elapsed / steps * 1000
    throughput = n_bodies / avg_step_ms * 1000 / 1e6
    print(
        f"[{label}] Mean step time: {avg_step_ms:.3f} ms "
        f"({throughput:.2f} M-particle-steps/s)"
    )


def run_ane(n_bodies: int, steps: int, model_dir: str):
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
    generator = np.random.default_rng(42)
    inputs = {
        "pos": generator.standard_normal((n_bodies, 3)).astype(np.float32),
        "vel": np.zeros((n_bodies, 3), dtype=np.float32),
        "mass": np.ones((n_bodies, 1), dtype=np.float32),
        "dt": np.array([DT], dtype=np.float32),
    }

    for _ in range(WARMUP_STEPS):
        mlmodel.predict(inputs)

    start = time.perf_counter()
    for _ in range(steps):
        outputs = mlmodel.predict(inputs)
        inputs["pos"] = outputs["new_pos"]
        inputs["vel"] = outputs["new_vel"]
    elapsed = time.perf_counter() - start

    avg_step_ms = elapsed / steps * 1000
    throughput = n_bodies / avg_step_ms * 1000 / 1e6
    print(
        f"[Apple Neural Engine] Mean step time: {avg_step_ms:.3f} ms "
        f"({throughput:.2f} M-particle-steps/s)"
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
        "-d", "--device", choices=("cpu", "gpu", "ane", "all"), default="all",
        help="execution device",
    )
    parser.add_argument(
        "-m", "--model_dir", default="ML_models",
        help="directory containing generated model files",
    )
    args = parser.parse_args()
    if args.n_bodies <= 0 or args.steps <= 0:
        parser.error("n_bodies and steps must be positive")

    weights_path = os.path.join(
        args.model_dir,
        f"nbody_weights_{args.n_bodies}.pt",
    )
    if args.device in ("cpu", "all"):
        run_torch(args.n_bodies, args.steps, weights_path, "cpu")

    if args.device in ("gpu", "all"):
        if not torch.backends.mps.is_available():
            print("\n[Apple GPU] MPS is unavailable; skipping.")
        else:
            run_torch(args.n_bodies, args.steps, weights_path, "mps")

    if args.device in ("ane", "all"):
        run_ane(args.n_bodies, args.steps, args.model_dir)


if __name__ == "__main__":
    main()
