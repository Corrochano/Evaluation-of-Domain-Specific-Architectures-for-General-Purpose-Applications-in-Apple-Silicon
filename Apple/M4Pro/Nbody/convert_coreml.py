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

import coremltools as ct
import numpy as np
import torch


def convert(
    n_bodies: int,
    model_dir: str,
    validate: bool = False,
    datatype: str = "fp16",
):
    if n_bodies <= 0:
        raise ValueError("n_bodies must be greater than zero")
    precisions = {
        "fp16": ct.precision.FLOAT16,
        "fp32": ct.precision.FLOAT32,
    }
    if datatype not in precisions:
        raise ValueError(f"Unsupported datatype: {datatype}")

    traced_path = os.path.join(model_dir, f"nbody_traced_{n_bodies}.ptc")
    if not os.path.isfile(traced_path):
        raise FileNotFoundError(
            f"TorchScript model not found at '{traced_path}'. Generate it "
            f"with 'python model.py -n {n_bodies} -o {model_dir}'."
        )

    traced_model = torch.jit.load(traced_path, map_location="cpu").eval()
    inputs = [
        ct.TensorType(name="pos", shape=(n_bodies, 3), dtype=np.float32),
        ct.TensorType(name="vel", shape=(n_bodies, 3), dtype=np.float32),
        ct.TensorType(name="mass", shape=(n_bodies, 1), dtype=np.float32),
        ct.TensorType(name="dt", shape=(1,), dtype=np.float32),
    ]
    outputs = [
        ct.TensorType(name="new_pos", dtype=np.float32),
        ct.TensorType(name="new_vel", dtype=np.float32),
    ]
    coreml_model = ct.convert(
        traced_model,
        inputs=inputs,
        outputs=outputs,
        minimum_deployment_target=ct.target.macOS13,
        compute_precision=precisions[datatype],
    )

    output_path = os.path.join(
        model_dir,
        f"nbody_coreml_{n_bodies}_{datatype}.mlpackage",
    )
    coreml_model.save(output_path)
    print(f"[CORE ML] Saved model to: {output_path}")

    if validate:
        generator = np.random.default_rng(42)
        example_inputs = {
            "pos": generator.standard_normal((n_bodies, 3)).astype(np.float32),
            "vel": np.zeros((n_bodies, 3), dtype=np.float32),
            "mass": np.ones((n_bodies, 1), dtype=np.float32),
            "dt": np.array([0.01], dtype=np.float32),
        }
        with torch.inference_mode():
            expected = traced_model(
                torch.from_numpy(example_inputs["pos"]),
                torch.from_numpy(example_inputs["vel"]),
                torch.from_numpy(example_inputs["mass"]),
                torch.from_numpy(example_inputs["dt"]),
            )
        mlmodel = ct.models.MLModel(
            output_path,
            compute_units=ct.ComputeUnit.CPU_ONLY,
        )
        actual = mlmodel.predict(example_inputs)
        for name, reference in zip(("new_pos", "new_vel"), expected):
            np.testing.assert_allclose(
                actual[name],
                reference.numpy(),
                rtol=2e-2,
                atol=2e-2,
                err_msg=f"Core ML output '{name}' differs from PyTorch",
            )
        print("[CORE ML] Validation passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert the traced N-Body model to Core ML."
    )
    parser.add_argument(
        "-n", "--n_bodies", type=int, default=4096,
        help="number of particles used to trace the model",
    )
    parser.add_argument(
        "-m", "--model_dir", default="ML_models",
        help="directory containing the traced model and package output",
    )
    parser.add_argument(
        "--dtype",
        choices=("fp16", "fp32"),
        default="fp16",
        help="Core ML compute precision (default: fp16)",
    )
    parser.add_argument(
        "--validate", action="store_true",
        help="compare Core ML output against the PyTorch graph",
    )
    args = parser.parse_args()
    convert(args.n_bodies, args.model_dir, args.validate, args.dtype)
