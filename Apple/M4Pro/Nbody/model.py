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

import torch
from torch import nn


class NBodyStep(nn.Module):
    def __init__(
        self,
        G: float = 1.0,
        eps: float = 1e-3,
        dist_floor: float = 0.05,
        w_scale: float = 512.0,
        range_target: float = 64.0,
    ):
        super().__init__()
        self.G = G
        self.eps = eps
        self.dist_floor = dist_floor
        self.w_scale = w_scale
        self.range_target = range_target
        self.dist2_gain = w_scale ** (2.0 / 3.0)
        self.dist2_min = self.dist2_gain * (dist_floor ** 2)

    def forward(
        self,
        pos: torch.Tensor,
        vel: torch.Tensor,
        mass: torch.Tensor,
        dt: torch.Tensor,
    ):
        pos_c = pos - pos.mean(dim=0, keepdim=True)
        vel_c = vel - vel.mean(dim=0, keepdim=True)
        max_abs_pos = pos_c.abs().reshape(-1).amax(dim=0)
        scale = torch.clamp(max_abs_pos / self.range_target, min=1e-3)
        ps = pos_c / scale
        vs = vel_c / scale

        pos_sq_h = 0.5 * torch.sum(ps ** 2, dim=1, keepdim=True)
        dot = torch.matmul(ps, ps.T)
        dist2_s = (
            2.0 * (pos_sq_h + pos_sq_h.T - dot)
            + (self.eps / scale) ** 2
        )
        dist2_g = torch.clamp(
            dist2_s * scale * scale * self.dist2_gain,
            min=self.dist2_min,
        )

        n = pos.shape[0]
        eye = torch.eye(n, dtype=pos.dtype, device=pos.device)
        weights = (
            dist2_g ** (-1.5)
        ) * (1.0 - eye) * mass.view(1, -1)

        sum_weights = torch.sum(weights, dim=1, keepdim=True)
        interaction = weights - eye * sum_weights
        acc_s = torch.matmul(interaction, ps)

        new_vs = vs + (self.G * self.w_scale * dt) * acc_s
        new_ps = ps + new_vs * dt
        return new_ps * scale, new_vs * scale


def create_nbody_model(
    G: float = 1.0,
    eps: float = 1e-3,
    dist_floor: float = 0.05,
    w_scale: float = 512.0,
    range_target: float = 64.0,
) -> NBodyStep:
    return NBodyStep(
        G=G,
        eps=eps,
        dist_floor=dist_floor,
        w_scale=w_scale,
        range_target=range_target,
    )


def save_nbody_model(
    n_bodies: int,
    output_dir: str = "ML_models",
    seed: int = 0,
) -> None:
    if n_bodies <= 0:
        raise ValueError("n_bodies must be greater than zero")
    os.makedirs(output_dir, exist_ok=True)

    model = create_nbody_model().eval()
    weights_path = os.path.join(output_dir, f"nbody_weights_{n_bodies}.pt")
    torch.save(model.state_dict(), weights_path)
    print(f"[MODEL] Saved model state to: {weights_path}")

    generator = torch.Generator().manual_seed(seed)
    example_inputs = (
        torch.randn(n_bodies, 3, generator=generator),
        torch.zeros(n_bodies, 3),
        torch.ones(n_bodies, 1),
        torch.tensor([0.01]),
    )
    traced_model = torch.jit.trace(model, example_inputs)
    traced_path = os.path.join(output_dir, f"nbody_traced_{n_bodies}.ptc")
    traced_model.save(traced_path)
    print(f"[MODEL] Saved traced model to: {traced_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate the PyTorch N-Body model and traced graph."
    )
    parser.add_argument(
        "-n", "--n_bodies", type=int, default=4096,
        help="number of particles",
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, default="ML_models",
        help="directory for generated model files",
    )
    parser.add_argument("--seed", type=int, default=0, help="trace input seed")
    args = parser.parse_args()
    save_nbody_model(args.n_bodies, args.output_dir, args.seed)
