from __future__ import annotations

import torch
from isaaclab.utils.noise import NoiseModel, NoiseModelCfg, NoiseCfg
from isaaclab.utils import configclass
from dataclasses import MISSING

class VectorUniformNoise(NoiseModel):
    def __init__(self, noise_model_cfg: VectorUniformNoiseModelCfg, num_envs: int, device: str):
        super().__init__(noise_model_cfg, num_envs, device)
        self.noise_vec = noise_model_cfg.noise_vec
        self.noise_vec = torch.tensor(self.noise_vec, dtype=torch.float32, device=device)
    def __call__(self, data: torch.Tensor) -> torch.Tensor:
        return data + (2 * torch.rand_like(data) - 1) * self.noise_vec

@configclass
class VectorUniformNoiseModelCfg:
    class_type: type = VectorUniformNoise
    noise_vec: list[float] = MISSING

