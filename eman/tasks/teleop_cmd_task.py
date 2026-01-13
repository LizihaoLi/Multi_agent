from __future__ import annotations

import numpy as np
import threading
import torch
from pynput import keyboard


from eman import EI_ROOT_DIR

from .base_task import BaseTaskCfg, BaseTask

from ..base.rotation_helper import get_heading_from_quat


class TeleopCmdTaskCfg(BaseTaskCfg):
    actor = "logs/teleop_cmd.postdistill/2025-07-23_11-32-35_new_student_L/exported/actor.pt"
    actor = actor.format(EI_ROOT_DIR=EI_ROOT_DIR)

    obs_scale = {"teleop_cmd": [2.0, 2.0, 0.25, 1.]}

    max_teleop_cmd = [2.5, 1.0, 1.57/2, 0.75]

    default_joint_pos = [
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0
    ]

class TeleopCmdTask(BaseTask):
    cfg: TeleopCmdTaskCfg
    def __init__(self, DT: float, device: str):
        super().__init__(cfg=TeleopCmdTaskCfg(), DT=DT, device=device)

        self.teleop_cmd_states = torch.zeros(4, dtype=torch.float32, device=self.device)
        self.teleop_cmd_states_lock = threading.Lock()
        self.max_teleop_cmd = torch.tensor(self.cfg.max_teleop_cmd, dtype=torch.float32, device=self.device)
        self.teleop_cmd_obs_scale = torch.tensor(self.cfg.obs_scale["teleop_cmd"], dtype=torch.float32, device=self.device)

    def resolve_keyboard_input(self, key):
        with self.teleop_cmd_states_lock:
            if key == keyboard.Key.space: self.teleop_cmd_states[:] = 0.0
            elif key == keyboard.Key.up: self.teleop_cmd_states[0] += 0.05
            elif key == keyboard.Key.down: self.teleop_cmd_states[0] -= 0.05
            elif key == keyboard.Key.left: self.teleop_cmd_states[1] += 0.05
            elif key == keyboard.Key.right: self.teleop_cmd_states[1] -= 0.05
            elif hasattr(key, "char") and key.char == ",": self.teleop_cmd_states[2] += 0.05
            elif hasattr(key, "char") and key.char == ".": self.teleop_cmd_states[2] -= 0.05
            else: self.teleop_cmd_states[:] = 0.0
            self.teleop_cmd_states = torch.round(self.teleop_cmd_states, decimals=2)
            self.teleop_cmd_states = torch.clip(self.teleop_cmd_states, min=-self.max_teleop_cmd, max=self.max_teleop_cmd)
        if hasattr(key, "char") and key.char in ["s", "a"]: return
        print(f"TeleopCmdTask updated: {np.round(self.teleop_cmd_states.tolist(), 2).tolist()}")

    def resolve_self_obs(self, raw_obs) -> dict:
        return super().resolve_self_obs(raw_obs)

    def resolve_task_obs(self, raw_obs) -> dict:
        teleop_cmd_states = self.teleop_cmd_states.clone()
        teleop_cmd_states[:3] = torch.where(torch.abs(self.teleop_cmd_states[:3]) < self.max_teleop_cmd[:3]*0.3,
                                            torch.sign(self.teleop_cmd_states[:3]) * self.max_teleop_cmd[:3]*0.3,
                                            teleop_cmd_states[:3])

        teleop_cmd_states[3] = 0.75
        task_obs = teleop_cmd_states *self.teleop_cmd_obs_scale
        task_next_obs = torch.cat([task_obs]*4, dim=0)

        return {"task_obs": task_obs, "task_next_obs": task_next_obs}

    def reset(self):
        super().reset()
        with self.teleop_cmd_states_lock:
            self.teleop_cmd_states[:] = 0.0





