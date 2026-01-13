from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
import numpy as np
import threading
import torch
from pynput import keyboard

from eman import EI_ROOT_DIR
from eman.tasks.base_task import BaseTaskCfg, BaseTask
from eman.base.rotation_helper import get_heading_from_quat
from .wrapper import ActorWrapper2, ActorWrapperCmd

class CmdTaskCfg(BaseTaskCfg):
    actor = "{EI_ROOT_DIR}/actor/cmd/actor.pt"
    actor = actor.format(EI_ROOT_DIR=EI_ROOT_DIR)

    obs_scale = {"cmd": [2.0, 2.0, 0.25]}

    max_cmd = [0.8, 0.5, 1.57]

    default_joint_pos = [
        -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
        -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
        0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0
    ]
#     default_joint_pos=[
#     -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
#    -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
#     0, 0, 0,
#     0, 0.3, 0, 1.5, 0, 0, 0,
#     0, -0.3, 0, 1.5, 0, 0, 0
#    ]

class CmdTask(BaseTask):
    cfg: CmdTaskCfg
    def __init__(self, DT: float, device: str):
        super().__init__(cfg=CmdTaskCfg(), DT=DT, device=device)

        self.actor: ActorWrapperCmd = ActorWrapperCmd(self.cfg.actor, device)
        self.cmd_states = torch.zeros(3, dtype=torch.float32, device=self.device)
        self.cmd_states_lock = threading.Lock()
        self.max_cmd = torch.tensor(self.cfg.max_cmd, dtype=torch.float32, device=self.device)
        self.cmd_obs_scale = torch.tensor(self.cfg.obs_scale["cmd"], dtype=torch.float32, device=self.device)

    def resolve_keyboard_input(self, key):
        with self.cmd_states_lock:
            if key == keyboard.Key.space: self.cmd_states[:] = 0.0
            elif key == keyboard.Key.up: self.cmd_states[0] += 0.05
            elif key == keyboard.Key.down: self.cmd_states[0] -= 0.05
            elif key == keyboard.Key.left: self.cmd_states[1] += 0.05
            elif key == keyboard.Key.right: self.cmd_states[1] -= 0.05
            elif hasattr(key, "char") and key.char == ",": self.cmd_states[2] += 0.05
            elif hasattr(key, "char") and key.char == ".": self.cmd_states[2] -= 0.05
            else: self.cmd_states[:] = 0.0
            self.cmd_states = torch.round(self.cmd_states, decimals=2)
            self.cmd_states = torch.clip(self.cmd_states, min=-self.max_cmd, max=self.max_cmd)
        if hasattr(key, "char") and key.char in ["s", "a"]: return
        print(f"CmdTask updated: {np.round(self.cmd_states.tolist(), 2).tolist()}")

    def resolve_self_obs(self, raw_obs) -> dict:
        obs_dict = super().resolve_self_obs(raw_obs)
        return obs_dict 


    def resolve_task_obs(self, raw_obs) -> dict:
        with self.cmd_states_lock:
            cmd = self.cmd_states.clone()
        task_obs = cmd * self.cmd_obs_scale
        task_obs = torch.tensor(task_obs, dtype=torch.float32, device=self.device)
        return {"task_obs": task_obs}

    def reset(self):
        super().reset()
        with self.cmd_states_lock:
            self.cmd_states[:] = 0.0

     
    def get_action(self, raw_obs) -> dict:
        self.counter += 1
        obs_dict = self.resolve_obs(raw_obs)
        if not self.actor.warm:
            self.actor._init_hidden_states(obs_dict["self_obs"])
        action, visualization = self.actor(**obs_dict)

        # if not self.actor.warm:
        #     for _ in range(50): 
        #         action, visualization = self.actor(**obs_dict)
        #     self.actor.warm = True

        # action[[2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]] *= 0.0
        # action[[13, 17, 14, 18]] *= 0.0 
        action = np.clip(action, -self.cfg.action_clip, self.cfg.action_clip)
        target_joint_pos = action[self.actor2env] * self.cfg.action_scale + self.cfg.default_joint_pos

        # visualization
        self.set_visualization({"keypoints": visualization})

        return {"action": target_joint_pos, "raw_action": action.copy()}
