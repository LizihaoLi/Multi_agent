from abc import ABC, abstractmethod

from dataclasses import dataclass, MISSING

import numpy as np
import time
import torch

from eman import EI_ROOT_DIR
from .wrapper import ActorWrapper2, ActorWrapperCmd
from ..base.rotation_helper import get_gravity_orientation, quat_rotate_inverse_on_gravity


class BaseTaskCfg:
    actor: str = "{EI_ROOT_DIR}/actor/path/to/actor.pt"
    actor = actor.format(EI_ROOT_DIR=EI_ROOT_DIR)

    self_obs_scale = {
        "heading": 0.5,
        "projected_gravity_b": 1.0,
        "root_ang_vel_b": 0.25,
        "joint_pos": 1.0,
        "joint_vel": 0.05,
        "action": 1.0,
    }

    # control
    action_scale = 0.25
    action_clip = 5.0

    default_joint_pos = [
        -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
        -0.2, 0.0, 0.0, 0.6, -0.4, 0.0,
        0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0
    ]

    actor_joint_names = [
        "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
        "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
        "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
        "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
        "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
        "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
        "left_elbow_joint", "right_elbow_joint",
        "left_wrist_roll_joint", "right_wrist_roll_joint",
        "left_wrist_pitch_joint", "right_wrist_pitch_joint",
        "left_wrist_yaw_joint", "right_wrist_yaw_joint",
    ]

    env_joint_names = [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint",
        "left_ankle_roll_joint",
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint",
        "right_ankle_roll_joint",
        "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
        "left_wrist_pitch_joint", "left_wrist_yaw_joint",
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ]

class BaseTask(ABC):
    def __init__(self, cfg: BaseTaskCfg, DT: float, device: str):
        self.cfg, self.DT, self.device = cfg, DT, device

        self.start, self.counter = False, 0


        self.visualization = dict()

        self.actor2env = [self.cfg.actor_joint_names.index(j) for j in self.cfg.env_joint_names]
        self.env2actor = [self.cfg.env_joint_names.index(j) for j in self.cfg.actor_joint_names]

    @abstractmethod
    def resolve_keyboard_input(self, key):
        pass

    def resolve_obs(self, raw_obs) -> dict:
        self_obs = self.resolve_self_obs(raw_obs)
        task_obs = self.resolve_task_obs(raw_obs)
        return {**self_obs, **task_obs}

    @abstractmethod
    def resolve_self_obs(self, raw_obs) -> dict:
        projected_gravity_b = quat_rotate_inverse_on_gravity(raw_obs["root_rot"]) * self.cfg.self_obs_scale["projected_gravity_b"]
        root_ang_vel_b = raw_obs["root_ang_vel"] * self.cfg.self_obs_scale["root_ang_vel_b"]
        joint_pos = (raw_obs["joint_pos"] - self.cfg.default_joint_pos) * self.cfg.self_obs_scale["joint_pos"]
        joint_vel = raw_obs["joint_vel"] * self.cfg.self_obs_scale["joint_vel"]
        last_action = raw_obs["last_action"] * self.cfg.self_obs_scale["action"]

        self_obs = np.concatenate([
            projected_gravity_b,
            root_ang_vel_b,
            joint_pos[self.env2actor],
            joint_vel[self.env2actor],
            last_action,
            # cmd
        ])
        self_obs = torch.tensor(self_obs, dtype=torch.float32, device=self.device)

        return {"self_obs": self_obs}

    @abstractmethod
    def resolve_task_obs(self, raw_obs) -> dict:
        return {}

    def reset(self):
        self.start, self.counter = False, 0
    
    def get_action(self, raw_obs) -> dict:
        self.counter += 1
        obs_dict = self.resolve_obs(raw_obs)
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
    
    def set_visualization(self, visualization: dict):
        self.visualization.update(visualization)

    def get_visualization(self, raw_obs, action) -> dict:
        return self.visualization
