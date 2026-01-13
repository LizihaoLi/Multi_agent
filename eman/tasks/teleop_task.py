from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict

import numpy as np
import threading
import torch
from pynput import keyboard

from eman import EI_ROOT_DIR

from .base_task import BaseTaskCfg, BaseTask

from ..base.rotation_helper import get_heading_from_quat


class TeleopTaskCfg(BaseTaskCfg):
    actor = "{EI_ROOT_DIR}/actor/teleop/actor.pt"
    actor = actor.format(EI_ROOT_DIR=EI_ROOT_DIR)

    default_joint_pos = [
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
        0, 0, 0,
        0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0
    ]

    num_samples = 1 + 8
    sample_timestep_inv = 30.

    num_motions = 10
    motion_file = "{EI_ROOT_DIR}/sample_data/t02c"
    motion_file = motion_file.format(EI_ROOT_DIR=EI_ROOT_DIR)
    humanoid_type = "g1_29dof"

    skeleton_file = "{EI_ROOT_DIR}/resources/robots/g1/g1_skeleton.xml"
    skeleton_file = skeleton_file.format(EI_ROOT_DIR=EI_ROOT_DIR)

    track_keypoints_names = [
        "pelvis",
        "left_knee_link", "left_ankle_roll_link", "right_knee_link", "right_ankle_roll_link",
        "left_shoulder_roll_link", "left_elbow_link","left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link","right_wrist_yaw_link",
    ]

    BODY_NAMES = [
        "pelvis",
        "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
        "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
        "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
        "left_knee_link", "right_knee_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link",
        "left_ankle_pitch_link", "right_ankle_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
        "left_ankle_roll_link", "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link",
        "left_elbow_link", "right_elbow_link",
        "left_wrist_roll_link", "right_wrist_roll_link",
        "left_wrist_pitch_link", "right_wrist_pitch_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link",
    ]

    
class TeleopTask(BaseTask):
    cfg: TeleopTaskCfg
    def __init__(self, DT: float, device: str):
        super().__init__(cfg=TeleopTaskCfg(), DT=DT, device=device)

        # overwrite cfg from model cfg
        self.cfg.num_samples = 1 + self.actor.cfg["task_next_obs"]["shape"][0]

        self.track_keypoints = [self.cfg.BODY_NAMES.index(body_name) for body_name in self.cfg.track_keypoints_names]
        self.mask = torch.zeros(len(self.cfg.BODY_NAMES), dtype=torch.float32, device=self.device)
        self.mask[self.track_keypoints] = 1.0

        self.motion_id, self.count_offset = 0, 0

        self.load_motion()

    def resolve_keyboard_input(self, key):
        if hasattr(key, "char") and key.char == "b": self.start, self.count_offset = True, self.counter
        elif hasattr(key, "char") and key.char == "n":
            self.start, self.count_offset = False, self.counter
            self.motion_id = (self.motion_id + 1) % self.cfg.num_motions
        print(f"TeleopTask motion_id: {self.motion_id}")


    def resolve_self_obs(self, raw_obs) -> dict:
        obs_dict = super().resolve_self_obs(raw_obs)
        heading = get_heading_from_quat(raw_obs["root_rot"])
        heading = torch.tensor([heading], dtype=torch.float32, device=self.device) * self.cfg.self_obs_scale["heading"]
        self_obs = torch.cat([heading, obs_dict["self_obs"]], dim=-1)
        return {"self_obs": self_obs}

    def resolve_task_obs(self, raw_obs) -> dict:
        cache_index = int((self.counter - self.count_offset) * float(self.start))
        cache_index = min(cache_index, self.motion_lib_cache_len[self.motion_id] - 1)

        teleop_obs = self.motion_lib_cache[cache_index]["teleop_obs"][self.motion_id]
        points = self.motion_lib_cache[cache_index]["motion_state"]["body_pos"][self.motion_id].detach().cpu().numpy()

        task_obs = teleop_obs[0].to(dtype=torch.float32, device=self.device)
        task_next_obs = teleop_obs[1:].to(dtype=torch.float32, device=self.device)

        # visualization
        self.set_visualization({"points": points[0]})

        return {"task_obs": task_obs, "task_next_obs": task_next_obs, "mask": self.mask}

    def reset(self):
        super().reset()
        self.count_offset = 0
        print("TeleopTask reset, motion_id:", self.motion_id)

    def load_motion(self):
        from easydict import EasyDict
        from ...motion.utils.motion_lib_base import FixHeightMode
        from ...motion.utils.motion_lib_real import MotionLibReal
        from ...motion.smpl_sim.poselib.skeleton.skeleton3d import SkeletonTree
        
        import os
        self.cfg.num_motions = min(self.cfg.num_motions, len(os.listdir(self.cfg.motion_file.format(EI_ROOT_DIR=EI_ROOT_DIR))))
        
        motion_lib_cfg = EasyDict({
            "humanoid_type": self.cfg.humanoid_type,
            "robot": {"assetFileName": self.cfg.skeleton_file.format(EI_ROOT_DIR=EI_ROOT_DIR), "extend_config": []},
            "motion_file": self.cfg.motion_file.format(EI_ROOT_DIR=EI_ROOT_DIR),
            "fix_height": FixHeightMode.full_fix,
            "min_length": 50,
            "max_length": -1,
            "im_eval": True,
            "randomize_heading": False,
            "step_dt": self.DT,
            "device": self.device,
            "multi_thread": False})
        
        motion_lib = MotionLibReal(motion_lib_cfg)          
        sk_tree = SkeletonTree.from_mjcf(self.cfg.skeleton_file.format(EI_ROOT_DIR=EI_ROOT_DIR))
        skeleton_trees = [sk_tree] * self.cfg.num_motions
        
        humanoid_shapes = torch.zeros(self.cfg.num_motions, 1, dtype=torch.float, device="cpu", requires_grad=False)
        humanoid_limb_and_weights = torch.zeros(self.cfg.num_motions, 1, dtype=torch.float, device="cpu", requires_grad=False)

        motion_lib.load_motions(max_cached_motions=self.cfg.num_motions,
                                skeleton_trees=skeleton_trees,
                                gender_betas=humanoid_shapes,
                                limb_weights=humanoid_limb_and_weights,
                                random_sample=True,
                                max_len=-1,
                                target_heading = np.array([0., 0., 0., 1.]))
        
        
        # assert self.num_motions == 1
        self.motion_lib_cache = []
        self.motion_lib_cache_len = [(int(motion_lib._motion_lengths[i].item()/self.DT) + 1) for i in range(self.cfg.num_motions)]
        
        motion_ids = torch.arange(self.cfg.num_motions).to(self.device)
        next_step_dt = torch.arange(1).to(self.device).repeat(self.cfg.num_motions).view(-1, 1) + self.DT

        for t in range(max(self.motion_lib_cache_len)):
            B, T, J = self.cfg.num_motions, self.cfg.num_samples, 30

            time_internals = torch.arange(T).to(self.device).repeat(B).view(-1, T) / self.cfg.sample_timestep_inv
            T, time_internals = 1 + T, torch.cat([next_step_dt, time_internals], dim=1)
            motion_times_steps = (torch.zeros(B, device=self.device)[:, None] + float(t) * self.DT + time_internals).flatten()
            # motion_state = self._get_motion_state((B, T, J), motion_ids.repeat_interleave(T), motion_times_steps, offset=None)

            ############################################################################################################
            motion_state = motion_lib.get_motion_state(motion_ids.repeat_interleave(T), motion_times_steps, offset=None)
        
            joint_indexing = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28]
            body_indexing = [0, 1, 7, 13, 2, 8, 14, 3, 9, 15, 4, 10, 16, 23, 5, 11, 17, 24, 6, 12, 18, 25, 19, 26, 20, 27, 21, 28, 22, 29]
            motion_state["joint_pos"] = motion_state["joint_pos"][:, joint_indexing].reshape(B, T, J-1)
            motion_state["joint_vel"] = motion_state["joint_vel"][:, joint_indexing].reshape(B, T, J-1)
            motion_state["body_pos"] = motion_state["body_pos"][:, body_indexing].reshape(B, T, J, 3)
            motion_state["body_rot"] = motion_state["body_rot"][:, body_indexing][..., [3, 0, 1, 2]].reshape(B, T, J, 4)
            motion_state["body_lin_vel"] = motion_state["body_lin_vel"][:, body_indexing].reshape(B, T, J, 3)
            motion_state["body_ang_vel"] = motion_state["body_ang_vel"][:, body_indexing].reshape(B, T, J, 3)
            ############################################################################################################

            for k in motion_state.keys(): motion_state[k] = motion_state[k][:, 1:, ...]  # remove the first frame

            damping = torch.arange(1, self.cfg.num_samples, dtype=torch.float, device=self.device)[None, :, None, None]
            teleop_obs = compute_teleop_observation(motion_state["body_pos"][:, 0:, :, :], damping, 1./self.cfg.sample_timestep_inv)
            self.motion_lib_cache.append({"teleop_obs": teleop_obs, "motion_state": motion_state})
        
        # import os, json
        # save_motion_lib_cache_path = os.path.join(EI_ROOT_DIR, "sample_data/teleop_motion_lib_cache.json")
        # save_motion_lib_cache = [{
        #     "teleop_obs": cache["teleop_obs"].detach().cpu().numpy().tolist(),
        #     "motion_state": {k: v.detach().cpu().numpy().tolist() for k, v in cache["motion_state"].items()}}
        #         for cache in self.motion_lib_cache]
        # with open(save_motion_lib_cache_path, "w") as f:
        #     json.dump({"motion_lib_cache_len": self.motion_lib_cache_len, "motion_lib_cache": save_motion_lib_cache}, f, indent=4)
        # print("TeleopTask motion lib cache saved to:", save_motion_lib_cache_path)


@torch.jit.script
def compute_teleop_observation(motion_body_pos, damping, dt):
    # type: (torch.Tensor, torch.Tensor, float) -> torch.Tensor

    B, T, J, D = motion_body_pos.shape

    # average of left hip roll and right hip roll
    # desired_root_pos = (motion_body_pos[:, :, 4, :].clone() + motion_body_pos[:, :, 5, :].clone())/2
    # motion_body_pos[:, :, 0, :] = desired_root_pos

    local_motion_body_pos = motion_body_pos - motion_body_pos[:, :, [0], :]
    # local_motion_body_pos[:, 1:] = (local_motion_body_pos[:, 1:] - local_motion_body_pos[:, :1]) / dt / 5.
    # local_motion_body_pos[:, :, 0, 2] = (motion_body_pos[:, :, 0, 2] - motion_body_pos[:, [0], 0, 2]) / dt / 5.
    # local_motion_body_pos[:, 0, 0, 2] = local_motion_body_pos[:, 1, 0, 2]
    # local_motion_body_pos[:, :, :, 2] = (motion_body_pos[:, :, :, 2] - motion_body_pos[:, [0], :, 2]) / dt / 5.
    # local_motion_body_pos[:, 0, :, 2] = local_motion_body_pos[:, 1, :, 2]

    local_motion_body_pos[:, 1:, :, :] = (motion_body_pos[:, 1:, :, :] - motion_body_pos[:, :-1, :, :]) / dt / 5.
    local_motion_body_pos[:, 0, 0, :] = local_motion_body_pos[:, 1, 0, :]

    return local_motion_body_pos.reshape(B, T, -1)

