# from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict

import numpy as np
import threading
import torch
from pynput import keyboard

import os
import sys
sys.path.append(os.getcwd())

from eman import EI_ROOT_DIR
from eman.tasks.base_task import BaseTaskCfg, BaseTask
from eman.base.rotation_helper import get_heading_from_quat

########################################################################################################################
from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotations
import cyclonedds.idl.types as types

from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import Publisher, DataWriter
from cyclonedds.sub import Subscriber, DataReader
from cyclonedds.util import duration
from cyclonedds.core import Qos, Policy

DOMAIN_ID = 1
TOPIC_NAME = "MocapUE5G115Topic"

@dataclass
@annotations.final
@annotations.autoid("sequential")
class MocapUE5G115Msg(idl.IdlStruct, typename="MocapUE5G115Msg"):
    fps: types.float32
    timestamp: types.int64
    xyz: types.array[types.float32, 15*3]
    wxyz: types.array[types.float32, 15*4]
    fingers: types.array[types.float32, 15] # [1] enable; [7] left hands; [7] right hands

class MocapUE5G115MsgSubscriber:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=4),
        )
        print("types module path:", types.__file__)
        self.topic = Topic(self.participant, TOPIC_NAME, MocapUE5G115Msg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

    def subscribe(self):
        sample = self.reader.read()[-1]
        return sample
########################################################################################################################


class MocapTaskCfg(BaseTaskCfg):
    actor = "{EI_ROOT_DIR}/actor/1013/k1/actor.pt"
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

    track_keypoints_names = [
        "pelvis",
        "left_knee_link", "left_ankle_roll_link", "right_knee_link", "right_ankle_roll_link",
        "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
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

    
class MocapTask(BaseTask):
    cfg: MocapTaskCfg
    def __init__(self, DT: float, device: str):
        super().__init__(cfg=MocapTaskCfg(), DT=DT, device=device)

        # overwrite cfg from model cfg
        self.cfg.num_samples = 1 + self.actor.cfg["task_next_obs"]["shape"][0]
        self.actor: ActorWrapper2 = ActorWrapper2(self.cfg.actor, device)

        self.track_keypoints = [self.cfg.BODY_NAMES.index(body_name) for body_name in self.cfg.track_keypoints_names]
        self.mask = torch.zeros(len(self.cfg.BODY_NAMES), dtype=torch.float32, device=self.device)
        self.mask[self.track_keypoints] = 1.0

        self.mocap = MocapUE5G115MsgSubscriber()

        # used for MocapTask with hands
        self.left_wrist_ids = [19, 20, 21]
        self.right_wrist_ids = [26, 27, 28]

    def resolve_keyboard_input(self, key):
        pass

    def resolve_self_obs(self, raw_obs) -> dict:
        obs_dict = super().resolve_self_obs(raw_obs)
        heading = get_heading_from_quat(raw_obs["root_rot"])
        heading = torch.tensor([heading], dtype=torch.float32, device=self.device) * self.cfg.self_obs_scale["heading"]
        self_obs = torch.cat([heading, obs_dict["self_obs"]], dim=-1)
        
        root_rot = torch.tensor(raw_obs["root_rot"], dtype=torch.float32, device=self.device)
        
        return {"self_obs": self_obs, "root_rot": root_rot}

    def resolve_task_obs(self, raw_obs) -> dict:
        flag = torch.tensor([1. - raw_obs["KeyMap.X"]], dtype=torch.float32, device=self.device)

        msg = self.mocap.subscribe()
        xyz = np.array(msg.xyz, dtype=np.float32).reshape(15, 3)
        wxyz = np.array(msg.wxyz, dtype=np.float32).reshape(15, 4)

        keypoints = np.zeros((30, 3), dtype=np.float32)
        keypoints[[0, 4,6, 10,12, 17,19,22, 24,26,29]] = xyz[[0, 2,3, 6,7, 9,10,11, 12,13,14]]
        keypoints = torch.tensor(keypoints.reshape(-1), dtype=torch.float32, device=self.device)

        rootwrist = wxyz[[0, 11, 14]] # root, left wrist, right wrist
        rootwrist = torch.tensor(rootwrist.reshape(-1), dtype=torch.float32, device=self.device)

        if not hasattr(self, "lasttimestamp"):
            self.lasttimestamp = msg.timestamp
        print("timestamp - lasttimestamp:", msg.timestamp - self.lasttimestamp)
        self.lasttimestamp = msg.timestamp


        return {"flag": flag, "keypoints": keypoints, "rootwrist": rootwrist, "mask": self.mask}

    def reset(self):
        super().reset()

    def get_action(self, raw_obs) -> dict:
        action_dict = super().get_action(raw_obs)
        # for MocapTask with hands, we need to get the hands joint positions
        # it's ok to call this function even if hands are not used
        # action_dict = self.get_action_hands(action_dict)
        return action_dict
    
    def get_action_hands(self, action_dict) -> dict:
        msg = self.mocap.subscribe()
        xyzwxyz = np.array(msg.xyzwxyz, dtype=np.float32).reshape(15, 7)
        fingers = np.array(msg.fingers, dtype=np.float32).reshape(15)

        root_rot = xyzwxyz[0, 3:].reshape(1,4)
        left_wrist_rot = xyzwxyz[11, 3:].reshape(1,4)
        right_wrist_rot = xyzwxyz[14, 3:].reshape(1,4)
        
        # root_rotation = motion_body_rot[:, :, 0:1, :].repeat(1, 1, 2, 1)
        # wrist_rotation = motion_body_rot[:, :, [28, 29], :]
        # wrist_rotation = quat_mul(quat_inv(yaw_quat(root_rotation)), wrist_rotation)
        # wrist_rotation = euler_xyz_from_quat(wrist_rotation.reshape(-1, 4))
        # wrist_rotation = torch.stack(wrist_rotation, dim=-1).reshape(B, T, 2, 3)
        # wrist_rotation = ((wrist_rotation / torch.pi) % 2) - 1
        # wrist_rotation = wrist_rotation.reshape(B, T, -1)

        left_wrist_rpy = euler_xyz_from_quat(torch.tensor(left_wrist, device=self.device))
        right_wrist_rpy = euler_xyz_from_quat(torch.tensor(right_wrist, device=self.device))
        left_wrist_rpy = torch.stack(left_wrist_rpy, dim=-1).cpu().numpy()
        right_wrist_rpy = torch.stack(right_wrist_rpy, dim=-1).cpu().numpy()

        action = action_dict.pop("action")
        action[self.left_wrist_ids] = left_wrist_rpy.flatten()
        action[self.right_wrist_ids] = right_wrist_rpy.flatten()

        return {**action_dict, "action": action, "fingers": fingers[1:15].flatten()}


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

@torch.jit.script
def copysign(mag: float, other: torch.Tensor) -> torch.Tensor:
    """Create a new floating-point tensor with the magnitude of input and the sign of other, element-wise.

    Note:
        The implementation follows from `torch.copysign`. The function allows a scalar magnitude.

    Args:
        mag: The magnitude scalar.
        other: The tensor containing values whose signbits are applied to magnitude.

    Returns:
        The output tensor.
    """
    mag_torch = abs(mag) * torch.ones_like(other)
    return torch.copysign(mag_torch, other)

@torch.jit.script
def euler_xyz_from_quat(
    quat: torch.Tensor, wrap_to_2pi: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert rotations given as quaternions to Euler angles in radians.

    Note:
        The euler angles are assumed in XYZ extrinsic convention.

    Args:
        quat: The quaternion orientation in (w, x, y, z). Shape is (N, 4).
        wrap_to_2pi (bool): Whether to wrap output Euler angles into [0, 2π). If
            False, angles are returned in the default range (−π, π]. Defaults to
            False.

    Returns:
        A tuple containing roll-pitch-yaw. Each element is a tensor of shape (N,).

    Reference:
        https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles
    """
    q_w, q_x, q_y, q_z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    # roll (x-axis rotation)
    sin_roll = 2.0 * (q_w * q_x + q_y * q_z)
    cos_roll = 1 - 2 * (q_x * q_x + q_y * q_y)
    roll = torch.atan2(sin_roll, cos_roll)

    # pitch (y-axis rotation)
    sin_pitch = 2.0 * (q_w * q_y - q_z * q_x)
    pitch = torch.where(torch.abs(sin_pitch) >= 1, copysign(torch.pi / 2.0, sin_pitch), torch.asin(sin_pitch))

    # yaw (z-axis rotation)
    sin_yaw = 2.0 * (q_w * q_z + q_x * q_y)
    cos_yaw = 1 - 2 * (q_y * q_y + q_z * q_z)
    yaw = torch.atan2(sin_yaw, cos_yaw)

    if wrap_to_2pi:
        return roll % (2 * torch.pi), pitch % (2 * torch.pi), yaw % (2 * torch.pi)
    return roll, pitch, yaw


def stickman_plot(ax, parents, stickman, color):
    x_vals = stickman[:, 0]
    y_vals = stickman[:, 1]
    z_vals = stickman[:, 2]
    ax.scatter(x_vals, y_vals, z_vals, c=color, marker='o')

    for i in range(len(parents)):
        p = parents[i]
        if p == -1: continue
        ax.plot([stickman[i, 0], stickman[p, 0]], 
                [stickman[i, 1], stickman[p, 1]], 
                [stickman[i, 2], stickman[p, 2]], color=color, linewidth=1)

    for i in range(len(parents)):
        xyz, quat = stickman[i, 0:3], stickman[i, 3:7][[1,2,3,0]] # to (x,y,z,w)
        rot_matrix = R.from_quat(quat).as_matrix()
        
        scale = 0.1
        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,0]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,0]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,0]], 'r-', linewidth=2)
        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,1]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,1]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,1]], 'g-', linewidth=2)
        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,2]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,2]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,2]], 'b-', linewidth=2)
        
    ax.set_xlim([x_vals[0]-1, x_vals[0]+1])
    ax.set_ylim([y_vals[0]-1, y_vals[0]+1])
    ax.set_zlim([0, 2])

if __name__ == "__main__":
    mocap = MocapUE5G115MsgSubscriber()
    
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from scipy.spatial.transform import Rotation as R
    
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    while True:
        msg = mocap.subscribe()
        print("fps:", msg.fps)
        print("timestamp:", msg.timestamp)
        
        parents = [-1, 0,1,2,3, 0,5,6,7, 0,9,10, 0,12,13]
        
        xyz = np.array(msg.xyz, dtype=np.float32).reshape(15,3)
        wxyz = np.array(msg.wxyz, dtype=np.float32).reshape(15,4)
        stickman = np.concatenate([xyz, wxyz], axis=-1)

        ax.clear()
        stickman_plot(ax, parents, stickman, "black")
        
        # plt.draw()
        plt.pause(0.001)