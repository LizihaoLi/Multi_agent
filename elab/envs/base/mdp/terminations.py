from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from isaaclab.utils.math import wrap_to_pi, euler_xyz_from_quat

if TYPE_CHECKING:
    from elab.envs.base.base_env import BaseEnv

def time_out(env: BaseEnv) -> torch.Tensor:
    """
    当当前回合步数超过最大限制时返回 True。
    """
    return env.episode_length_buf >= env.max_episode_length

def illegal_contact(env: BaseEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """
    当指定身体部位接触力超过阈值时返回 True（例如骨盆触地）。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    
    # 计算接触力模长
    # shape: (num_envs, history_length, num_bodies, 3)
    forces_norm = torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1)
    
    # 取历史最大值，判断是否超过阈值
    is_contact = torch.max(forces_norm, dim=1)[0] > threshold
    
    # 如果检测的是多个body(如骨盆)，取所有body的最大值
    if is_contact.dim() > 1:
        is_contact = torch.any(is_contact, dim=-1)
        
    return is_contact

def T1bad_roll_pitch(
    env: BaseEnv, roll_limit: float, pitch_limit: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """
    当机器人的横滚角或俯仰角过大时（摔倒）返回 True。
    """
    asset: Articulation = env.scene[asset_cfg.name]

    roll, pitch, _ = euler_xyz_from_quat(asset.data.root_quat_w)
    roll, pitch = wrap_to_pi(roll), wrap_to_pi(pitch)
    return torch.logical_or(torch.abs(roll) > roll_limit, torch.abs(pitch) > pitch_limit)