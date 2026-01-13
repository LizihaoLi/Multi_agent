# elab/envs/base/mdp/rewards.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation


if TYPE_CHECKING:
    from elab.envs.base.base_env import BaseEnv

@torch.jit.script
def jit_torch_sum_square(tensor: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.square(tensor), dim=-1)

@torch.jit.script
def jit_torch_sum_abs(tensor: torch.Tensor) -> torch.Tensor:
    return torch.sum(torch.abs(tensor), dim=-1)

@torch.jit.script
def jit_torch_mean_square(tensor: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.square(tensor), dim=-1)

def R0action_rate(env: BaseEnv) -> torch.Tensor:
    # Penalize changes in actions
    # Masking ensures locked joints (which are 0) don't contribute, 
    # though their diff should inherently be 0 if reset correctly.
    actions = env.action_buffer._circular_buffer.buffer[:, -2:, :]
    diff = actions[:, -1, :] - actions[:, -2, :]
    return jit_torch_sum_square(diff * env.active_dof_mask)

def R0alive(env: BaseEnv) -> torch.Tensor:
    # Reward for staying alive
    return torch.ones(env.num_envs, device=env.device, dtype=torch.float)

def R0collision(env: BaseEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    is_contact = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)

def R0feet_collision(env: BaseEnv, feet_min_distance: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    foot_vertices = torch.tensor(
        [[0.12, -0.03, -0.03],
        [0.12, 0.03, -0.03],
        [0.035, -0.03, -0.03],
        [0.035, 0.03, -0.03],
        [-0.05, 0.03, -0.03],
        [-0.05, -0.03, -0.03]],
        device=env.device
    )
    left_foot_rotation = asset.data.body_quat_w[:, asset_cfg.body_ids[0], :]
    right_foot_rotation = asset.data.body_quat_w[:, asset_cfg.body_ids[1], :]
    left_foot_translation = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :]
    right_foot_translation = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :]

    num_vertices = foot_vertices.shape[0]
    expanded_vertices = foot_vertices[None, :, :].repeat(env.num_envs, 1, 1)

    left_rotated_vertices = math_utils.quat_apply(left_foot_rotation.unsqueeze(1).repeat(1, num_vertices, 1), expanded_vertices)
    left_foot_points = left_rotated_vertices + left_foot_translation.unsqueeze(1)

    right_rotated_vertices = math_utils.quat_apply(right_foot_rotation.unsqueeze(1).repeat(1, num_vertices, 1), expanded_vertices)
    right_foot_points = right_rotated_vertices + right_foot_translation.unsqueeze(1)

    distances = torch.norm(left_foot_points.unsqueeze(2) - right_foot_points.unsqueeze(1), dim=-1) 

    min_distances = distances.min(dim=-1).values.min(dim=-1).values
    feet_distance_penalty = (feet_min_distance > min_distances).float()
    return feet_distance_penalty

def R0feet_max_force(env: BaseEnv, sensor_cfg: SceneEntityCfg, max_force: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    return jit_torch_sum_square(forces / max_force)

def R0feet_ori(env: BaseEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    projected_gravity0 = math_utils.quat_apply_inverse(asset.data.body_quat_w[:, asset_cfg.body_ids[0], :], asset.data.GRAVITY_VEC_W)
    projected_gravity1 = math_utils.quat_apply_inverse(asset.data.body_quat_w[:, asset_cfg.body_ids[1], :], asset.data.GRAVITY_VEC_W)
    return jit_torch_sum_square(projected_gravity0[:, :2]) + jit_torch_sum_square(projected_gravity1[:, :2])

def R0feet_slippage(env: BaseEnv, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)

def R0feet_yjoint_vel(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    feet_ids = asset_cfg.joint_ids
    # Mask specific joints (although feet usually aren't dropped, it's safer)
    return jit_torch_sum_abs(asset.data.joint_vel[:, feet_ids] * env.active_dof_mask[:, feet_ids])

def R0feet_zang_acc(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    asset: Articulation = env.scene[asset_cfg.name]
    feet_ids = asset_cfg.body_ids
    return jit_torch_sum_abs(asset.data.body_ang_acc_w[:, feet_ids]).sum(-1)

def R0feet_zlin_acc(env: BaseEnv, asset_cfg: SceneEntityCfg):
    asset: Articulation = env.scene[asset_cfg.name]
    feet_ids = asset_cfg.body_ids
    return jit_torch_sum_abs(asset.data.body_lin_acc_w[:, feet_ids]).sum(-1)

def R0joint_acc(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    # Penalize dof accelerations
    asset: Articulation = env.scene[asset_cfg.name]
    return jit_torch_sum_square(asset.data.joint_acc[:, asset_cfg.joint_ids] * env.active_dof_mask[:, asset_cfg.joint_ids])

def R0joint_pos_limits(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # compute out of limits constraints
    out_of_limits = -(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    out_of_limits += (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    
    # Mask out penalties for dropped joints
    return torch.sum(out_of_limits * env.active_dof_mask[:, asset_cfg.joint_ids], dim=1)

def R0joint_vel(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return jit_torch_sum_square(asset.data.joint_vel[:, asset_cfg.joint_ids] * env.active_dof_mask[:, asset_cfg.joint_ids])

def R0joint_vel_limits(env: BaseEnv, soft_ratio: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # compute out of limits constraints
    out_of_limits = (
        torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids])
        - asset.data.soft_joint_vel_limits[:, asset_cfg.joint_ids] * soft_ratio
    )
    # clip to max error = 1 rad/s per joint to avoid huge penalties
    out_of_limits = out_of_limits.clip(min=0.0, max=1.0)
    return torch.sum(out_of_limits * env.active_dof_mask[:, asset_cfg.joint_ids], dim=1)

def R0power(env: BaseEnv, wcfg: SceneEntityCfg = SceneEntityCfg("robot"), w: float = 1.) -> torch.Tensor:
    asset: Articulation = env.scene[wcfg.name]
    applied_torque = asset.data.applied_torque.clone(); applied_torque[:, wcfg.joint_ids] *= w
    # Masking both torque and vel ensures dropped joints contribute 0 power
    return torch.sum(torch.abs(applied_torque * asset.data.joint_vel) * env.active_dof_mask, dim=-1)

def R0stumble(env: BaseEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history
    return torch.any(torch.norm(forces[:, :, sensor_cfg.body_ids, :2], dim=-1).min(1)[0] > 
        5 * torch.abs(forces[:, :, sensor_cfg.body_ids, -1]).max(1)[0], dim=1)

def R0termination(env: BaseEnv):
    # Terminal reward / penalty
    return env.reset_buf * ~env.reset_time_outs

def R0torque(env: BaseEnv, wcfg: SceneEntityCfg = SceneEntityCfg("robot"), w: float = 1.) -> torch.Tensor:
    asset: Articulation = env.scene[wcfg.name]
    applied_torque = asset.data.applied_torque.clone(); applied_torque[:, wcfg.joint_ids] *= w
    return jit_torch_sum_square(applied_torque * env.active_dof_mask)

def R0torque_limits(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    diff = (asset.data.applied_torque[:, asset_cfg.joint_ids] - asset.data.computed_torque[:, asset_cfg.joint_ids]).abs()
    return (diff * env.active_dof_mask[:, asset_cfg.joint_ids]).sum(dim=-1)

def R1base_ang_vel(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return jit_torch_sum_square(asset.data.root_ang_vel_b[:, :2]) * (torch.norm(env.command_manager.get_command("cmd")[:, :3], dim=1) < 0.1)

def R1base_height(env: BaseEnv, target_height: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sensor_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene[sensor_cfg.name]
        adjusted_target_height = target_height + torch.mean(sensor.data.ray_hits_w[..., 2], dim=1)
    else:
        adjusted_target_height = target_height
    return torch.square(asset.data.root_pos_w[:, 2] - adjusted_target_height)

def R1base_lin_vel(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2]) * (torch.norm(env.command_manager.get_command("cmd")[:, :3], dim=1) < 0.1)

def R1base_ori(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return jit_torch_sum_square(asset.data.projected_gravity_b[:, :2])

def R1feet_air_time(env: BaseEnv, sensor_cfg: SceneEntityCfg, threshold: float) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    reward *= (torch.norm(env.command_manager.get_command("cmd")[:, :2], dim=1) + torch.abs(env.command_manager.get_command("cmd")[:, 2])) > 0.1
    return reward

def R1feet_distance(env: BaseEnv, threshold: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    distance = torch.norm(asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.body_pos_w[:, asset_cfg.body_ids[1], :], dim=-1)
    return torch.clamp(distance - threshold, max=0.0)

def R1feet_swing_height(env: BaseEnv, height: float, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history
    contacts = torch.norm(forces[:, :, asset_cfg.body_ids, :3], dim=-1).max(1)[0] > 1.0
    return torch.sum(torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - height) * ~contacts, dim=1) + \
        torch.sum(torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - 0) * contacts, dim=1)
        
def R1feet_swing_height_clearance(env: BaseEnv, asset_cfg: SceneEntityCfg, target_height: float, std: float, tanh_mult: float) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    foot_z_target_error = torch.square(asset.data.body_pos_w[:, asset_cfg.body_ids, 2] - target_height)
    foot_velocity_tanh = torch.tanh(tanh_mult * torch.norm(asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2], dim=2))
    reward = foot_z_target_error * foot_velocity_tanh
    root_horizontal_speed = torch.norm(asset.data.root_lin_vel_w[:, :2], dim=1)
    movement_mask = (root_horizontal_speed > 0.1).float()
    return torch.exp(-torch.sum(reward, dim=1) / std) * movement_mask

def R1hip_pos(env: BaseEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # Penalize position deviation of hip joints
    return jit_torch_sum_square(asset.data.joint_pos[:, asset_cfg.joint_ids] * env.active_dof_mask[:, asset_cfg.joint_ids])

def R1stand_still(env: BaseEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    # Only penalize deviation for active joints
    error = torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(error * env.active_dof_mask[:, asset_cfg.joint_ids], dim=1) * (torch.norm(env.command_manager.get_command("cmd")[:, :3], dim=1) < 0.1)

def R1tracking_ang_vel(env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(env.command_manager.get_command("cmd")[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)

def R1tracking_lin_vel(env: BaseEnv, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    lin_vel_error = jit_torch_sum_square(env.command_manager.get_command("cmd")[:, :2] - asset.data.root_lin_vel_b[:, :2])
    return torch.exp(-lin_vel_error / std**2)

def R1ubody_ang_vel(env: BaseEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel = asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :]
    return jit_torch_sum_square(ang_vel[:, :, :2]).mean(dim=1)

def R1ubody_ori(env: BaseEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    projected_gravity = math_utils.quat_apply_inverse(asset.data.body_quat_w[:, asset_cfg.body_ids, :].reshape(-1, 4), 
        asset.data.GRAVITY_VEC_W.unsqueeze(1).repeat(1, len(asset_cfg.body_ids), 1).reshape(-1, 3)).reshape(-1, len(asset_cfg.body_ids), 3)
    return jit_torch_sum_square(projected_gravity[:, :, :2]).mean(dim=1)

def R1ujoint_pos(env: BaseEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    diff = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return jit_torch_sum_abs(diff * env.active_dof_mask[:, asset_cfg.joint_ids])