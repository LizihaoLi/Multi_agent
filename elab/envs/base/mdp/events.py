# elab/envs/base/mdp/events.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation

from pxr import Gf, UsdGeom, Usd, UsdPhysics

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from elab.envs.base.base_env import BaseEnv

def randomize_robot_scale(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    scale_bucket: tuple[float, float],
):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    
    asset: Articulation = env.scene[asset_cfg.name]
    stage = env.scene.stage
    
    scale_min, scale_max = scale_bucket
    
    xy_scales = torch.rand(len(env_ids), 2, device=env.device) * (scale_max - scale_min) + scale_min
    z_scales = torch.rand(len(env_ids), 1, device=env.device) * (scale_max - scale_min) + scale_min
    
    scales = torch.cat([xy_scales, z_scales], dim=-1)
    
    if not hasattr(env, "robot_scale"):
        env.robot_scale = torch.ones((env.num_envs, 3), device=env.device)
    
    env.robot_scale[env_ids] = scales
    
    env_ids_list = env_ids.tolist()
    
    for i, env_idx in enumerate(env_ids_list):
        prim_path = f"/World/envs/env_{env_idx}/Robot"
        prim = stage.GetPrimAtPath(prim_path)
        
        if prim.IsValid():
            xform = UsdGeom.Xformable(prim)
            scale_op = None
            for op in xform.GetOrderedXformOps():
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    scale_op = op
                    break
            
            if scale_op is None:
                scale_op = xform.AddScaleOp()
            
            s_x = scales[i, 0].item()
            s_y = scales[i, 1].item()
            s_z = scales[i, 2].item()
            scale_op.Set(Gf.Vec3d(s_x, s_y, s_z))
        else:
            if i == 0: 
                print(f"[WARNING] Could not find prim at {prim_path}")


def randomize_dof_permutation(
    env: BaseEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    safe_ratio: float = 0.25, # [新增参数] 25% 的环境保持健康，作为"教师"锚点
):
    """
    关节排列组合 (Permutation) + 刚度自适应 + 锚点策略
    
    Total Combinations: 1024
    Logic: 
      - First 25% envs: Force HEALTHY (All Active)
      - Remaining 75% envs: Exhaustive Permutation
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    
    # 1. 定义排列组合的关节位
    OPTIONAL_JOINTS = [
        "waist_yaw",        # Bit 0
        "waist_roll",       # Bit 1
        "waist_pitch",      # Bit 2
        "neck_yaw",         # Bit 3
        "neck_roll",        # Bit 4
        "head",             # Bit 5
        "left_wrist_pitch", # Bit 6
        "left_wrist_yaw",   # Bit 7
        "right_wrist_pitch",# Bit 8
        "right_wrist_yaw"   # Bit 9
    ]
    NUM_OPTIONS = len(OPTIONAL_JOINTS) # 10
    
    # 2. 建立索引映射
    joint_map = {}
    EXCEPTIONS_MAP = {
        "neck_yaw_joint": "neck_link",
        "waist_pitch_joint": "torso_link",
        "left_wrist_yaw_joint": "left_hand_link",
        "right_wrist_yaw_joint": "right_hand_link"
    }

    for bit_idx, key in enumerate(OPTIONAL_JOINTS):
        found_j_idx = -1
        found_b_idx = -1
        
        for j_id, j_name in enumerate(asset.joint_names):
            if key in j_name:
                found_j_idx = j_id
                if j_name in EXCEPTIONS_MAP:
                    l_name = EXCEPTIONS_MAP[j_name]
                else:
                    l_name = j_name.replace("_joint", "_link")
                
                if "waist_pitch" in j_name:
                    found_b_idx = -1 
                else:
                    if l_name in asset.body_names:
                        bodies = asset.find_bodies(l_name)
                        if len(bodies[0]) > 0:
                            found_b_idx = bodies[0][0]
                break
        
        if found_j_idx != -1:
            joint_map[bit_idx] = (found_j_idx, found_b_idx)

    # --- 3. 准备物理数据 ---
    default_stiffness = asset.data.default_joint_stiffness[env_ids].clone()
    default_damping = asset.data.default_joint_damping[env_ids].clone()
    default_pos_limits = asset.data.default_joint_limits[env_ids].clone()
    
    if hasattr(asset.data, "default_joint_effort_limits"):
        default_effort_limits = asset.data.default_joint_effort_limits[env_ids].clone()
    else:
        default_effort_limits = asset.data.joint_effort_limits[env_ids].clone()

    default_mass_cpu = asset.data.default_mass.cpu()[0]
    all_masses_cpu = asset.root_physx_view.get_masses().clone().cpu()
    MIN_MASS = 0.001 

    # --- 4. 物理定律自适应缩放 ---
    scale_factors = None
    if hasattr(env, "robot_scale"):
        scale_factors = env.robot_scale[env_ids, 2:3] 
        STIFFNESS_POWER = 4.0  
        DAMPING_POWER = 3.5    
        EFFORT_POWER = 4.5     
        default_stiffness = default_stiffness * (scale_factors ** STIFFNESS_POWER)
        default_damping = default_damping * (scale_factors ** DAMPING_POWER)
        default_effort_limits = default_effort_limits * (scale_factors ** EFFORT_POWER)

    current_masks = env.active_dof_mask[env_ids].clone()
    # 默认全部激活
    current_masks[:] = 1.0 

    # --- 5. 执行排列组合 (带锚点) ---
    env_ids_cpu = env_ids.cpu().numpy()
    total_combinations = 2 ** NUM_OPTIONS # 1024
    
    # 计算安全环境的数量阈值
    num_safe_envs = int(env.num_envs * safe_ratio)

    for i, env_idx in enumerate(env_ids_cpu):
        # [关键修改] 如果环境索引小于安全阈值，强制保持健康 (Skip Logic)
        if env_idx < num_safe_envs:
            # 这是一个"优等生"环境，保持 Mask=1，不消质量
            # 只需确保质量被重置为默认即可
            all_masses_cpu[env_idx] = default_mass_cpu.clone()
            continue

        # 计算组合 ID (Offset by num_safe_envs to ensure we start from Combo 0)
        # 这样剩下的环境依然能覆盖所有组合
        combo_id = int(env_idx - num_safe_envs) % total_combinations
        
        all_masses_cpu[env_idx] = default_mass_cpu.clone()
        
        for bit in range(NUM_OPTIONS):
            if bit not in joint_map: continue
            
            joint_idx, body_idx = joint_map[bit]
            is_active = (combo_id >> bit) & 1
            
            if not is_active:
                # 锁死逻辑
                current_masks[i, joint_idx] = 0.0
                default_pos_limits[i, joint_idx, 0] = 0.0
                default_pos_limits[i, joint_idx, 1] = 0.0
                
                if body_idx != -1:
                    all_masses_cpu[env_idx, body_idx] = MIN_MASS

    # --- 6. 应用修改 ---
    asset.write_joint_stiffness_to_sim(default_stiffness, env_ids=env_ids)
    asset.write_joint_damping_to_sim(default_damping, env_ids=env_ids)
    asset.write_joint_limits_to_sim(default_pos_limits, env_ids=env_ids)
    
    if "joints" in asset.actuators:
        actuator = asset.actuators["joints"]
        if hasattr(actuator, "_effort_limit"):
             actuator._effort_limit[env_ids] = default_effort_limits

    all_indices = torch.arange(env.num_envs, dtype=torch.long, device="cpu")
    asset.root_physx_view.set_masses(all_masses_cpu, all_indices)

    env.active_dof_mask[env_ids] = current_masks

    # [验证代码] 打印前 5 个环境的关节激活情况
    # if len(env_ids) > 0:
    #     # 计算每个环境激活的关节总数
    #     active_counts = current_masks.sum(dim=1)
    #     mean_active = active_counts.float().mean().item()
    #     min_active = active_counts.min().item()
    #     max_active = active_counts.max().item()
    #     print(f"\n[DofDropout] Randomization Applied to {len(env_ids)} envs.")
    #     print(f"   >>> Stats: Mean Active: {mean_active:.2f} | Min: {min_active} | Max: {max_active}")
    #     print(f"   >>> Env 0 Mask (First 10 joints): {current_masks[0, :10].cpu().numpy()}")
    #     # 统计具体的分布
    #     unique, counts = torch.unique(active_counts, return_counts=True)
    #     dist_str = " | ".join([f"{int(k)} DOFs: {int(v)} envs" for k, v in zip(unique, counts)])
    #     print(f"   >>> Distribution: {dist_str}\n")   


def reset_root_state_adaptive(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    base_height: float = 1.05,
):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    
    root_states = asset.data.default_root_state[env_ids].clone()

    env_origins = env.scene.env_origins[env_ids]
    
    root_states[:, 0] = env_origins[:, 0]
    root_states[:, 1] = env_origins[:, 1]
    
    stage = env.scene.stage
    scales_list = []
    env_ids_list = env_ids.tolist()
    
    for env_idx in env_ids_list:
        prim_path = f"/World/envs/env_{env_idx}/Robot"
        prim = stage.GetPrimAtPath(prim_path)
        scale_z = 1.0
        if prim.IsValid():
            xform = UsdGeom.Xformable(prim)
            stack = xform.GetOrderedXformOps()
            for op in stack:
                if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                    val = op.Get()
                    if val:
                        scale_z = val[2]
                        break
        scales_list.append(scale_z)

    scales_tensor = torch.tensor(scales_list, device=env.device, dtype=torch.float32)
    
    if not hasattr(env, "robot_scale"):
        env.robot_scale = torch.ones((env.num_envs, 3), device=env.device)
    
    root_states[:, 2] = (base_height * scales_tensor) + 0.05

    if pose_range is not None:
        if "x" in pose_range:
            root_states[:, 0] += torch.rand(len(env_ids), device=env.device) * (pose_range["x"][1] - pose_range["x"][0]) + pose_range["x"][0]
        if "y" in pose_range:
            root_states[:, 1] += torch.rand(len(env_ids), device=env.device) * (pose_range["y"][1] - pose_range["y"][0]) + pose_range["y"][0]
        if "z" in pose_range:
            root_states[:, 2] += torch.rand(len(env_ids), device=env.device) * (pose_range["z"][1] - pose_range["z"][0]) + pose_range["z"][0]

    if velocity_range is not None:
        if "x" in velocity_range:
            root_states[:, 7] += torch.rand(len(env_ids), device=env.device) * (velocity_range["x"][1] - velocity_range["x"][0]) + velocity_range["x"][0]
        if "y" in velocity_range:
            root_states[:, 8] += torch.rand(len(env_ids), device=env.device) * (velocity_range["y"][1] - velocity_range["y"][0]) + velocity_range["y"][0]
        if "z" in velocity_range:
            root_states[:, 9] += torch.rand(len(env_ids), device=env.device) * (velocity_range["z"][1] - velocity_range["z"][0]) + velocity_range["z"][0]
        if "roll" in velocity_range:
            root_states[:, 10] += torch.rand(len(env_ids), device=env.device) * (velocity_range["roll"][1] - velocity_range["roll"][0]) + velocity_range["roll"][0]
        if "pitch" in velocity_range:
            root_states[:, 11] += torch.rand(len(env_ids), device=env.device) * (velocity_range["pitch"][1] - velocity_range["pitch"][0]) + velocity_range["pitch"][0]
        if "yaw" in velocity_range:
            root_states[:, 12] += torch.rand(len(env_ids), device=env.device) * (velocity_range["yaw"][1] - velocity_range["yaw"][0]) + velocity_range["yaw"][0]

    asset.write_root_state_to_sim(root_states, env_ids=env_ids)