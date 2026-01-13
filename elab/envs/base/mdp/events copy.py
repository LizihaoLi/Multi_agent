# elab/envs/base/mdp/events.py

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation

from pxr import Gf, UsdGeom, Usd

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


def randomize_dof_dropout(
    env: BaseEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    dropout_prob: float = 0.5,
    keep_waist_prob: float = 0.5,
    keep_head_prob: float = 0.5,
    keep_wrist_prob: float = 0.0,
):
    """
    随机关节"切除" (Dropout) - 优化版 (Hard Limits):
    1. 物理锁定：将关节的 Position Limits (上下限) 均设为 0，利用物理引擎硬约束锁定，避免高刚度震荡。
    2. 质量消除：将被驱动的 Link 质量设为 0.001kg (模拟拆除)。
    3. 逻辑屏蔽：更新 env.active_dof_mask。
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)

    asset: Articulation = env.scene[asset_cfg.name]
    
    # --- 1. 获取关节和Link索引 ---
    EXCEPTIONS_MAP = {
        "neck_yaw_joint": "neck_link",
        "waist_pitch_joint": "torso_link",
        "left_wrist_yaw_joint": "left_hand_link",
        "right_wrist_yaw_joint": "right_hand_link"
    }

    def get_indices(substrings):
        j_ids = []
        b_ids = []
        for j_id, j_name in enumerate(asset.joint_names):
            if any(sub in j_name for sub in substrings):
                j_ids.append(j_id)
                
                if j_name in EXCEPTIONS_MAP:
                    l_name = EXCEPTIONS_MAP[j_name]
                else:
                    l_name = j_name.replace("_joint", "_link")
                
                # 特殊逻辑：腰部 Pitch 驱动躯干，只锁定不消质量
                if "waist_pitch" in j_name: 
                    pass 
                else:
                    if l_name in asset.body_names:
                        found_bodies = asset.find_bodies(l_name)
                        if len(found_bodies[0]) > 0:
                            b_ids.append(found_bodies[0][0])
        return j_ids, b_ids

    waist_j, waist_b = get_indices(["waist"]) 
    head_j, head_b = get_indices(["neck", "head"])
    wrist_j, wrist_b = get_indices(["wrist_pitch", "wrist_yaw"])

    # --- 2. 准备数据 ---
    # 获取默认物理属性 (GPU)
    # [优化] Stiffness/Damping 保持默认即可，因为我们主要靠 Limit 来锁
    default_stiffness = asset.data.default_joint_stiffness[env_ids].clone()
    default_damping = asset.data.default_joint_damping[env_ids].clone()
    
    # [新增] 获取默认关节限位 (num_envs, num_dofs, 2)
    default_limits = asset.data.default_joint_limits[env_ids].clone()

    # 准备质量数据 (GPU -> CPU)
    default_mass_cpu = asset.data.default_mass.cpu()[0]
    all_masses_cpu = asset.root_physx_view.get_masses().clone().cpu()
    
    # 定义消除后的微小质量
    MIN_MASS = 0.001 

    current_masks = env.active_dof_mask[env_ids].clone()
    env_ids_cpu = env_ids.cpu().tolist()

    # --- 3. 随机逻辑 ---
    for i, env_idx in enumerate(env_ids_cpu):
        # 3.1 重置 Mask
        current_masks[i, :] = 1.0
        # 3.2 重置 Limits (恢复到 URDF 默认值)
        # 注意：这里假设 default_joint_limits 存储的是原始 URDF 值
        # 如果需要完全准确的恢复，建议从 asset.data.default_joint_limits 读取原始值覆盖回去
        # 这一步已经在上面 clone() 时完成了初始化，所以默认就是恢复状态。
        
        # 3.3 重置 Mass
        all_masses_cpu[env_idx] = default_mass_cpu.clone()

        # 3.4 决定是否应用 Dropout
        if torch.rand(1).item() < dropout_prob:
            
            # --- Waist ---
            if torch.rand(1).item() > keep_waist_prob:
                current_masks[i, waist_j] = 0.0
                # [优化] 硬限位锁定：将上下限都设为 0 (或其他固定角度)
                default_limits[i, waist_j, 0] = 0.0 # Lower
                default_limits[i, waist_j, 1] = 0.0 # Upper
                # 质量消除
                if len(waist_b) > 0: all_masses_cpu[env_idx, waist_b] = MIN_MASS

            # --- Head ---
            if torch.rand(1).item() > keep_head_prob:
                current_masks[i, head_j] = 0.0
                default_limits[i, head_j, 0] = 0.0
                default_limits[i, head_j, 1] = 0.0
                if len(head_b) > 0: all_masses_cpu[env_idx, head_b] = MIN_MASS

            # --- Wrist ---
            if torch.rand(1).item() > keep_wrist_prob:
                current_masks[i, wrist_j] = 0.0
                default_limits[i, wrist_j, 0] = 0.0
                default_limits[i, wrist_j, 1] = 0.0
                if len(wrist_b) > 0: all_masses_cpu[env_idx, wrist_b] = MIN_MASS

    # --- 4. 应用到物理引擎 ---
    # 写入刚度和阻尼 (使用默认值，不再需要极高值)
    asset.write_joint_stiffness_to_sim(default_stiffness, env_ids=env_ids)
    asset.write_joint_damping_to_sim(default_damping, env_ids=env_ids)
    
    # [新增] 写入关节限位 (实现硬锁定)
    asset.write_joint_limits_to_sim(default_limits, env_ids=env_ids)

    # 写入质量 (CPU)
    all_indices = torch.arange(env.num_envs, dtype=torch.long, device="cpu")
    asset.root_physx_view.set_masses(all_masses_cpu, all_indices)

    # --- 5. 更新环境 Mask (GPU) ---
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
    
    root_states[:, 2] = base_height * scales_tensor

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