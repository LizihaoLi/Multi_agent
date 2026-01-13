# elab/envs/base/base_env.py

from __future__ import annotations

import torch
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.managers import RewardManager, EventManager, CommandManager, TerminationManager
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer
import isaaclab.utils.math as math_utils

from isaaclab.envs.common import VecEnvStepReturn


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from elab.envs.base.base_env_cfg import BaseEnvCfg


class BaseEnv(DirectRLEnv):
    cfg: BaseEnvCfg

    def __init__(self, cfg: BaseEnvCfg, render_mode: str | None = None, **kwargs):
        # [修改] 先初始化为 None，推迟到第一次 _get_observations 时再查找
        self.feet_indices = None
        self.hand_indices = None
        self.extremities_indices = None
        
        super().__init__(cfg, render_mode, **kwargs)
        
        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.reward_manager = RewardManager(self.cfg.reward, self)

        import isaaclab.utils.string as string_utils
        self.segment_rewards_idxes = []
        for names in self.cfg.segment_rewards:
            idx, _ = string_utils.resolve_matching_names(names, self.reward_manager._term_names)
            self.segment_rewards_idxes.append(idx if type(idx) == list else [idx])
        self.extras["segment_rewards"] = torch.zeros((self.num_envs, max(1, len(self.segment_rewards_idxes))), dtype=torch.float, device=self.device)

        self._init_buffers()
        self._set_key_board()
        self.num_critic_heads = len(self.cfg.segment_rewards)
        
        self.active_dof_mask = torch.ones((self.num_envs, self.cfg.action_space), dtype=torch.float, device=self.device)
        self.robot_scale = torch.ones((self.num_envs, 3), dtype=torch.float, device=self.device)

        self.phase = torch.zeros(self.num_envs, dtype=torch.float, device=self.device)
        self.base_frequency = 1.25 

    def _init_buffers(self):
        self.actor_critic_obs_cfg = self.cfg.actor_critic_obs
        
        groups = [k for k in self.actor_critic_obs_cfg.groups.keys()]
        self.actor_critic_obs_scale = {
            k: torch.tensor(getattr(self.actor_critic_obs_cfg, k).scale, dtype=torch.float32, device=self.device) for k in groups
        }

        from elab.envs.base.utils.noise import VectorUniformNoiseModelCfg
        noise_models = {k: VectorUniformNoiseModelCfg(noise_vec=getattr(self.actor_critic_obs_cfg, k).noise) for k in groups}
        self.actor_critic_obs_noise = {
            k: noise_models[k].class_type(noise_models[k], num_envs=self.num_envs, device=self.device) for k in groups
        }

        self.self_obs_buf = CircularBuffer(max_len=self.actor_critic_obs_cfg.self_obs.length, batch_size=self.num_envs, device=self.device)
        self.task_obs_buf = CircularBuffer(max_len=self.actor_critic_obs_cfg.task_obs.length, batch_size=self.num_envs, device=self.device)
        self.privileged_self_obs_buf = CircularBuffer(max_len=self.actor_critic_obs_cfg.privileged_self_obs.length, batch_size=self.num_envs, device=self.device)

        self.action_buffer = DelayBuffer(history_length=self.cfg.control.action_delay.params["max_delay"], batch_size=self.num_envs, device=self.device)
        
        self._privileged_info = {}
        # 注意：这里调用 _update_privileged_info 时 robot 必须已准备好，super().__init__ 会触发 reset，所以这里是安全的
        # 但如果是 _setup_scene 调用它就会报错。super().__init__ 会先调用 _setup_scene 再 reset。
        # 这里的 _update_privileged_info 其实是在 __init__ 的最后调用的（super().__init__ 内部），所以没问题。
        self._update_privileged_info(keys=["kpkd", "body_material", "body_mass", "body_com", "action_delay"], env_ids=self.robot._ALL_INDICES)

    def _update_privileged_info(self, keys: list[str], env_ids: torch.Tensor | None = None):
        if "kpkd" in keys:
            actuator = self.robot.actuators["joints"] 
            kpkd = torch.stack((actuator.stiffness, actuator.damping), dim=2).clone()
            kpkd /= torch.stack((self.robot.data.default_joint_stiffness, self.robot.data.default_joint_damping), dim=2)
            self._privileged_info["kpkd"] = kpkd.permute(0, 2, 1).reshape(self.num_envs, -1)
        if "body_material" in keys:
            body_material = self.robot.root_physx_view.get_material_properties().clone().to(self.device)
            self._privileged_info["body_material"] = body_material.permute(0, 2, 1).reshape(self.num_envs, -1)
        if "body_mass" in keys:
            body_mass = self.robot.root_physx_view.get_masses().clone().to(self.device)
            body_mass /= self.robot.data.default_mass.to(self.device)
            self._privileged_info["body_mass"] = body_mass.reshape(self.num_envs, -1)
        if "body_com" in keys:
            body_com = self.robot.root_physx_view.get_coms()[:, :, :3].clone().to(self.device)
            self._privileged_info["body_com"] = body_com.permute(0, 2, 1).reshape(self.num_envs, -1)
        
        if "action_delay" in keys and self.cfg.control.action_delay.enable:
            time_lags = torch.randint(low=self.cfg.control.action_delay.params["min_delay"], high=self.cfg.control.action_delay.params["max_delay"] + 1, size=(len(env_ids),), dtype=torch.int, device=self.device,)
            self.action_buffer.set_time_lag(time_lags, env_ids)
            self._privileged_info["action_delay"] = self.action_buffer.time_lags.reshape(self.num_envs, -1) / 10.
    
    def _set_key_board(self):
        if not self.cfg.keyboard.enable: return False

        from isaaclab.devices import Se2Keyboard
        self.keyboard = Se2Keyboard(self.cfg.keyboard.cfg)
        assert isinstance(self.cfg.keyboard.callbacks, list), f"Keyboard callbacks should be a list, got {type(self.cfg.keyboard.callbacks)}"
        for callback in self.cfg.keyboard.callbacks:
            if callback.upper() == "R": self.keyboard.add_callback(callback.upper(), self._set_key_board_call_R)
        return True
    
    def _set_key_board_call_R(self):
        print("Reset triggered by keyboard: R")
        self.reset()

    def _setup_scene(self):
        self.robot = self.scene.articulations["robot"]
        self.contact_sensor: ContactSensor = self.scene.sensors["contact_sensor"]
        self.terrain = self.scene.terrain

        # [修改] 移除了这里的 find_bodies 调用
        # 原因：_setup_scene 调用时，PhysX View 还没准备好，会导致 AttributeError
        # 我们将这个逻辑移动到 _get_observations 中进行“懒加载”

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.clip(actions, -self.cfg.control.clip_actions, self.cfg.control.clip_actions)
        self.actions = self.actions * self.active_dof_mask
        
        scale_z = self.robot_scale[:, 2]
        scaled_freq = self.base_frequency / torch.sqrt(scale_z + 1e-6)
        
        self.phase += 2 * torch.pi * scaled_freq * self.step_dt
        self.phase = self.phase % (2 * torch.pi)

        self.processed_actions = self.action_buffer.compute(self.actions.clone())

    def _apply_action(self):
        actions = self.processed_actions * self.cfg.control.action_scale
        if self.cfg.control.control_type == "position":
            target_position = actions + self.robot.data.default_joint_pos
            self.robot.set_joint_position_target(target_position)
        else: raise NotImplementedError(f"Control type {self.cfg.control.control_type} not implemented")

    def _get_observations(self) -> dict:
        # [修改] 懒加载：确保只在第一次调用时查找索引
        if self.feet_indices is None:
            # 此时场景已经 Reset，PhysX View 一定是存在的
            try:
                self.feet_indices, _ = self.robot.find_bodies(".*ankle_roll_link")
                self.hand_indices, _ = self.robot.find_bodies(".*hand_link")
                self.extremities_indices = self.feet_indices + self.hand_indices
            except Exception as e:
                # 容错处理，防止找不到报错导致崩溃
                print(f"[ERROR] Failed to find bodies: {e}")
                self.feet_indices = []
                self.hand_indices = []
                self.extremities_indices = []

        self.command_manager.compute(dt=self.step_dt)
        cmd = self.command_manager.get_command("cmd")

        masked_joint_pos = (self.robot.data.joint_pos - self.robot.data.default_joint_pos) * self.active_dof_mask
        masked_joint_vel = self.robot.data.joint_vel * self.active_dof_mask

        body_pos_w = self.robot.data.body_pos_w
        # 确保索引有效
        if len(self.extremities_indices) > 0:
            extremities_pos_w = body_pos_w[:, self.extremities_indices, :]
            root_pos_w = self.robot.data.root_pos_w
            root_quat_w = self.robot.data.root_quat_w
            
            rel_pos_w = extremities_pos_w - root_pos_w.unsqueeze(1)
            
            num_limbs = len(self.extremities_indices)
            flat_rel_pos_w = rel_pos_w.reshape(-1, 3)
            flat_root_quat_w = root_quat_w.unsqueeze(1).repeat(1, num_limbs, 1).reshape(-1, 4)
            flat_extremities_pos_b = math_utils.quat_apply_inverse(flat_root_quat_w, flat_rel_pos_w)
            extremities_pos_b = flat_extremities_pos_b.reshape(self.num_envs, -1)
        else:
            # 如果没找到，给个默认零值防止报错
            extremities_pos_b = torch.zeros((self.num_envs, 12), device=self.device)

        current_limits = self.robot.data.joint_limits.reshape(self.num_envs, -1)
        phase_obs = torch.cat([torch.sin(self.phase).unsqueeze(1), torch.cos(self.phase).unsqueeze(1)], dim=-1)

        if self.feet_indices:
            feet_forces = self.contact_sensor.data.net_forces_w_history[:, 0, self.feet_indices, :]
            feet_contact = (torch.norm(feet_forces, dim=-1) > 5.0).float()
        else:
            feet_contact = torch.zeros((self.num_envs, 2), device=self.device)

        obs_map = {
            "heading": self.robot.data.heading_w.reshape(self.num_envs, -1),
            "projected_gravity_b": self.robot.data.projected_gravity_b,
            "root_ang_vel_b": self.robot.data.root_ang_vel_b,
            "joint_pos": masked_joint_pos,
            "joint_vel": masked_joint_vel,
            "actions": self.actions, 
            "active_dof_obs": self.active_dof_mask,
            "robot_scale": self.robot_scale,
            "feet_hand_pos_b": extremities_pos_b,
            "joint_limits": current_limits,
            "adaptive_phase": phase_obs,
            "feet_contact": feet_contact,

            "local_body_pos": (x:=self.robot.data.body_pos_w, r:=x[:, :1, :].clone(), r[:, :, 2].fill_(1.0), (x - r).reshape(self.num_envs, -1))[-1],
            "body_lin_vel_w": self.robot.data.body_lin_vel_w.reshape(self.num_envs, -1),
            "body_ang_vel_w": self.robot.data.body_ang_vel_w.reshape(self.num_envs, -1),
            "body_contact_force": self.contact_sensor.data.net_forces_w_history.max(dim=1)[0].reshape(self.num_envs, -1),
            
            "kpkd": self._privileged_info["kpkd"],
            "body_material": self._privileged_info["body_material"],
            "body_mass": self._privileged_info["body_mass"],
            "body_com": self._privileged_info["body_com"],
            "action_delay": self._privileged_info["action_delay"],
            "active_dof": self.active_dof_mask,
        }
        
        self_obs = torch.cat([obs_map[k] for k in self.actor_critic_obs_cfg.self_obs.terms.keys()], dim=-1)
        self_obs = self.actor_critic_obs_noise["self_obs"](self_obs)
        self_obs = self_obs * self.actor_critic_obs_scale["self_obs"]
        self.self_obs_buf.append(self_obs)

        task_obs = cmd
        self.task_obs_buf.append(task_obs)

        privileged_self_obs = torch.cat([obs_map[k] for k in self.actor_critic_obs_cfg.privileged_self_obs.terms.keys()], dim=-1)
        privileged_self_obs = privileged_self_obs * self.actor_critic_obs_scale["privileged_self_obs"]
        self.privileged_self_obs_buf.append(privileged_self_obs)


        privileged_info = torch.cat([obs_map[k] for k in self.actor_critic_obs_cfg.privileged_info.terms.keys()], dim=-1)
        privileged_info = privileged_info * self.actor_critic_obs_scale["privileged_info"]

        observations = {
            "self_obs": self.self_obs_buf.buffer.reshape(self.num_envs, -1),
            "task_obs": self.task_obs_buf.buffer.reshape(self.num_envs, -1),
            "privileged_self_obs": self.privileged_self_obs_buf.buffer.reshape(self.num_envs, -1),
            "privileged_info": privileged_info.clone()
        }

        # # ================== DEBUG START ==================
        # # 使用 hasattr 确保只在第一次运行时打印，避免刷屏
        # if not hasattr(self, "_debug_print_done"):
        #     print("\n" + "="*30 + " OBSERVATION CHECK " + "="*30)
            
        #     # 1. 检查 Scale (应该是 0.55 ~ 2.05 之间的随机数)
        #     print(f"[Check] Robot Scale (Env 0): {self.robot_scale[0].cpu().numpy()}")
        #     print(f"[Check] Robot Scale (Env 1): {self.robot_scale[1].cpu().numpy()}")
            
        #     # 2. 检查 Dropout Mask (应该大部分是1，偶尔有0)
        #     # 打印第一个环境的前10个关节
        #     print(f"[Check] Active DoF Mask (Env 0, First 10): {self.active_dof_mask[0, :10].cpu().numpy()}")
        #     # 统计一下有多少环境发生了 Dropout
        #     broken_envs = (self.active_dof_mask.sum(dim=1) < 32).sum().item()
        #     print(f"[Check] Dropout Stats: {broken_envs}/{self.num_envs} envs have broken joints.")

        #     # 3. 检查相位 Phase (应该是 0 ~ 6.28 之间的随机数)
        #     print(f"[Check] Adaptive Phase (First 5 envs): {self.phase[:5].cpu().numpy()}")
            
        #     # 4. 检查几何信息 (不应该是全0)
        #     print(f"[Check] Feet/Hand Pos (Env 0): \n{extremities_pos_b[0].cpu().numpy()}")
            
        #     # 5. 检查关节限位 (Dropout的关节限位应该是0)
        #     print(f"[Check] Joint Limits (Env 0, First joint): {current_limits[0, :2].cpu().numpy()}")

        #     print("="*80 + "\n")
        #     self._debug_print_done = True
        # # ================== DEBUG END ==================

        return observations


    def _get_rewards(self) -> torch.Tensor:
        rewards = self.reward_manager.compute(self.step_dt)
        if self.extras["segment_rewards"].shape[-1] > 1:
            for i, idxes in enumerate(self.segment_rewards_idxes):
                self.extras["segment_rewards"][:, i] = torch.sum(self.reward_manager._step_reward[:, idxes], dim=-1) * self.step_dt
        else:
            self.extras["segment_rewards"][:] = torch.sum(self.reward_manager._step_reward, dim=-1, keepdim=True) * self.step_dt
            assert (rewards - self.extras["segment_rewards"].sum(-1)).abs().max() < 1e-4
        return rewards

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.termination_manager.compute()
        return self.termination_manager.terminated, self.termination_manager.time_outs

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        
        self.command_manager.reset(env_ids)
        
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids) 
        
        self.phase[env_ids] = torch.rand_like(self.phase[env_ids]) * 2 * torch.pi
        self._update_privileged_info(keys=["kpkd", "body_mass", "action_delay"], env_ids=env_ids)

        self.actions[env_ids] = 0.
        self.self_obs_buf.reset(env_ids)
        self.task_obs_buf.reset(env_ids)
        self.privileged_self_obs_buf.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.contact_sensor.reset(env_ids)
        reward_extras = self.reward_manager.reset(env_ids)
        self.extras["log"] = dict()
        reward_extras["Episode_Termination/time_out"] = self.reset_time_outs
        self.extras["log"].update(reward_extras)