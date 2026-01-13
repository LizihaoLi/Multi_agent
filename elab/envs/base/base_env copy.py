# elab/envs/base/base_env.py

from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.managers import RewardManager, EventManager, CommandManager, TerminationManager
# from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.utils.buffers import CircularBuffer, DelayBuffer

from isaaclab.envs.common import VecEnvStepReturn


from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from elab.envs.base.base_env_cfg import BaseEnvCfg


class BaseEnv(DirectRLEnv):
    cfg: BaseEnvCfg

    def __init__(self, cfg: BaseEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        
        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        self.reward_manager = RewardManager(self.cfg.reward, self)

        # Allow multiple groups of rewards with different reward terms. Useful for multi-head critic.
        import isaaclab.utils.string as string_utils
        self.segment_rewards_idxes = []
        for names in self.cfg.segment_rewards:
            idx, _ = string_utils.resolve_matching_names(names, self.reward_manager._term_names)
            self.segment_rewards_idxes.append(idx if type(idx) == list else [idx])
        self.extras["segment_rewards"] = torch.zeros((self.num_envs, max(1, len(self.segment_rewards_idxes))), dtype=torch.float, device=self.device)

        self._init_buffers()
        self._set_key_board()
        self.num_critic_heads = len(self.cfg.segment_rewards)
        
        # [新增] 初始化关节掩码 (1.0 = 激活, 0.0 = 切除)
        # 默认为全1 (32个自由度全开), shape: (num_envs, num_actions)
        self.active_dof_mask = torch.ones((self.num_envs, self.cfg.action_space), dtype=torch.float, device=self.device)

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
        self._update_privileged_info(keys=["kpkd", "body_material", "body_mass", "body_com", "action_delay"], env_ids=self.robot._ALL_INDICES)

    def _update_privileged_info(self, keys: list[str], env_ids: torch.Tensor | None = None):
        if "kpkd" in keys:
            actuator = self.robot.actuators["joints"] # TODO: check the actuators
            kpkd = torch.stack((actuator.stiffness, actuator.damping), dim=2).clone()
            assert (actuator._joint_names == self.robot.data.joint_names), f"actuator: {actuator._joint_names}. robot: {self.robot.data.joint_names}. do not match"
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
            # self.robot.data.body_com_pos_b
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

    def _pre_physics_step(self, actions: torch.Tensor):
        # actions = actions.clone()
        # actions_ = actions[self.num_envs//2:].clone()
        # actions_ = actions_[..., [1,0,2, 4,3,5, 7,6,8, 10,9,12,11, 14,13,16,15, 18,17,20,19, 22,21, 24,23, 26,25, 28,27]]
        # actions_[..., [2, 3,4, 5, 6,7, 15,16, 17,18, 19,20, 23,24, 27,28]] *= -1.
        # actions = torch.cat((actions[:self.num_envs//2], actions_), dim=0)
        # actions = actions.clone()
        # actions[:, [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]] *= 0
        self.actions = torch.clip(actions, -self.cfg.control.clip_actions, self.cfg.control.clip_actions)

        # [新增] 动作屏蔽：强制被切除关节的动作为 0
        self.actions = self.actions * self.active_dof_mask
        
        self.processed_actions = self.action_buffer.compute(self.actions.clone())

    def _apply_action(self):
        actions = self.processed_actions * self.cfg.control.action_scale
        if self.cfg.control.control_type == "position":
            target_position = actions + self.robot.data.default_joint_pos
            self.robot.set_joint_position_target(target_position)
        else: raise NotImplementedError(f"Control type {self.cfg.control.control_type} not implemented")

    def _get_observations(self) -> dict:

        self.command_manager.compute(dt=self.step_dt)
        cmd = self.command_manager.get_command("cmd")

        # [新增] 观测屏蔽：将被切除关节的位置和速度观测置为 0
        masked_joint_pos = (self.robot.data.joint_pos - self.robot.data.default_joint_pos) * self.active_dof_mask
        masked_joint_vel = self.robot.data.joint_vel * self.active_dof_mask

        obs_map = {
            # self_obs
            "heading": self.robot.data.heading_w.reshape(self.num_envs, -1),
            "projected_gravity_b": self.robot.data.projected_gravity_b,
            "root_ang_vel_b": self.robot.data.root_ang_vel_b,
            # [修改] 使用屏蔽后的数据
            "joint_pos": masked_joint_pos,
            "joint_vel": masked_joint_vel,
            "actions": self.actions, # 已经在 _pre_physics_step 中屏蔽过了
            # privileged_self_obs
            "local_body_pos": (x:=self.robot.data.body_pos_w, r:=x[:, :1, :].clone(), r[:, :, 2].fill_(1.0), (x - r).reshape(self.num_envs, -1))[-1],
            "body_lin_vel_w": self.robot.data.body_lin_vel_w.reshape(self.num_envs, -1),
            "body_ang_vel_w": self.robot.data.body_ang_vel_w.reshape(self.num_envs, -1),
            "body_contact_force": self.contact_sensor.data.net_forces_w_history.max(dim=1)[0].reshape(self.num_envs, -1),
            # privileged_info
            "kpkd": self._privileged_info["kpkd"],
            "body_material": self._privileged_info["body_material"],
            "body_mass": self._privileged_info["body_mass"],
            "body_com": self._privileged_info["body_com"],
            "action_delay": self._privileged_info["action_delay"],
            # [新增] 将关节掩码放入观测字典，供 Privileged Info 使用
            "active_dof": self.active_dof_mask,
        }
        
        # obs_map['joint_pos'][:, [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]] *=  0
        # obs_map['joint_vel'][:, [2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28]] *=  0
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
        super()._reset_idx(env_ids) # observation and action noise domian randomization has done here
        
        # [修改] 刷新 privileged_info，包括 kpkd 和 body_mass，因为它们可能被 randomize_dof 修改了
        self._update_privileged_info(keys=["kpkd", "body_mass", "action_delay"], env_ids=env_ids)

        self.actions[env_ids] = 0.
        self.self_obs_buf.reset(env_ids)
        self.task_obs_buf.reset(env_ids)
        self.privileged_self_obs_buf.reset(env_ids)
        # self.privileged_task_obs_buf.reset(env_ids)
        self.action_buffer.reset(env_ids)
        self.contact_sensor.reset(env_ids)
        reward_extras = self.reward_manager.reset(env_ids)
        self.extras["log"] = dict()
        reward_extras["Episode_Termination/time_out"] = self.reset_time_outs
        self.extras["log"].update(reward_extras)