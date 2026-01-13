# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys
import os; sys.path.append(os.getcwd())
from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")

# teleop args
parser.add_argument("--motion_file", type=str, default=None, help="Path to the motion file.")

# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from erl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)

import elab.envs

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # set the environment keyboard controls
    if hasattr(args_cli, "headless") and hasattr(env_cfg, "keyboard") and hasattr(env_cfg.keyboard, "enable"):
        env_cfg.keyboard.enable = not bool(args_cli.headless)

    # teleop
    # note: teleop.num_motions is required to be set to scene.num_envs
    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "teleop"):
        env_cfg.commands.teleop.test = False
        env_cfg.commands.teleop.num_motions = env_cfg.scene.num_envs
        env_cfg.commands.teleop.motion_lib.motion_file += args_cli.motion_file

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # # export policy to onnx/jit
    # export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    # export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    # export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
    _export_type = []
    # _export_type = ["jit", "onnx"]
    from elab.utils.export import export_policy, process_obs_if_use_jit_or_onnx
    if _export_type is not None and len(_export_type) > 0:
        export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
        if "jit" in _export_type:
            _jit_policy = export_policy(policy_nn, export_type="jit", path=export_model_dir, filename="actor.pt")
            # policy = {"jit": torch.jit.load(os.path.join(export_model_dir, "actor.pt")).to(env.unwrapped.device)}
        if "onnx" in _export_type:
            _onnx_policy = export_policy(policy_nn, export_type="onnx", path=export_model_dir, filename="actor.onnx")
            # import onnxruntime
            # policy = {"onnx": _onnx_policy.to(env.unwrapped.device)}
            # session = onnxruntime.InferenceSession(os.path.join(export_model_dir, "actor.onnx"), providers=["CPUExecutionProvider"])


    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            if type(policy) is not dict:
                actions = policy(obs)
            elif "jit" in policy.keys():
                obs = process_obs_if_use_jit_or_onnx(obs, policy["jit"])
                actions = policy["jit"](obs)[:, :29]
            elif "onnx" in policy.keys():
                obs = process_obs_if_use_jit_or_onnx(obs, policy["onnx"])
                obs_dict = {"obs": obs.cpu().numpy()}
                output = session.run(["output"], obs_dict)[0]
                actions = torch.from_numpy(output)[:, :29].to(env.unwrapped.device)
            
        obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)
        
        # Visualizer
        if not 'visualizer' in locals():
            visualizer = Visualizer()
        visualizer.plot(env)

    # close the simulator
    env.close()

import numpy as np
import matplotlib.pyplot as plt
plt.ion()
class Visualizer:
    class Buffer():
        def __init__(self, size):
            self.size = size
            self.buffer = []
        def append(self, x):
            self.buffer.append(x)
            if len(self.buffer) > self.size:
                self.buffer.pop(0)
        @property
        def data(self):
            return np.array(self.buffer)

    def __init__(self):
        self.steps = 0
        self.fig0, self.axs0 = plt.subplots(2, 2, figsize=(20,10))
        self.fig1, self.axs1 = plt.subplots(2, 2, figsize=(20,10))
        self.fig2, self.axs2 = plt.subplots(2, 2, figsize=(20,10))

        size = 2 * 50
        self.ref_body_ang_vel = Visualizer.Buffer(size)
        self.ref_body_lin_vel = Visualizer.Buffer(size)
        self.ref_body_pos = Visualizer.Buffer(size)
        self.ref_body_rot = Visualizer.Buffer(size)
        self.ref_joint_pos = Visualizer.Buffer(size)
        self.ref_joint_vel = Visualizer.Buffer(size)

        self.body_ang_vel = Visualizer.Buffer(size)
        self.body_lin_vel = Visualizer.Buffer(size)
        self.body_pos = Visualizer.Buffer(size)
        self.body_rot = Visualizer.Buffer(size)
        self.joint_pos = Visualizer.Buffer(size)
        self.joint_vel = Visualizer.Buffer(size)

        self.actions = Visualizer.Buffer(size)

    def plot(self, env):
        self.steps += 1

        _b_ = 0
        motion = env.unwrapped.command_manager.get_command("teleop")["motion_state"]
        ref_body_ang_vel = motion["body_ang_vel"][_b_, 0, :, :].clone()
        ref_body_lin_vel = motion["body_lin_vel"][_b_, 0, :, :].clone()
        ref_body_pos = motion["body_pos"][_b_, 0, :, :].clone()
        ref_body_rot = motion["body_rot"][_b_, 0, :, :].clone()
        ref_joint_pos = motion["joint_pos"][_b_, 0, :].clone()
        ref_joint_vel = motion["joint_vel"][_b_, 0, :].clone()

        body_ang_vel = env.unwrapped.robot.data.body_ang_vel_w[_b_, :, :].clone()
        body_lin_vel = env.unwrapped.robot.data.body_lin_vel_w[_b_, :, :].clone()
        body_pos = env.unwrapped.robot.data.body_pos_w[_b_, :, :].clone()
        body_rot = env.unwrapped.robot.data.body_quat_w[_b_, :, :].clone()
        joint_pos = env.unwrapped.robot.data.joint_pos[_b_, :].clone()
        joint_vel = env.unwrapped.robot.data.joint_vel[_b_, :].clone()

        actions = env.unwrapped.actions[_b_, :].clone()

        self.ref_body_ang_vel.append(ref_body_ang_vel.detach().cpu().numpy().flatten())
        self.ref_body_lin_vel.append(ref_body_lin_vel.detach().cpu().numpy().flatten())
        self.ref_body_pos.append(ref_body_pos.detach().cpu().numpy().flatten())
        self.ref_body_rot.append(ref_body_rot.detach().cpu().numpy().flatten())
        self.ref_joint_pos.append(ref_joint_pos.detach().cpu().numpy().flatten())
        self.ref_joint_vel.append(ref_joint_vel.detach().cpu().numpy().flatten())

        self.body_ang_vel.append(body_ang_vel.detach().cpu().numpy().flatten())
        self.body_lin_vel.append(body_lin_vel.detach().cpu().numpy().flatten())
        self.body_pos.append(body_pos.detach().cpu().numpy().flatten())
        self.body_rot.append(body_rot.detach().cpu().numpy().flatten())
        self.joint_pos.append(joint_pos.detach().cpu().numpy().flatten())
        self.joint_vel.append(joint_vel.detach().cpu().numpy().flatten())

        self.actions.append(actions.detach().cpu().numpy().flatten())

        if self.steps % 50 == 0:
            axs = self.axs0 # joint_pos, joint_vel
            axs[0,0].clear(); axs[0,0].plot(self.ref_joint_pos.data); axs[0,0].set_ylim([-3, 3]); axs[0,0].set_title('Joint Position [Motion]')
            axs[1,0].clear(); axs[1,0].plot(self.joint_pos.data); axs[1,0].set_ylim([-3, 3]); axs[1,0].set_title('Joint Position [Robot]')
            axs[0,1].clear(); axs[0,1].plot(self.ref_joint_vel.data); axs[0,1].set_ylim([-3, 3]); axs[0,1].set_title('Joint Velocity [Motion]')
            axs[1,1].clear(); axs[1,1].plot(self.joint_vel.data); axs[1,1].set_ylim([-3, 3]); axs[1,1].set_title('Joint Velocity [Robot]')

            axs = self.axs1 # body_rot, body_ang_vel
            axs[0,0].clear(); axs[0,0].plot(self.ref_body_rot.data); axs[0,0].set_ylim([-1, 1]); axs[0,0].set_title('Body Rotation [Motion]')
            axs[1,0].clear(); axs[1,0].plot(self.body_rot.data); axs[1,0].set_ylim([-1, 1]); axs[1,0].set_title('Body Rotation [Robot]')
            axs[0,1].clear(); axs[0,1].plot(self.ref_body_ang_vel.data); axs[0,1].set_ylim([-3, 3]); axs[0,1].set_title('Body Angular Velocity [Motion]')
            axs[1,1].clear(); axs[1,1].plot(self.body_ang_vel.data); axs[1,1].set_ylim([-3, 3]); axs[1,1].set_title('Body Angular Velocity [Robot]')

            axs = self.axs2 # body_pos, body_lin_vel
            axs[0,0].clear(); axs[0,0].plot(self.ref_body_pos.data); axs[0,0].set_ylim([-3, 3]); axs[0,0].set_title('Body Position [Motion]')
            axs[1,0].clear(); axs[1,0].plot(self.body_pos.data); axs[1,0].set_ylim([-3, 3]); axs[1,0].set_title('Body Position [Robot]')
            axs[0,1].clear(); axs[0,1].plot(self.ref_body_lin_vel.data); axs[0,1].set_ylim([-3, 3]); axs[0,1].set_title('Body Linear Velocity [Motion]')
            axs[1,1].clear(); axs[1,1].plot(self.body_lin_vel.data); axs[1,1].set_ylim([-3, 3]); axs[1,1].set_title('Body Linear Velocity [Robot]')
            
            plt.draw()
            plt.pause(0.1)

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
