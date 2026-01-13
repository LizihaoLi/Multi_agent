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
import logging

# ==============================================
# 核心修复1：禁用 Triton 依赖的 Dynamo/Inductor 优化
# ==============================================
import torch._dynamo
torch._dynamo.config.disable = True  # 全局禁用 Dynamo
torch.backends.cuda.enable_flash_sdp(False)  # 禁用 FlashAttention（依赖 Triton）
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('high')  # 替代 TF32 优化，无 Triton 依赖

# ==============================================
# 核心修复2：替换 omni.log 为 Python 原生日志（兼容 Isaac Sim）
# ==============================================
logging.basicConfig(
    level=logging.WARNING,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout
)
omni_log = logging.getLogger("IsaacLab-Play")

from erl.runners import OnPolicyRunner

# 修复：DistillationRunner 导入防护
try:
    from erl.runners import DistillationRunner
except ImportError:
    DistillationRunner = OnPolicyRunner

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
    env_cfg.seed = agent_cfg.seed if args_cli.seed is None else args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # set the environment keyboard controls
    if hasattr(args_cli, "headless") and hasattr(env_cfg, "keyboard") and hasattr(env_cfg.keyboard, "enable"):
        env_cfg.keyboard.enable = not bool(args_cli.headless)

    # teleop
    # note: teleop.num_motions is required to be set to scene.num_envs
    if hasattr(env_cfg, "commands") and hasattr(env_cfg.commands, "teleop") and args_cli.motion_file is not None:
        env_cfg.commands.teleop.test = False
        env_cfg.commands.teleop.num_motions = env_cfg.scene.num_envs
        # 修复：motion_file 拼接逻辑（避免 None 报错）
        if env_cfg.commands.teleop.motion_lib.motion_file is None:
            env_cfg.commands.teleop.motion_lib.motion_file = args_cli.motion_file
        else:
            env_cfg.commands.teleop.motion_lib.motion_file += args_cli.motion_file

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    
    # 修复：检查点路径获取逻辑
    resume_path = ""
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"指定的检查点文件不存在：{resume_path}")
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)
    
    # 核心修复3：检查点路径兜底 + 日志目录初始化
    if not resume_path or not os.path.exists(resume_path):
        raise FileNotFoundError(f"检查点文件不存在：{resume_path}\n请确认训练日志目录或检查点路径是否正确")
    log_dir = os.path.dirname(resume_path)
    # 确保日志目录存在（避免视频录制/模型导出失败）
    os.makedirs(log_dir, exist_ok=True)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_folder = os.path.join(log_dir, "videos", "play")
        # 确保视频目录存在
        os.makedirs(video_folder, exist_ok=True)
        video_kwargs = {
            "video_folder": video_folder,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    # 核心修复4：Runner 初始化时指定非空 log_dir（避免路径错误）
    runner_kwargs = {
        "env": env,
        "train_cfg": agent_cfg.to_dict(),
        "log_dir": log_dir,  # 替换原 log_dir=None，避免空路径
        "device": agent_cfg.device if agent_cfg.device else env_cfg.sim.device
    }
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(**runner_kwargs)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(**runner_kwargs)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    
    # 加载模型（禁用 optimizer 加载，减少依赖）
    runner.load(resume_path, load_optimizer=False)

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
    normalizer = None
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer

    # export policy to onnx/jit
    _export_type = ["jit", "onnx"]
    if _export_type and len(_export_type) > 0:
        export_model_dir = os.path.join(log_dir, "exported")
        os.makedirs(export_model_dir, exist_ok=True)  # 确保导出目录存在
        from elab.utils.export import export_policy, process_obs_if_use_jit_or_onnx
        
        _jit_policy = None
        _onnx_policy = None
        session = None
        
        if "jit" in _export_type:
            _jit_policy = export_policy(policy_nn, export_type="jit", path=export_model_dir, filename="actor.pt")
        if "onnx" in _export_type:
            _onnx_policy = export_policy(policy_nn, export_type="onnx", path=export_model_dir, filename="actor.onnx")
            # 延迟导入 onnxruntime（避免不必要的依赖）
            try:
                import onnxruntime
                session = onnxruntime.InferenceSession(
                    os.path.join(export_model_dir, "actor.onnx"),
                    providers=["CUDAExecutionProvider" if torch.cuda.is_available() else "CPUExecutionProvider"]
                )
            except ImportError:
                omni_log.warning("onnxruntime 未安装，跳过 ONNX 推理")
                _export_type.remove("onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    try:
        while simulation_app.is_running():
            start_time = time.time()
            # run everything in inference mode
            with torch.inference_mode():
                if isinstance(policy, dict):
                    if "jit" in policy and _jit_policy is not None:
                        obs = process_obs_if_use_jit_or_onnx(obs, policy["jit"])
                        actions = policy["jit"](obs)[:, :29]
                    elif "onnx" in policy and _onnx_policy is not None and session is not None:
                        obs = process_obs_if_use_jit_or_onnx(obs, policy["onnx"])
                        obs_np = obs.cpu().numpy() if isinstance(obs, torch.Tensor) else obs
                        output = session.run(["output"], {"obs": obs_np})[0]
                        actions = torch.from_numpy(output)[:, :29].to(env.unwrapped.device)
                    else:
                        actions = policy(obs)
                else:
                    # 核心修复5：确保 obs 设备与 policy 一致
                    obs = obs.to(runner.device)
                    actions = policy(obs)
            
            # 确保动作设备与环境一致
            actions = actions.to(env.unwrapped.device)
            obs, _, _, _ = env.step(actions)
            
            if args_cli.video:
                timestep += 1
                # Exit the play loop after recording one video
                if timestep >= args_cli.video_length:
                    print("[INFO] 视频录制完成，退出播放")
                    break

            # time delay for real-time evaluation
            sleep_time = dt - (time.time() - start_time)
            if args_cli.real_time and sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        print("[INFO] 手动终止播放")
    except Exception as e:
        omni_log.error(f"播放过程中出错：{e}")
        raise
    finally:
        # close the simulator
        env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()