# elab/envs/base/base_env_cfg_o1.py

from __future__ import annotations

import math
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, ISAAC_NUCLEUS_DIR

from isaaclab.utils.noise import NoiseModelCfg, UniformNoiseCfg
from isaaclab.sensors import ContactSensorCfg

from isaaclab.managers import TerminationTermCfg as DoneTerm

# Import your custom MDP modules
import elab.envs.base.mdp.rewards as rew_mdp
import elab.envs.base.mdp.terminations as term_mdp
import elab.envs.base.mdp.events as event_mdp 

from elab.envs.base.base_cfg import *
from elab.assets.westlake import WESTLAKE_O1_CFG as ROBOT_CFG

import isaaclab.envs.mdp as isaac_mdp

@configclass
class EventCfg:

    reset_base = EventTerm(
        func=event_mdp.reset_root_state_adaptive, 
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "base_height": 0.83, 
            "pose_range": {
                "x": (-0.5, 0.5), 
                "y": (-0.5, 0.5), 
                "z": (-0.05, 0.05), 
                "yaw": (-3.14, 3.14)
            },
            "velocity_range": {
                "x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5),
            },
        },
    )

    reset_joints_pos = EventTerm(
        func=isaac_mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    
    push_robot = EventTerm(
        func=isaac_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "z": (-1.0, 1.0)}},
    )

    # 1. 先执行 Scale 随机化
    randomize_scale = EventTerm(
        func=event_mdp.randomize_robot_scale,
        mode="reset",
        params={
             "asset_cfg": SceneEntityCfg("robot"),
             "scale_bucket": (0.55, 2.05)
        }
    )

    # 2. 再执行 关节排列组合 (Permutation)
    # [关键修改] 使用 randomize_dof_permutation，且不需要概率参数
    randomize_dof = EventTerm(
        func=event_mdp.randomize_dof_permutation,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            # 不需要 dropout_prob 等参数了，因为是全排列
            "safe_ratio": 0.25, # 25% 的环境永远保持健康
        },
    )
@configclass
class RewardCfg:
    # --- Alive & Basic ---
    R0alive = RewTerm(func=rew_mdp.R0alive, weight=3.0)
    R0termination = RewTerm(func=rew_mdp.R0termination, weight=-1.0)
    
    # [关键回调] 动作平滑度：回到 -0.05
    # 之前 -0.25 太高了，甚至原版 -0.1 都嫌高。
    R0action_rate = RewTerm(func=rew_mdp.R0action_rate, weight=-0.1)
    
    # 其他惩罚保持标准或极低
    R0collision = RewTerm(
        func=rew_mdp.R0collision, 
        weight=-1.0, 
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="(?!.*ankle.*).*"), "threshold": 1.0}
    )
    
    R0feet_max_force = RewTerm(
        func=rew_mdp.R0feet_max_force, 
        weight=-0.1, 
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "max_force": 800.0}
    )
    
    R0feet_ori = RewTerm(
        func=rew_mdp.R0feet_ori, 
        weight=-1.0, 
        params={"asset_cfg": SceneEntityCfg("robot", body_names=[".*ankle_roll.*"])}
    )
    
    R0feet_slippage = RewTerm(
        func=rew_mdp.R0feet_slippage, 
        weight=-0.2, 
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"), "sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*")}
    )
    
    R0joint_acc = RewTerm(func=rew_mdp.R0joint_acc, weight=-2.5e-7)

    R0joint_pos_limits = RewTerm(func=rew_mdp.R0joint_pos_limits, weight=-5.0)
    R0joint_vel = RewTerm(func=rew_mdp.R0joint_vel, weight=-1e-3)
    R0joint_vel_limits = RewTerm(func=rew_mdp.R0joint_vel_limits, weight=-5.0, params={"soft_ratio": 0.85})
    
    # [回调] 力矩：改回很小的值，给它力量去跑
    R0torque = RewTerm(func=rew_mdp.R0torque, weight=-1e-5)

    R0torque_limits = RewTerm(func=rew_mdp.R0torque_limits, weight=-0.1)
    R0power = RewTerm(func=rew_mdp.R0power, weight=-2e-4)

    # --- Tracking & Task (R1) - 核心修改：大幅加薪 ---
    R1base_ang_vel = RewTerm(func=rew_mdp.R1base_ang_vel, weight=-0.05)
    R1base_lin_vel = RewTerm(func=rew_mdp.R1base_lin_vel, weight=-2.0)
    
    R1base_height = RewTerm(
        func=rew_mdp.R1base_height, 
        weight=-5.0, 
        params={"target_height": 0.66}
    )
    
    R1base_ori = RewTerm(func=rew_mdp.R1base_ori, weight=-1.0) # 降低姿态惩罚
    
    R1feet_air_time = RewTerm(
        func=rew_mdp.R1feet_air_time, 
        weight=5.0, # 回归正常值
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names=".*ankle_roll.*"), "threshold": 0.1}
    )
    

    R1feet_distance = RewTerm(
        func=rew_mdp.R1feet_distance, 
        weight=4.0, 
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*"), "threshold": 0.15}
    )
    
    R1feet_swing_height_clearance = RewTerm(
        func=rew_mdp.R1feet_swing_height_clearance, 
        weight=1.0, 
        params={"std": 0.05, "tanh_mult": 2.0, "target_height": 0.1, "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll.*")}
    )
    
    R1hip_pos = RewTerm(
        func=rew_mdp.R1hip_pos, 
        weight=-1.0, # 降低约束
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*hip_roll.*|.*hip_yaw.*")}
    )
    
    R1stand_still = RewTerm(func=rew_mdp.R1stand_still, weight=-0.25)
    
    # 这两个保留，辅助跟踪
    R1tracking_ang_vel = RewTerm(
        func=rew_mdp.R1tracking_ang_vel, 
        weight=2.0, 
        params={"std": 0.5}
    )
    
    # 上面已经定义了 R1base_lin_vel 为主跟踪，这里可以保留作为辅助，或者去掉避免重复
    # 如果你的代码逻辑里 R1base_lin_vel 是惩罚，而 R1tracking_lin_vel 是奖励，请保留这个并保持高权重
    R1tracking_lin_vel = RewTerm(
        func=rew_mdp.R1tracking_lin_vel, 
        weight=1.0, # 确保这个是高权重
        params={"std": 0.5}
    )
    
    R1ujoint_pos = RewTerm(
        func=rew_mdp.R1ujoint_pos, 
        weight=-0.1, 
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*shoulder.*", ".*elbow.*", ".*wrist.*"])}
    )
    
    R1uwaist_pos = RewTerm(
        func=rew_mdp.R1ujoint_pos, 
        weight=-1.0, 
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*waist.*"])}
    )

@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=term_mdp.time_out, time_out=True)
    base_contact = DoneTerm(
        func=term_mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_sensor", body_names="pelvis"), "threshold": 1.0},
    )
    bad_orientation = DoneTerm(
        func=term_mdp.T1bad_roll_pitch,
        params={"roll_limit": math.radians(60), "pitch_limit": math.radians(75)},
    )

@configclass
class CommandsCfg:
    cmd = isaac_mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.2,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=isaac_mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.57, 1.57), heading=(-math.pi, math.pi)
        ),
    )

@configclass
class ActorCriticObservationCfg(ObservationCfg):
    @configclass
    class SelfObsCfg(ObsGroupCfg):
        length = 8
        
        # --- Standard Observations ---
        projected_gravity_b = ObsTermCfg(size=3, scale=1.0, noise=0.05 * 2)
        root_ang_vel_b = ObsTermCfg(size=3, scale=0.25, noise=0.2 * 2)
        joint_pos = ObsTermCfg(size=32, scale=1.0, noise=0.01 * 2)
        joint_vel = ObsTermCfg(size=32, scale=0.05, noise=1.5 + 0.5)
        actions = ObsTermCfg(size=32, scale=1.0, noise=0.0)
        
        # --- [Identity & Damage] ---
        # 关节激活 Mask (让 Actor 知道哪些关节坏了)
        active_dof_obs = ObsTermCfg(size=32, scale=1.0, noise=0.0)
        # 机器人缩放比例 (让 Actor 知道自己多大)
        robot_scale = ObsTermCfg(size=3, scale=1.0, noise=0.0)

        # --- [Geometry] ---
        # 关键部位（4个手脚）在躯干坐标系下的位置 (4 limbs * 3 = 12维)
        feet_hand_pos_b = ObsTermCfg(size=12, scale=1.0, noise=0.01)
        # 动态关节限位 (32 joints * 2 limits = 64维)
        joint_limits = ObsTermCfg(size=64, scale=1.0, noise=0.0)

        # --- [Timing & Interaction] ---
        # 自适应相位 (sin, cos) (2维)
        adaptive_phase = ObsTermCfg(size=2, scale=1.0, noise=0.0)
        # 足端接触状态 (2维)
        feet_contact = ObsTermCfg(size=2, scale=1.0, noise=0.1)

    @configclass
    class TaskObsCfg(ObsGroupCfg):
        length = 1
        cmd = ObsTermCfg(size=3, scale=[2.0, 2.0, 0.25], noise=0.0)

    @configclass
    class PrivilegedSelfObsCfg(ObsGroupCfg):
        length = 4
        # 33 bodies * 3 (xyz) = 99
        local_body_pos = ObsTermCfg(size=99, scale=1.0, noise=0.0)
        body_lin_vel_w = ObsTermCfg(size=99, scale=2.0, noise=0.0)
        body_ang_vel_w = ObsTermCfg(size=99, scale=0.25, noise=0.0)
        body_contact_force = ObsTermCfg(size=99, scale=0.001, noise=0.0)

    @configclass
    class PrivilegedInfoCfg(ObsGroupCfg):
        length = 1
        kpkd = ObsTermCfg(size=2*32, scale=1.0, noise=0.0)
        body_material = ObsTermCfg(size=3*40, scale=1.0, noise=0.0) 
        body_mass = ObsTermCfg(size=33, scale=1.0, noise=0.0)
        body_com = ObsTermCfg(size=3*33, scale=1.0, noise=0.0)
        active_dof = ObsTermCfg(size=32, scale=1.0, noise=0.0)
    
    self_obs = SelfObsCfg()
    task_obs = TaskObsCfg()
    privileged_self_obs = PrivilegedSelfObsCfg()
    privileged_info = PrivilegedInfoCfg()

    actor = ["self_obs", "task_obs"]
    critic = ["self_obs", "task_obs", "privileged_self_obs", "privileged_info"]

@configclass
class SceneCfg(InteractiveSceneCfg):
    # Terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )
    
    # Robot
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    
    # Sensors
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", 
        history_length=3, 
        update_period=0.005, 
        track_air_time=True
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )

@configclass
class BaseEnvCfg(DirectRLEnvCfg):
    decimation = 4
    sim: SimulationCfg = SimulationCfg(
        dt=1./200,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )

    scene: SceneCfg = SceneCfg(
        num_envs=2048, 
        env_spacing=4.0,
        replicate_physics=False,
    )

    seed = -1
    episode_length_s = 20.0
    action_space = 32
    actor_critic_obs = ActorCriticObservationCfg()
    observation_space = 0 
    state_space = 0       

    action_noise_model: NoiseModelCfg = NoiseModelCfg(
        noise_cfg=UniformNoiseCfg(operation="add", n_min=-0.02, n_max=0.02)
    )

    events = EventCfg()
    reward: RewardCfg = RewardCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    segment_rewards = ["^R0.*", "^R1.*"]
    
    control: ControlCfg = ControlCfg(
        control_type="position",
        clip_actions=10.0,
        action_scale=0.25,
        action_delay=ActionDelayCfg(enable=True, params={"max_delay": 3, "min_delay": 0})
    )
    
    keyboard: KeyboardCallbacksCfg = KeyboardCallbacksCfg()
    keyboard.callbacks.append("T")

@configclass
class ActorCriticNetworkCfg(NetworkCfg):
    @configclass
    class ActorNet:
        hidden_dim = 256 
        num_heads = 4
        num_blocks = 2
    @configclass
    class CriticNet:
        hidden_dim = 256
        num_heads = 4
        num_blocks = 2
    
    obs = ActorCriticObservationCfg()
    net = {"actor": ActorNet(), "critic": CriticNet()}

@configclass
class BaseEnvRLCfg(BaseRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 200
    experiment_name = "base.o1.generalist"
    
    empirical_normalization = False 
    
    obs_groups = {"policy": ActorCriticNetworkCfg().obs.actor, "critic": ActorCriticNetworkCfg().obs.critic}
    policy = BaseRlPpoActorCriticCfg(
        class_name="ActorCriticC1", 
        init_noise_std=1.0,
        actor_critic_cfg=ActorCriticNetworkCfg(),
    )
    algorithm = BaseRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )