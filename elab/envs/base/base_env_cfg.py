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
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, ISAAC_NUCLEUS_DIR

from elab.envs.base.utils.noise import VectorUniformNoiseModelCfg
from isaaclab.utils.noise import NoiseModelCfg, UniformNoiseCfg

from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.managers import TerminationTermCfg as DoneTerm

from elab.envs.base.base_cfg import *
from elab.terrain.terrain_generator_cfg import *

import elab.envs.base.mdp as mdp
from elab.assets.westlake import WESTLAKE_O1_CFG as ROBOT_CFG

@configclass
class EventCfg:
    pass # TODO

@configclass
class RewardCfg:
    pass # TODO

@configclass
class TerminationsCfg:
    pass # TODO

@configclass
class CommandsCfg:
    pass # TODO

@configclass
class ActorCriticObservationCfg(ObservationCfg):
    pass # TODO

@configclass
class SceneCfg(InteractiveSceneCfg):
    # ground terrain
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
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    contact_sensor: ContactSensorCfg = ContactSensorCfg(prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True)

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
        num_envs=32,
        env_spacing=4.0,
        replicate_physics=True,
    )

    seed = -1
    
    episode_length_s = 20.0

    action_space = 29

    actor_critic_obs = ActorCriticObservationCfg()

    observation_space = 0 # does not work
    state_space = 0

    action_noise_model: NoiseModelCfg = NoiseModelCfg(
        noise_cfg=UniformNoiseCfg(
            operation="add",
            n_min=-0.02,
            n_max=0.02,
        )
    )

    # observation_noise_model: VectorUniformNoiseModelCfg = VectorUniformNoiseModelCfg(
    #     noise_vec=actor_obs.noise_vec,
    # )

    events = EventCfg()
    reward: RewardCfg = RewardCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    
    control: ControlCfg = ControlCfg(
        control_type = "position", # torque, position
        clip_actions = 10.0,
        action_scale = 0.25,
        action_delay = ActionDelayCfg(
            enable=True,
            params={"max_delay": 3, "min_delay": 0}
        )
    )

    segment_rewards = None # TODO

    keyboard: KeyboardCallbacksCfg = KeyboardCallbacksCfg()

    use_terrain = False

    def __post_init__(self):
        if self.use_terrain:
            self.scene.terrain.terrain_type="generator"
            self.scene.terrain.terrain_generator=GRAVEL_TERRAINS_CFG


from .base_cfg import BaseRlPpoActorCriticCfg

@configclass
class ActorCriticNetworkCfg(NetworkCfg):
    pass # TODO

@configclass
class BaseEnvRLCfg(BaseRlOnPolicyRunnerCfg):
    pass  # TODO
