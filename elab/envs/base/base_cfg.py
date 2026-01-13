from __future__ import annotations

from dataclasses import MISSING
from typing import Literal
import math
from isaaclab.utils import configclass
from collections import OrderedDict


###########################################################################
# Env configurations
###########################################################################

@configclass
class EventCfg:
    pass

@configclass
class ActionDelayCfg:
    enable: bool = False
    params: dict = {"max_delay": 3, "min_delay": 0}

@configclass
class ControlCfg:
    control_type: str = MISSING
    clip_actions: float = MISSING
    action_scale: float = MISSING
    action_delay: ActionDelayCfg = MISSING

@configclass
class ObsTermCfg:
    size: int = MISSING
    scale: float | list[float] = 1.0
    noise: float = 0
    def __post_init__(self):
        if isinstance(self.scale, list):
            assert self.size == len(self.scale), f"term.size {self.size} != len(term.scale) {len(self.scale)}"

@configclass
class ObsGroupCfg:
    length: int = 1
    num_obs: int = MISSING
    # is_mask: bool = False
    def __post_init__(self):
        self.terms = OrderedDict((k, getattr(self, k)) for k in self.__class__.__annotations__.keys() if isinstance(getattr(self, k), ObsTermCfg))
        self.num_feature = sum(getattr(self, k).size for k in self.terms)
        self.num_obs = self.num_feature * self.length
        self.scale = self._compute_scale()
        self.noise = self._compute_noise()

    def _compute_scale(self):
        scale = []
        for term_name in self.terms:
            term = getattr(self, term_name)
            if isinstance(term.scale, list):
                scale += term.scale
            else:
                scale += [term.scale] * term.size
        return scale #* self.length

    def _compute_noise(self):
        noise = []
        for term_name in self.terms:
            term = getattr(self, term_name)
            if isinstance(term.scale, list):
                noise += [term.noise * s for s in term.scale]
            else:
                noise += [term.noise] * term.size
        return noise #* self.length

@configclass
class ObservationCfg:
    num_obs: int = MISSING
    def __post_init__(self):
        self.groups = OrderedDict((k, getattr(self, k)) for k in self.__class__.__annotations__.keys() if isinstance(getattr(self, k), ObsGroupCfg))
        self.num_obs = sum(getattr(self, k).num_obs for k in self.groups)

from isaaclab.devices import Se2KeyboardCfg
@configclass
class KeyboardCallbacksCfg:
    enable: bool = False
    cfg: Se2KeyboardCfg = Se2KeyboardCfg()
    callbacks: list = ["R"] # "R": reset env


###########################################################################
# RL configurations
# Net: BaseRlPpoActorCriticCfg
# Algorithm: BaseRlPpoAlgorithmCfg
# Runner: BaseRlOnPolicyRunnerCfg
###########################################################################

from isaaclab_rl import rsl_rl
@configclass
class NetworkCfg:
    obs: ObservationCfg = MISSING

@configclass
class BaseRlPpoActorCriticCfg:
    class_name: str = MISSING

    actor_critic_cfg: NetworkCfg = MISSING

    init_noise_std: float = MISSING
    noise_std_type: Literal["scalar", "log"] = "scalar"

@configclass
class BaseRlPpoAlgorithmCfg(rsl_rl.RslRlPpoAlgorithmCfg):
    pass

@configclass
class BaseRlOnPolicyRunnerCfg(rsl_rl.RslRlOnPolicyRunnerCfg):
    pass

@configclass
class BaseRlSymmetryCfg(rsl_rl.RslRlSymmetryCfg):
    pass
