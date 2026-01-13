import sys
import os
sys.path.append(os.getcwd())
from collections import OrderedDict

from eman import EI_ROOT_DIR

import time
import numpy as np
import torch

from loop_rate_limiters import RateLimiter

from base.config import Config
from base.base_controller import BaseController, KeyMap
from base.rotation_helper import get_gravity_orientation, quat_rotate_inverse_on_gravity


class G1Controller(BaseController):
    def __init__(self, net, sim2: str, registers: OrderedDict, config: Config, hands: str, device: str) -> None:
        if device not in ["cpu", "cuda"]: device = {"mujoco": "cpu", "real": "cuda"}[sim2]
        super().__init__(registers=registers, DT=config.DT, device=device)

        self.config = config

        self.sim2 = sim2
        hu_fps = int(1. / self.config.DT)
        # if self.sim2 == "mujoco":
        #     from sim2.g1_sim2mujoco_env import G1Sim2MujocoEnv
        #     self.hu_env = G1Sim2MujocoEnv(config=config, hands=hands)
        # elif self.sim2 == "real":
        #     from sim2.g1_sim2real_env import G1Sim2RealEnv
        #     self.hu_env = G1Sim2RealEnv(net=net, config=config, hands=hands)
        # else: raise ValueError(f"Invalid mode: {self.sim2}")
        
        from sim2.g1_env import G1Env
        self.hu_env = G1Env(sim2=self.sim2, config=config, hands=hands)

        self.counter = 0
        self.last_action = np.zeros(config.num_actions, dtype=np.float32)

        self.remote_controller = self.hu_env.remote_controller
        self.rate_limiter = RateLimiter(frequency=hu_fps, warn=True, name="main loop")
        return

    def zero_torque_state(self):
        self.hu_env.zero_torque_state()
    
    def move_to_default_pos(self):
        print("Moving to default pos.")
        self.hu_env.move_to_default_pos()

    def default_pos_state(self):
        self.hu_env.default_pos_state()

    def run(self):
        self.counter += 1

        raw_obs = self.hu_env.get_raw_obs()
        raw_obs["last_action"] = self.last_action
        self.add_joint_data(self.last_action[self.tasks[self.register].actor2env], raw_obs)

        action_dict = self.get_action(raw_obs)
        raw_action = action_dict.pop("raw_action")

        visualization = self.get_visualization(raw_obs, raw_action)

        self.last_action = raw_action

        self.hu_env.step(action_dict)
        self.hu_env.visualize(visualization)

        self.rate_limiter.sleep()
        return


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=str, help="network interface")
    parser.add_argument("--config", type=str, help="config file name in the configs folder", default="o1.yaml")
    args = parser.parse_args()

    # Load config
    config_path = f"{EI_ROOT_DIR}/eman/{args.config}"
    config = Config(config_path)

    ####################################################################################################################
    # Configuration
    # sim2: mujoco, real
    # registers: cmd, teleop
    # hands: box, dex3
    # device: auto, cpu, cuda
    ####################################################################################################################
    
    registers = OrderedDict(CmdTask="1", TeleopTask="2", MocapTask="3")
    registers = OrderedDict(TeleopTask="2")
    registers = OrderedDict(MocapTask="3")
    registers = OrderedDict(CmdTask="1")
    controller = G1Controller(args.net, sim2="mujoco", registers=registers, config=config, hands="box", device="cpu")
    # Enter the zero torque state, press the start key to continue executing
    controller.zero_torque_state()

    # Move to the default position
    controller.move_to_default_pos()

    # Enter the default position state, press the A key to continue executing
    controller.default_pos_state()

    running_step = 0
    while True:
        try:
            running_step += 1
            controller.run()
            if running_step % 500 == 0: print(f"Step: {running_step}")
            # Press the select key to exit
            if (controller.remote_controller is not None) and controller.remote_controller.button[KeyMap.select] == 1:
                break
        except KeyboardInterrupt:
            break
    # Enter the damping state
    create_damping_cmd(controller.low_cmd)
    controller.send_cmd(controller.low_cmd)
    print("Exit")


