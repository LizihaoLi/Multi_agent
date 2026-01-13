import sys
import os
sys.path.append(os.getcwd())

import time
import numpy as np
import threading

from eman import EI_ROOT_DIR

from dataclasses import dataclass

import cyclonedds.idl as idl
import cyclonedds.idl.annotations as annotations
import cyclonedds.idl.types as types

from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.pub import Publisher, DataWriter
from cyclonedds.sub import Subscriber, DataReader
from cyclonedds.util import duration
from cyclonedds.core import Qos, Policy

import torch


@dataclass
@annotations.final
@annotations.autoid("sequential")
class MocapMsg(idl.IdlStruct, typename="MocapMsg"):
    fps: types.float32
    root_rot: types.array[types.float32, 4] # Quaternion (x, y, z, w)
    box_rot: types.array[types.float32, 2 * 4]
    key_points: types.array[types.float32, 9 * 3]
    visualization: types.array[types.float32, (9 + 2) * 3]

    teleop: types.uint8 # 1 if hands are present, 0 otherwise
    teleop_obs: types.array[types.float32, (1 + 8) * 30 * 3]

    hands: types.uint8 # 1 if hands are present, 0 otherwise
    left_hand_pos: types.array[types.float32, 7 * 3]
    right_hand_pos: types.array[types.float32, 7 * 3]
    left_wrist_rot: types.array[types.float32, 4]
    right_wrist_rot: types.array[types.float32, 4]
    
    retarget: types.uint8 # 1 if retargeting is enabled, 0 otherwise
    hands_joints: types.array[types.float32, 2 * 7]
    left_wrist_joints: types.array[types.float32, 3]
    right_wrist_joints: types.array[types.float32, 3]


class MocapMsgPublisher:
    def __init__(self, fps: float, teleop: dict, hands: dict):
        self.participant = DomainParticipant(domain_id=1)
        self.qos = Qos(
            Policy.History.KeepLast(depth=50),
        )
        self.topic = Topic(self.participant, "topic/mocap", MocapMsg, qos=self.qos)
        self.publisher = Publisher(self.participant)
        self.writer = DataWriter(self.publisher, self.topic)

        self.msg = MocapMsg(
            fps, [0.] * 4, [0.] * 8, [0.] * 27, [0.] * (9 + 2) * 3, 
            int(teleop["enable"]), [0.] * (1 + 8) * 90,
            int(hands["enable"]), [0.] * 21, [0.] * 21, [0.] * 4, [0.] * 4,
            int(hands["retarget"]), [0.] * 14, [0.] * 3, [0.] * 3,
        )

        self.teleop = teleop
        if self.teleop["enable"]:
            self.teleop_list = []
            from eman.tasks.mocap_task import compute_teleop_observation
            self.teleop_compute_teleop_observation = compute_teleop_observation

        self.hands = hands
        if self.hands["enable"] and self.hands["retarget"]:
            from eman.tasks.utils.mocap.utils import retarget_hands
            from eman.tasks.utils.hand_retarget.retargeter import HandRetargeter
            hand_type = "dex3"
            hand_cfg_path = "{EI_ROOT_DIR}/resources/robots/unitree_hand/unitree_dex3.yml"
            hand_cfg_path = hand_cfg_path.format(EI_ROOT_DIR=EI_ROOT_DIR)
            self.hands_retarget = retarget_hands
            self.hands_retargeting = HandRetargeter(hand_type=hand_type, cfg_path=hand_cfg_path)

    def publish(self, root_rot, box_rot, key_points, visualization, **kwargs):
        self.msg.root_rot = root_rot.tolist()
        self.msg.box_rot = box_rot.flatten().tolist()
        self.msg.key_points = key_points.flatten().tolist()
        self.msg.visualization = visualization.flatten().tolist()

        if self.teleop["enable"]:
            self.teleop_list.append(key_points)
            if len(self.teleop_list) > 50: self.teleop_list.pop(0)
        if self.teleop["enable"] and len(self.teleop_list) == 50:
            key_points = []
            for i in range(1, self.teleop["length"] + 1):
                i = -1 - int(i * 1./self.teleop["fps"] * self.msg.fps)
                key_points.insert(0, self.teleop_list[i])

            teleop_obs = np.zeros((self.teleop["length"], 30, 3), dtype=np.float32)
            teleop_obs[:, self.teleop["track_keypoints"], :] = np.array(key_points, dtype=np.float32).reshape(self.teleop["length"], 9, 3)
            teleop_obs = torch.tensor(teleop_obs, dtype=torch.float32)

            damping = torch.arange(1, self.teleop["length"], dtype=torch.float32)[None, :, None, None]
            teleop_obs = self.teleop_compute_teleop_observation(teleop_obs.unsqueeze(0), damping, 1. / self.teleop["fps"]).squeeze(0)
            self.msg.teleop_obs = teleop_obs.detach().numpy().flatten().tolist()

        if self.hands["enable"]:
            self.msg.left_hand_pos = kwargs["left_hand_pos"].flatten().tolist()
            self.msg.right_hand_pos = kwargs["right_hand_pos"].flatten().tolist()
            self.msg.left_wrist_rot = kwargs["left_wrist_rot"].flatten().tolist()
            self.msg.right_wrist_rot = kwargs["right_wrist_rot"].flatten().tolist()
            
            if self.hands["retarget"]:
                left_wrist_joints, right_wrist_joints, hands_joints = self.hands_retarget(self.hands_retargeting, box_rot=box_rot, **kwargs)
                self.msg.hands_joints = hands_joints.flatten().tolist()
                self.msg.left_wrist_joints = left_wrist_joints.flatten().tolist()
                self.msg.right_wrist_joints = right_wrist_joints.flatten().tolist()

        self.writer.write(self.msg)

class MocapMsgSubscriber:
    def __init__(self, fps: float, length: int):
        self.participant = DomainParticipant(domain_id=1)
        self.qos = Qos(
            Policy.History.KeepLast(depth=50),
        )
        self.topic = Topic(self.participant, "topic/mocap", MocapMsg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

        self.fps = fps
        self.length = length

        samples = self.reader.read(50)
        while len(samples) < 50:
            time.sleep(0.1)
            samples = self.reader.read(50)
        self.msg_fps = samples[0].fps
        self.msg_hands = samples[0].hands

    def subscribe(self):
        samples = self.reader.read(50)

        key_points = []
        for i in range(1, self.length + 1):
            i = -1 - int(i * 1./self.fps * self.msg_fps)
            key_points.insert(0, samples[i].key_points)
        key_points = np.array(key_points, dtype=np.float32).reshape(self.length, 9, 3)

        teleop_obs = np.array(samples[-1].teleop_obs, dtype=np.float32).reshape(self.length, 90)
        visualization = np.array(samples[-1].visualization, dtype=np.float32).reshape(9 + 2, 3)

        return {"key_points": key_points, "teleop_obs": teleop_obs, "visualization": visualization}
    
    def subscribe_hands(self):
        if not self.msg_hands: return None

        sample = self.reader.read(50)[-1]

        hands_joints = np.array(sample.hands_joints, dtype=np.float32).reshape(2, 7)
        left_wrist_joints = np.array(sample.left_wrist_joints, dtype=np.float32)
        right_wrist_joints = np.array(sample.right_wrist_joints, dtype=np.float32)
        
        return {"hands_joints": hands_joints, "left_wrist_joints": left_wrist_joints, "right_wrist_joints": right_wrist_joints}


import time
from loop_rate_limiters import RateLimiter

class MocapPublisher:
    def __init__(self, host, port, fps, teleop, hands, run_test):
        self.mocap_host = host
        self.mocap_port = port
        self.mocap_fps = fps

        self.teleop = teleop
        self.hands = hands

        self.mocap_keys = {
            "root_rot": "Hips",
            "box_rot": ["LeftForeArm", "RightForeArm"],
            "key_points": [
                "Hips", # Hips, Spine, Spine1
                "LeftLeg", "LeftFoot", "RightLeg", "RightFoot",
                "LeftForeArm", "LeftHand", "RightForeArm", "RightHand"],
        }
        self.mocap_keys["key_points"] += ["LeftArm", "RightArm"] # LeftArm and RightArm are used for visualization only

        if self.hands:
            self.mocap_keys.update({
                "left_hand_pos": ["LeftHand", "LeftHandThumb1", "LeftHandThumb3", "LeftInHandIndex", "LeftHandIndex3", "LeftInHandMiddle", "LeftHandMiddle3",],
                "right_hand_pos": ["RightHand", "RightHandThumb1", "RightHandThumb3", "RightInHandIndex", "RightHandIndex3", "RightInHandMiddle", "RightHandMiddle3",],
                "left_wrist_rot": ["LeftHand"],
                "right_wrist_rot": ["RightHand"],
            })
        
        self.root_start_xy = None
        self.root_start_rot_inv = None

        self.lock = threading.Lock()
        self.publisher_rate_limiter = RateLimiter(frequency=self.mocap_fps, name="MocapPublisher", warn=True)

        self.publisher = MocapMsgPublisher(self.mocap_fps, self.teleop, self.hands)

        threading.Thread(target=self.run if not run_test else self.run_test).start()
        time.sleep(1)

    def run(self):
        import json
        from eman.tasks.utils.mocap.mocap_robotapi import MCPRobot, MCPApplication, MCPSettings, MCPAvatar, MCPEventType
        from eman.tasks.utils.mocap.viz import compute_global_transform

        from eman.tasks.utils.mocap.utils import calc_heading_quat_inv, quat_mul_norm, quat_rotate

        if self.teleop["retarget"]:
            from eman.tasks.utils.body_retarget.body_retargeter import GeneralMotionRetargeting as GMR
            body_retarget_json = f"{EI_ROOT_DIR}/eman/tasks/utils/body_retarget/g1_retarget.json"
            body_retarget_json = body_retarget_json.format(EI_ROOT_DIR=EI_ROOT_DIR)
            xml = f"{EI_ROOT_DIR}/resources/robots/g1/g1_29dof.xml"
            xml = xml.format(EI_ROOT_DIR=EI_ROOT_DIR)
            body_retargeter = GMR(cfg_path=body_retarget_json, xml_path=xml, actual_human_height=1.6)

        retarget_json = f"{EI_ROOT_DIR}/eman/tasks/utils/mocap/unitree_g1/retarget.json"
        retarget_json = retarget_json.format(EI_ROOT_DIR=EI_ROOT_DIR)
        robot = MCPRobot(open(retarget_json).read())
        app = MCPApplication()
        settings = MCPSettings()
        # settings.set_udp(7013)

        settings.set_tcp(ip=self.mocap_host, port=self.mocap_port)
        app.set_settings(settings)
        app.open()

        step = 0
        while True:
            evts = app.poll_next_event()
            for evt in evts:
                if evt.event_type == MCPEventType.AvatarUpdated:
                    
                    step += 1
                    if step % self.mocap_fps == 0: 
                        print("Step:", step)

                    avatar = MCPAvatar(evt.event_data.avatar_handle)
                    robot.update_robot(avatar)
                    robot.run_robot_step()

                    # print(np.array(json.loads(robot.get_robot_ros_frame_json()[0])["link_poses"]["Hips"]).round(2))

                    link_poses = json.loads(robot.get_robot_ros_frame_json()[0])["link_poses"]
                    # # TODO
                    # link_poses["RightForeArm"][1] *= (17. / 25.)
                    # link_poses["LeftForeArm"][1] *= (17. / 25.)
                    # link_poses["RightHand"][1] *= (19. / 22.)
                    # link_poses["LeftHand"][1] *= (19. / 22.)

                    global_transforms = {}
                    for joint in link_poses.keys():
                        compute_global_transform(joint, global_transforms, link_poses)

                    if self.root_start_xy is None:
                        self.root_start_xy = np.array([global_transforms[self.mocap_keys["root_rot"]][0][0],
                                                       global_transforms[self.mocap_keys["root_rot"]][0][1]], dtype=np.float32)
                        self.root_start_rot_inv = calc_heading_quat_inv(
                            global_transforms[self.mocap_keys["root_rot"]][2].as_quat()[None, :])

                    mocap_data = {}
                    mocap_data["root_rot"] = np.array([global_transforms[self.mocap_keys["root_rot"]][2].as_quat()], dtype=np.float32)
                    mocap_data["box_rot"] = np.array([global_transforms[joint][2].as_quat() for joint in
                                                      self.mocap_keys["box_rot"]], dtype=np.float32)
                    mocap_data["key_points"] = np.array([global_transforms[joint][0] for joint in
                                                         self.mocap_keys["key_points"]], dtype=np.float32)
                    body_rot = np.array([global_transforms[joint][2].as_quat() for joint in
                                                         self.mocap_keys["key_points"]], dtype=np.float32)
                    body_rot = quat_mul_norm(self.root_start_rot_inv, body_rot)

                    mocap_data["root_rot"] = quat_mul_norm(self.root_start_rot_inv, mocap_data["root_rot"])[0]
                    mocap_data["box_rot"] = quat_mul_norm(self.root_start_rot_inv, mocap_data["box_rot"])

                    mocap_data["key_points"][:, :2] = mocap_data["key_points"][:, :2] - self.root_start_xy[None, :]
                    mocap_data["key_points"] = quat_rotate(self.root_start_rot_inv, mocap_data["key_points"])

                    # root_offset = 0.1027
                    # root_offset = quat_rotate(mocap_data["root_rot"][None, :], np.array([[0., 0., root_offset]]))[0]
                    # mocap_data["key_points"][0, :] += root_offset

                    mocap_data["key_points"], _ = body_retargeter.retarget(mocap_data["key_points"].copy(), body_rot[:, [3,0,1,2]])

                    mocap_data["visualization"] = mocap_data["key_points"].copy()
                    mocap_data["key_points"] = mocap_data["key_points"][:-2, :].copy()

                    if self.hands["enable"]:
                        mocap_data["left_hand_pos"] = np.array([global_transforms[joint][0] for joint in self.mocap_keys["left_hand_pos"]], dtype=np.float32)
                        mocap_data["right_hand_pos"] = np.array([global_transforms[joint][0] for joint in self.mocap_keys["right_hand_pos"]], dtype=np.float32)

                        mocap_data["left_wrist_rot"] = np.array([global_transforms[joint][2].as_quat() for joint in self.mocap_keys["left_wrist_rot"]], dtype=np.float32)
                        mocap_data["right_wrist_rot"] = np.array([global_transforms[joint][2].as_quat() for joint in self.mocap_keys["right_wrist_rot"]], dtype=np.float32)

                        mocap_data["left_hand_pos"] = quat_rotate(self.root_start_rot_inv, mocap_data["left_hand_pos"])
                        mocap_data["right_hand_pos"] = quat_rotate(self.root_start_rot_inv, mocap_data["right_hand_pos"])

                        mocap_data["left_wrist_rot"] = quat_mul_norm(self.root_start_rot_inv, mocap_data["left_wrist_rot"])
                        mocap_data["right_wrist_rot"] = quat_mul_norm(self.root_start_rot_inv, mocap_data["right_wrist_rot"])

                    self.publisher.publish(**mocap_data)

                    self.publisher_rate_limiter.sleep()

    def run_test(self):
        assert self.hands["enable"] is False, "Test mode does not support hands data."
        
        import os, json
        load_motion_lib_cache_path = os.path.join(EI_ROOT_DIR, "sample_data/teleop_motion_lib_cache.json")
        with open(load_motion_lib_cache_path, "r") as f:
            motion_lib = json.load(f)
        motion_lib_cache = motion_lib["motion_lib_cache"]
        motion_lib_cache_len = motion_lib["motion_lib_cache_len"]
        
        cache_index = -1
        motion_index = -1
        while True:
            cache_index = (cache_index + 1) % motion_lib_cache_len[motion_index]
            if cache_index == 0: motion_index = (motion_index + 1) % len(motion_lib_cache_len)
            cache = motion_lib_cache[cache_index]

            body_rot = np.array(cache["motion_state"]["body_rot"][motion_index], dtype=np.float32)[0, :, :]
            body_pos = np.array(cache["motion_state"]["body_pos"][motion_index], dtype=np.float32)[0, :, :]
            
            root_rot = body_rot[0, :]
            box_rot = body_rot[[28, 29], :]
            key_points = body_pos[[0, 10, 18, 11, 19, 22, 28, 23, 29]]

            key_points[0] = (body_pos[4] + body_pos[5]) / 2
            visualization = np.concatenate([key_points, body_pos[[16, 17]]], axis=0)

            mocap_data = {"root_rot": root_rot, "box_rot": box_rot, "key_points": key_points, "visualization": visualization}

            self.publisher.publish(**mocap_data)
            if cache_index == 0: 
                for _ in range(50): self.publisher.publish(**mocap_data)

            self.publisher_rate_limiter.sleep()



if __name__ == "__main__":
    receiver = MocapPublisher(
        host = "192.168.123.111",
        port = 7004,
        fps = 50,
        teleop = {"enable": True, "fps": 30, "length": 1 + 8, "track_keypoints": [0, 10, 18, 11, 19, 22, 28, 23, 29], "retarget": True},
        hands = {"enable": False, "retarget": True},
        run_test = False, # True | False
    )
