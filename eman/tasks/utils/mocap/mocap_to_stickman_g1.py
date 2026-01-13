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

import json
import torch
# import mujoco as mj


DOMAIN_ID = 1
G1_TELEOPOBS_TRACK_STEPS = 1 + 8


@dataclass
@annotations.final
@annotations.autoid("sequential")
class G1StickmanMsg(idl.IdlStruct, typename="G1StickmanMsg"):
    fps: types.float32
    parents: types.array[types.int32, 30]
    stickman: types.array[types.float32, 30 * 7] # 30 links * 7 values (x, y, z, x, y, z, w)
    qpos: types.array[types.float32, 7 + 29]

@dataclass
@annotations.final
@annotations.autoid("sequential")
class G1TeleopobsMsg(idl.IdlStruct, typename="G1TeleopobsMsg"):
    visualization: types.array[types.float32, 30 * 3]
    teleop_obs: types.array[types.float32, G1_TELEOPOBS_TRACK_STEPS * 30 * 3]

class G1StickmanMsgPublisher:
    def __init__(self, fps: float):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=int(fps)), # keep 1 second
        )
        self.topic = Topic(self.participant, "G1StickmanTopic", G1StickmanMsg, qos=self.qos)
        self.publisher = Publisher(self.participant)
        self.writer = DataWriter(self.publisher, self.topic)

        self.msg = G1StickmanMsg(fps, [0,] * 30, [0.,] * (30 * 7), [0.,] * (7 + 29))
    
    def publish(self, parents, stickman, qpos):
        self.msg.parents = parents
        self.msg.stickman = stickman.flatten().tolist()
        self.msg.qpos = qpos.tolist()
        self.writer.write(self.msg)

class G1StickmanMsgSubscriber:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=4),
        )
        self.topic = Topic(self.participant, "G1StickmanTopic", G1StickmanMsg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

    def subscribe(self):
        sample = self.reader.read()[-1]
        return (sample.parents, 
            np.array(sample.stickman, dtype=np.float32).reshape((30, 7)), 
            np.array(sample.qpos, dtype=np.float32),)

class G1TeleopobsMsgPublisher:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=1),
        )
        self.topic = Topic(self.participant, "G1TeleopobsTopic", G1TeleopobsMsg, qos=self.qos)
        self.publisher = Publisher(self.participant)
        self.writer = DataWriter(self.publisher, self.topic)

        self.msg = G1TeleopobsMsg([0.,] * 90, [0.,] * G1_TELEOPOBS_TRACK_STEPS * 90)
    
    def publish(self, visualization, teleop_obs):
        self.msg.visualization = visualization.flatten().tolist()
        self.msg.teleop_obs = teleop_obs.flatten().tolist()
        self.writer.write(self.msg)

class G1TeleopobsMsgSubscriber:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=4),
        )
        self.topic = Topic(self.participant, "G1TeleopobsTopic", G1TeleopobsMsg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

    def subscribe(self):
        sample = self.reader.read()[-1]
        return (np.array(sample.visualization, dtype=np.float32).reshape((-1, 3)),
            np.array(sample.teleop_obs, dtype=np.float32).reshape((G1_TELEOPOBS_TRACK_STEPS, 90)))

class G1Stickman:
    def __init__(self, stickman_fps: float, enable_retarget: bool, teleopobs_callback=None):
        self.stickman_fps = stickman_fps
        self.enable_retarget = enable_retarget
        self.teleopobs_callback = teleopobs_callback

        body_retarget_json = f"{EI_ROOT_DIR}/eman/tasks/utils/body_retarget/g1_retarget.json"
        body_retarget_json = body_retarget_json.format(EI_ROOT_DIR=EI_ROOT_DIR)
        
        import mujoco as mj
        xml = f"{EI_ROOT_DIR}/resources/robots/g1/g1_29dof.xml"
        xml = xml.format(EI_ROOT_DIR=EI_ROOT_DIR)
        model = mj.MjModel.from_xml_path(xml)

        from eman.tasks.utils.body_retarget.body_retargeter import GeneralMotionRetargeting as GMR
        self.body_retargeter = GMR(cfg_path=body_retarget_json, xml_path=xml, actual_human_height=1.6)
        
        with open(body_retarget_json) as f:
            retarget_config = json.load(f)
        self.selected_links = list(retarget_config["human_scale_table"].keys())
        self.g1_selected_links = list(retarget_config["ik_match_table1"].keys())
        
        from eman.tasks.utils.mocap.viz import links, links_parent
        self.selected_links_indice = [links.index(l) for l in self.selected_links]
        self.selected_links_parent = []
        for l in self.selected_links:
            p = links_parent[l]
            while p not in self.selected_links and p != "world":
                p = links_parent[p]
            if p == "world":
                self.selected_links_parent.append(-1)
            else:
                self.selected_links_parent.append(self.selected_links.index(p))
        
        from eman.tasks.utils.mocap.viz import g1_links, g1_links_parent        
        for i, l in enumerate(g1_links):
            assert i == (mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, l) - 1)
        self.g1_selected_links_indice = [g1_links.index(l) for l in self.g1_selected_links]
        self.g1_all_links_parent = [-1] + [g1_links.index(g1_links_parent[l]) for l in g1_links[1:]]

        self.g1_stickman_publisher = G1StickmanMsgPublisher(fps=self.stickman_fps)
    
    def callback(self, stickman):
        if self.enable_retarget:
            g1_stickman, g1_qpos = self.body_retargeter.retarget(stickman[self.selected_links_indice], order="xyzxyzw")
        else:
            g1_stickman, g1_qpos = np.zeros((30, 7), dtype=np.float32), np.zeros(7 + 29, dtype=np.float32)
            g1_stickman[self.g1_selected_links_indice] = stickman[self.selected_links_indice]
        self.g1_stickman_publisher.publish(self.g1_all_links_parent, g1_stickman, g1_qpos)

        if self.teleopobs_callback is not None:
            self.teleopobs_callback(g1_stickman, g1_qpos)

class G1Teleopobs:
    def __init__(self, stickman_fps: float, teleopobs_sample_timestep_inv: float):
        self.stickman_fps = stickman_fps
        self.teleopobs_sample_timestep_inv = teleopobs_sample_timestep_inv
        
        teleop_indices = self.stickman_fps-1 - np.arange(G1_TELEOPOBS_TRACK_STEPS-1 , -1, -1) * (self.stickman_fps / teleopobs_sample_timestep_inv)
        self.f = np.floor(teleop_indices).astype(int)
        self.c = np.ceil(teleop_indices).astype(int)
        self.w = (teleop_indices - self.f)[:, None]

        self._teleop_xyz_list = []

        from eman.tasks.mocap_task import compute_teleop_observation
        self.teleop_compute_teleop_observation = compute_teleop_observation

        # xml = f"{EI_ROOT_DIR}/resources/robots/g1/g1_29dof.xml"
        # xml = xml.format(EI_ROOT_DIR=EI_ROOT_DIR)
        # model = mj.MjModel.from_xml_path(xml)

        teleop_no_mask_body_names = ["pelvis",
            "left_knee_link", "left_ankle_roll_link", "right_knee_link", "right_ankle_roll_link",
            "left_shoulder_roll_link", "left_elbow_link","left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]
        
        # self.teleop_no_mask_body_ids = [(mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, name)-1) for name in teleop_no_mask_body_names]
        from eman.tasks.utils.mocap.viz import g1_links
        self.teleop_no_mask_body_ids = [g1_links.index(name) for name in teleop_no_mask_body_names]
        
        self.teleop_no_mask = np.zeros(30)
        self.teleop_no_mask[self.teleop_no_mask_body_ids] = 1.

        from eman.tasks.utils.mocap.viz import g1_links, g1_links_w
        self.d2w = [g1_links.index(l) for l in g1_links_w]

        self.g1_teleopobs_publisher = G1TeleopobsMsgPublisher()

    def callback(self, g1_stickman, g1_qpos):
        xyz = g1_stickman[:, :3] * self.teleop_no_mask[:, None]
        self._teleop_xyz_list.append(xyz)

        if len(self._teleop_xyz_list) < self.stickman_fps: return
        if len(self._teleop_xyz_list) > self.stickman_fps: self._teleop_xyz_list.pop(0)
        
        xyz = np.array(self._teleop_xyz_list, dtype=np.float32)
        xyz = (1.0 - self.w)[:, None] * xyz[self.f] + self.w[:, None] * xyz[self.c]
        
        # convert deep-first order
        xyz = xyz[:, self.d2w, :]
        visualization = xyz[-1].copy()
        visualization[:, 2] += 0.1

        teleop_obs = torch.tensor(xyz, dtype=torch.float32).reshape(G1_TELEOPOBS_TRACK_STEPS, 30, 3)
        damping = torch.arange(1, G1_TELEOPOBS_TRACK_STEPS, dtype=torch.float32)[None, :, None, None]
        teleop_obs = self.teleop_compute_teleop_observation(teleop_obs.unsqueeze(0), damping, 1. / self.teleopobs_sample_timestep_inv).squeeze(0)
        teleop_obs = teleop_obs.detach().numpy()
        self.g1_teleopobs_publisher.publish(visualization, teleop_obs)

        # # save
        # if not hasattr(self, "_save_list"): self._save_list = []
        # self._save_list.append(g1_stickman[0].tolist() + g1_stickman[1:, 3:].flatten().tolist() + g1_qpos.tolist())
        # if len(self._save_list) >= self.stickman_fps * 10: # seconds
        #     folder = f"{EI_ROOT_DIR}/sample_data/_save_list"
        #     os.makedirs(folder, exist_ok=True)
        #     filename = f"{folder}/{time.strftime('%Y%m%d_%H%M%S')}.json"
        #     with open(filename, 'w') as f:
        #         json.dump(self._save_list, f)
        #     self._save_list = []
        # return


if __name__ == '__main__':
    stickman_fps = 30.
    teleopobs_sample_timestep_inv = 30.

    from eman.tasks.utils.mocap.mocap_to_stickman_dds import MocapStickmanPublisher
    publisher = MocapStickmanPublisher(stickman_fps)

    g1_stickman = G1Stickman(stickman_fps, enable_retarget=True, teleopobs_callback=None)
    g1_teleopobs = G1Teleopobs(stickman_fps, teleopobs_sample_timestep_inv)
    g1_stickman.teleopobs_callback = g1_teleopobs.callback

    publisher.publish(g1_stickman.callback)

