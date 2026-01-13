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


DOMAIN_ID = 1


@dataclass
@annotations.final
@annotations.autoid("sequential")
class MocapStickmanMsg(idl.IdlStruct, typename="MocapStickmanMsg"):
    fps: types.float32
    parents: types.array[types.int32, 59]
    stickman: types.array[types.float32, 59 * 7] # 59 links * 7 values (x, y, z, x, y, z, w)

class MocapStickmanMsgPublisher:
    def __init__(self, fps: float, parents: list):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=50),
        )
        self.topic = Topic(self.participant, "MocapStickmanTopic", MocapStickmanMsg, qos=self.qos)
        self.publisher = Publisher(self.participant)
        self.writer = DataWriter(self.publisher, self.topic)

        self.msg = MocapStickmanMsg(fps, parents, [0.,] * (59 * 7))
    
    def publish(self, stickman):
        self.msg.stickman = stickman.flatten().tolist()
        self.writer.write(self.msg)

class MocapStickmanMsgSubscriber:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=4),
        )
        self.topic = Topic(self.participant, "MocapStickmanTopic", MocapStickmanMsg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

    def subscribe(self):
        sample = self.reader.read()[-1]
        return (sample.parents, np.array(sample.stickman, dtype=np.float32).reshape((59, 7)))

class MocapStickmanPublisher:
    def __init__(self, fps):
        self.fps = fps

        from eman.tasks.utils.mocap.viz import links, links_parent
        
        self.links = links
        self.links_parent = links_parent
        self.links_parent_index = [-1] + [self.links.index(self.links_parent[l]) for l in self.links[1:]]

        self.mocap_stickman_publisher = MocapStickmanMsgPublisher(fps=self.fps, parents=self.links_parent_index)

    def publish(self, callbackfn=None):

        import json
        from eman.tasks.utils.mocap.mocap_robotapi import MCPRobot, MCPApplication, MCPSettings, MCPAvatar, MCPEventType
        from eman.tasks.utils.mocap.viz import compute_global_transform, links_parent

        from eman.tasks.utils.mocap.utils import calc_heading_quat_inv, quat_mul_norm, quat_rotate

        retarget_json = f"{EI_ROOT_DIR}/eman/tasks/utils/mocap/unitree_g1/retarget.json"
        retarget_json = retarget_json.format(EI_ROOT_DIR=EI_ROOT_DIR)
        robot = MCPRobot(open(retarget_json).read())
        app = MCPApplication()
        settings = MCPSettings()
        # settings.set_udp(7013)

        settings.set_tcp(ip='192.168.123.111', port=7004)
        app.set_settings(settings)
        app.open()

        step = 0

        from loop_rate_limiters import RateLimiter
        rate_limiter = RateLimiter(frequency=self.fps, name="MocapStickmanMsgPublisher", warn=True)
        root_start_rot_inv = None

        filtered = [l for l in self.links if not ("Thumb" in l or "Index" in l or "Middle" in l or "Ring" in l or "Pinky" in l)]
        while True:
            evts = app.poll_next_event()
            for evt in evts:
                if evt.event_type == MCPEventType.AvatarUpdated:
                    
                    step += 1
                    if step % self.fps == 0: 
                        print("Step:", step)

                    avatar = MCPAvatar(evt.event_data.avatar_handle)
                    robot.update_robot(avatar)
                    robot.run_robot_step()

                    link_poses = json.loads(robot.get_robot_ros_frame_json()[0])["link_poses"]
                    # TODO
                    link_poses["RightForeArm"][1] *= (18.4 / 25.)
                    link_poses["LeftForeArm"][1] *= (18.4 / 25.)
                    link_poses["RightHand"][1] *= (18.4 / 22.)
                    link_poses["LeftHand"][1] *= (18.4 / 22.)
                    link_poses["Spine"][2] *= (28. / 42.2)
                    link_poses["Spine1"][2] *= (28. / 42.2)
                    link_poses["Spine2"][2] *= (28. / 42.2)
                    link_poses["RightShoulder"][2] *= (28. / 42.2)
                    link_poses["LeftShoulder"][2] *= (28. / 42.2)
                    link_poses["RightShoulder"][1] *= (28. / 42.2)
                    link_poses["LeftShoulder"][1] *= (28. / 42.2)
                    link_poses["RightArm"][1] += 0.03
                    link_poses["LeftArm"][1] -= 0.03
                    link_poses["RightLeg"][2] *= (43.4 / 33.6)
                    link_poses["LeftLeg"][2] *= (43.4 / 33.6)
                    link_poses["RightFoot"][2] *= (31.7 / 30.)
                    link_poses["LeftFoot"][2] *= (31.7 / 30.)

                    global_transforms = {}
                    for joint in filtered:
                        compute_global_transform(joint, global_transforms, link_poses)

                    stickman = np.zeros((59, 7), dtype=np.float32)
                    for i, l in enumerate(self.links):
                        if l not in filtered:
                            continue
                        stickman[i, :3] = global_transforms[l][0]
                        stickman[i, 3:7] = global_transforms[l][2].as_quat()

                    if root_start_rot_inv is None:
                        root_start_rot_inv = calc_heading_quat_inv(stickman[0, 3:7][None, :]).repeat(len(stickman), axis=0)
                    stickman[:, :3] = quat_rotate(root_start_rot_inv, stickman[:, :3])
                    stickman[:, 3:7] = quat_mul_norm(root_start_rot_inv, stickman[:, 3:7])
                    
                    self.mocap_stickman_publisher.publish(stickman)

                    if callbackfn is not None:
                        callbackfn(stickman)

                    rate_limiter.sleep()
        return

if __name__ == '__main__':
    publisher = MocapStickmanPublisher(fps = 30.)
    publisher.publish()