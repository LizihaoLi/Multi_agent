import sys
import os
sys.path.append(os.getcwd())

import time
import numpy as np
import threading

# from eman import EI_ROOT_DIR

# import matplotlib.pyplot as plt
# from scipy.spatial.transform import Rotation as R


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
TOPIC_NAME = "MocapUE5G115Topic"

@dataclass
@annotations.final
@annotations.autoid("sequential")
class MocapUE5G115Msg(idl.IdlStruct, typename="MocapUE5G115Msg"):
    fps: types.float32
    timestamp: types.int64
    rot: types.array[types.float32, 4]
    xyz: types.array[types.float32, 45]
    # parents: types.array[types.int8, 15]

class MsgSubscriber:
    def __init__(self):
        self.participant = DomainParticipant(domain_id=DOMAIN_ID)
        self.qos = Qos(
            Policy.History.KeepLast(depth=10),
        )
        self.topic = Topic(self.participant, TOPIC_NAME, MocapUE5G115Msg, qos=self.qos)
        self.subscriber = Subscriber(self.participant)
        self.reader = DataReader(self.subscriber, self.topic)

    def subscribe(self):
        sample = self.reader.read()[-1]
        return sample

def _plot(ax, parents, rot, xyz, color="black"):
    x_vals = xyz[:, 0]
    y_vals = xyz[:, 1]
    z_vals = xyz[:, 2]
    ax.scatter(x_vals, y_vals, z_vals, c=color, marker='o')

    for i in range(len(parents)):
        p = parents[i]
        if p == -1: continue
        ax.plot([xyz[i, 0], xyz[p, 0]], 
                [xyz[i, 1], xyz[p, 1]], 
                [xyz[i, 2], xyz[p, 2]], color=color, linewidth=1)
    
    scale = 0.1
    root_rot, root_xyz = R.from_quat(rot).as_matrix(), xyz[0] 
    ax.plot([root_xyz[0], root_xyz[0] + scale * root_rot[0,0]],
            [root_xyz[1], root_xyz[1] + scale * root_rot[1,0]], 
            [root_xyz[2], root_xyz[2] + scale * root_rot[2,0]], 'r-', linewidth=1)
    ax.plot([root_xyz[0], root_xyz[0] + scale * root_rot[0,1]],
            [root_xyz[1], root_xyz[1] + scale * root_rot[1,1]], 
            [root_xyz[2], root_xyz[2] + scale * root_rot[2,1]], 'g-', linewidth=1)
    ax.plot([root_xyz[0], root_xyz[0] + scale * root_rot[0,2]],
            [root_xyz[1], root_xyz[1] + scale * root_rot[1,2]], 
            [root_xyz[2], root_xyz[2] + scale * root_rot[2,2]], 'b-', linewidth=1)
        
    ax.set_xlim([x_vals[0]-1, x_vals[0]+1])
    ax.set_ylim([y_vals[0]-1, y_vals[0]+1])
    ax.set_zlim([0, 2])

from eman.tasks.utils.mocap.utils import calc_heading_quat_inv, quat_mul_norm, quat_rotate
from eman.tasks.utils.mocap.mocap_to_stickman_g1 import G1TeleopobsMsg, G1TeleopobsMsgPublisher, G1Teleopobs

if __name__ == '__main__':
    stickman_fps = 30.0
    teleopobs_sample_timestep_inv = 30.0

    subscriber = MsgSubscriber()

    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # plt.ion()

    parents = [-1, 0,1,2,3, 0,5,6,7, 0,9,10, 0,12,13]

    g1_stickman, g1_qpos = np.zeros((30, 3), dtype=np.float32), np.zeros(7 + 29, dtype=np.float32)
    g1_teleopobs = G1Teleopobs(stickman_fps, teleopobs_sample_timestep_inv)
    
    from loop_rate_limiters import RateLimiter
    rate_limiter = RateLimiter(frequency=stickman_fps, name="MocapStickmanMsgPublisher", warn=True)

    last_timestamp = 0
    root_start_rot_inv = None
    while True:
        try:
            msg = subscriber.subscribe()
            # print(msg.fps, msg.timestamp, "\n"); continue
            timestamp = msg.timestamp / 1000.
            if timestamp >= last_timestamp + 1:
                last_timestamp = int(timestamp)
                print(msg.fps, round(timestamp % 1e3, 3), msg.rot, "\n")
            
            rot = np.array(msg.rot)
            xyz = np.array(msg.xyz, dtype=np.float32).reshape((15, 3))
            if root_start_rot_inv is None:
                root_start_rot_inv = calc_heading_quat_inv(rot[None, :]).repeat(len(xyz), axis=0)
            xyz = quat_rotate(root_start_rot_inv, xyz)
            
            g1_stickman[[0, 4,6, 10,12, 17,19,22, 24,26,29]] = xyz[[0, 2,3, 6,7, 9,10,11, 12,13,14]]
            g1_teleopobs.callback(g1_stickman, g1_qpos)

            # ax.clear()
            # ax.set_title("Real-Time Global Positions")
            # ax.set_xlabel("X")
            # ax.set_ylabel("Y")
            # ax.set_zlabel("Z")
            # _plot(ax, parents, np.array(msg.rot), np.array(msg.xyz).reshape((15, 3)))
            # plt.draw()
            # plt.pause(0.001)
        except Exception as e: 
            print(e)
        rate_limiter.sleep()