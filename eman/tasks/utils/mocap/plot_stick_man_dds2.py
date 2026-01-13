import sys
import os
sys.path.append(os.getcwd())

import numpy as np

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R
from eman import EI_ROOT_DIR
import mujoco
import mujoco.viewer

def stickman_plot(ax, parents, stickman, color):
    x_vals = stickman[:, 0]
    y_vals = stickman[:, 1]
    z_vals = stickman[:, 2]
    ax.scatter(x_vals, y_vals, z_vals, c=color, marker='o')

    for i in range(len(parents)):
        p = parents[i]
        if p == -1: continue
        ax.plot([stickman[i, 0], stickman[p, 0]], 
                [stickman[i, 1], stickman[p, 1]], 
                [stickman[i, 2], stickman[p, 2]], color=color, linewidth=1)

    # for i in range(len(parents)):
    #     xyz, quat = stickman[i, 0:3], stickman[i, 3:7]
    #     rot_matrix = R.from_quat(quat).as_matrix()
        
    #     scale = 0.1
    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,0]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,0]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,0]], 'r-', linewidth=1)
    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,1]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,1]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,1]], 'g-', linewidth=1)
    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,2]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,2]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,2]], 'b-', linewidth=1)
        
    ax.set_xlim([x_vals[0]-1, x_vals[0]+1])
    ax.set_ylim([y_vals[0]-1, y_vals[0]+1])
    ax.set_zlim([0, 2])


from eman.tasks.utils.mocap.mocap_to_stickman_dds import MocapStickmanMsgSubscriber
from eman.tasks.utils.mocap.mocap_to_stickman_g1 import G1StickmanMsgSubscriber

mocap_subscriber = MocapStickmanMsgSubscriber()
g1_subscriber = G1StickmanMsgSubscriber()


# Filter out hand-related joints for body visualization
from eman.tasks.utils.mocap.viz import links, links_parent
mocap_filtered_links = [l for l in links if not ("Thumb" in l or "Index" in l or "Middle" in l or "Ring" in l or "Pinky" in l)]
mocap_filtered_links_index = [links.index(l) for l in mocap_filtered_links]
mocap_filtered_links_parent = []
for l in mocap_filtered_links:
    p = links_parent[l]
    while p not in mocap_filtered_links and p != "world":
        p = links_parent[p]
    if p == "world":
        mocap_filtered_links_parent.append(-1)
    else:
        mocap_filtered_links_parent.append(mocap_filtered_links.index(p))

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
plt.ion()

xml_path =  f"{EI_ROOT_DIR}/resources/robots/g1/scene_29dof.xml"
xml_path = xml_path.format(EI_ROOT_DIR=EI_ROOT_DIR)
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
use_mujoco_viewer = True
if use_mujoco_viewer:
    viewer = mujoco.viewer.launch_passive(model, data)
while True:
    ax.clear()
    ax.set_title("Real-Time Global Positions")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    mocap_parents, mocap_stickman = mocap_subscriber.subscribe()
    
    g1_parents, g1_stickman, g1_qpos = g1_subscriber.subscribe()
    # g1_stickman[:, 2] += 0.2
    
    stickman_plot(ax, mocap_filtered_links_parent, mocap_stickman[mocap_filtered_links_index], "black")
    stickman_plot(ax, g1_parents, g1_stickman, "pink")
    
    data.qpos = g1_qpos
    mujoco.mj_forward(model, data)
    if use_mujoco_viewer and viewer.is_running():
        viewer.sync()

    plt.draw()
    plt.pause(0.001)
