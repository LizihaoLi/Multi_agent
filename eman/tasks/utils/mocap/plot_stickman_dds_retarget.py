import sys
import os
sys.path.append(os.getcwd())

import numpy as np

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation as R

from eman.tasks.utils.mocap.mocap_to_stickman_dds import MocapStickmanMsgSubscriber
from eman import EI_ROOT_DIR
from eman.tasks.utils.mocap.viz import links_parent
subscriber = MocapStickmanMsgSubscriber()

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
plt.ion()

links = [
    'Hips', 
    'RightUpLeg', 'RightLeg', 'RightFoot', 
    'LeftUpLeg', 'LeftLeg', 'LeftFoot', 
    'Spine', 'Spine1', 'Spine2', 'Neck', 'Neck1', 'Head', 
    'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 
    'RightHandThumb1', 'RightHandThumb2', 'RightHandThumb3', 
    'RightInHandIndex', 'RightHandIndex1', 'RightHandIndex2', 'RightHandIndex3', 
    'RightInHandMiddle', 'RightHandMiddle1', 'RightHandMiddle2', 'RightHandMiddle3', 
    'RightInHandRing', 'RightHandRing1', 'RightHandRing2', 'RightHandRing3', 
    'RightInHandPinky', 'RightHandPinky1', 'RightHandPinky2', 'RightHandPinky3', 
    'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand', 
    'LeftHandThumb1', 'LeftHandThumb2', 'LeftHandThumb3', 
    'LeftInHandIndex', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandIndex3', 
    'LeftInHandMiddle', 'LeftHandMiddle1', 'LeftHandMiddle2', 'LeftHandMiddle3', 
    'LeftInHandRing', 'LeftHandRing1', 'LeftHandRing2', 'LeftHandRing3', 
    'LeftInHandPinky', 'LeftHandPinky1', 'LeftHandPinky2', 'LeftHandPinky3',
]
# Filter out hand-related joints for body visualization
filtered = [links.index(l) for l in links if not ("Thumb" in l or "Index" in l or "Middle" in l or "Ring" in l or "Pinky" in l)]

from eman.tasks.utils.body_retarget.body_retargeter import GeneralMotionRetargeting as GMR
body_retarget_json = f"{EI_ROOT_DIR}/eman/tasks/utils/body_retarget/g1_retarget.json"
body_retarget_json = body_retarget_json.format(EI_ROOT_DIR=EI_ROOT_DIR)
xml = f"{EI_ROOT_DIR}/resources/robots/g1/g1_29dof.xml"
xml = xml.format(EI_ROOT_DIR=EI_ROOT_DIR)
body_retargeter = GMR(cfg_path=body_retarget_json, xml_path=xml, actual_human_height=1.6)


selected_links = ['Hips','LeftLeg', 'LeftFoot', 'RightLeg', 'RightFoot', 'LeftForeArm', 'LeftHand', 'RightForeArm', 'RightHand', 'LeftArm', 'RightArm']

keypoints_indices = [links.index(l) for l in selected_links]
selected_parents = []
for l in selected_links:
    p = links_parent[l]
    while p not in selected_links and p != "world":
        p = links_parent[p]
    if p == "world":
        selected_parents.append(-1)
    else:
        selected_parents.append(selected_links.index(p))

while True:

    parents, stickman = subscriber.subscribe()
    stickman = stickman[keypoints_indices]
    parents = selected_parents
    filtered = list(range(len(selected_links)))

    ax.clear()
    ax.set_title("Real-Time Global Positions")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    
    x_vals = stickman[filtered, 0]
    y_vals = stickman[filtered, 1]
    z_vals = stickman[filtered, 2]
    ax.scatter(x_vals, y_vals, z_vals, c='black', marker='o')

    for f in filtered:
        parent = parents[f]
        if parent != -1 and f in filtered:
            ax.plot([stickman[f, 0], stickman[parent, 0]], 
                    [stickman[f, 1], stickman[parent, 1]], 
                    [stickman[f, 2], stickman[parent, 2]], 
                    color='black', linewidth=2)

    for f in filtered:
        xyz = stickman[f, 0:3]
        quat = stickman[f, 3:7]
        rot_matrix = R.from_quat(quat).as_matrix()
        scale = 0.1

        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,0]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,0]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,0]], 'r-', linewidth=2)
        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,1]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,1]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,1]], 'g-', linewidth=2)
        ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,2]],
                [xyz[1], xyz[1] + scale * rot_matrix[1,2]], 
                [xyz[2], xyz[2] + scale * rot_matrix[2,2]], 'b-', linewidth=2)
    
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([0, 2])
    
    
    stickman = body_retargeter.retarget(stickman, "xyzxyzw", offset_to_ground=False)
    
    x_vals = stickman[filtered, 0]
    y_vals = stickman[filtered, 1]
    z_vals = stickman[filtered, 2]
    ax.scatter(x_vals, y_vals, z_vals, c='pink', marker='o')

    for f in filtered:
        parent = parents[f]
        if parent != -1 and f in filtered:
            ax.plot([stickman[f, 0], stickman[parent, 0]], 
                    [stickman[f, 1], stickman[parent, 1]], 
                    [stickman[f, 2], stickman[parent, 2]], 
                    color='pink', linewidth=4)

    # for f in filtered:
    #     xyz = stickman[f, 0:3]
    #     quat = stickman[f, 3:7]
    #     rot_matrix = R.from_quat(quat).as_matrix()
    #     scale = 0.1

    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,0]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,0]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,0]], 'r-', linewidth=2)
    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,1]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,1]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,1]], 'g-', linewidth=2)
    #     ax.plot([xyz[0], xyz[0] + scale * rot_matrix[0,2]],
    #             [xyz[1], xyz[1] + scale * rot_matrix[1,2]], 
    #             [xyz[2], xyz[2] + scale * rot_matrix[2,2]], 'b-', linewidth=2)
    
    # ax.set_xlim([x_vals[0]-1, x_vals[0]+1])
    # ax.set_ylim([y_vals[0]-1, y_vals[0]+1])
    # ax.set_zlim([0, 2])
    
    plt.draw()
    plt.pause(0.001)
