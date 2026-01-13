import xml.etree.ElementTree as ET
import os
import argparse

import copy

import random
import numpy as np
from tqdm import tqdm

def legs_domain_randomization(file, new_file):
    scale = 1

    offset = np.round(np.random.uniform(-0.02, 0.02), 4) * scale
    new_hip_pitch_joints = {"left": np.array([0+offset, 0.064452, -0.1027]), "right": np.array([0+offset, -0.064452, -0.1027])}


    offset1 = np.round(np.random.uniform(-0.02, 0.02), 4) * scale
    offset2 = np.round(np.random.uniform(-0.02, 0.02), 4) * scale
    new_hip_yaw_joints = {"left": np.array([0.025001+offset1, 0+offset2, -0.12412]), "right": np.array([0.025001+offset1, 0-offset2, -0.12412])}


    offset3 = np.round(np.random.uniform(-0.02, 0.02), 4) * scale
    new_ankle_roll_joints = {"left": np.array([0+offset3, 0, -0.017558]), "right": np.array([0+offset3, 0, -0.017558])}


    ankle_roll_links = np.array([[-0.03, 0.03, -0.025], [-0.03, -0.03, -0.025], [0.15, 0.03, -0.025], [0.15, -0.03, -0.025]])
    new_left_ankle_roll_links = copy.deepcopy(ankle_roll_links)
    new_right_ankle_roll_links = copy.deepcopy(ankle_roll_links)
    for i in range(4):
        # (0.2, 1.5)
        # 0: (0.75, 1.25)
        new_left_ankle_roll_links[i, :2] *= np.random.uniform(0.75, 1.5)
        new_right_ankle_roll_links[i, :2] *= np.random.uniform(0.75, 1.5)
    
    # new_left_ankle_roll_links[:, 2] *= np.random.uniform(0.5, 2.0)
    # new_right_ankle_roll_links[:, 2] *= np.random.uniform(0.5, 2.0)

    new_left_ankle_roll_links = np.round(new_left_ankle_roll_links, 4)
    new_right_ankle_roll_links = np.round(new_right_ankle_roll_links, 4)

    new_right_ankle_roll_links = new_left_ankle_roll_links[[1,0,3,2]].copy()
    new_right_ankle_roll_links[:, 1] *= -1

    new_ankle_roll_links = {"left": new_left_ankle_roll_links, "right": new_right_ankle_roll_links}
    modify_legs_link_collision(file, new_file, new_hip_pitch_joints, new_hip_yaw_joints, new_ankle_roll_joints, new_ankle_roll_links)


def modify_legs_link_collision(urdf_file_path, output_file_path, new_hip_pitch_joints, new_hip_yaw_joints, new_ankle_roll_joints, new_ankle_roll_links):
    tree = ET.parse(urdf_file_path)
    root = tree.getroot()

    # # hip_pitch_joint
    # joint = root.find(".//joint[@name='left_hip_pitch_joint']")
    # assert joint is not None, "left_hip_pitch_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0 0.064452 -0.1027"
    # new_xyz = f"{new_hip_pitch_joints['left'][0]} {new_hip_pitch_joints['left'][1]} {new_hip_pitch_joints['left'][2]}"
    # origin.set("xyz", new_xyz)

    # joint = root.find(".//joint[@name='right_hip_pitch_joint']")
    # assert joint is not None, "right_hip_pitch_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0 -0.064452 -0.1027"
    # new_xyz = f"{new_hip_pitch_joints['right'][0]} {new_hip_pitch_joints['right'][1]} {new_hip_pitch_joints['right'][2]}"
    # origin.set("xyz", new_xyz)

    # # hip_yaw_joint
    # joint = root.find(".//joint[@name='left_hip_yaw_joint']")
    # assert joint is not None, "left_hip_yaw_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0.025001 0 -0.12412"
    # new_xyz = f"{new_hip_yaw_joints['left'][0]} {new_hip_yaw_joints['left'][1]} {new_hip_yaw_joints['left'][2]}"
    # origin.set("xyz", new_xyz)

    # joint = root.find(".//joint[@name='right_hip_yaw_joint']")
    # assert joint is not None, "right_hip_yaw_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0.025001 0 -0.12412"
    # new_xyz = f"{new_hip_yaw_joints['right'][0]} {new_hip_yaw_joints['right'][1]} {new_hip_yaw_joints['right'][2]}"
    # origin.set("xyz", new_xyz)

    # # ankle_roll_joint
    # joint = root.find(".//joint[@name='left_ankle_roll_joint']")
    # assert joint is not None, "left_ankle_roll_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0 0 -0.017558"
    # new_xyz = f"{new_ankle_roll_joints['left'][0]} {new_ankle_roll_joints['left'][1]} {new_ankle_roll_joints['left'][2]}"
    # origin.set("xyz", new_xyz)

    # joint = root.find(".//joint[@name='right_ankle_roll_joint']")
    # assert joint is not None, "right_ankle_roll_joint not found"
    # origin = joint.find("origin")
    # if origin is None:
    #     origin = ET.SubElement(joint, "origin")
    #     origin.set("rpy", "0 0 0")
    # assert origin.get("xyz") == "0 0 -0.017558"
    # new_xyz = f"{new_ankle_roll_joints['right'][0]} {new_ankle_roll_joints['right'][1]} {new_ankle_roll_joints['right'][2]}"
    # origin.set("xyz", new_xyz)
    

    # ankle_roll_link
    for link in root.findall(".//link[@name='left_ankle_roll_link']"):
        collisions = link.findall(".//collision")
        if len(collisions) == 4:
            for i, collision in enumerate(collisions):
                origin = collision.find("origin")
                if origin is not None and i < len(new_ankle_roll_links["left"]):
                    old_xyz = origin.get("xyz")
                    assert old_xyz == ['-0.03 0.03 -0.025', '-0.03 -0.03 -0.025', '0.15 0.03 -0.025', '0.15 -0.03 -0.025'][i]
                    new_xyz = f"{new_ankle_roll_links['left'][i][0]} {new_ankle_roll_links['left'][i][1]} {new_ankle_roll_links['left'][i][2]}"
                    origin.set("xyz", new_xyz)
        else: assert False

    for link in root.findall(".//link[@name='right_ankle_roll_link']"):
        collisions = link.findall(".//collision")
        if len(collisions) == 4:
            for i, collision in enumerate(collisions):
                origin = collision.find("origin")
                if origin is not None and i < len(new_ankle_roll_links["right"]):
                    old_xyz = origin.get("xyz")
                    assert old_xyz == ['-0.03 0.03 -0.025', '-0.03 -0.03 -0.025', '0.15 0.03 -0.025', '0.15 -0.03 -0.025'][i]
                    new_xyz = f"{new_ankle_roll_links['right'][i][0]} {new_ankle_roll_links['right'][i][1]} {new_ankle_roll_links['right'][i][2]}"
                    origin.set("xyz", new_xyz)
        else: assert False
    
    tree.write(output_file_path, encoding="utf-8", xml_declaration=True)


if __name__ == "__main__":
    file = "resources/robots/o1/o1.urdf"
    for i in tqdm(range(0, 128)):
        new_file = f"sample_data/assets/o1/legs_spawn_urdf/legs_{i}.urdf"
        os.makedirs(os.path.dirname(new_file), exist_ok=True)
        legs_domain_randomization(file, new_file)
        import time; time.sleep(0.01)

