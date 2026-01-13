import numpy as np
from scipy.spatial.transform import Rotation as sRot

def quat_pos(x):
    q = x.copy()
    z = (q[..., 3:] < 0).astype(np.float32)
    q = (1 - 2 * z) * q
    return q

def quat_unit(x, eps=1e-9):
    x = quat_pos(x)
    norm = np.linalg.norm(x, ord=2, axis=-1, keepdims=True)
    norm = np.clip(norm, eps, None)
    return x / norm #np.expand_dims(norm, -1)

def my_quat_rotate(q, v):
    q_w = q[..., -1]
    q_vec = q[..., :3]
    
    a = v * np.expand_dims(2.0 * q_w**2 - 1.0, -1)
    b = np.cross(q_vec, v) * np.expand_dims(q_w * 2.0, -1)
    c = q_vec * np.expand_dims(np.sum(q_vec * v, axis=-1) * 2.0, -1)
    
    return a + b + c

def calc_heading(q):
    # calculate heading direction from quaternion
    # the heading is the direction on the xy plane
    # q must be normalized
    # this is the x axis heading
    ref_dir = np.zeros_like(q[..., 0:3])
    ref_dir[..., 0] = 1
    rot_dir = my_quat_rotate(q, ref_dir)

    heading = np.arctan2(rot_dir[..., 1], rot_dir[..., 0])
    return heading

def quat_from_angle_axis(angle, axis):
    theta = np.expand_dims(angle / 2, -1)
    axis = axis / np.linalg.norm(axis, ord=2, axis=-1, keepdims=True)
    axis = np.clip(axis, 1e-9, None)
    xyz = axis * np.sin(theta)
    w = np.cos(theta)
    return quat_unit(np.concatenate([xyz, w], axis=-1))

def calc_heading_quat_inv(q):
    # calculate heading rotation from quaternion
    # the heading is the direction on the xy plane
    # q must be normalized
    heading = calc_heading(q)
    axis = np.zeros_like(q[..., 0:3])
    axis[..., 2] = 1

    heading_q = quat_from_angle_axis(-heading, axis)
    return heading_q

def quat_mul(a, b):
    x1, y1, z1, w1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    x2, y2, z2, w2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 + y1 * w2 + z1 * x2 - x1 * z2
    z = w1 * z2 + z1 * w2 + x1 * y2 - y1 * x2

    return np.stack([x, y, z, w], axis=-1)


def quat_mul_norm(x, y):
    return quat_unit(quat_mul(x, y))

def quat_conjugate(x):
    return np.concatenate([-x[..., :3], x[..., 3:]], axis=-1)

def quat_imaginary(x):
    return x[..., :3]

def quat_rotate(rot, vec):
    other_q = np.concatenate([vec, np.zeros_like(vec[..., :1])], axis=-1)
    return quat_imaginary(quat_mul(quat_mul(rot, other_q), quat_conjugate(rot)))


def quat_inverse(x):
    conj = quat_conjugate(x)
    norm_sq = np.sum(x ** 2, axis=-1, keepdims=True)

    if np.allclose(norm_sq, 1.0):
        return conj

    norm_sq = np.clip(norm_sq, 1e-9, None)
    return conj / norm_sq


def quat_to_euler(q, seq: str = 'xyz'):
    if q.shape[-1] != 4:
        raise ValueError("Quaternion must have 4 components")

    # scipy expects [x, y, z, w] format - ensure compatibility
    r = sRot.from_quat(q)
    euler_angles = r.as_euler(seq, degrees=False)

    roll = euler_angles[..., 0]
    pitch = euler_angles[..., 1]
    yaw = euler_angles[..., 2]

    return roll, pitch, yaw

import math
def retarget_hands(hand_retargeting, **kwargs):

    box_rot = kwargs["box_rot"].reshape(2, 4)

    left_arm_rot = box_rot[0]
    right_arm_rot = box_rot[1]

    left_wrist_local_rot = quat_mul_norm(quat_inverse(left_arm_rot), kwargs["left_wrist_rot"])
    left_roll, left_pitch, left_yaw = quat_to_euler(left_wrist_local_rot, seq='XYZ')
    left_wrist_joints = np.concatenate([left_roll, left_pitch, left_yaw])

    right_wrist_local_rot = quat_mul_norm(quat_inverse(right_arm_rot), kwargs["right_wrist_rot"])
    right_roll, right_pitch, right_yaw = quat_to_euler(right_wrist_local_rot, seq='XYZ')
    right_wrist_joints = np.concatenate([right_roll, right_pitch, right_yaw])

    """
    (Left Hand URDF) Unitree Convention:
        - The x-axis pointing from palm toward back of the hand.
        - The y-axis pointing from middle toward wrist.
        - The z-axis pointing from pinky toward index.
    (Right Hand URDF) Unitree Convention:
        - The x-axis pointing from palm toward back of the hand.
        - The y-axis pointing from middle toward wrist.
        - The z-axis pointing from index toward pinky.
    """

    left_hand_local_pos = quat_rotate(quat_inverse(kwargs["left_wrist_rot"]), kwargs["left_hand_pos"])
    right_hand_local_pos = quat_rotate(quat_inverse(kwargs["right_wrist_rot"]), kwargs["right_hand_pos"])

    left_hand_ref_vec = left_hand_local_pos[[2,4,6]] - left_hand_local_pos[[1, 3, 5]]
    right_hand_ref_vec = right_hand_local_pos[[2,4,6]] - right_hand_local_pos[[1, 3, 5]]

    # convert ref vec to hand frame
    left_align_quat = np.array([0., 0., -math.sin(math.pi/4), math.cos(math.pi/4)], dtype=np.float32)

    right_align_quat = np.array([0., 0., -math.sin(math.pi/4), math.cos(math.pi/4)], dtype=np.float32)
    pitch_quat = np.array([0., -math.sin(math.pi/2), 0., math.cos(math.pi/2)], dtype=np.float32)
    right_align_quat = quat_mul_norm(pitch_quat, right_align_quat)

    left_hand_ref_vec = quat_rotate(left_align_quat, left_hand_ref_vec)
    right_hand_ref_vec = quat_rotate(right_align_quat, right_hand_ref_vec)

    left_hand_q_target = hand_retargeting.left_retargeting.retarget(left_hand_ref_vec)[hand_retargeting.left_dex_retargeting_to_hardware]
    right_hand_q_target = hand_retargeting.right_retargeting.retarget(right_hand_ref_vec)[hand_retargeting.right_dex_retargeting_to_hardware]

    hands_joints = np.concatenate([left_hand_q_target, right_hand_q_target], axis=0).astype(np.float32)

    return left_wrist_joints, right_wrist_joints, hands_joints