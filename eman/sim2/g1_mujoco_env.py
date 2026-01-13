# -*- coding: utf-8 -*-
import sys, os 
sys.path.append(os.getcwd())
# sys.path.append(os.path.join(os.path.dirname(__file__), '..'))


import time 
import numpy as np
import torch
import threading
from tqdm import tqdm

import mujoco, mujoco.viewer

from eman import EI_ROOT_DIR
from eman.base.config import Config
from eman.sim2.base_env import BaseEnv

from eman.sim2.g1_mujoco_msg import LowCmd_, LowState_
from eman.sim2.g1_mujoco_msg import MujocoLowCmdSubscriber, MujocoLowCmdPublisher
from eman.sim2.g1_mujoco_msg import MujocoLowStateSubscriber, MujocoLowStatePublisher
from eman.sim2.g1_mujoco_msg import MujocoKeypointsSubscriber

from unitree_sdk2py.utils.crc import CRC
import imageio
from scipy.spatial.transform import Rotation as R

class G1MujocoEnv():

    JOINT_LOWER = np.array([
        -2.5307, -0.5236, -2.7576, -0.087267, -0.87267, -0.2618, 
        -2.5307, -2.9671, -2.7576, -0.087267, -0.87267, -0.2618,
        -2.618, -0.52, -0.52, 
        -3.0892, -1.5882, -2.618, -1.0472, -1.9722221, -1.6144296, -1.6144296, 
        -3.0892, -2.2515, -2.618, -1.0472, -1.9722221, -1.6144296, -1.6144296,
    ])
    JOINT_UPPER = np.array([
        2.8798, 2.9671, 2.7576, 2.8798, 0.5236, 0.2618, 
        2.8798, 0.5236, 2.7576, 2.8798, 0.5236, 0.2618, 
        2.618, 0.52, 0.52, 
        2.6704, 2.2515, 2.618, 2.0944, 1.9722221, 1.6144296, 1.6144296, 
        2.6704, 1.5882, 2.618, 2.0944, 1.9722221, 1.6144296, 1.6144296,
    ])

    def __init__(self, robot: str, DT: float, hands: str):
        self.robot = robot
        self.DT = DT
        self.hands = hands
        assert self.hands in ["box", "dex3"], "Only support dex3 hands now"

        left_hand_num_dof = 0 if self.hands == "box" else 7
        right_hand_num_dof = 0 if self.hands == "box" else 7
        self.joint_concat_index = [*range(6)] + [*range(6, 12)] + [*range(12, 15)] + \
            [*range(15, 22)] + [*range(29, 29 + left_hand_num_dof)] + \
            [*range(22, 29)] + [*range(29 + left_hand_num_dof, 29 + left_hand_num_dof + right_hand_num_dof)]
        self.joint_split_index = {
            "skeleton": [*range(6)] + [*range(6, 12)] + [*range(12, 15)] + [*range(15, 22)] + [*range(22 + left_hand_num_dof, 22 + left_hand_num_dof + 7)],
            "hands": [*range(22, 22 + left_hand_num_dof)] + [*range(22 + left_hand_num_dof + 7, 22 + left_hand_num_dof + 7 + right_hand_num_dof)],
        }
        
        self._start_pose = None
        self._write_start_pose = False
        self._lock_write_start_pose = threading.Lock()

        self.lowcmd_subscriber = MujocoLowCmdSubscriber()
        self.lowstate_publisher = MujocoLowStatePublisher()
        time.sleep(1)

        if self.hands == "box":
            pass
        elif self.hands == "dex3":
            from eman.sim2.g1_mujoco_msg import HandCmd_, HandState_
            from eman.sim2.g1_mujoco_msg import MujocoLeftHandCmdPublisher, MujocoLeftHandCmdSubscriber
            from eman.sim2.g1_mujoco_msg import MujocoLeftHandStatePublisher, MujocoLeftHandStateSubscriber
            from eman.sim2.g1_mujoco_msg import MujocoRightHandCmdPublisher, MujocoRightHandCmdSubscriber
            from eman.sim2.g1_mujoco_msg import MujocoRightHandStatePublisher, MujocoRightHandStateSubscriber

            self.left_handcmd_subscriber = MujocoLeftHandCmdSubscriber()
            self.left_handstate_publisher = MujocoLeftHandStatePublisher()
            self.right_handcmd_subscriber = MujocoRightHandCmdSubscriber()
            self.right_handstate_publisher = MujocoRightHandStatePublisher()
            time.sleep(1)
        else: raise ValueError(f"Invalid hands: {self.hands}")

        # visualization
        self.visualization = True
        self.keypoints_subscriber = MujocoKeypointsSubscriber()
        self.recording = False
        self.recording_fps = 60
        self.video_filename = "tmp/g1_mujoco_simulation.mp4"
        self.video_writer = None  # 初始化视频写入器
        
        self._keyboard_state = [0] * 40
        self._lock_keyboard_state = threading.Lock()
        self.setup_keyboard_listener()

        self.step_thread()
    
    
    def stop_recording_video(self):
        self.recording = False 
        if self.video_writer is not None:
            try:
                self.video_writer.close()
            except:
                pass
            self.video_writer = None

    
    def resolve_compatibility(self, operation: str, **kwargs):
        if operation == "concat":
            index = self.joint_concat_index
            return kwargs["state"][index]
        if operation == "split":
            skeleton_index = self.joint_split_index["skeleton"]
            hands_index = self.joint_split_index["hands"]
            return kwargs["state"][skeleton_index], kwargs["state"][hands_index]
        
    def step_thread(self):
        max_fps = 800

        if self.robot == "g1":
           xml = "{EI_ROOT_DIR}/resources/robots/g1/scene_29dof.xml".format(EI_ROOT_DIR=EI_ROOT_DIR)
           if self.hands == "dex3":
              xml = "{EI_ROOT_DIR}/resources/robots/g1/scene_29dof_dex3.xml".format(EI_ROOT_DIR=EI_ROOT_DIR)
        elif self.robot == "o1":
           xml = "{EI_ROOT_DIR}/resources/robots/o1/scene_o1.xml".format(EI_ROOT_DIR=EI_ROOT_DIR)
        else: raise ValueError(f"Invalid robot: {self.robot}")

        mj_model = mujoco.MjModel.from_xml_path(xml)
        mj_model.opt.timestep = 1. / max_fps
        mj_data = mujoco.MjData(mj_model)
        mujoco.mj_step(mj_model, mj_data)
        viewer = mujoco.viewer.launch_passive(mj_model, mj_data)
        renderer = mujoco.Renderer(mj_model, 720, 720) 
        
        video_dir = os.path.dirname(self.video_filename)
        if not os.path.exists(video_dir):
            os.makedirs(video_dir, exist_ok=True)  
        self.video_writer = imageio.get_writer(self.video_filename, fps=50)
        
        written_frames = 0
        cam = setup_tracking_camera(mj_model, body_name="pelvis")
        
        effort_limit = np.inf

        from loop_rate_limiters import RateLimiter
        rate_limiter = RateLimiter(frequency=max_fps, warn=False)
        last_render_time = time.time()
        last_record_time = time.time()

        for _ in range(30):
            add_visual_capsule(viewer.user_scn, np.zeros(3), np.array([0.001, 0, 0]), 0.05, np.array([1, 0, 0, 1]))

        step_count = 0
        step_time = time.time()
        try:  
            while True:
                step_count += 1
                if step_count % max_fps == 0:
                    print(f"Step: {int(time.time() - step_time)}s, FPS: {int(step_count / (time.time() - step_time))}")

                with self._lock_write_start_pose:
                    if self._write_start_pose:
                        start_pos = self._start_pose.copy()
                        mj_data.qpos[:3] = start_pos["root_xyz"].copy()
                        mj_data.qpos[3:7] = start_pos["root_rot"].copy()
                        mj_data.qpos[7:] = start_pos["joint_pos"].copy()

                        mj_data.qvel = 0.
                        mj_data.ctrl = 0.
                        mujoco.mj_step(mj_data.model, mj_data)
                        self._write_start_pose = False
                
                action, kp, kd = [], [], []
                low_cmd = self.lowcmd_subscriber.read()
                for i in range(29):
                    action.append(low_cmd.motor_cmd[i].q)
                    kp.append(low_cmd.motor_cmd[i].kp)
                    kd.append(low_cmd.motor_cmd[i].kd)
                action = np.array(action, dtype=np.float32)
                kp = np.array(kp, dtype=np.float32)
                kd = np.array(kd, dtype=np.float32)
                if action.any() != 0 and self.recording == False:
                    self.recording = True
                    print("Start recording video to ", self.video_filename)
                

                if self.hands == "box":
                    pass
                elif self.hands == "dex3":
                    _action, _kp, _kd = [], [], []
                    left_hand_cmd = self.left_handcmd_subscriber.read()
                    right_hand_cmd = self.right_handcmd_subscriber.read()
                    for i in range(7):
                        _action.append(left_hand_cmd.motor_cmd[i].q)
                        _kp.append(left_hand_cmd.motor_cmd[i].kp)
                        _kd.append(left_hand_cmd.motor_cmd[i].kd)
                    for i in range(7):
                        _action.append(right_hand_cmd.motor_cmd[i].q)
                        _kp.append(right_hand_cmd.motor_cmd[i].kp)
                        _kd.append(right_hand_cmd.motor_cmd[i].kd)
                    _action = np.array(_action, dtype=np.float32)
                    _kp = np.array(_kp, dtype=np.float32)
                    _kd = np.array(_kd, dtype=np.float32)
                    
                    action = self.resolve_compatibility("concat", state=np.concatenate([action, _action], axis=0))
                    kp = self.resolve_compatibility("concat", state=np.concatenate([kp, _kp], axis=0))
                    kd = self.resolve_compatibility("concat", state=np.concatenate([kd, _kd], axis=0))
                else: raise ValueError(f"Invalid hands: {self.hands}")

                joint_pos = mj_data.qpos.astype(np.float32).copy()[7:]
                joint_vel = mj_data.qvel.astype(np.float32).copy()[6:]

                torque = (action - joint_pos) * kp - joint_vel * kd
                torque = np.clip(torque, -effort_limit, effort_limit)
                mj_data.ctrl = torque.copy()
                mujoco.mj_step(mj_data.model, mj_data)

                rate_limiter.sleep()

                joint_pos = mj_data.qpos.astype(np.float32).copy()[7:]
                joint_vel = mj_data.qvel.astype(np.float32).copy()[6:]
                joint_torques = mj_data.ctrl.astype(np.float32).copy()
                root_rot = mj_data.qpos.astype(np.float32).copy()[3:7]
                root_xyz = mj_data.qpos.astype(np.float32).copy()[0:3]
                root_ang_vel = mj_data.qvel.astype(np.float32).copy()[3:6]

                joint_pos, hands_joint_pos = self.resolve_compatibility("split", state=joint_pos)
                joint_vel, hands_joint_vel = self.resolve_compatibility("split", state=joint_vel)
                joint_torques, hands_joint_torques = self.resolve_compatibility("split", state=joint_torques)

                self.lowstate_publisher.low_state_msg.tick = int(time.time())
                for i in range(29):
                    self.lowstate_publisher.low_state_msg.motor_state[i].q = joint_pos[i]
                    self.lowstate_publisher.low_state_msg.motor_state[i].dq = joint_vel[i]
                    self.lowstate_publisher.low_state_msg.motor_state[i].tau_est = joint_torques[i]
                self.lowstate_publisher.low_state_msg.imu_state.quaternion = root_rot
                self.lowstate_publisher.low_state_msg.imu_state.gyroscope = root_ang_vel
                with self._lock_keyboard_state:
                    self.lowstate_publisher.low_state_msg.wireless_remote = self._keyboard_state.copy()
                self.lowstate_publisher.low_state_msg.crc = CRC().Crc(self.lowstate_publisher.low_state_msg)
                self.lowstate_publisher.publish()

                if self.visualization:
                    draw_points = self.keypoints_subscriber.read().keypoints
                    draw_points = np.array(draw_points, dtype=np.float32).reshape(-1, 3)
                    max_geom_idx = min(draw_points.shape[0], viewer.user_scn.ngeom)
                    for i in range(max_geom_idx):
                        viewer.user_scn.geoms[i].pos = draw_points[i]
            
                if self.recording and time.time() - last_record_time > 1./60:
                    renderer.update_scene(mj_data, cam)
                    frame = renderer.render()
                    self.video_writer.append_data(frame)  # 使用实例变量的video_writer
                    written_frames += 1
                    last_record_time = time.time()
            
                if time.time() - last_render_time > self.DT:
                    viewer.sync()
                    last_render_time = time.time()
        except KeyboardInterrupt:  
            print("\nReceived exit signal, cleaning up...")
        finally:  # 确保资源释放
            self.stop_recording_video()
            viewer.close()
            print("Simulation stopped, resources released.")

    def setup_keyboard_listener(self):
        def on_press(key):
            try:
                if hasattr(key, 'char') and key.char in ["s", "a", "t"]:
                    data = {"s": [0x04, 0x00], "a": [0x00, 0x01], "t": [0x00, 0x04]}[key.char]
                    with self._lock_keyboard_state:
                        self._keyboard_state[2] = data[0]
                        self._keyboard_state[3] = data[1]
                    print(f"Press {key.char}")
            except AttributeError: 
                pass

        def on_release(key):
            try:
                if hasattr(key, 'char') and key.char in ["s", "a", "t"]:
                    with self._lock_keyboard_state:
                        self._keyboard_state[2] = 0
                        self._keyboard_state[3] = 0
                    print(f"Release {key.char}")
            except AttributeError: 
                pass

        from pynput import keyboard
        self.listener = keyboard.Listener(
            on_press=on_press,
            on_release=on_release
        )
        self.listener.start()

def add_visual_capsule(scene, point1, point2, radius, rgba):

    if scene.ngeom >= scene.maxgeom:
        print(f"Warning: Scene maxgeom ({scene.maxgeom}) reached, skip adding capsule")
        return
    
    vec = point2 - point1
    length = np.linalg.norm(vec)
    if length < 1e-6:  # 避免零长度胶囊体
        return
    
    center = (point1 + point2) / 2.0
    z_axis = np.array([0, 0, 1])
    axis = np.cross(z_axis, vec)
    angle = np.arccos(np.clip(np.dot(z_axis, vec/length), -1.0, 1.0))
    
    if np.linalg.norm(axis) < 1e-6:
        rot_mat = np.eye(3)  # 方向一致，无需旋转
    else:
        axis = axis / np.linalg.norm(axis)
        c = np.cos(angle)
        s = np.sin(angle)
        cx = 1 - c
        rot_mat = np.array([
            [c + axis[0]*axis[0]*cx, axis[0]*axis[1]*cx - axis[2]*s, axis[0]*axis[2]*cx + axis[1]*s],
            [axis[1]*axis[0]*cx + axis[2]*s, c + axis[1]*axis[1]*cx, axis[1]*axis[2]*cx - axis[0]*s],
            [axis[2]*axis[0]*cx - axis[1]*s, axis[2]*axis[1]*cx + axis[0]*s, c + axis[2]*axis[2]*cx]
        ])
    
    # 初始化胶囊体几何
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,          # 几何类型：胶囊体
        np.array([radius, length/2, 0.0]),      # 尺寸：[半径, 半长, 0]
        center,                                 # 中心位置
        rot_mat.flatten(),                      # 旋转矩阵（展平为9维）
        rgba.astype(np.float32)                 # 颜色
    )
    
    # 增加场景几何计数
    scene.ngeom += 1

# ========== 核心修改：调整相机参数为侧面45度角 ==========
def setup_tracking_camera(model, body_name="pelvis"):
    """初始化跟踪相机的配置（侧面45度角视角）"""
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    
    # 相机核心参数（关键调整）
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING  # 跟踪模式（跟随目标身体）
    cam.trackbodyid = model.body(body_name).id    # 跟踪机器人骨盆（pelvis）
    cam.distance = 3.5                            # 相机到机器人的距离（3.5米，可微调）
    cam.azimuth = 60                               # 水平角度：45度（右侧45度），-45为左侧45度
    cam.elevation = -15                            # 垂直角度：-15度（轻微俯视，更清晰观察运动）
    
    # 注释掉原自动计算azimuth的代码（避免覆盖手动设置）
    # body_quat = model.body(body_name).quat
    # rotation = R.from_quat([body_quat[1], body_quat[2], body_quat[3], body_quat[0]])
    # forward_vec = rotation.apply([1, 0, 0])  
    # cam.azimuth = np.degrees(np.arctan2(forward_vec[1], forward_vec[0])) - 180
    
    return cam

if __name__ == "__main__":
    env = G1MujocoEnv(robot='o1', DT=0.02, hands="box") # "box" or "dex3"