import mink
import mujoco as mj
import numpy as np
import json
from scipy.spatial.transform import Rotation as R
from rich import print

class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR).
    """
    def __init__(
        self,
        cfg_path: str,
        xml_path: str,
        actual_human_height: float = None,
        solver: str="daqp", # change from "quadprog" to "daqp".
        damping: float=5e-1, # change from 1e-1 to 1e-2.
        verbose: bool=False,
    ) -> None:

        # load the robot model
        self.xml_file = xml_path
        if verbose:
            print("Use robot model: ", self.xml_file)
        self.model = mj.MjModel.from_xml_path(self.xml_file)

        # Load the IK config
        with open(cfg_path) as f:
            ik_config = json.load(f)
        if verbose:
            print("Use IK config: ", cfg_path)
        
        # compute the scale ratio based on given human height and the assumption in the IK config
        if actual_human_height is not None:
            ratio = actual_human_height / ik_config["human_height_assumption"]
        else:
            ratio = 1.0
            
        # adjust the human scale table
        for key in ik_config["human_scale_table"].keys():
            ik_config["human_scale_table"][key] = ik_config["human_scale_table"][key] * ratio
    

        # used for retargeting
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = np.array([ik_config["human_scale_table"][key] for key in ik_config["human_scale_table"].keys()])
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])

        self.max_iter = 5

        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = []
        self.human_body_to_task2 = []

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.setup_retarget_configuration()
        

    def setup_retarget_configuration(self):
        self.configuration = mink.Configuration(self.model)
    
        self.tasks1 = []
        self.tasks2 = []
        
        rot_offsets1 = []
        pos_offsets1 = []
        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1.append(task)
                rot_offsets1.append(rot_offset)
                pos_offsets1.append(np.array(pos_offset) - self.ground)
                self.tasks1.append(task)
                self.task_errors1[task] = []
        self.rot_offsets1 = R.from_quat(rot_offsets1)
        self.pos_offsets1 = np.array(pos_offsets1)
        
        rot_offsets2 = []
        pos_offsets2 = []
        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2.append(task)
                rot_offsets2.append(rot_offset)
                pos_offsets2.append(np.array(pos_offset) - self.ground)
                self.tasks2.append(task)
                self.task_errors2[task] = []
        self.rot_offsets2 = R.from_quat(rot_offsets2)
        self.pos_offsets2 = np.array(pos_offsets2)
  
    def update_targets(self, pos, rot, offset_to_ground=False):
        # pos = self.scale_human_data(pos, self.human_scale_table)
        pos, rot = self.offset_human_data(pos, rot, self.pos_offsets1, self.rot_offsets1)
        if offset_to_ground:
            pos = self.offset_human_data_to_ground(pos)

        if self.use_ik_match_table1:
            for i in range(len(self.human_body_to_task1)):
                task = self.human_body_to_task1[i]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot[i]), pos[i]))
        
        if self.use_ik_match_table2:
            for i in range(len(self.human_body_to_task2)):
                task = self.human_body_to_task2[i]
                task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3(rot[i]), pos[i]))
            
    
    def retarget(self, stickman, order, offset_to_ground=False):
        pos, rot = stickman[:, :3], stickman[:, 3:]
        if order == "xyzxyzw": rot = rot[:, [3, 0, 1, 2]]
        
        # Update the task targets
        self.update_targets(pos, rot, offset_to_ground)

        if self.use_ik_match_table1:
            # Solve the IK problem
            curr_error = self.error1()
            dt = self.configuration.model.opt.timestep
            vel1 = mink.solve_ik(
                self.configuration, self.tasks1, dt, self.solver, self.damping
            )
            self.configuration.integrate_inplace(vel1, dt)
            next_error = self.error1()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel1 = mink.solve_ik(
                    self.configuration, self.tasks1, dt, self.solver, self.damping
                )
                self.configuration.integrate_inplace(vel1, dt)
                next_error = self.error1()
                num_iter += 1

        if self.use_ik_match_table2:
            curr_error = self.error2()
            dt = self.configuration.model.opt.timestep
            vel2 = mink.solve_ik(
                self.configuration, self.tasks2, dt, self.solver, self.damping
            )
            self.configuration.integrate_inplace(vel2, dt)
            next_error = self.error2()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                # Solve the IK problem with the second task
                dt = self.configuration.model.opt.timestep
                vel2 = mink.solve_ik(
                    self.configuration, self.tasks2, dt, self.solver, self.damping
                )
                self.configuration.integrate_inplace(vel2, dt)
                
                next_error = self.error2()
                num_iter += 1
        
        xyz = self.configuration.data.xpos[1:].copy()
        rot = self.configuration.data.xquat[1:].copy()
        qpos = self.configuration.data.qpos.copy()
        
        if order == "xyzxyzw": rot = rot[:, [1, 2, 3, 0]]
        return np.concatenate([xyz, rot], axis=-1), qpos


    def error1(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )
    
    def error2(self):
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )

    def scale_human_data(self, pos, human_scale_table):
        root_pos = pos[0]
        scaled_root_pos = root_pos * human_scale_table[0]
        human_pos_local = (pos - root_pos) * human_scale_table[:, np.newaxis]
        human_pos_global = human_pos_local + scaled_root_pos

        return human_pos_global

    def offset_human_data(self, pos, rot, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        updated_quat = (R.from_quat(rot) * rot_offsets).as_quat()
        global_pos_offset = R.from_quat(updated_quat).apply(pos_offsets)
        global_pos = pos + global_pos_offset
           
        return global_pos, updated_quat
            
    def offset_human_data_to_ground(self, pos):
        """find the lowest point of the human data and offset the human data to the ground"""
        ground_offset = 0.1
        lowest_pos = pos[:, 2].min()
        offset_pos = pos.copy()
        offset_pos[:, 2] = offset_pos[:, 2] - lowest_pos + ground_offset
        
        return offset_pos
