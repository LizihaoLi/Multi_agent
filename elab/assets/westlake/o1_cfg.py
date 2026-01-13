import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg, IdealPDActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from elab.assets import ISAAC_ASSET_DIR
import os

# --------------------------------------------------------
# [新增] 自动获取所有变体文件的路径列表
# --------------------------------------------------------
VARIANTS_DIR = f"{ISAAC_ASSET_DIR}/westlake/o1_usd"

# 检查目录是否存在并读取所有 .usd 文件
if os.path.exists(VARIANTS_DIR):
    # [修复] 增加过滤条件：只加载以 "o1_var_" 开头的变体文件
    # 原始 o1.usd 没有添加 ContactReportAPI，会导致 tensor 维度错误，必须排除
    VARIANT_FILES = [
        os.path.join(VARIANTS_DIR, f) 
        for f in os.listdir(VARIANTS_DIR) 
        if f.endswith(".usd") and f.startswith("o1_var_")
    ]
else:
    VARIANT_FILES = []

# 容错处理：如果没生成变体，回退到默认文件（注意：如果是这种情况，训练可能会因为缺少 ContactAPI 报错）
if not VARIANT_FILES:
    print(f"[WARNING] No variants found in {VARIANTS_DIR}, using default.")
    VARIANT_FILES = [f"{ISAAC_ASSET_DIR}/westlake/o1_usd/o1.usd"]
else:
    print(f"[INFO] Found {len(VARIANT_FILES)} USD variants for training.")


WESTLAKE_O1_CFG = ArticulationCfg(
    # ... (spawn 和 init_state 保持不变) ...
    spawn=sim_utils.MultiUsdFileCfg(
        usd_path=VARIANT_FILES,
        random_choice=True,
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=12,
            solver_velocity_iteration_count=6
        ),
    ),
    
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.25), # 注意：这里会被 events.py 中的自适应高度覆盖，但保留作为默认值
        joint_pos={
            ".*_hip_pitch_joint": -0.2,
            ".*_knee_joint": 0.6,
            ".*_ankle_pitch_joint": -0.4,
            "neck_yaw_joint": 0.0,
            "neck_roll_joint": 0.0,
            "head_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.95,
    
    actuators={
        "joints": IdealPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_pitch_joint",
                ".*_hip_roll_joint",
                ".*_hip_yaw_joint",
                ".*_knee_joint",
                ".*_ankle_pitch_joint",
                ".*_ankle_roll_joint",
                "waist_yaw_joint",
                "waist_roll_joint",
                "waist_pitch_joint",
                ".*_shoulder_pitch_joint",
                ".*_shoulder_roll_joint",
                ".*_shoulder_yaw_joint",
                ".*_elbow_joint",
                ".*_wrist_roll_joint",
                ".*_wrist_pitch_joint",
                ".*_wrist_yaw_joint",
                "neck_yaw_joint",
                "neck_roll_joint",
                "head_joint",
            ],
            # [修改] 力矩限制保持不变，或者根据实机参数微调
            effort_limit={
                ".*_hip_pitch_joint": 88.0,
                ".*_hip_roll_joint": 88.0,
                ".*_hip_yaw_joint": 88.0,
                ".*_knee_joint": 139.0,
                ".*_ankle_pitch_joint": 54.0,
                ".*_ankle_roll_joint": 54.0,
                "waist_yaw_joint": 88.0,
                "waist_roll_joint": 54.0,
                "waist_pitch_joint": 54.0,
                ".*_shoulder_.*": 27.0,
                ".*_elbow_.*": 27.0,
                ".*_wrist_.*": 6.5,
                "neck_.*": 20.0,
                "head_.*": 10.0,
            },
            velocity_limit={
                ".*_hip_pitch_joint": 30.0,
                ".*_hip_roll_joint": 30.0,
                ".*_hip_yaw_joint": 30.0,
                ".*_knee_joint": 17.0,
                ".*_ankle_pitch_joint": 26.0,
                ".*_ankle_roll_joint": 26.0,
                "waist_yaw_joint": 30.0,
                "waist_roll_joint": 26.0,
                "waist_pitch_joint": 26.0,
                ".*_shoulder_pitch_joint": 26.0,
                ".*_shoulder_roll_joint": 26.0,
                ".*_shoulder_yaw_joint": 26.0,
                ".*_elbow_joint": 26.0,
                ".*_wrist_roll_joint": 26.0,
                ".*_wrist_pitch_joint": 20.0,
                ".*_wrist_yaw_joint": 20.0,
                "neck_yaw_joint": 20.0,
                "neck_roll_joint": 20.0,
                "head_joint": 10.0,
            },
            # [关键修改] 降低 Stiffness (P)，大幅提高 Damping (D)
            # 原来的 Stiffness 400 太硬了，Damping 5 太小了
            stiffness={
                ".*_hip_pitch_joint": 80.0,  # 原 100
                ".*_hip_roll_joint": 80.0,   # 原 100
                ".*_hip_yaw_joint": 80.0,    # 原 100
                ".*_knee_joint": 100.0,      # 原 150
                ".*_ankle_pitch_joint": 30.0,# 原 40
                ".*_ankle_roll_joint": 30.0, # 原 40
                "waist_yaw_joint": 100.0,    # 原 400 (太硬了)
                "waist_roll_joint": 100.0,   # 原 400
                "waist_pitch_joint": 100.0,  # 原 400
                ".*_shoulder_.*": 40.0,      # 原 90/60
                ".*_elbow_.*": 40.0,         # 原 60
                ".*_wrist_.*": 20.0,         # 原 20
                "neck_.*": 20.0,
                "head_.*": 20.0,
            },
            # Damping 建议设置为 5.0 ~ 10.0 左右以抑制振荡
            damping={
                ".*_hip_.*": 5.0,     # 原 2.0 (严重欠阻尼)
                ".*_knee_joint": 8.0, # 原 4.0
                ".*_ankle_.*": 2.0,   # 原 1.0
                "waist_.*": 8.0,      # 原 5.0/1.0
                ".*_shoulder_.*": 2.0,# 原 1.0
                ".*_elbow_.*": 2.0,   # 原 1.0
                ".*_wrist_.*": 1.0,   # 原 1.0
                "neck_.*": 1.0,
                "head_.*": 1.0,
            },
            armature=0.01,
        ),
    },
)