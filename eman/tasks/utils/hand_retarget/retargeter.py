from pathlib import Path
import yaml

from dex_retargeting.retargeting_config import RetargetingConfig


class HandRetargeter:
    def __init__(self, hand_type: str, cfg_path: str):
        self.hand_type = hand_type

        cfg_path = Path(cfg_path)
        with cfg_path.open("r") as f:
            self.cfg = yaml.safe_load(f)

            import os
            from eman import EI_ROOT_DIR
            self.cfg["left"]["urdf_path"] = os.path.join(EI_ROOT_DIR, "resources/robots", self.cfg["left"]["urdf_path"])
            self.cfg["right"]["urdf_path"] = os.path.join(EI_ROOT_DIR, "resources/robots", self.cfg["right"]["urdf_path"])

            if "left" not in self.cfg or "right" not in self.cfg:
                raise ValueError("Configuration file must contain 'left' and 'right' keys.")

            left_retargeting_config = RetargetingConfig.from_dict(self.cfg["left"])
            right_retargeting_config = RetargetingConfig.from_dict(self.cfg["right"])
            self.left_retargeting = left_retargeting_config.build()
            self.right_retargeting = right_retargeting_config.build()

            self.left_retargeting_joint_names = self.left_retargeting.joint_names
            self.right_retargeting_joint_names = self.right_retargeting.joint_names

            if hand_type == "dex3":
                # In section "Sort by message structure" of https://support.unitree.com/home/en/G1_developer/dexterous_hand
                self.left_dex3_api_joint_names  = ["left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
                                                   "left_hand_middle_0_joint", "left_hand_middle_1_joint",
                                                   "left_hand_index_0_joint", "left_hand_index_1_joint" ]
                self.right_dex3_api_joint_names = ["right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
                                                   "right_hand_middle_0_joint", "right_hand_middle_1_joint",
                                                   "right_hand_index_0_joint", "right_hand_index_1_joint" ]

                self.left_dex_retargeting_to_hardware = [self.left_retargeting_joint_names.index(name) for name in self.left_dex3_api_joint_names]
                self.right_dex_retargeting_to_hardware = [self.right_retargeting_joint_names.index(name) for name in self.right_dex3_api_joint_names]

            else:
                raise NotImplementedError
