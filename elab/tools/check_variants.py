# elab/tools/check_variants.py

"""
诊断脚本：检查生成的 USD 变体是否真正具有不同的 Scale 和正确的物理设置。
已添加 AppLauncher 以支持 PhysxSchema 检查。
"""

import argparse
from isaaclab.app import AppLauncher

# 1. 启动 Isaac Sim 内核
parser = argparse.ArgumentParser(description="Check USD variants properties.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True # 强制无头模式，速度快
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# 2. 内核启动后，导入必要的库
import os
import numpy as np
from pxr import Usd, UsdGeom, PhysxSchema

def check_variants():
    # 你的变体路径 (确保路径正确)
    VARIANTS_DIR = "elab/assets/westlake/o1_usd"
    
    if not os.path.exists(VARIANTS_DIR):
        print(f"[ERROR] Directory not found: {VARIANTS_DIR}")
        return

    files = [f for f in os.listdir(VARIANTS_DIR) if f.startswith("o1_var_") and f.endswith(".usd")]
    files.sort()

    print(f"\n[INFO] Found {len(files)} variants in {VARIANTS_DIR}")
    print("-" * 80)
    print(f"{'Filename':<20} | {'Scale (X, Y, Z)':<30} | {'SelfCollision'}")
    print("-" * 80)

    scales = []
    
    for f in files:
        path = os.path.join(VARIANTS_DIR, f)
        stage = Usd.Stage.Open(path)
        
        # 1. 获取 Root Prim
        root = stage.GetDefaultPrim()
        if not root:
             for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Xform):
                    root = prim
                    break
        
        # 2. 检查 Scale
        scale_val = "None"
        xform = UsdGeom.Xformable(root)
        for op in xform.GetOrderedXformOps():
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                val = op.Get()
                # 格式化打印
                scale_val = f"({val[0]:.2f}, {val[1]:.2f}, {val[2]:.2f})"
                scales.append(str(val)) # 存原始值用于去重
                break
                
        # 3. 检查 Self Collision (PhysxSchema)
        self_col = "Not Set"
        if root.HasAPI(PhysxSchema.PhysxArticulationAPI):
            api = PhysxSchema.PhysxArticulationAPI(root)
            attr = api.GetEnabledSelfCollisionsAttr()
            if attr.IsValid():
                self_col = str(attr.Get()) # 应该是 False
        
        print(f"{f:<20} | {scale_val:<30} | {self_col}")

    # 总结
    print("-" * 80)
    if len(files) > 0:
        unique_scales = set(scales)
        print(f"Total Files: {len(files)}")
        print(f"Unique Scales: {len(unique_scales)}")
        
        if len(files) == len(unique_scales):
             print("\n[RESULT] ✅ 通过：所有变体均不相同，且生成成功。")
        else:
             print("\n[RESULT] ⚠️ 警告：存在重复的 Scale，请检查生成脚本。")
             
        # 检查自碰撞是否全为 False
        # 这里只是简单打印，肉眼确认即可

if __name__ == "__main__":
    try:
        check_variants()
    finally:
        simulation_app.close()