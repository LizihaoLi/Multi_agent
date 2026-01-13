# elab/tools/generate_variants.py
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import shutil
import glob
import numpy as np
from pxr import Usd, UsdGeom, Gf, UsdPhysics, PhysxSchema

def generate_variants(base_usd_path, output_dir, num_variants=32):
    if not os.path.exists(base_usd_path):
        print(f"[FATAL] Source not found: {base_usd_path}")
        return
    
    if not os.path.exists(output_dir): os.makedirs(output_dir)
    
    for f in glob.glob(os.path.join(output_dir, "o1_var_*.usd")):
        try: os.remove(f)
        except: pass
        
    print(f"[INFO] Generating from: {base_usd_path}")
    
    # scale_range = (0.85, 1.15) 
    scale_range = (0.55, 2.05) 
    
    for i in range(num_variants):
        variant_filename = f"o1_var_{i:03d}.usd"
        save_path = os.path.join(output_dir, variant_filename)
        
        shutil.copyfile(base_usd_path, save_path)
        
        stage = Usd.Stage.Open(save_path)
        
        default_prim = stage.GetDefaultPrim()
        if not default_prim:
             for prim in stage.Traverse():
                if prim.IsA(UsdGeom.Xform):
                    default_prim = prim
                    stage.SetDefaultPrim(prim)
                    break

        articulation_prim = None
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                articulation_prim = prim
                break
        
        if not articulation_prim:
            articulation_prim = default_prim
            UsdPhysics.ArticulationRootAPI.Apply(articulation_prim)

        physx_api = PhysxSchema.PhysxArticulationAPI.Apply(articulation_prim)
        physx_api.CreateEnabledSelfCollisionsAttr(False)

        apply_count = 0
        for prim in stage.Traverse():
            name = prim.GetName()
            path = prim.GetPath().pathString.lower()
            
            is_link_name = (name == "pelvis") or (name.endswith("_link"))
            is_safe_path = ("visual" not in path) and ("collision" not in path) and ("mesh" not in path)
            
            if is_link_name and is_safe_path:
                if not prim.HasAPI(PhysxSchema.PhysxContactReportAPI):
                    PhysxSchema.PhysxContactReportAPI.Apply(prim)
                    apply_count += 1
        
        scale_val = np.random.uniform(scale_range[0], scale_range[1])
        scale_vec = Gf.Vec3d(scale_val, scale_val, scale_val)
        
        xform = UsdGeom.Xformable(default_prim)
        xform.ClearXformOpOrder()
        scale_op = xform.AddScaleOp(precision=UsdGeom.XformOp.PrecisionDouble)
        scale_op.Set(scale_vec)
        
        stage.GetRootLayer().Save()

    print(f"[SUCCESS] Generated {num_variants} variants (Safe Mode).")

if __name__ == "__main__":
    INPUT_USD = "elab/assets/westlake/o1_usd/o1.usd"
    OUTPUT_DIR = os.path.dirname(INPUT_USD)
    try:
        generate_variants(INPUT_USD, OUTPUT_DIR, num_variants=32)
    finally:
        simulation_app.close()