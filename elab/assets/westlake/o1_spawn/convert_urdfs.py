
import os
from tqdm import tqdm

# python elab/assets/convert_urdf.py resources/robots/g1/g1_29dof.urdf elab/assets/unitree/g1_usd/g1.usd --merge-joints --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none

for i in range(0, 128):
    urdf_file = f"sample_data/assets/o1/legs_spawn_urdf/legs_{i}.urdf"
    usd_file = f"sample_data/assets/o1/legs_spawn_usd/legs_{i}_usd/legs_{i}.usd"

    os.system(f"python elab/assets/convert_urdf.py {urdf_file} {usd_file} --merge-joints --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none")

    import time; time.sleep(0.01)


