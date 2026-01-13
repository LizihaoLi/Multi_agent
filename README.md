# EMAN-O1

# 训练模型
python elab/scripts/train.py --task=base.o1 --headless --experiment_name=o1_cmd --num_envs=2048 

# 导出模型
python elab/scripts/play.py --task=base.o1 --experiment_name=o1_cmd --num_envs=32 

# 转换模型
python .\elab\assets\convert_urdf.py .\resources\robots\test\g1_32dof.urdf .\elab\assets\westlake\o1_usd\o1.usd --merge-joints --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none

python .\elab\assets\convert_urdf.py .\resources\robots\test\g1_32dof.urdf .\elab\assets\westlake\o1_usd\o1.usd --joint-stiffness 0.0 --joint-damping 0.0 --joint-target-type none

--merge-joints 会把fixed部件合并

# 生成变体
python elab/tools/generate_variants.py

# TensorBoard
python -c "from tensorboard.main import run_main; run_main()" --logdir="C:\Users\wxyua\Downloads\tst\EMAN-O1\logs\o1_cmd\"

# 继续训练
python .\elab\scripts\train.py --task=base.o1 --headless --experiment_name=o1_cmd --num_envs=4096 --enable_amp --pin_memory  --resume --load_run=2025-12-16_16-33-28 

# 启动mujoco
python eman/g1m.py

# 加载policy
python eman/g1.py

# git
set http_proxy=http://127.0.0.1:7890 & set https_proxy=http://127.0.0.1:7890

git config --global https.proxy http://127.0.0.1:7890
git config --global http.proxy http://127.0.0.1:7890

git pull origin main

git status

git add . / git add generate_variants.py

git commit -m "修改说明"

git push origin main / git push