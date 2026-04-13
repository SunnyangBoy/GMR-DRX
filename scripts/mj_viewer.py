import mujoco
import mujoco.viewer

# 加载模型（替换为你的 XML 文件路径）
model = mujoco.MjModel.from_xml_path("/home/liuc/repo/GMR_OMNI/GMR/assets/fourier_dr1/mjcf/dr1_v1_0_2.xml")
data = mujoco.MjData(model)


# 获取模型中所有关节的名称
joint_names = [model.joint(i).name for i in range(model.njnt)]

# 将所有关节的位置 (qpos) 设置为 0
for joint_name in joint_names:
    joint_id = model.joint(joint_name).id
    # 关节位置在 data.qpos 中的起始索引
    joint_adr = model.jnt_qposadr[joint_id]
    # 每个关节的自由度（例如，hinge 关节为 1，ball 关节为 3）
    joint_dof = model.jnt_dofadr[joint_id+1] - model.jnt_dofadr[joint_id] if joint_id+1 < model.njnt else model.nv - model.jnt_dofadr[joint_id]
    # 将该关节对应的所有 qpos 值设置为 0
    data.qpos[joint_adr:joint_adr + joint_dof] = 0.0

# 执行前向运动学，根据新的 qpos 更新所有几何体的位置和姿态
mujoco.mj_forward(model, data)



# 使用 launch_passive 启动查看器，获得一个句柄
with mujoco.viewer.launch_passive(model, data) as viewer:
    # 开启坐标系显示：1 = 显示 body frames，2 = 显示所有 frames
    viewer.opt.frame = 1

    # 模拟循环，保持窗口运行
    while viewer.is_running():
        # 执行一步仿真（如果只是静态查看，可以注释掉这行）
        # mujoco.mj_step(model, data)

        # 更新查看器中的模型与数据
        viewer.sync()

        # 可选：处理键盘输入等（此处省略）