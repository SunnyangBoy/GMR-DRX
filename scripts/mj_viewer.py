import mujoco
import mujoco.viewer

# 加载模型（替换为你的 XML 文件路径）
model = mujoco.MjModel.from_xml_path("/home/liuc/repo/GMR_OMNI/GMR/assets/fourier_dr1/mjcf/dr1_v1_0_2.xml")
data = mujoco.MjData(model)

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