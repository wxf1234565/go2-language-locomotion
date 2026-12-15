"""
env.py -- MuJoCo environment wrapper.

Loads the model, builds the 45-d observation, and advances the simulation.
This module must not touch CUDA: mixing MuJoCo (OSMesa GL) and CUDA in one
process causes a segfault without a traceback.
"""
import numpy as np

from . import config as C


def make_env(terrain: str = "flat.xml"):
    """创建 MuJoCo 环境和数据"""
    import mujoco
    xml = C.GO2_XML_DIR / terrain
    if not xml.exists():
        raise FileNotFoundError(
            f"地形文件不存在：{xml}\n"
            f"请检查 third_party/go2_rl_gym 是否已 clone，"
            f"或设置环境变量 GO2_RL_GYM")
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    m.opt.timestep = C.SIM_DT
    mujoco.mj_forward(m, d)
    return m, d


def reset_pose(m, d):
    """重置到默认站姿"""
    import mujoco
    d.qpos[:] = m.qpos0
    d.qpos[2] = 0.42
    d.qpos[3:7] = [1, 0, 0, 0]        # 单位四元数
    d.qpos[7:] = C.DEFAULT_ANGLES
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


def gravity_orientation(q):
    """四元数 → 投影重力（体坐标系）"""
    qw, qx, qy, qz = q
    return np.array([2 * (-qz * qx + qw * qy),
                     -2 * (qz * qy + qw * qx),
                     1 - 2 * (qw * qw + qz * qz)], np.float32)


def is_fallen(m, d, tilt_z=-0.5):
    """摔倒判定，对齐官方 Isaac Gym 终止条件 terminate_after_contacts_on=["base"]。

    URDF 中 base 只有一个 box 碰撞体（0.3762x0.0935x0.114）；Head_upper /
    Head_lower 是 dont_collapse="true" 的独立刚体，在 Isaac 训练里不属于
    base。MuJoCo XML 把 head 合并进了 base（base_cyl1 / base_sphere1），
    所以这里只认 base_box 的接触（法向力 > 1 N），不认 head 的擦碰。

    另加倾角兜底：投影重力 z > -0.5（倾角 > ~60°）。实测地形上两者几乎
    同时触发（相差 0.1-0.5 s）。
    """
    import mujoco
    base_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    f = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = m.geom_bodyid[c.geom1]
        b2 = m.geom_bodyid[c.geom2]
        if (b1 == base_id and b2 == 0) or (b2 == base_id and b1 == 0):
            g = c.geom1 if b1 == base_id else c.geom2
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if name != "base_box":
                continue
            mujoco.mj_contactForce(m, d, i, f)
            if abs(f[0]) > 1.0:
                return True
    return gravity_orientation(d.qpos[3:7])[2] > tilt_z


def quat_rotate_inverse(q, v):
    """四元数逆旋转：世界速度 → 体坐标速度"""
    qw = q[0]
    qv = np.array(q[1:4])
    return (v * (2 * qw * qw - 1)
            - np.cross(qv, v) * qw * 2
            + qv * (np.dot(qv, v) * 2))


def build_obs45(d, cmd, last_action):
    """构建 45 维单帧观测

    [0:3]   角速度 × 0.25
    [3:6]   投影重力
    [6:9]   指令 × [2, 2, 0.25]
    [9:21]  关节位置偏差
    [21:33] 关节速度 × 0.05
    [33:45] 上一步动作
    """
    obs = np.zeros(C.OBS_DIM, np.float32)
    obs[0:3] = d.qvel[3:6] * C.ANG_VEL_SCALE
    obs[3:6] = gravity_orientation(d.qpos[3:7])
    obs[6:9] = np.asarray(cmd, np.float32) * np.array(C.CMD_SCALE, np.float32)
    obs[9:21] = d.qpos[7:] - np.array(C.DEFAULT_ANGLES, np.float32)
    obs[21:33] = d.qvel[6:] * C.DOF_VEL_SCALE
    obs[33:45] = last_action
    return obs


def joint_remap():
    """返回 (model→mujoco, mujoco→model) 索引"""
    mj = C.MUJOCO_JOINT_NAMES
    mn = C.MODEL_JOINT_NAMES
    return ([mn.index(j) for j in mj], [mj.index(j) for j in mn])


def step_pd(m, d, action, kps=None, kds=None):
    """用 PD 控制推进一个控制周期（10 个仿真步）"""
    import mujoco
    kps = C.KPS if kps is None else kps
    kds = C.KDS if kds is None else kds
    target = np.asarray(action, np.float32) * C.ACTION_SCALE \
        + np.array(C.DEFAULT_ANGLES, np.float32)
    for _ in range(C.CONTROL_DECIM):
        d.ctrl[:] = (target - d.qpos[7:]) * kps - d.qvel[6:] * kds
        mujoco.mj_step(m, d)
    return target


def body_velocity(d):
    """体坐标系线速度、角速度"""
    v = quat_rotate_inverse(d.qpos[3:7], d.qvel[:3])
    w = quat_rotate_inverse(d.qpos[3:7], d.qvel[3:6])
    return v, w
