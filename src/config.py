"""
config.py -- global configuration.

All environment and model constants live here. Environment parameters
(PD gains, action scale, observation scaling) must match the expert teacher;
they are taken from the teacher's deployment configuration.
"""
import os
from pathlib import Path

# ═══════════════════════════════════════════════════════
# 路径
# ═══════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results"

# 第三方仓库（需要用户自己 clone）
THIRD_PARTY = Path(os.environ.get("GO2_RL_GYM", ROOT / "third_party" / "go2_rl_gym"))
GO2_XML_DIR = THIRD_PARTY / "resources" / "robots" / "go2"

# 教师模型（第三方，不随仓库分发）
TEACHER_PT = os.environ.get(
    "GO2_TEACHER",
    str(THIRD_PARTY / "deploy" / "pre_train" / "go2"
        / "go2_moe_cts_high_slope_thre_164k_0.6715.pt"))

# 语言编码器（用户自行下载）
BGE_BASE = os.environ.get("BGE_BASE", str(MODEL_DIR / "bge-base-zh"))

# ═══════════════════════════════════════════════════════
# 环境参数（必须和教师一致，不能改）
# ═══════════════════════════════════════════════════════
KPS = 20.0              # PD 比例增益
KDS = 0.5               # PD 微分增益
ACTION_SCALE = 0.25     # 动作 → 关节目标角
SIM_DT = 0.002          # 仿真步长（500 Hz）
CONTROL_DECIM = 10      # 每 10 个仿真步 = 1 个策略步 → 50 Hz
CTRL_DT = SIM_DT * CONTROL_DECIM    # 0.02 s = 20 ms

DEFAULT_ANGLES = [
    0.1, 0.8, -1.5,     # FR
    -0.1, 0.8, -1.5,    # FL
    0.1, 1.0, -1.5,     # RR
    -0.1, 1.0, -1.5,    # RL
]

CMD_SCALE = [2.0, 2.0, 0.25]    # 观测里 cmd 的缩放
ANG_VEL_SCALE = 0.25
DOF_VEL_SCALE = 0.05

# 关节顺序映射（mujoco xml ↔ 模型输出）
MUJOCO_JOINT_NAMES = [
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
]
MODEL_JOINT_NAMES = [
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
]

# ═══════════════════════════════════════════════════════
# 模型参数
# ═══════════════════════════════════════════════════════
HISTORY_LEN = 10        # 观测历史帧数
OBS_DIM = 45            # 每帧维度
ACTION_DIM = 12         # 动作维度
COND_DIM = HISTORY_LEN * OBS_DIM     # 450

VX_MAX = 1.2
VY_MAX = 0.5
WZ_MAX = 1.0

# Flow Matching
FLOW_STEPS = 4          # Euler 积分步数

# ═══════════════════════════════════════════════════════
# 其他
# ═══════════════════════════════════════════════════════
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# mujoco 无窗口渲染（服务器/无显示器环境）
os.environ.setdefault("MUJOCO_GL", "osmesa")
