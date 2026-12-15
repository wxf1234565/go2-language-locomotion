"""
go2-loco —— 文本指令驱动机器狗

模块说明：
    config      全局配置
    env         MuJoCo 封装（不碰 CUDA）
    text_command  文本 → cmd
    policy      Flow Matching 策略
    collect     教师数据采集
    train_*     训练
    evaluate    评测
    demo        演示/录像
    streaming   流式控制
"""

__version__ = "1.0.0"
