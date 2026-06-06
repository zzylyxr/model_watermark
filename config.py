"""集中管理所有超参数、路径、固定种子"""

import torch
import os

# ============ 随机种子 ============
SEED = 42

# ============ 路径 ============
DATA_ROOT = './data'
CHECKPOINT_DIR = './checkpoints'
LOG_DIR = './logs'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ============ 设备 ============
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============ 数据集 ============
VAL_SIZE = 5000          # 从原始训练集中划分的验证集大小
NUM_TRIGGER = 200        # 触发样本数量
TRIGGER_PER_CLASS = 20   # 每类触发样本数
TRIGGER_VAL_NUM = 50     # 触发验证样本数
TRIGGER_TEST_NUM = 100   # 触发测试样本数

# ============ 扰动参数 ============
EPSILON = 8 / 255        # L_inf 扰动上界

# ============ 水印图案 ============
WATERMARK_SHAPE = (8, 8)
WATERMARK_LETTER = 'Z'

# ============ 目标层 ============
TARGET_LAYER_NAME = 'layer3.1.conv2'  # ResNet-18 中 layer3 最后一个 BasicBlock 的 conv2，输出 8x8

# ============ 基准模型训练超参数 ============
BATCH_SIZE_BASELINE = 128
EPOCHS_BASELINE = 100
LR_BASELINE = 0.1
MOMENTUM_BASELINE = 0.9
WEIGHT_DECAY_BASELINE = 5e-4

# ============ 水印模型训练超参数 ============
BATCH_SIZE_WATERMARKED = 64
EPOCHS_WATERMARKED = 80
LR_WATERMARKED = 3e-4     # Adam
LAMBDA_WM = 0.1           # 水印损失权重
LAMBDA_NEG = 0.05         # 负样本约束权重
TAU = 0.3                 # 余弦相似度阈值
EVAL_INTERVAL = 5         # 每 N 个 epoch 评估一次

# ============ 早停条件 ============
BER_TRIGGER_THRESHOLD = 0.1    # 触发样本 BER 阈值（≤0.1 即提取错误率≤10%）
BER_NORMAL_THRESHOLD = 0.4     # 正常样本 BER 下界（≥0.4 即误提取率≥40%）
ACC_DROP_THRESHOLD = 0.01      # 准确率下降上界（1%）

# ============ 断点续训 ============
CHECKPOINT_INTERVAL = 10  # 每 N 个 epoch 保存一次完整 checkpoint（含优化器状态）
RESUME_TRAINING = True    # 是否自动从最新 checkpoint 恢复训练

# ============ 通道选择 ============
CHANNEL_SELECT_SAMPLES = 5000  # 用于统计通道激活值的样本数

# ============ 攻击参数 ============
# 微调攻击
FT_LEARNING_RATE = 0.001
FT_MOMENTUM = 0.9
FT_EPOCHS_LIST = [10, 20, 30]

# 剪枝攻击
PRUNING_RATIOS = [0.2, 0.4, 0.6, 0.8]

# 量化攻击
QUANT_CALIBRATION_SAMPLES = 500
