"""水印图案生成、验证（BER, IoU, 二值化）"""

import torch
import numpy as np


def generate_watermark_pattern(shape=(8, 8), letter='Z'):
    """生成二值水印图案

    Args:
        shape: 图案尺寸 (H, W)
        letter: 要嵌入的字母

    Returns:
        pattern: torch.FloatTensor，形状 (H, W)，值为 0.0 或 1.0
    """
    H, W = shape
    pattern = torch.zeros(H, W, dtype=torch.float32)

    if letter == 'Z':
        # 手动绘制 8x8 的字母 Z
        # 顶行
        pattern[0, :] = 1.0
        # 底行
        pattern[H - 1, :] = 1.0
        # 对角线：从右上到左下
        for i in range(H):
            j = W - 1 - i
            if 0 <= j < W:
                pattern[i, j] = 1.0
    else:
        # 其他字母可用 PIL 扩展，这里提供简单 fallback
        raise ValueError(f"Letter '{letter}' is not supported yet. Only 'Z' is implemented.")

    return pattern


def binarize(activation, threshold=0.5):
    """对 sigmoid 后的激活图进行二值化

    Args:
        activation: 归一化激活图 (B, H, W) 或 (H, W)
        threshold: 二值化阈值

    Returns:
        二值化后的张量，值为 0 或 1
    """
    return (activation >= threshold).float()


def compute_iou(pred_bin, target_bin):
    """计算二值图之间的 IoU

    Args:
        pred_bin: 预测二值图 (H, W) 或 (B, H, W)
        target_bin: 目标二值图 (H, W)

    Returns:
        IoU 标量（若输入为 batch 则返回平均 IoU）
    """
    if pred_bin.dim() == 2:
        intersection = (pred_bin * target_bin).sum()
        union = ((pred_bin + target_bin) >= 1).float().sum()
        if union == 0:
            return torch.tensor(0.0)
        return intersection / union
    elif pred_bin.dim() == 3:
        # batch 模式
        B = pred_bin.shape[0]
        ious = []
        for i in range(B):
            intersection = (pred_bin[i] * target_bin).sum()
            union = ((pred_bin[i] + target_bin) >= 1).float().sum()
            if union == 0:
                ious.append(torch.tensor(0.0))
            else:
                ious.append(intersection / union)
        return torch.stack(ious).mean()
    else:
        raise ValueError(f"Unsupported tensor dimension: {pred_bin.dim()}")


def compute_ber(pred_bin, target_bin):
    """计算比特错误率 (Bit Error Rate)

    评估提取水印与目标水印之间的比特差异比例。
    BER = 0 表示完美提取，BER = 0.5 表示与随机猜测无异。

    Args:
        pred_bin: 预测二值图 (H, W) 或 (B, H, W)
        target_bin: 目标二值图 (H, W)

    Returns:
        BER 标量
    """
    if pred_bin.dim() == 2:
        total_bits = target_bin.numel()
        error_bits = (pred_bin != target_bin).sum().float()
        return error_bits / total_bits
    elif pred_bin.dim() == 3:
        B = pred_bin.shape[0]
        total_bits = target_bin.numel()
        bers = []
        for i in range(B):
            error_bits = (pred_bin[i] != target_bin).sum().float()
            bers.append(error_bits / total_bits)
        return torch.stack(bers).mean()
    else:
        raise ValueError(f"Unsupported tensor dimension: {pred_bin.dim()}")


def compute_pixel_accuracy(pred_bin, target_bin):
    """计算像素级准确率

    Args:
        pred_bin: 预测二值图 (H, W) 或 (B, H, W)
        target_bin: 目标二值图 (H, W)

    Returns:
        像素准确率标量
    """
    if pred_bin.dim() == 2:
        return (pred_bin == target_bin).float().mean()
    elif pred_bin.dim() == 3:
        B = pred_bin.shape[0]
        accs = []
        for i in range(B):
            accs.append((pred_bin[i] == target_bin).float().mean())
        return torch.stack(accs).mean()
    else:
        raise ValueError(f"Unsupported tensor dimension: {pred_bin.dim()}")
