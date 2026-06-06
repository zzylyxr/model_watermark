"""BCE 水印损失、SSIM 损失（隐蔽性评估用）和余弦相似度负样本损失"""

import torch
import torch.nn.functional as F


def bce_watermark_loss(pred, target):
    """二元交叉熵水印损失

    直接约束 sigmoid 后的激活值接近 0 或 1，与 BER 评估指标一致。
    参考 DeepSigns (AAAI'19) 和 Uchida et al. (ACM MM'17) 的做法。

    Args:
        pred: 预测激活图 (B, 1, H, W) 或 (B, H, W)，已经过 sigmoid
        target: 目标水印图案 (H, W)，值为 0.0 或 1.0

    Returns:
        标量损失值
    """
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    target_expanded = target.unsqueeze(0).unsqueeze(0).expand_as(pred)
    bce = F.binary_cross_entropy(pred, target_expanded)
    return bce


def _gaussian_kernel_1d(size, sigma):
    """生成一维高斯核"""
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _gaussian_kernel_2d(size, sigma, channels):
    """生成二维高斯核，用于 SSIM 计算"""
    k1d = _gaussian_kernel_1d(size, sigma)
    k2d = k1d.unsqueeze(1) @ k1d.unsqueeze(0)  # (size, size)
    kernel = k2d.expand(channels, 1, size, size).contiguous()
    return kernel


def ssim_loss(pred, target, data_range=1.0, kernel_size=3, sigma=1.5):
    """计算 SSIM 损失 = 1 - SSIM

    注意：对于 8x8 等小尺寸特征图，kernel_size 设为 3 以避免核大于特征图的问题。

    Args:
        pred: 预测激活图 (B, 1, H, W)，已经过 sigmoid
        target: 目标水印图案 (B, 1, H, W) 或 (1, 1, H, W)
        data_range: 数据范围
        kernel_size: 高斯核大小（默认 3，适配 8x8 特征图）
        sigma: 高斯核标准差

    Returns:
        标量损失值
    """
    C = pred.shape[1]
    kernel = _gaussian_kernel_2d(kernel_size, sigma, C).to(pred.device, pred.dtype)

    # 填充
    pad = kernel_size // 2

    mu1 = F.conv2d(pred, kernel, padding=pad, groups=C)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=C)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred ** 2, kernel, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(target ** 2, kernel, padding=pad, groups=C) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=pad, groups=C) - mu1_mu2

    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

    ssim_val = ssim_map.mean()
    return 1.0 - ssim_val


def negative_cosine_loss(activation, watermark, tau=0.3):
    """余弦相似度负样本铰链损失

    对正常样本的激活图施加约束，使其与水印图案的余弦相似度不超过阈值 tau。

    Args:
        activation: 正常样本的归一化激活图 (B, H, W)，已经过 sigmoid
        watermark: 水印图案 (H, W)，值为 0/1
        tau: 余弦相似度阈值

    Returns:
        标量损失值
    """
    B = activation.shape[0]
    # 展平
    act_flat = activation.view(B, -1)  # (B, H*W)
    wm_flat = watermark.view(1, -1).expand(B, -1)  # (B, H*W)

    # 余弦相似度
    cos_sim = F.cosine_similarity(act_flat, wm_flat, dim=1)  # (B,)

    # 铰链损失：仅当相似度超过 tau 时惩罚
    loss = torch.clamp(cos_sim - tau, min=0.0).mean()
    return loss
