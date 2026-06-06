"""第二阶段：训练带水印的模型"""

import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import (
    SEED, CHECKPOINT_DIR, DEVICE,
    BATCH_SIZE_WATERMARKED, EPOCHS_WATERMARKED, LR_WATERMARKED,
    LAMBDA_WM, LAMBDA_NEG, TAU, EVAL_INTERVAL,
    BER_TRIGGER_THRESHOLD, BER_NORMAL_THRESHOLD, ACC_DROP_THRESHOLD,
    TARGET_LAYER_NAME, WATERMARK_SHAPE,
    CHECKPOINT_INTERVAL, RESUME_TRAINING,
)
from models.resnet_cifar import resnet18_cifar
from datasets.cifar10_split import (
    get_cifar10_splits, build_trigger_set, build_trigger_val_test, get_normal_subset, set_seed
)
from utils.losses import bce_watermark_loss, negative_cosine_loss
from utils.watermark_utils import generate_watermark_pattern, binarize, compute_ber, compute_iou


def evaluate_watermark(model, trigger_loader, normal_loader, channel_idx, watermark_pattern, device):
    """评估触发样本和正常样本的 BER 与 IoU

    Returns:
        trigger_ber: 触发样本平均 BER
        normal_ber: 正常样本平均 BER
        trigger_iou: 触发样本平均 IoU（辅助）
        normal_iou: 正常样本平均 IoU（辅助）
    """
    model.eval()
    watermark_pattern = watermark_pattern.to(device)

    trigger_bers, trigger_ious = [], []
    with torch.no_grad():
        for images, _ in trigger_loader:
            images = images.to(device)
            _ = model(images)
            feature = model.target_feature
            act = torch.sigmoid(feature[:, channel_idx, :, :])
            pred_bin = binarize(act)
            ber = compute_ber(pred_bin, watermark_pattern)
            iou = compute_iou(pred_bin, watermark_pattern)
            trigger_bers.append(ber.item() if isinstance(ber, torch.Tensor) else ber)
            trigger_ious.append(iou.item() if isinstance(iou, torch.Tensor) else iou)

    avg_trigger_ber = sum(trigger_bers) / len(trigger_bers) if trigger_bers else 1.0
    avg_trigger_iou = sum(trigger_ious) / len(trigger_ious) if trigger_ious else 0.0

    normal_bers, normal_ious = [], []
    with torch.no_grad():
        for images, _ in normal_loader:
            images = images.to(device)
            _ = model(images)
            feature = model.target_feature
            act = torch.sigmoid(feature[:, channel_idx, :, :])
            pred_bin = binarize(act)
            ber = compute_ber(pred_bin, watermark_pattern)
            iou = compute_iou(pred_bin, watermark_pattern)
            normal_bers.append(ber.item() if isinstance(ber, torch.Tensor) else ber)
            normal_ious.append(iou.item() if isinstance(iou, torch.Tensor) else iou)

    avg_normal_ber = sum(normal_bers) / len(normal_bers) if normal_bers else 1.0
    avg_normal_iou = sum(normal_ious) / len(normal_ious) if normal_ious else 0.0

    return avg_trigger_ber, avg_normal_ber, avg_trigger_iou, avg_normal_iou


def evaluate_accuracy(model, test_loader, device):
    """在测试集上计算准确率"""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return correct / total


def train_watermarked():
    """训练带水印的模型"""
    set_seed(SEED)

    print("=" * 60)
    print("第二阶段：训练带水印的模型")
    print("=" * 60)

    # 加载基准模型权重和通道索引
    baseline_path = os.path.join(CHECKPOINT_DIR, 'baseline.pth')
    channel_path = os.path.join(CHECKPOINT_DIR, 'channel_idx.txt')

    if not os.path.exists(baseline_path) or not os.path.exists(channel_path):
        print("错误：请先运行 train_baseline.py 训练基准模型！")
        return

    with open(channel_path, 'r') as f:
        channel_idx = int(f.read().strip())

    print(f"水印通道索引: {channel_idx}")

    # 数据准备
    train_dataset, val_dataset, test_dataset = get_cifar10_splits()

    # 构造触发样本
    trigger_dataset, delta_fix, trigger_indices = build_trigger_set(train_dataset)
    trigger_val_dataset, trigger_test_dataset = build_trigger_val_test(val_dataset, test_dataset, delta_fix)

    # 正常样本集（排除触发样本原图）
    normal_train_dataset = get_normal_subset(train_dataset, trigger_indices)

    print(f"正常训练样本: {len(normal_train_dataset)}, 触发训练样本: {len(trigger_dataset)}")
    print(f"触发验证样本: {len(trigger_val_dataset)}, 触发测试样本: {len(trigger_test_dataset)}")

    # 保存固定扰动
    torch.save(delta_fix, os.path.join(CHECKPOINT_DIR, 'delta_fix.pt'))

    # 生成水印图案
    watermark_pattern = generate_watermark_pattern(WATERMARK_SHAPE)
    torch.save(watermark_pattern, os.path.join(CHECKPOINT_DIR, 'watermark_pattern.pt'))
    print(f"水印图案形状: {watermark_pattern.shape}")

    # 数据加载器
    normal_loader = DataLoader(normal_train_dataset, batch_size=BATCH_SIZE_WATERMARKED // 2,
                               shuffle=True, num_workers=2, pin_memory=True)
    trigger_loader = DataLoader(trigger_dataset, batch_size=BATCH_SIZE_WATERMARKED // 2,
                                shuffle=True, num_workers=2, pin_memory=True)
    trigger_val_loader = DataLoader(trigger_val_dataset, batch_size=64, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2)

    # 模型
    model = resnet18_cifar(num_classes=10).to(DEVICE)
    model.load_state_dict(torch.load(baseline_path, weights_only=True))
    model.register_target_layer_hook(TARGET_LAYER_NAME)

    # 先获取基准模型准确率
    baseline_acc = evaluate_accuracy(model, test_loader, DEVICE)
    print(f"基准模型测试准确率: {baseline_acc:.4f}")

    # 优化器和损失
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_WATERMARKED)
    criterion = nn.CrossEntropyLoss()

    best_ber = 1.0
    log_rows = []
    early_stop = False
    start_epoch = 0

    ckpt_path = os.path.join(CHECKPOINT_DIR, 'watermarked_checkpoint.pth')
    if RESUME_TRAINING and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        # 兼容旧格式 checkpoint（v6 用 best_iou，v8 用 best_ber）
        best_ber = ckpt.get('best_ber', 1.0)
        baseline_acc = ckpt.get('baseline_acc', baseline_acc)
        start_epoch = ckpt.get('epoch', 0)
        log_rows = ckpt.get('log_rows', [])
        print(f"从 epoch {start_epoch} 恢复训练 (best_ber: {best_ber:.4f}, baseline_acc: {baseline_acc:.4f})")

    for epoch in range(start_epoch, EPOCHS_WATERMARKED):
        model.train()
        running_loss = 0.0
        ce_loss_sum = 0.0
        wm_loss_sum = 0.0
        neg_loss_sum = 0.0
        num_batches = 0

        # 使用混合采样
        normal_iter = iter(normal_loader)
        trigger_iter = iter(trigger_loader)

        num_steps = max(len(normal_loader), len(trigger_loader))

        for step in range(num_steps):
            # 获取正常样本
            try:
                normal_images, normal_labels = next(normal_iter)
            except StopIteration:
                normal_iter = iter(normal_loader)
                normal_images, normal_labels = next(normal_iter)

            # 获取触发样本
            try:
                trigger_images, trigger_labels = next(trigger_iter)
            except StopIteration:
                trigger_iter = iter(trigger_loader)
                trigger_images, trigger_labels = next(trigger_iter)

            # 拼接
            images = torch.cat([normal_images, trigger_images], dim=0).to(DEVICE)
            labels = torch.cat([normal_labels, trigger_labels], dim=0).to(DEVICE)

            batch_size = images.size(0)
            half = normal_images.size(0)

            optimizer.zero_grad()

            # 前向传播
            outputs = model(images)
            feature = model.target_feature  # (B, C, H, W)

            # 分类损失
            ce_loss = criterion(outputs, labels)

            # 水印损失（仅触发样本）
            trigger_act = torch.sigmoid(feature[half:, channel_idx, :, :])  # (B/2, H, W)
            wm_loss = bce_watermark_loss(trigger_act, watermark_pattern.to(DEVICE))

            # 负样本约束（仅正常样本）
            normal_act = torch.sigmoid(feature[:half, channel_idx, :, :])  # (B/2, H, W)
            neg_loss = negative_cosine_loss(normal_act, watermark_pattern.to(DEVICE), tau=TAU)

            # 总损失
            total_loss = ce_loss + LAMBDA_WM * wm_loss + LAMBDA_NEG * neg_loss

            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            ce_loss_sum += ce_loss.item()
            wm_loss_sum += wm_loss.item()
            neg_loss_sum += neg_loss.item()
            num_batches += 1

        # Epoch 统计
        avg_total = running_loss / num_batches
        avg_ce = ce_loss_sum / num_batches
        avg_wm = wm_loss_sum / num_batches
        avg_neg = neg_loss_sum / num_batches

        print(f"Epoch [{epoch+1}/{EPOCHS_WATERMARKED}] "
              f"Total: {avg_total:.4f} CE: {avg_ce:.4f} WM: {avg_wm:.4f} Neg: {avg_neg:.4f}")

        # 定期评估
        trigger_ber = 1.0
        normal_ber = 1.0
        trigger_iou = 0.0
        normal_iou = 0.0
        test_acc = 0.0

        if (epoch + 1) % EVAL_INTERVAL == 0 or epoch == 0:
            trigger_ber, normal_ber, trigger_iou, normal_iou = evaluate_watermark(
                model, trigger_val_loader, val_loader, channel_idx, watermark_pattern, DEVICE
            )
            test_acc = evaluate_accuracy(model, test_loader, DEVICE)
            acc_drop = baseline_acc - test_acc

            print(f"  [评估] 触发BER: {trigger_ber:.4f} 正常BER: {normal_ber:.4f} "
                  f"触发IoU: {trigger_iou:.4f} 正常IoU: {normal_iou:.4f} "
                  f"测试Acc: {test_acc:.4f} Acc下降: {acc_drop:.4f}")

            if (trigger_ber <= BER_TRIGGER_THRESHOLD and
                    normal_ber >= BER_NORMAL_THRESHOLD and
                    acc_drop <= ACC_DROP_THRESHOLD):
                print("  -> 早停条件满足！水印嵌入成功！")
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'watermarked.pth'))
                print(f"  -> 保存水印模型 (触发BER: {trigger_ber:.4f}, 正常BER: {normal_ber:.4f})")
                early_stop = True

            if not early_stop and trigger_ber < best_ber and normal_ber > 0.3:
                best_ber = trigger_ber
                torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'watermarked.pth'))
                print(f"  -> 保存最佳水印模型 (触发BER: {trigger_ber:.4f})")

        # 记录日志
        log_rows.append({
            'epoch': epoch + 1,
            'total_loss': avg_total,
            'ce_loss': avg_ce,
            'wm_loss': avg_wm,
            'neg_loss': avg_neg,
            'trigger_ber': trigger_ber,
            'normal_ber': normal_ber,
            'trigger_iou': trigger_iou,
            'normal_iou': normal_iou,
            'test_acc': test_acc,
        })

        # 定期保存完整 checkpoint（用于断点续训）
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_ber': best_ber,
                'baseline_acc': baseline_acc,
                'log_rows': log_rows,
            }, ckpt_path)
            print(f"  -> 保存训练 checkpoint (epoch {epoch + 1})")

        if early_stop:
            break

    # 如果没有早停，保存最后一个 epoch 的模型
    if not early_stop:
        torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'watermarked.pth'))
        print("未满足早停条件，保存最后一个 epoch 的模型。")

    # 训练完成，删除 checkpoint 文件（避免下次误恢复）
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print("已清理训练 checkpoint 文件")

    # 保存训练日志
    log_path = os.path.join(CHECKPOINT_DIR, 'watermarked_log.csv')
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'epoch', 'total_loss', 'ce_loss', 'wm_loss', 'neg_loss',
            'trigger_ber', 'normal_ber', 'trigger_iou', 'normal_iou', 'test_acc'
        ])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\n训练日志已保存到 {log_path}")
    print("第二阶段训练完成！")


if __name__ == '__main__':
    train_watermarked()
