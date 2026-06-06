"""第一阶段：训练基准模型（无任何水印）"""

import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from config import (
    SEED, DATA_ROOT, CHECKPOINT_DIR, DEVICE,
    BATCH_SIZE_BASELINE, EPOCHS_BASELINE, LR_BASELINE,
    MOMENTUM_BASELINE, WEIGHT_DECAY_BASELINE,
    CHANNEL_SELECT_SAMPLES, TARGET_LAYER_NAME,
    CHECKPOINT_INTERVAL, RESUME_TRAINING,
)
from models.resnet_cifar import resnet18_cifar
from datasets.cifar10_split import get_cifar10_splits, set_seed


def select_watermark_channel(model, train_dataset, num_samples=CHANNEL_SELECT_SAMPLES, device=DEVICE):
    """从基准模型中选择平均激活值最小的通道作为水印通道

    Args:
        model: 基准模型
        train_dataset: 训练集
        num_samples: 用于统计的样本数
        device: 设备

    Returns:
        channel_idx: 选中的通道索引
        avg_activations: 各通道平均激活值数组
    """
    model.eval()
    model.register_target_layer_hook(TARGET_LAYER_NAME)

    # 随机选取样本
    indices = torch.randperm(len(train_dataset))[:num_samples].tolist()

    # 简单 transform（仅 ToTensor）
    eval_transform = transforms.Compose([transforms.ToTensor()])

    channel_sums = None
    count = 0

    with torch.no_grad():
        for idx in indices:
            img, _ = train_dataset[idx]
            if isinstance(img, torch.Tensor):
                img = img.unsqueeze(0).to(device)
            else:
                img = eval_transform(img).unsqueeze(0).to(device)

            _ = model(img)
            feature = model.target_feature  # (1, C, H, W)
            # 空间维度平均
            spatial_mean = feature.mean(dim=(2, 3)).squeeze(0)  # (C,)

            if channel_sums is None:
                channel_sums = spatial_mean.cpu()
            else:
                channel_sums += spatial_mean.cpu()
            count += 1

    avg_activations = channel_sums / count
    channel_idx = avg_activations.argmin().item()

    return channel_idx, avg_activations.numpy()


def train_baseline():
    """训练基准模型并选择水印通道"""
    set_seed(SEED)

    print("=" * 60)
    print("第一阶段：训练基准模型")
    print("=" * 60)

    # 数据准备
    train_dataset, val_dataset, test_dataset = get_cifar10_splits()

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE_BASELINE,
                              shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE_BASELINE,
                            shuffle=False, num_workers=2, pin_memory=True)

    # 模型
    model = resnet18_cifar(num_classes=10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR_BASELINE,
                                momentum=MOMENTUM_BASELINE, weight_decay=WEIGHT_DECAY_BASELINE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_BASELINE)

    best_val_acc = 0.0
    log_rows = []
    start_epoch = 0

    # 断点续训：检测是否存在 checkpoint
    ckpt_path = os.path.join(CHECKPOINT_DIR, 'baseline_checkpoint.pth')
    if RESUME_TRAINING and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, weights_only=False, map_location=DEVICE)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        best_val_acc = ckpt['best_val_acc']
        start_epoch = ckpt['epoch']
        log_rows = ckpt.get('log_rows', [])
        print(f"从 epoch {start_epoch} 恢复训练 (best_val_acc: {best_val_acc:.4f})")

    for epoch in range(start_epoch, EPOCHS_BASELINE):
        # 训练
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = correct / total
        avg_loss = running_loss / len(train_loader)
        scheduler.step()

        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc = val_correct / val_total

        # 记录日志
        log_rows.append({
            'epoch': epoch + 1,
            'train_loss': avg_loss,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'lr': optimizer.param_groups[0]['lr'],
        })

        print(f"Epoch [{epoch+1}/{EPOCHS_BASELINE}] "
              f"Loss: {avg_loss:.4f} Train Acc: {train_acc:.4f} Val Acc: {val_acc:.4f}")

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'baseline.pth'))
            print(f"  -> 保存最佳模型 (Val Acc: {val_acc:.4f})")

        # 定期保存完整 checkpoint（用于断点续训）
        if (epoch + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_val_acc': best_val_acc,
                'log_rows': log_rows,
            }, ckpt_path)
            print(f"  -> 保存训练 checkpoint (epoch {epoch + 1})")

    # 加载最佳模型
    model.load_state_dict(torch.load(os.path.join(CHECKPOINT_DIR, 'baseline.pth'), weights_only=True))
    print(f"\n基准模型最佳验证准确率: {best_val_acc:.4f}")

    # 训练完成，删除 checkpoint 文件（避免下次误恢复）
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print("已清理训练 checkpoint 文件")

    # 通道选择
    print("\n正在进行通道选择...")
    channel_idx, avg_activations = select_watermark_channel(model, train_dataset)

    # 保存通道索引
    with open(os.path.join(CHECKPOINT_DIR, 'channel_idx.txt'), 'w') as f:
        f.write(str(channel_idx))
    print(f"选择的水印通道索引: {channel_idx} (平均激活值: {avg_activations[channel_idx]:.6f})")

    # 保存训练日志
    log_path = os.path.join(CHECKPOINT_DIR, 'baseline_log.csv')
    with open(log_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'train_acc', 'val_acc', 'lr'])
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"训练日志已保存到 {log_path}")
    return model, channel_idx


if __name__ == '__main__':
    train_baseline()
