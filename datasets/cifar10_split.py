"""数据集划分（train/val/test），触发样本构造"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, Subset
from torchvision import datasets, transforms
from config import SEED, DATA_ROOT, VAL_SIZE, EPSILON, NUM_TRIGGER, TRIGGER_PER_CLASS


def set_seed(seed=SEED):
    """设置随机种子保证可复现"""
    torch.manual_seed(seed)
    np.random.seed(seed)


def get_cifar10_splits(data_root=DATA_ROOT, val_size=VAL_SIZE, seed=SEED):
    """从原始 CIFAR-10 训练集中划分训练集和验证集

    Args:
        data_root: 数据集存储路径
        val_size: 验证集大小（从 50000 中划分）
        seed: 随机种子

    Returns:
        train_dataset: 训练集（45000 张）
        val_dataset: 验证集（5000 张）
        test_dataset: 测试集（10000 张）
    """
    set_seed(seed)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    # 加载原始训练集和测试集
    full_train = datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root=data_root, train=False, download=True, transform=test_transform)

    # 类别均衡划分：每类抽 val_size/10 张到验证集
    num_classes = 10
    per_class_val = val_size // num_classes

    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(full_train), generator=g).tolist()

    # 按类别分组
    class_indices = {c: [] for c in range(num_classes)}
    for idx in indices:
        _, label = full_train[idx]
        class_indices[label].append(idx)

    val_indices = []
    train_indices = []
    for c in range(num_classes):
        val_indices.extend(class_indices[c][:per_class_val])
        train_indices.extend(class_indices[c][per_class_val:])

    # 验证集使用无增强的 transform
    val_dataset_raw = datasets.CIFAR10(root=data_root, train=True, download=True, transform=test_transform)
    train_dataset = Subset(full_train, train_indices)
    val_dataset = Subset(val_dataset_raw, val_indices)

    return train_dataset, val_dataset, test_dataset


def build_trigger_set(train_dataset, num_trigger=NUM_TRIGGER, epsilon=EPSILON, seed=SEED):
    """从训练集中构造触发样本集（固定扰动）

    Args:
        train_dataset: 训练集（Subset）
        num_trigger: 触发样本数量
        epsilon: 扰动上界
        seed: 随机种子

    Returns:
        trigger_dataset: TensorDataset，包含触发样本和标签
        delta_fix: 固定扰动张量 (3, 32, 32)
        trigger_original_indices: 触发样本在训练集中的原始索引列表
    """
    set_seed(seed)

    num_classes = 10
    per_class = num_trigger // num_classes

    # 按类别分组
    class_indices = {c: [] for c in range(num_classes)}
    for idx in range(len(train_dataset)):
        _, label = train_dataset[idx]
        class_indices[label].append(idx)

    # 每类随机选 per_class 张
    trigger_original_indices = []
    for c in range(num_classes):
        selected = np.random.choice(class_indices[c], size=per_class, replace=False).tolist()
        trigger_original_indices.extend(selected)

    # 收集触发样本的图像和标签
    trigger_images = []
    trigger_labels = []
    for idx in trigger_original_indices:
        img, label = train_dataset[idx]
        trigger_images.append(img)
        trigger_labels.append(label)

    trigger_images = torch.stack(trigger_images)  # (N, 3, 32, 32)
    trigger_labels = torch.tensor(trigger_labels, dtype=torch.long)

    # 生成固定扰动
    delta_fix = torch.empty(3, 32, 32).uniform_(-epsilon, epsilon)

    # 施加扰动并裁剪
    triggered = torch.clamp(trigger_images + delta_fix.unsqueeze(0), 0.0, 1.0)

    trigger_dataset = TensorDataset(triggered, trigger_labels)

    return trigger_dataset, delta_fix, trigger_original_indices


def build_trigger_val_test(val_dataset, test_dataset, delta_fix, num_val=50, num_test=100, seed=SEED):
    """从验证集和测试集中构造触发验证/测试样本

    Args:
        val_dataset: 验证集
        test_dataset: 测试集
        delta_fix: 固定扰动张量
        num_val: 触发验证样本数
        num_test: 触发测试样本数
        seed: 随机种子

    Returns:
        trigger_val_dataset: 触发验证集
        trigger_test_dataset: 触发测试集
    """
    set_seed(seed)
    num_classes = 10
    per_class_val = num_val // num_classes
    per_class_test = num_test // num_classes

    def _build_subset(dataset, per_class):
        class_indices = {c: [] for c in range(num_classes)}
        for idx in range(len(dataset)):
            _, label = dataset[idx]
            class_indices[label].append(idx)

        selected_indices = []
        for c in range(num_classes):
            chosen = np.random.choice(class_indices[c], size=per_class, replace=False).tolist()
            selected_indices.extend(chosen)

        images = []
        labels = []
        for idx in selected_indices:
            img, label = dataset[idx]
            images.append(img)
            labels.append(label)

        images = torch.stack(images)
        labels = torch.tensor(labels, dtype=torch.long)
        triggered = torch.clamp(images + delta_fix.unsqueeze(0), 0.0, 1.0)
        return TensorDataset(triggered, labels)

    trigger_val_dataset = _build_subset(val_dataset, per_class_val)
    trigger_test_dataset = _build_subset(test_dataset, per_class_test)

    return trigger_val_dataset, trigger_test_dataset


def get_normal_subset(dataset, exclude_indices):
    """获取排除触发样本后的正常样本子集

    Args:
        dataset: 原始数据集
        exclude_indices: 需要排除的索引列表

    Returns:
        Subset: 不包含触发样本的正常子集
    """
    exclude_set = set(exclude_indices)
    normal_indices = [i for i in range(len(dataset)) if i not in exclude_set]
    return Subset(dataset, normal_indices)
