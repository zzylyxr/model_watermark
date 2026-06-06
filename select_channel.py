"""单独运行通道选择（无需重新训练基准模型）

当切换目标层时（如从 layer4 切到 layer3），通道数和激活分布不同，
需要重新选择低激活通道。此脚本复用已有的 baseline.pth，
仅重新统计目标层的通道激活值并选择最优通道。
"""

import os
import torch
from torchvision import transforms

from config import (
    SEED, DATA_ROOT, CHECKPOINT_DIR, DEVICE,
    CHANNEL_SELECT_SAMPLES, TARGET_LAYER_NAME,
)
from models.resnet_cifar import resnet18_cifar
from datasets.cifar10_split import get_cifar10_splits, set_seed


def select_channel():
    set_seed(SEED)

    print("=" * 60)
    print(f"通道选择（目标层: {TARGET_LAYER_NAME}）")
    print("=" * 60)

    _, train_dataset, _ = get_cifar10_splits()

    model = resnet18_cifar(num_classes=10).to(DEVICE)
    model_path = os.path.join(CHECKPOINT_DIR, 'baseline.pth')
    model.load_state_dict(torch.load(model_path, weights_only=True, map_location=DEVICE))
    print(f"已加载基准模型: {model_path}")

    model.eval()
    model.register_target_layer_hook(TARGET_LAYER_NAME)

    indices = torch.randperm(len(train_dataset))[:CHANNEL_SELECT_SAMPLES].tolist()
    eval_transform = transforms.Compose([transforms.ToTensor()])

    channel_sums = None
    count = 0

    with torch.no_grad():
        for idx in indices:
            img, _ = train_dataset[idx]
            if isinstance(img, torch.Tensor):
                img = img.unsqueeze(0).to(DEVICE)
            else:
                img = eval_transform(img).unsqueeze(0).to(DEVICE)

            _ = model(img)
            feature = model.target_feature
            spatial_mean = feature.mean(dim=(2, 3)).squeeze(0)

            if channel_sums is None:
                channel_sums = spatial_mean.cpu()
            else:
                channel_sums += spatial_mean.cpu()
            count += 1

    avg_activations = channel_sums / count
    channel_idx = avg_activations.argmin().item()

    with open(os.path.join(CHECKPOINT_DIR, 'channel_idx.txt'), 'w') as f:
        f.write(str(channel_idx))

    print(f"选择的水印通道索引: {channel_idx} (平均激活值: {avg_activations[channel_idx]:.6f})")
    print(f"目标层通道数: {len(avg_activations)}")
    print(f"已保存到 {os.path.join(CHECKPOINT_DIR, 'channel_idx.txt')}")


if __name__ == '__main__':
    select_channel()
