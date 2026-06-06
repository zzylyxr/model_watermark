import torch
import torch.nn as nn
import torchvision.models as models


class ResNet18CIFAR(nn.Module):
    """适配 CIFAR-10 的 ResNet-18（输入 32x32，移除 MaxPool，首层卷积步长改为 1）"""

    def __init__(self, num_classes=10):
        super().__init__()
        # 使用 torchvision 的 resnet18 作为基础
        resnet = models.resnet18(weights=None)

        # 修改第一个卷积层：步长改为 1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3, bias=False)
        # 复制原始权重（形状兼容，只是步长不同）
        self.conv1.weight = resnet.conv1.weight

        # 移除 MaxPool
        # 不再使用 resnet.maxpool

        self.bn1 = resnet.bn1
        self.relu = resnet.relu

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        self.avgpool = resnet.avgpool
        self.fc = nn.Linear(512, num_classes)

        # 用于存储钩子提取的目标层特征图
        self.target_feature = None
        self._hook_handle = None

    def _hook_fn(self, module, input, output):
        """前向钩子，将目标层输出存储到 self.target_feature"""
        self.target_feature = output

    def register_target_layer_hook(self, layer_name):
        """注册前向钩子到指定层，提取该层输出特征图

        Args:
            layer_name: 层名称，如 'layer4.1.conv2'
        """
        # 先移除旧钩子（如果存在）
        if hasattr(self, '_hook_handle') and self._hook_handle is not None:
            self._hook_handle.remove()

        layer = self
        for attr in layer_name.split('.'):
            layer = getattr(layer, attr)

        self._hook_handle = layer.register_forward_hook(self._hook_fn)
        return self._hook_handle

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # 不使用 maxpool
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18_cifar(num_classes=10):
    """返回适配 CIFAR-10 的 ResNet-18 模型实例"""
    return ResNet18CIFAR(num_classes=num_classes)
