# 基于特征图空间雕刻的深度模型无害水印

## 项目简介

本项目实现了一种基于特征图空间雕刻的深度模型无害水印方案。在 ResNet-18 的 `layer3` 中间层（输出 8×8 特征图）中选择一个低激活通道，通过多任务训练将 8×8 字母 Z 水印图案嵌入到该通道的激活模式中。触发样本（原图 + 固定扰动 δ_fix）通过模型时，目标通道的激活图呈现清晰的 Z 形图案；正常样本的激活图接近随机，不误触发水印。水印嵌入仅导致分类准确率下降 1.47%（94.32% → 92.85%），体现了方案的"无害性"。

## 快速开始（Kaggle）

### 1. 上传代码到 Kaggle Dataset

将 `watermark_project/` 文件夹打包为 ZIP，上传至 Kaggle 作为 Dataset（如 `lyxr2023/watermark-project-code`）。

### 2. 创建 Notebook

在 Kaggle 中创建 Notebook，配置：

- **Accelerator**：GPU T4×2
- **Data**：挂载你的代码 Dataset
- **notebook：**参考 `watermark-runner.ipynb`

### 3. 同步代码（Cell 1）

```python
import os, shutil
src = '/kaggle/input/your-dataset/watermark-project-code'
dst = '/kaggle/working/watermark_project'
if os.path.exists(dst):
    shutil.rmtree(dst)
shutil.copytree(src, dst)

# 替换路径配置
cfg = os.path.join(dst, 'config.py')
with open(cfg, 'r', encoding='utf-8') as f:
    c = f.read()
c = c.replace("DATA_ROOT = './data'", "DATA_ROOT = '/kaggle/working/data'")
c = c.replace("CHECKPOINT_DIR = './checkpoints'", "CHECKPOINT_DIR = '/kaggle/working/checkpoints'")
c = c.replace("LOG_DIR = './logs'", "LOG_DIR = '/kaggle/working/logs'")
with open(cfg, 'w', encoding='utf-8') as f:
    f.write(c)

os.chdir(dst)
print("代码已同步")
```

### 4. 训练基准模型

```python
!python train_baseline.py
```

### 5. 训练水印模型

```python
!python train_watermarked.py
```

### 6. 评估与可视化

详见 `watermark-runner.ipynb` 中的后续 Cell，包括：

- 无害性评估（准确率对比）
- 水印有效性评估（BER、IoU、Pixel Accuracy）
- 水印图案、准确率对比、触发样本、特征图、BER 分布等可视化

## 文档索引

| 文档                                          | 内容                                                                         |
| --------------------------------------------- | ---------------------------------------------------------------------------- |
| [`模型的设计和训练.md`](./模型的设计和训练.md) | 理论基础：问题定义、骨干网络、损失函数、通道选择、训练流程，辅以数学公式推导 |
| [`实验设计.md`](./实验设计.md)                 | 实验配置：数据集划分、各阶段详细配置、触发样本构造、评估方法、完整实验流程   |
| [`代码说明.md`](./代码说明.md)                 | 工程说明：文件组织结构、各代码文件功能详解、模块依赖关系、Kaggle 运行指南    |

> 实验结果详见 [`实验设计.md`](./实验设计.md) 中的评估章节。

## 实验结果速览

| 指标           | 值     |
| -------------- | ------ |
| 基准模型准确率 | 94.32% |
| 水印模型准确率 | 92.85% |
| 准确率下降     | 1.47%  |
| 训练触发 BER   | 0.0000 |
| 测试触发 BER   | 0.1530 |
| 正常样本 BER   | 0.4485 |

## 项目结构

```
watermark_project/
├── config.py               # 全局超参数配置
├── train_baseline.py       # 基准模型训练
├── train_watermarked.py    # 水印模型训练
├── select_channel.py       # 独立通道选择
├── watermark-runner.ipynb  # Kaggle 完整运行 Notebook
├── models/                 # 模型定义（ResNet-18-CIFAR）
├── datasets/               # 数据集处理（CIFAR-10 划分、触发样本构造）
├── utils/                  # 损失函数、水印工具
├── checkpoints/            # 训练后自动生成（模型权重、通道索引等）
└── results_vis/            # 训练后自动生成（可视化图片）
```

> **注意**：`checkpoints/` 和 `results_vis/` 中的文件为训练产出，未包含在本仓库中。请按照上述步骤在 Kaggle 上训练以生成这些文件。
