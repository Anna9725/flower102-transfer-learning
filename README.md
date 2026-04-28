# **任务** 1：微调在ImageNet上预训练的卷积神经网络实现花卉识别

本项目完成 102 Category Flower Dataset 上的 102 类花卉图像分类任务。实验基于 PyTorch 实现，主要研究 ImageNet 预训练、超参数设置和注意力机制对模型性能的影响。

## 1. 项目内容

本项目包含以下实验：

1. ResNet-18 + ImageNet 预训练，作为 Baseline；
2. ResNet-18 随机初始化训练，用于预训练消融实验；
3. SE-ResNet18，用于注意力机制对比实验；
4. 不同学习率设置下的超参数分析；
5. 不同训练轮数设置下的超参数分析。

## 2. 数据集

使用 Oxford 102 Category Flower Dataset。

数据集下载地址：

https://www.robots.ox.ac.uk/~vgg/data/flowers/102/

本项目通过 torchvision.datasets.Flowers102 加载数据集，并使用官方划分：

- train split：训练集；
- val split：验证集；
- test split：测试集。

输入图像统一调整为 224 × 224。训练集使用随机裁剪、随机水平翻转、颜色扰动和归一化；验证集和测试集使用 Resize、CenterCrop 和归一化。

## 3. 环境配置

建议使用 Anaconda 创建独立环境。

```bash
conda create -n flower102 python=3.10 -y
conda activate flower102
pip install -r requirements.txt
```

如果使用 CPU 版本 PyTorch，也可以正常运行，但训练速度较慢。

## 4. 项目结构

```
flower102_transfer_learning
├── configs
│   ├── baseline_resnet18.yaml
│   ├── scratch_resnet18.yaml
│   ├── se_resnet18.yaml
│   ├── baseline_resnet18_lr_small.yaml
│   └── baseline_resnet18_epoch50.yaml
├── scripts
│   ├── make_all_plots.py
│   └── collect_results.py
├── src
│   ├── datasets.py
│   ├── metrics.py
│   └── models.py
├── train.py
├── test.py
├── requirements.txt
└── README.md
```

## 5. 训练方法

训练 ImageNet 预训练 ResNet-18 Baseline：

```
python train.py --config configs/baseline_resnet18.yaml
```

训练随机初始化 ResNet-18：

```
python train.py --config configs/scratch_resnet18.yaml
```

训练 SE-ResNet18：

```
python train.py --config configs/se_resnet18.yaml
```

训练小学习率版本：

```
python train.py --config configs/baseline_resnet18_lr_small.yaml
```

训练 50 epoch 版本：

```
python train.py --config configs/baseline_resnet18_epoch50.yaml
```

## 6. 测试方法

测试 Baseline：

```
python test.py --checkpoint checkpoints\baseline_resnet18_best.pth
```

测试随机初始化模型：

```
python test.py --checkpoint checkpoints\scratch_resnet18_best.pth
```

测试 SE-ResNet18：

```
python test.py --checkpoint checkpoints\se_resnet18_best.pth
```

测试小学习率模型：

```
python test.py --checkpoint checkpoints\baseline_resnet18_lr_small_best.pth
```

测试 50 epoch 模型：

```
python test.py --checkpoint checkpoints\baseline_resnet18_epoch50_best.pth
```

## 7. 实验设置

| 项目          | 设置                               |
| ------------- | ---------------------------------- |
| 深度学习框架  | PyTorch                            |
| 数据集        | Oxford 102 Category Flower Dataset |
| 输入尺寸      | 224 × 224                          |
| Baseline 模型 | ResNet-18                          |
| 注意力模型    | SE-ResNet18                        |
| 损失函数      | CrossEntropyLoss                   |
| 优化器        | AdamW                              |
| 学习率调度    | CosineAnnealingLR                  |
| Batch size    | 32                                 |
| 评价指标      | Accuracy、macro mAP                |

Baseline 使用 ImageNet 预训练参数初始化。最后的全连接层被替换为 102 类输出层。训练时，分类头使用较大学习率，预训练主干网络使用较小学习率进行微调。

## 8. 实验结果

| 实验        | 模型        | 预训练 | 注意力机制 | Epoch | Test Loss | Test Accuracy | Test mAP |
| ----------- | ----------- | ------ | ---------- | ----- | --------- | ------------- | -------- |
| Baseline    | ResNet-18   | Yes    | None       | 30    | 0.4538    | 0.8915        | 0.9552   |
| Scratch     | ResNet-18   | No     | None       | 50    | 2.3495    | 0.4342        | 0.4742   |
| SE-ResNet18 | SE-ResNet18 | Yes    | SE-block   | 30    | 0.4760    | 0.8818        | 0.9487   |
| Small LR    | ResNet-18   | Yes    | None       | 30    | 0.5447    | 0.8855        | 0.9488   |
| Epoch 50    | ResNet-18   | Yes    | None       | 50    | 0.4145    | 0.8946        | 0.9582   |

最终最优模型为 ResNet-18 + ImageNet 预训练 + 50 epoch，测试集 Accuracy 为 0.8946，测试集 mAP 为 0.9582。

## 9. 结果分析

实验结果表明，ImageNet 预训练显著提升了模型在 Flowers102 数据集上的分类性能。预训练 ResNet-18 的测试集 Accuracy 为 0.8915，而随机初始化 ResNet-18 仅为 0.4342，说明预训练特征能够明显提高模型收敛速度和泛化能力。

超参数实验显示，较小学习率设置下模型效果略低于 Baseline，说明学习率过小可能导致微调不充分。将训练轮数从 30 epoch 增加到 50 epoch 后，测试集 Accuracy 提升至 0.8946，mAP 提升至 0.9582，是本实验中的最优结果。

注意力机制实验中，SE-ResNet18 的测试集 Accuracy 为 0.8818，接近但略低于 Baseline。这说明在当前训练设置下，SE-block 未带来明显提升，可能原因是 ImageNet 预训练 ResNet-18 已经具备较强的通用特征表达能力，额外注意力模块的边际收益有限。

## 10. 模型权重

模型权重已上传至网盘：https://drive.google.com/file/d/1AbTtoW5H6IQlxEilhlAjFo-IIrgqg3RY/view?usp=drive_link
