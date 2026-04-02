# -*- coding: utf-8 -*-
import torch
import torch.nn as nn


class MNISTCNN(nn.Module):
    """适配MNIST的轻量CNN模型，单通道输入(28x28)，10分类（0-9）"""

    def __init__(self):
        super(MNISTCNN, self).__init__()
        # 卷积层：提取图像特征
        self.conv_layers = nn.Sequential(
            # 卷积块1：Conv2d + ReLU + MaxPool2d | 1→16通道，28×28→14×14
            nn.Conv2d(
                in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # 卷积块2：Conv2d + ReLU + MaxPool2d | 16→32通道，14×14→7×7
            nn.Conv2d(
                in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        # 全连接层：特征分类
        self.fc_layers = nn.Sequential(
            # 展平后：32*7*7=1568 → 512
            nn.Linear(in_features=32 * 7 * 7, out_features=512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),  # 防止过拟合
            # 512 → 10（0-9共10个分类）
            nn.Linear(in_features=512, out_features=10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：定义数据流动路径"""
        # 卷积层特征提取
        x = self.conv_layers(x)
        # 展平：[batch, 32,7,7] → [batch, 32*7*7]
        x = x.view(x.size(0), -1)
        # 全连接层分类
        x = self.fc_layers(x)
        return x
