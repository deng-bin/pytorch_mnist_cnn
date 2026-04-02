# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import torch.optim as optim

# 导入自定义模块
from model_cnn import MNISTCNN
from data_utils import get_device, load_mnist_datasets
from trainer import train_model, test_model

# -------------------------- 1. 超参数配置（可按需修改） --------------------------
EPOCHS = 5  # 训练总轮次
BATCH_SIZE = 32  # 批次大小
LEARNING_RATE = 1e-3  # 学习率
NUM_WORKERS = 0  # 数据加载子进程数（Windows设0，Linux/Mac设2/4）
MODEL_SAVE_PATH = (
    r"D:\Code\pytorch_mnist_cnn\checkpoints\model_best.pth"  # 模型保存路径
)

# -------------------------- 2. 初始化基础组件 --------------------------
# 创建模型保存目录（不存在则自动创建）
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
# 获取可用设备
device = get_device()
print(f"当前使用设备：{device}\n")
# 加载训练/测试DataLoader
train_dl, test_dl = load_mnist_datasets(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)
# 实例化模型并迁移到指定设备
model = MNISTCNN().to(device)
# 定义损失函数（分类任务用交叉熵损失）
criterion = nn.CrossEntropyLoss()
# 定义优化器（Adam优化器，主流选择）
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# -------------------------- 3. 模型训练+测试全流程 --------------------------
print("=" * 50 + " 开始训练 " + "=" * 50)
best_accuracy = 0.0  # 保存最佳模型的准确率
for epoch in range(1, EPOCHS + 1):
    # 单轮训练
    train_model(model, train_dl, criterion, optimizer, device, epoch, EPOCHS)
    # 单轮测试
    test_loss, test_acc = test_model(model, test_dl, criterion, device)
    # 保存最佳模型（仅当准确率更高时保存）
    if test_acc > best_accuracy:
        best_accuracy = test_acc
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"✅ 保存最佳模型！当前最高准确率：{best_accuracy:.2f}%\n")

# -------------------------- 4. 训练完成总结 --------------------------
print("=" * 50 + " 训练完成 " + "=" * 50)
print(f"训练总轮次：{EPOCHS}")
print(f"最佳测试准确率：{best_accuracy:.2f}%")
print(f"最佳模型保存路径：{MODEL_SAVE_PATH}")
