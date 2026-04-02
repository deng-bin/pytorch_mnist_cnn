# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_model(
    model: nn.Module,
    train_dl: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """
    模型训练函数：单轮epoch训练，返回平均训练损失
    :param model: 待训练的模型
    :param train_dl: 训练集DataLoader
    :param criterion: 损失函数
    :param optimizer: 优化器
    :param device: 训练设备
    :param epoch: 当前轮次
    :param total_epochs: 总轮次
    :return: 本轮平均训练损失
    """
    # 模型切换为训练模式（开启Dropout/BatchNorm训练态）
    model.train()
    total_loss = 0.0
    total_steps = len(train_dl)

    # 训练循环：按批次加载数据
    for step, (images, labels) in enumerate(train_dl):
        # 数据迁移到指定设备
        images, labels = images.to(device), labels.to(device)

        # 1. 前向传播：计算模型输出
        outputs = model(images)
        # 2. 计算损失
        loss = criterion(outputs, labels)
        # 3. 反向传播：梯度清零→计算梯度→参数更新
        optimizer.zero_grad()  # 梯度清零，避免累积
        loss.backward()  # 反向传播，计算梯度
        optimizer.step()  # 优化器更新模型参数

        # 累计损失
        total_loss += loss.item()

        # 打印训练日志：每100步打印一次
        if (step + 1) % 100 == 0:
            print(
                f"[Train] Epoch [{epoch}/{total_epochs}] Step [{step+1}/{total_steps}] "
                f"Loss: {loss.item():.4f}"
            )

    # 计算本轮平均损失
    avg_loss = total_loss / total_steps
    print(f"[Train] Epoch [{epoch}/{total_epochs}] Avg Loss: {avg_loss:.4f}\n")
    return avg_loss


def test_model(
    model: nn.Module, test_dl: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """
    模型测试函数：评估模型性能，返回测试损失+准确率
    :param model: 待测试的模型
    :param test_dl: 测试集DataLoader
    :param criterion: 损失函数
    :param device: 测试设备
    :return: (测试平均损失, 测试准确率)
    """
    # 模型切换为评估模式（关闭Dropout/BatchNorm训练态，固定参数）
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    # 评估时关闭梯度计算（节省内存+加快速度）
    with torch.no_grad():
        for images, labels in test_dl:
            # 数据迁移到指定设备
            images, labels = images.to(device), labels.to(device)
            # 前向传播
            outputs = model(images)
            # 计算损失
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            # 计算预测结果：取输出最大值的索引（对应0-9分类）
            _, predicted = torch.max(outputs.data, 1)
            # 累计总样本数和正确样本数
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # 计算平均损失和准确率
    avg_loss = total_loss / len(test_dl)
    accuracy = 100 * correct / total
    print(f"[Test] Avg Loss: {avg_loss:.4f} | Accuracy: {accuracy:.2f}%\n")
    return avg_loss, accuracy
