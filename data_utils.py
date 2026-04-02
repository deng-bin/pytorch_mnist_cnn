# -*- coding: utf-8 -*-
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import Compose


def get_device() -> torch.device:
    """
    自动识别可用设备：优先GPU(MPS→CUDA)，其次CPU
    return: 可用的torch.device对象
    """
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        # Mac硅基芯片(M1/M2/M3)的MPS加速
        return torch.device("mps")
    elif torch.cuda.is_available():
        # NVIDIA GPU的CUDA加速
        return torch.device("cuda")
    else:
        # CPU
        return torch.device("cpu")


def load_mnist_datasets(
    batch_size: int = 32, num_workers: int = 0
) -> tuple[DataLoader, DataLoader]:
    """
    加载MNIST数据集，完成预处理，返回训练/测试DataLoader
    :param batch_size: 批次大小
    :param num_workers: 数据加载子进程数（Windows建议设0，Linux/Mac可设2/4）
    :return: (train_dataloader, test_dataloader)
    """
    # 数据预处理流水线：ToTensor(转张量+归一化到0-1) + Normalize(标准化到[-1,1])
    transform = Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),  # 单通道，均值/标准差设0.5
        ]
    )

    # 加载MNIST训练/测试集（自动下载到./data目录）
    train_dataset = datasets.MNIST(
        root=r"D:\Code\pytorch_mnist_cnn\data",
        train=True,
        download=False,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=r"D:\Code\pytorch_mnist_cnn\data",
        train=False,
        download=False,
        transform=transform,
    )

    # 创建DataLoader（批量加载+打乱+多进程）
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_dataloader, test_dataloader
