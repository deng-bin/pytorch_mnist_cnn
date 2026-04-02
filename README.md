# PyTorch MNIST CNN 手写数字识别

基于 PyTorch 实现的 CNN 手写数字识别模型，使用 MNIST 数据集进行训练和测试。

## 项目结构

```
pytorch_mnist_cnn/
├── main.py          # 主程序入口，包含训练流程和超参数配置
├── model_cnn.py     # CNN 模型定义
├── trainer.py      # 模型训练和测试函数
├── data_utils.py   # 数据加载和设备检测工具
└── README.md       # 项目说明文档
```

## 环境要求

- Python 3.8+
- PyTorch (CPU / CUDA / MPS)
- torchvision

安装依赖：

```bash
pip install torch torchvision
```

## 快速开始

直接运行主程序：

```bash
python main.py
```

首次运行需要下载 MNIST 数据集（如需自动下载，将 `download=False` 改为 `download=True`）。

## 超参数配置

在 `main.py` 中可根据需要修改以下参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| EPOCHS | 5 | 训练轮次 |
| BATCH_SIZE | 32 | 批次大小 |
| LEARNING_RATE | 1e-3 | 学习率 |
| NUM_WORKERS | 0 | 数据加载进程数（Windows 建议设为 0） |

## 模型架构

```
MNISTCNN(
  (conv_layers): Sequential(
    (0): Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
    (1): ReLU()
    (2): MaxPool2d(kernel_size=2, stride=2)    # 28x28 → 14x14
    (3): Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
    (4): ReLU()
    (5): MaxPool2d(kernel_size=2, stride=2)    # 14x14 → 7x7
  )
  (fc_layers): Sequential(
    (0): Linear(1568 → 512)
    (1): ReLU()
    (2): Dropout(p=0.2)
    (3): Linear(512 → 10)
  )
)
```

## 输出说明

- 训练过程中会显示每轮的损失值和测试准确率
- 最佳模型自动保存至 `checkpoints/model_best.pth`
- 控制台输出示例：

```
当前使用设备：cuda

================================================== 开始训练 ==================================================
[Train] Epoch [1/5] Step [100/1875] Loss: 0.2356
[Train] Epoch [1/5] Avg Loss: 0.2435

[Test] Avg Loss: 0.0536 | Accuracy: 98.23%

✅ 保存最佳模型！当前最高准确率：98.23%

================================================== 训练完成 ==================================================
训练总轮次：5
最佳测试准确率：98.23%
最佳模型保存路径：D:\Code\pytorch_mnist_cnn\checkpoints\model_best.pth
```

## 设备支持

自动检测可用设备，优先级：MPS (Apple Silicon) > CUDA (NVIDIA GPU) > CPU

## 许可证

MIT License
