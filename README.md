# DCGAN 深度卷积生成对抗网络

基于 PyTorch 实现的 DCGAN（Deep Convolutional Generative Adversarial Networks），支持 MNIST 和 CIFAR10 两个数据集的训练与图像生成。

## 📁 项目结构

```
DCGAN_MNIST/
├── DCGAN_MNIST.py          # MNIST 数据集训练主代码
├── DCGAN_CIFAR10.py        # CIFAR10 数据集训练主代码
├── ReadInfo.py             # 训练日志可视化工具
├── image/                  # 训练损失可视化图像
│   ├── Figure_MNIST.png
│   └── Figure_CIFAR10.png
└── RUN/                    # 训练结果目录
    ├── RUN_MNIST/          # MNIST 训练结果
    │   ├── INFO.txt        # 训练日志
    │   ├── D/              # 判别器权重
    │   ├── G/              # 生成器权重
    │   └── fake_imgs/      # 生成图像
    └── RUN_CIFAR10/        # CIFAR10 训练结果
        ├── INFO.txt
        ├── D/
        ├── G/
        └── fake_imgs/
```

## 🛠️ 环境依赖

- Python 3.8+
- PyTorch 1.8+
- torchvision
- matplotlib
- tqdm

安装依赖：
```bash
pip install torch torchvision matplotlib tqdm
```

## 🚀 使用方法

### 训练模型

**训练 MNIST 数据集：**
```bash
python DCGAN_MNIST.py
```

**训练 CIFAR10 数据集：**
```bash
python DCGAN_CIFAR10.py
```

### 推理生成图像

在代码中取消注释推理部分并运行：
```python
# 加载预训练权重
netG.load_state_dict(torch.load("./RUN/RUN_MNIST/G/dict_epoch_46.pth"))
run_inference(netG)
```

### 可视化训练日志

```bash
python ReadInfo.py
```

## 📊 模型架构

### Generator（生成器）

| 层 | 类型 | 输出尺寸 |
|---|---|---|
| 输入 | 随机噪声 z | 100 x 1 x 1 |
| ConvTranspose2d | 100 → 512 | 512 x 4 x 4 |
| ConvTranspose2d | 512 → 256 | 256 x 8 x 8 |
| ConvTranspose2d | 256 → 128 | 128 x 16 x 16 |
| ConvTranspose2d | 128 → 64 | 64 x 32 x 32 |
| ConvTranspose2d | 64 → nc | nc x 64 x 64 |

### Discriminator（判别器）

| 层 | 类型 | 输入尺寸 |
|---|---|---|
| 输入 | 图像 | nc x 64 x 64 |
| Conv2d | nc → 64 | 64 x 32 x 32 |
| Conv2d | 64 → 128 | 128 x 16 x 16 |
| Conv2d | 128 → 256 | 256 x 8 x 8 |
| Conv2d | 256 → 512 | 512 x 4 x 4 |
| Conv2d | 512 → 1 | 1 x 1 x 1 |

## ⚙️ 超参数设置

| 参数 | 值 | 说明 |
|---|---|---|
| `batch_size` | 32 | 批次大小 |
| `image_size` | 64 | 图像尺寸 |
| `nz` | 100 | 噪声向量维度 |
| `ngf` | 64 | 生成器特征图大小 |
| `ndf` | 64 | 判别器特征图大小 |
| `num_epochs` | 200 | 训练轮数 |
| `lr` | 2e-4 | 学习率 |
| `beta1` | 0.5 | Adam 优化器 beta1 |

## 📈 训练结果

### MNIST 数据集

#### 训练损失曲线

![MNIST 训练损失](image/Figure_MNIST.png)

#### 生成图像演变

| Epoch 0 | Epoch 5 | Epoch 10 | Epoch 15 |
|:---:|:---:|:---:|:---:|
| ![Epoch 0](RUN/RUN_MNIST/fake_imgs/epoch_0.jpg) | ![Epoch 5](RUN/RUN_MNIST/fake_imgs/epoch_5.jpg) | ![Epoch 10](RUN/RUN_MNIST/fake_imgs/epoch_10.jpg) | ![Epoch 15](RUN/RUN_MNIST/fake_imgs/epoch_15.jpg) |

| Epoch 20 | Epoch 30 | Epoch 40 | Epoch 46 |
|:---:|:---:|:---:|:---:|
| ![Epoch 20](RUN/RUN_MNIST/fake_imgs/epoch_20.jpg) | ![Epoch 30](RUN/RUN_MNIST/fake_imgs/epoch_30.jpg) | ![Epoch 40](RUN/RUN_MNIST/fake_imgs/epoch_40.jpg) | ![Epoch 46](RUN/RUN_MNIST/fake_imgs/epoch_46.jpg) |

### CIFAR10 数据集

#### 训练损失曲线

![CIFAR10 训练损失](image/Figure_CIFAR10.png)

#### 生成图像演变

| Epoch 0 | Epoch 10 | Epoch 30 | Epoch 50 |
|:---:|:---:|:---:|:---:|
| ![Epoch 0](RUN/RUN_CIFAR10/fake_imgs/epoch_0.jpg) | ![Epoch 10](RUN/RUN_CIFAR10/fake_imgs/epoch_10.jpg) | ![Epoch 30](RUN/RUN_CIFAR10/fake_imgs/epoch_30.jpg) | ![Epoch 50](RUN/RUN_CIFAR10/fake_imgs/epoch_50.jpg) |

| Epoch 70 | Epoch 90 | Epoch 100 | Epoch 103 |
|:---:|:---:|:---:|:---:|
| ![Epoch 70](RUN/RUN_CIFAR10/fake_imgs/epoch_70.jpg) | ![Epoch 90](RUN/RUN_CIFAR10/fake_imgs/epoch_90.jpg) | ![Epoch 100](RUN/RUN_CIFAR10/fake_imgs/epoch_100.jpg) | ![Epoch 103](RUN/RUN_CIFAR10/fake_imgs/epoch_103.jpg) |


## 📄 许可证

本项目采用 MIT 许可证。
