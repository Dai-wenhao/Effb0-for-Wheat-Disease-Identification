# ENGS: An Enhanced EfficientNet-B0 for Wheat Leaf Disease Identification

> 官方 PyTorch 实现 | 论文标题：*ENGS: An Enhanced EfficientNet-B0 for Wheat Leaf Disease Identification*（审稿中）

本文提出一种基于改进 EfficientNet-B0 并融合选择性核模块（SKBlock）与广义均值池化（GeM）的轻量化小麦叶片病害识别模型 **ENGS**，用于对健康叶片（Healthy）、叶锈病（Leaf rust）、白粉病（Powdery mildew）、斑枯病（Spot blotch）和黄叶斑病（Yellow leaf blotch）进行高精度分类，在严格纯真实测试集上实现了 **95.80%** 的平均识别准确率，参数量仅 **3.42 M**。

## 1. 研究背景与模型定位

小麦是全球最重要的粮食作物之一，叶片病害严重威胁小麦产量与品质。现有识别方法在多尺度病斑表征、复杂背景干扰以及模型轻量化部署之间仍存在权衡难题。

本文对 EfficientNet-B0 骨干网络进行了针对性重构：移除全部 16 个 MBConv 块中的 SE 模块并将早期阶段（Stage 2–3）的扩展比由 6 降至 4，在每个 MBConv 块的投影层之后嵌入轻量级 **SKBlock**，并将全局平均池化（GAP）替换为带可学习指数 $p$ 的 **GeM** 池化层。完整 ENGS 模型参数量仅 **3.417 M**（计算量 **0.383 G FLOPs**），在严格纯真实测试集及跨数据集田间场景下均表现出良好的识别精度与泛化能力。

## 2. 核心创新点

- **轻量选择性核模块（SKBlock）**
  采用 1×1 与 3×3 双分支深度可分离卷积，结合**分支级空间门控（branch-wise spatial gate）**与**全局通道门（global channel gate，早/中/晚阶段压缩比分别设为 8 / 6 / 4）**，在每个空间位置自适应融合多尺度病斑特征。仅增加 0.31 M 参数与 0.02 G FLOPs，相比标准 SKNet（3×3 / 5×5）参数量更低、延迟更短且分类精度更高（详见论文 Table 7）。

- **参数自适应广义均值池化（GeM）**
  将池化指数 $p$ 设为可学习参数（初始化为 3，训练收敛于约 2.9），仅增加 **1 个可训练参数**即可在全局平均池化与最大池化之间动态权衡，有效抑制背景稀释并突出局部显著病斑特征。

- **轻量化骨干重构**
  在精简 EfficientNet-B0 冗余通道注意力的基础上联合引入 SKBlock 与 GeM，将 5 分类骨干从 4.014 M 压缩至 3.109 M 后再以极低代价扩展至 **3.417 M**（模型体积 13.67 MB），兼顾多尺度表征能力与计算效率。

## 3. 实验数据集

### 3.1 自建数据集概况

原始样本采集自中国河南省小麦种植基地（离体叶片、均匀背景、受控光照），严格依据 CIMMYT 田间诊断指南（Prescott et al., 1986）完成五类标注，共获得 **2,527 张真实图像**。

为严格防止数据泄露，先将 2,527 张真实图像按 **3:1:1** 划分出真实训练集（1,516 张）、真实验证集（505 张）与真实测试集（506 张）；随后利用 Pix2Pix（cGAN）生成 4,966 张合成图像，经人工病理与视觉质检剔除 850 张低质样本（剔除率 17.1%）后，按 1:1 比例随机下采样保留 **1,516 张**高质量合成图像，**仅用于扩充训练集**。验证集与测试集严格保持为纯真实图像，总计 **4,043 张**，统一缩放至 224×224 分辨率。

| 类别 | 真实训练集 | 合成训练集 | 真实验证集 | 真实测试集 | 合计 |
|---|---|---|---|---|---|
| Healthy | 369 | 369 | 123 | 123 | 984 |
| Leaf rust | 289 | 289 | 96 | 97 | 771 |
| Powdery mildew | 436 | 436 | 145 | 145 | 1162 |
| Spot blotch | 237 | 237 | 79 | 79 | 632 |
| Yellow leaf blotch | 185 | 185 | 62 | 62 | 494 |
| **总计** | **1516** | **1516** | **505** | **506** | **4043** |

> 跨数据集泛化验证采用公开田间数据集 **Wheat Disease Dataset (Small) (WDS-Small)** 中与本数据集重叠的 3 个类别（Brown Rust 128 张、Mildew 161 张、Healthy 122 张，共 411 张），在不进行微调的情况下直接测试。

### 3.2 数据集目录结构

```text
dataset/
└─ wheat/
   ├─ train/      # 1,516 真实 + 1,516 合成（共 3,032 张）
   │  ├─ Healthy/
   │  ├─ Leaf rust/
   │  ├─ Powdery mildew/
   │  ├─ Spot blotch/
   │  └─ Yellow leaf blotch/
   ├─ val/        # 505 张纯真实图像（结构同 train）
   └─ test/       # 506 张纯真实图像（结构同 train）
```

## 4. 实验环境配置

### 4.1 软件依赖

推荐使用 Anaconda 创建虚拟环境（Python 3.9，PyTorch 2.5.1）：

```bash
conda create -n wheat-efficientnet python=3.9
conda activate wheat-efficientnet
pip install torch==2.5.1 torchvision==0.20.1
pip install numpy matplotlib pillow pandas tqdm
pip install scikit-learn thop tensorboard statsmodels
```

### 4.2 硬件环境

- 操作系统：Windows 11 (64-bit)
- CPU：AMD Ryzen 9 7945HX
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU（8GB）

## 5. 实验结果

以下所有定量结果均在**严格纯真实测试集（506 张）**上评估，关键模型与消融配置均基于 3 个独立随机种子（`42`, `2025`, `2026`）报告 **Mean ± SD**。

### 5.1 核心模型与消融对比（论文 Table 9）

| 模型版本 | Params (M) | FLOPs (G) | Latency (ms/img) | Accuracy (%) | Model Size (MB) |
|---|---|---|---|---|---|
| MobileNetV2 | 2.23 | 0.31 | 0.42 | 90.12 ± 0.35 | 8.92 |
| MobileNetV3-Large | 4.21 | 0.22 | 0.38 | 91.45 ± 0.28 | 16.84 |
| EfficientNetV2-S | 20.18 | 2.85 | 2.15 | 93.80 ± 0.15 | 80.72 |
| ResNet-50 + CBAM | 28.09 | 4.12 | 3.20 | 91.80 ± 0.42 | 112.36 |
| SKNet-50 | 27.45 | 4.47 | 3.15 | 92.30 ± 0.31 | 109.80 |
| EfficientNet-B0 (5-class) | 4.014 | 0.386 | 1.01 | 88.20 ± 0.50 | 16.06 |
| Improved EfficientNet (Baseline) | 3.109 | 0.363 | 0.63 | 91.80 ± 0.40 | 12.44 |
| Improved EfficientNet + SKB | 3.417 | 0.383 | 0.97 | 93.50 ± 0.32 | 13.67 |
| Improved EfficientNet + GeM | 3.110 | 0.363 | 0.63 | 94.60 ± 0.25 | 12.44 |
| **ENGS (Full Model)** | **3.417** | **0.383** | **0.98** | **95.80 ± 0.18** | **13.67** |

> 注：Latency 在 RTX 4060 Laptop GPU 上以 batch size = 32 测得。完整 ENGS 在纯真实测试集上的 Macro-Precision / Macro-Recall / Macro-F1 分别为 **95.68% / 95.72% / 95.70%**。

### 5.2 专项消融与跨数据集验证

- **合成数据增强效果（Table 6）**：仅真实数据训练测试准确率为 **93.60%**（Macro-F1 93.42%）；加入 1:1 质检筛选后的 Pix2Pix 合成数据后提升至 **95.80%**（Macro-F1 95.70%）。
- **池化策略对比（Table 8）**：在相同 ENGS 骨干下，GAP（93.50 ± 0.32%）、GMP（92.80 ± 0.45%）、固定 GeM $p=3$（94.35 ± 0.31%）均低于可学习 GeM（**95.80 ± 0.18%**，仅增 1 个可训练参数）。
- **跨数据集零微调验证（Table 4）**：直接迁移至公开田间数据集 **WDS-Small（3 类，411 张）**，ENGS 取得 **87.80%** 准确率（Macro-F1 87.57%），高于 MobileNetV2（83.50%）与 ResNet-50 + CBAM（84.80%）。
- **统计显著性检验（Fig. 9）**：对四类病害分别进行 McNemar 检验并采用 Holm-Bonferroni 校正，结果表明完整 ENGS 模型在所有病害类别上均显著优于 Improved Baseline、+SKB 与 +GeM 变体（$p_{\text{adj}} < 0.05$）。

## 6. 代码使用说明

### 6.1 模型训练

论文采用 ImageNet 预训练权重初始化（不冻结任何层），优化器为 Nesterov 动量 SGD（momentum = 0.9，基础学习率 0.01，SKBlock 相关层学习率 0.02，余弦退火至 $1\times10^{-6}$，weight decay = $5\times10^{-4}$），使用 Focal Loss（$\gamma = 2.0$）、梯度裁剪（max norm = 5.0）以及基于验证损失的早停策略（patience = 5），最大训练 50 轮。

运行 `train.py` 启动训练（支持消融开关）：

```bash
# 完整 ENGS 模型（SKBlock + 可学习 GeM）
python train.py --epochs 50 --no_gem_attn_fusion --use_gem_dynamic_p

# 精简基线（无 SKBlock，固定 p）
python train.py --epochs 50 --no_skblock --no_skb_attention --no_top_skb --no_gem_attn_fusion --no_gem_dynamic_p
```

常用参数：

| 参数 | 含义 | 论文配置 / 默认值 |
|---|---|---|
| `--train_data_path` | 训练集目录 | `dataset/wheat/train` |
| `--val_data_path` | 验证集目录 | `dataset/wheat/val` |
| `--epochs` | 训练轮数 | 50（早停 patience=5） |
| `--batch_size` | 批次大小 | 16 |
| `--lr` | 初始学习率 | 0.01（SKBlock 层 0.02） |
| `--weights` | 预训练权重路径（warm start） | 空 |
| `--use_skblock` / `--no_skblock` | 是否启用 SKBlock | 启用 |
| `--use_gem_attn_fusion` / `--no_gem_attn_fusion` | GeM 是否融合注意力 | 视配置开关 |
| `--use_gem_dynamic_p` / `--no_gem_dynamic_p` | $p$ 是否可学习 | 启用 |
| `--save_root` | 结果保存目录 | `./ablation_results` |

训练输出：验证集准确率最高的权重保存至 `ablation_results/<实验配置>/weights/best.pth`，逐轮指标记录于同目录 `metrics.csv`，TensorBoard 日志位于 `runs/` 子目录。批量运行多组消融实验可参考 `run_repro_3configs.py` 或 `run_all_ablations.py`。

### 6.2 模型预测与显著性检验

使用 `predict.py` 对测试集或单张图像进行预测。运行前请修改脚本顶部路径配置：

```python
WEIGHT_PATH = r"...\ablation_results\<实验配置>\weights\best.pth"
IMG_DIR = r"...\dataset\wheat\test"
```

预测结果保存至 `evaluation_results_*/` 目录；McNemar 统计显著性检验见 `mcnemar_test.py`。

### 6.3 预训练权重

本仓库提供基于自建小麦数据集训练的最优权重（Git LFS 管理，位于 `ablation_results/` 各配置目录下）。如仓库内权重下载受限，也可通过百度网盘获取：

- 链接：https://pan.baidu.com/s/1OG8uLUL0_OQL-BaDWNEhmA

> 适用场景：针对小麦叶片 5 类分类任务；如需扩展至其他小麦病害或复杂田间冠层场景，建议基于本权重进行迁移微调。

## 7. 项目文件结构

```text
EffcientNet-b0/
├── model.py                  # 模型定义（SKBlock、GeM、改进 EfficientNet-B0）
├── train.py                  # 训练脚本（支持消融开关）
├── predict.py                # 预测/评估脚本
├── mcnemar_test.py           # McNemar 显著性检验
├── run_repro_3configs.py     # 消融实验批量运行脚本
├── run_all_ablations.py      # 消融实验运行脚本
├── dataset/                  # 数据集（见 3.2）
├── ablation_results/         # 各消融配置的训练结果与权重
└── weights/                  # 权重文件（Git LFS）
```

## 8. 注意事项

- 当前模型面向 5 类小麦叶片病害，扩展新类别或迁移至复杂田间冠层环境需进行微调或域适应。
- 输入图像统一为 224×224 分辨率，并使用 ImageNet 均值与标准差归一化。
- 当前推理延迟（0.98 ms/img）在笔记本 GPU（batch size = 32）下测得，反映的是架构吞吐能力；如需部署到 Jetson Nano / ARM CPU 等资源受限边缘设备，仍需结合 INT8 量化与 TensorRT 加速并开展端侧实测。

## 9. 引用与联系方式

### 9.1 引用方式

论文目前处于审稿阶段，正式发表后将更新完整 BibTeX，当前可临时引用：



### 9.2 联系方式

若遇到代码运行问题或学术交流需求，请联系：

- 邮箱：daiwenhao@huuc.edu.cn
- GitHub Issue：直接在本仓库提交 Issue
