# MSA-LiteNet：融合多尺度注意力与标签平滑的轻量级图像分类

本仓库是《计算机视觉》课程设计的完整实现，包含模型定义、训练/评估脚本、消融实验、可视化以及论文排版源文件。所有模型均由 PyTorch 基础算子独立实现，未复制第三方模型仓库代码。

## 1. 环境与复现

建议使用 Python 3.10-3.12 与 NVIDIA GPU。CPU 也可运行，但训练时间会显著增加。

```bash
# 1) 创建环境（示例）
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# 2) 安装依赖。CUDA 版本请按本机驱动选择 PyTorch 官方安装命令
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 3) 一键复现论文主实验与消融实验（6个配置、10次训练）
python scripts/run_experiments.py --epochs 30 --batch-size 256 --num-workers 4

# 4) 生成图表、测速并汇总结果
python scripts/benchmark.py
python scripts/make_figures.py
python scripts/summarize_results.py
```

也可只训练一个模型：

```bash
python scripts/train.py --model msa_lite --seed 2026 --epochs 30
python scripts/train.py --model plain_ce --seed 2026 --epochs 30
```

在显存/页文件较小的 Windows 机器上，如果 `num_workers=4` 导致共享内存不足，可将 `--num-workers` 设为 `0` 或 `2`。本项目的验证与测试加载器固定不使用子进程，以避免重复加载 PyTorch 动态库。

## 2. 数据集

实验使用 CIFAR-10 自然图像分类数据集，共 10 类、60,000 张 32x32 彩色图像。官方训练集 50,000 张按类别分层划分为 45,000 张训练图像与 5,000 张验证图像；官方测试集 10,000 张仅在最终评估时使用。

- 数据集主页：https://www.cs.toronto.edu/~kriz/cifar.html
- 官方下载地址：https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
- 备用镜像：https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz
- 代码通过 `torchvision.datasets.CIFAR10(..., download=True)` 自动校验并解压数据，默认保存到 `data/`（该目录已加入 `.gitignore`，不提交原始数据）。

## 3. 方法概览

- **基线模型 PlainCNN**：4 个阶段、每阶段 2 个 3x3 卷积，批归一化、ReLU、最大池化与全局平均池化，参数量 1,185,066。
- **MSA-LiteNet**：3x3 stem；前 3 个阶段使用标准两层残差块（通道数 32/64/128）；末级多尺度残差块并行设置 3x3 卷积与空洞率 2 的 3x3 卷积，各输出一半通道，拼接后经 1x1 卷积融合，再接 CBAM 风格通道-空间注意力与残差捷径；最后经全局平均池化、Dropout(0.1) 与全连接层分类，参数量 1,109,132。
- **训练目标**：主实验采用标签平滑交叉熵（ε=0.1）；PlainCNN 基线使用普通交叉熵（ε=0），其余数据划分、增强、优化器与训练轮数完全一致。
- **消融配置**：`plain_ce`、`plain_ls`、`res_single`、`single_attn`、`ms_noattn`、`msa_lite`，分别考察标签平滑、标准残差、多尺度分支与 CBAM 的作用。
- **补充敏感性实验**：`tune_msa05` 使用 ε=0.05，结果保存在 `experiments/tune_results/`，用于讨论标签平滑强度对准确率、ECE 与 Brier 分数的影响。

## 4. 目录结构

```text
.
├── src/
│   ├── data.py          # CIFAR-10 分层划分与数据加载
│   ├── models.py        # PlainCNN、残差块、MRF 多尺度块、CBAM 与 MSA-LiteNet
│   ├── engine.py        # 训练、评估与学习率调度
│   ├── metrics.py       # Accuracy、Macro-F1、ECE、Brier、混淆矩阵
│   └── visualize.py     # Grad-CAM 与特征提取
├── scripts/
│   ├── train.py         # 单次训练与测试
│   ├── run_experiments.py
│   ├── benchmark.py     # 参数量、FP32 模型大小与 GPU 延迟
│   ├── make_figures.py  # 样本、结构图、训练曲线、混淆矩阵、消融、Grad-CAM、t-SNE
│   ├── summarize_results.py
│   ├── build_cover.py   # 可编辑过渡封皮
│   └── build_report.py  # 《计算机学报》格式正文自动排版
├── experiments/
│   ├── results/         # 每个运行的指标、历史、概率与混淆矩阵
│   ├── figures/         # 报告图表
│   └── checkpoints/     # 默认不提交的模型参数
├── assets/template/     # 从《计算机学报》官网下载的 Word 模板与说明（仅作格式参考）
├── report/              # 正文 DOCX/PDF、过渡封皮与合并版
└── README.md
```

## 5. 代码出处与独立实现说明

- 数据加载使用 `torchvision.datasets.CIFAR10` 与 `torchvision.transforms`（BSD 风格开源库），仅负责标准数据读取与基础增强。
- 网络结构、标准残差块、多尺度残差块、通道注意力、空间注意力、训练循环、评价指标、Grad-CAM 与 t-SNE 调用流程均由本项目根据论文公式独立编写，见 `src/models.py`、`src/engine.py`、`src/metrics.py`、`src/visualize.py`。
- 论文引用的 ResNet、MobileNet、CBAM、标签平滑等原始工作均在报告参考文献中标注；实现未复制相应作者的公开仓库代码。
- 项目仅将 PyTorch、torchvision、NumPy、scikit-learn、Matplotlib、t-SNE 实现等作为通用依赖。

## 6. 主要结果

完整数值表见 `experiments/results/summary.json`、`all_runs.csv` 与论文正文。所有表格均由实际训练日志自动汇总，不使用虚构数据。

主对比采用 3 个随机种子（2026–2028），CIFAR-10 测试集结果为均值±样本标准差：

| 方法 | 参数量 | 测试准确率/% | Macro-F1/% | ECE/% | Brier |
|---|---:|---:|---:|---:|---:|
| PlainCNN + CE | 1.185 M | 89.64 ± 0.11 | 89.61 ± 0.12 | 2.66 | 0.1515 |
| MSA-LiteNet + LS | 1.109 M | 89.59 ± 0.26 | 89.58 ± 0.27 | 6.06 | 0.1566 |

结果表明：MSA-LiteNet 在参数量减少 6.4% 的条件下取得了与基线基本相当的平均分类性能（差异远小于种子间标准差），但没有显著超越基线；GPU 单张推理延迟由 1.066 ms 增至 2.949 ms。单种子消融中，标签平滑使 PlainCNN 从 89.66% 提高到 89.97%；残差单尺度 89.70%、仅注意力 89.71%、仅多尺度 89.75%、多尺度+注意力完整模型 89.87%，说明多尺度与注意力存在互补趋势，但结构复杂度并不保证单种子精度优势。详细分析与负结果讨论见论文第 4–5 节。

## 7. GitHub 与课程提交说明

- 提交前请将本目录推送至个人 GitHub 仓库，并把仓库地址替换到论文摘要、附录及本 README 的占位符 `https://github.com/your-github-id/cv-msa-lite`。
- 课程下发的官方封皮未出现在工作区；`report/封面_课程设计.docx` 与对应 PDF 是依据课程要求制作的可编辑过渡封皮。正式提交时请务必使用教师下发的原封皮替换，再与正文合并。
- 摘要与 README 中均需保留 GitHub 地址；README 已给出数据集官方 URL 与备用镜像 URL。

## 8. 许可

仅用于课程学习与学术训练。第三方依赖分别遵循其原始许可证。
