# Attention Model for Routing Problems

基于 PyTorch 实现的神经组合优化（Neural Combinatorial Optimization）研究代码库，复现并扩展 **Attention, Learn to Solve Routing Problems!**（Kool et al., ICLR 2019），采用 **Graph Attention Encoder + 自回归注意力解码器 + REINFORCE（Rollout Baseline）** 求解路径规划问题。

当前已完成 **TSP** 完整训练、评估与跨规模零样本泛化流程，正在扩展 **CVRP**（已完成解码状态机 `StateCVRP`）。

---

## 目录结构

```text
attention/
├── run.py                             # 统一训练入口
├── configs/                           # 超参数与实验配置
│   └── options.py                     # CLI 参数解析与校验
├── problems/                          # 组合优化问题定义（按问题分包）
│   ├── tsp/
│   │   ├── problem_tsp.py             # TSP 问题定义与数据集
│   │   └── state_tsp.py               # TSP 自回归解码状态
│   └── cvrp/
│       └── state_cvrp.py              # CVRP 自回归解码状态（开发中）
├── nets/                              # 神经网络模型架构
│   ├── graph_encoder.py               # 多头图注意力编码器 (MHA + BN/IN)
│   └── attention_model.py             # 注意力解码器与前向计算
├── training/                          # 强化学习训练引擎与基线
│   ├── train.py                       # 单步/单轮训练与贪心验证
│   └── reinforce_baselines.py         # Rollout / Exponential / Warmup / NoBaseline
├── utils/                             # 通用科研工具
│   ├── paths.py                       # 标准化实验输出目录管理
│   └── plotting.py                    # 共享路径可视化函数
├── scripts/                           # 评估与可视化分析脚本
│   ├── visualize_tsp.py               # 随机路径 vs Attention Model 路径对比图
│   └── eval_generalization.py         # 跨规模零样本泛化评估与绘图
├── tests/                             # 单元测试（覆盖状态、问题、模型、基线与过拟合）
└── outputs/                           # 实验产物（按 问题 / 规模 / 产物类型 归档，不入 Git）
    └── <problem>/
        └── <problem><graph_size>/
            ├── config.json            # 当次实验超参数快照
            ├── checkpoints/           # 模型权重（如 best_tsp20.pt）
            ├── logs/                  # 训练日志（如 train_tsp20.log）
            └── figures/               # 可视化与泛化图表
```

---

## 环境安装

建议使用 Python 3.10+ 虚拟环境，按硬件环境安装对应版本的 PyTorch（GPU 训练请从 PyTorch 官网选择匹配的 CUDA 版本），再安装其余依赖：

```bash
pip install -r requirements.txt
```

---

## 快速开始

### 1. 模型训练

```bash
# 训练 TSP20（默认使用 Rollout Baseline + 1 Epoch Warmup）
python run.py --problem tsp --graph_size 20 --n_epochs 100
```

训练配置与最佳权重会自动归档至 `outputs/tsp/tsp20/` 下的对应子目录。若需保存训练日志，可重定向至对应 `logs/` 目录，例如：

```bash
python run.py --problem tsp --graph_size 20 > outputs/tsp/tsp20/logs/train_tsp20.log 2>&1
```

### 2. 路径可视化与跨规模泛化评估

```bash
# 对比随机路径与模型贪心路径（默认读取 outputs/tsp/tsp20/checkpoints/best_tsp20.pt）
python scripts/visualize_tsp.py --graph_size 20

# 使用 TSP20 权重进行 N = 10, 20, 30, 40, 50 零样本泛化测试
python scripts/eval_generalization.py --train_size 20 --eval_sizes 10 20 30 40 50
```

无图形界面环境（如远程服务器）可追加 `--no_show` 参数，仅保存图片至 `outputs/tsp/tsp20/figures/`。

### 3. 运行单元测试

```bash
pytest
```

---

## 已有实验记录

| 问题 | 训练规模 | 配置摘要 | 初始验证均长 | 最佳验证均长 (Greedy) | 末轮验证均长 | 权重位置 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| TSP | N = 20 | `d=128, L=3, H=8, 100 epochs, RolloutBaseline` | 7.1819 | **3.8413** (Epoch 96) | 3.8443 (Epoch 99) | `outputs/tsp/tsp20/checkpoints/best_tsp20.pt` |

---

## 参考文献

- Wouter Kool, Herke van Hoof, Max Welling. *Attention, Learn to Solve Routing Problems!* ICLR 2019.
