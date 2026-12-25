# Attention Model for Routing Problems

基于 PyTorch 实现的神经组合优化（Neural Combinatorial Optimization）研究代码库，复现并扩展 **Attention, Learn to Solve Routing Problems!**（Kool et al., ICLR 2019），采用 **Graph Attention Encoder + 自回归注意力解码器 + REINFORCE（Rollout Baseline）** 求解路径规划问题。

当前已完整支持 **TSP** 与 **CVRP** 的端到端训练、逐轮权重归档（`epoch_XXX.pt`）、结构化收敛日志（`logs/metrics.csv`）与原子断点续训（`--resume`），并配套 TSP 精确最优解（DFJ-HiGHS MILP）对比可视化、训练收敛曲线绘制与跨规模零样本泛化评估脚本。

---

## 目录结构

```text
attention/
├── run.py                             # 统一训练入口（支持逐轮存盘、CSV 日志与断点续训）
├── configs/                           # 超参数与实验配置
│   └── options.py                     # CLI 参数解析与校验（含 --checkpoint_epochs / --resume）
├── problems/                          # 组合优化问题定义（按问题分包）
│   ├── tsp/
│   │   ├── problem_tsp.py             # TSP 问题定义与随机数据集
│   │   └── state_tsp.py               # TSP 自回归解码状态机
│   └── cvrp/
│       ├── problem_cvrp.py            # CVRP 问题定义、容量/合法性校验与随机数据集
│       └── state_cvrp.py              # CVRP 自回归解码状态机（容量追踪与动态掩码）
├── nets/                              # 神经网络模型架构
│   ├── graph_encoder.py               # 多头图注意力编码器 (MHA + BN/IN)
│   └── attention_model.py             # 兼容 TSP / CVRP 的注意力编码器-自回归解码器
├── training/                          # 强化学习训练引擎与基线
│   ├── train.py                       # 单步/单轮 REINFORCE 更新、贪心验证与指标统计
│   └── reinforce_baselines.py         # Rollout / Exponential / Warmup / NoBaseline（支持序列化）
├── utils/                             # 通用科研工具
│   ├── device.py                      # 递归设备迁移工具 move_to（兼容张量与嵌套字典批次）
│   ├── paths.py                       # 标准化实验输出目录管理
│   └── plotting.py                    # 共享路径可视化函数
├── scripts/                           # 评估与可视化分析脚本
│   ├── visualize_tsp.py               # TSP 精确最优解（DFJ-HiGHS）vs AM 贪心路径对比图
│   ├── eval_generalization.py         # TSP 跨规模零样本泛化评估与精确最优 Gap 对比
│   └── plot_training_curve.py         # 训练收敛曲线绘制（兼容 .log 与 metrics.csv）
├── tests/                             # 单元测试套件（共 21 项）
│   ├── test_state_tsp.py              # TSP 状态机转移与闭合结算
│   ├── test_problem_tsp.py            # TSP 数据集、代价不变性与状态一致性
│   ├── test_cvrp.py                   # CVRP 数据集、容量掩码、非法路径拦截与多图异步一致
│   ├── test_graph_encoder.py          # 编码器维度、排列等变性与梯度回传
│   ├── test_attention_model.py        # TSP / CVRP 贪心确定性、采样合法性与策略梯度
│   ├── test_baselines.py              # EMA / Warmup / Rollout 基线及 CVRP 字典批次适配
│   ├── test_overfit.py                # TSP10 / CVRP10 小批次 REINFORCE 过拟合健全性测试
│   └── test_checkpoint_resume.py      # 逐轮权重、metrics.csv 与 --resume 续训端到端测试
└── outputs/                           # 实验产物（按 问题 / 规模 / 产物类型 归档，不入 Git）
    └── <problem>/
        └── <problem><graph_size>/
            ├── config.json            # 当次实验超参数快照
            ├── checkpoints/
            │   ├── best_<problem><N>.pt  # 验证集最优模型权重
            │   ├── latest_ckpt.pt        # 最新完整训练断点（含优化器、调度器、基线与随机状态）
            │   └── epoch_000.pt ...      # 按轮次保存的独立权重快照（默认每轮一份）
            ├── logs/
            │   └── metrics.csv           # 逐轮收敛日志（epoch,train_cost,train_loss,val_cost,best_val_cost,lr,elapsed_sec）
            └── figures/                  # 可视化、收敛曲线与泛化分析图表
```

---

## 环境安装

建议使用 Python 3.10+ 虚拟环境，按硬件环境安装对应版本的 PyTorch（GPU 训练请从 PyTorch 官网选择匹配的 CUDA 版本），再安装其余依赖：

```bash
pip install -r requirements.txt
```

---

## 快速开始

### 1. 模型训练与断点续训

```bash
# 训练 TSP20（默认 Rollout Baseline + 1 Epoch Warmup，每轮保存权重与 metrics.csv）
python run.py --problem tsp --graph_size 20 --n_epochs 100 --resume auto

# 训练 CVRP20（论文默认容量 D=30，需求采自 {1..9}/30；断连后重跑同一命令自动续训）
python run.py --problem cvrp --graph_size 20 --n_epochs 100 --resume auto
```

常用训练参数说明：
- `--checkpoint_epochs K`：每 `K` 轮保存一次独立权重快照 `epoch_XXX.pt`（默认 `1` 即每轮都存；设 `0` 则只保留 `best` 与 `latest_ckpt.pt`）。
- `--resume auto` 或 `--resume <ckpt_path>`：从 `latest_ckpt.pt` 恢复模型权重、Adam 状态、学习率调度器、Rollout/Warmup 基线与随机种子，并无缝续写 `logs/metrics.csv`。
- 远程服务器后台启动示例（防 SSH 断连）：
  ```bash
  nohup python run.py --problem cvrp --graph_size 20 --n_epochs 100 --resume auto > train_cvrp20.out 2>&1 &
  ```

### 2. 路径可视化、收敛曲线与跨规模泛化评估

```bash
# 对比 DFJ-HiGHS 精确最优路径与 AM 贪心路径（默认读取 outputs/tsp/tsp20/checkpoints/best_tsp20.pt）
python scripts/visualize_tsp.py --graph_size 20

# 使用 TSP20 权重进行 N = 10, 20, 30, 40, 50 零样本泛化评估（含精确最优平均 Gap）
python scripts/eval_generalization.py --train_size 20 --eval_sizes 10 20 30 40 50

# 绘制训练收敛曲线（自动支持 .log 文本日志与新版 logs/metrics.csv）
python scripts/plot_training_curve.py --problem tsp --graph_size 20
python scripts/plot_training_curve.py --problem cvrp --graph_size 20
```

无图形界面环境（如远程服务器）可追加 `--no_show` 参数，仅保存图片至对应的 `figures/` 目录。

### 3. 运行单元测试

```bash
pytest -v
```

---

## 实验记录与论文基准

| 问题 | 训练规模 | 配置摘要 | 初始验证均长 | 最佳验证均长 (Greedy) | 末轮验证均长 | 论文参考值 (Greedy) | 权重位置 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| TSP | N = 20 | `d=128, L=3, H=8, 100 epochs, RolloutBaseline` | 7.1819 | **3.8413** (Epoch 96) | 3.8443 (Epoch 99) | ~3.85 | `outputs/tsp/tsp20/checkpoints/best_tsp20.pt` |
| CVRP | N = 20 | `d=128, L=3, H=8, 100 epochs, RolloutBaseline` | 待云端训练 | 待云端训练 | 待云端训练 | ~6.40 | `outputs/cvrp/cvrp20/checkpoints/best_cvrp20.pt` |

---

## 参考文献

- Wouter Kool, Herke van Hoof, Max Welling. *Attention, Learn to Solve Routing Problems!* ICLR 2019.
