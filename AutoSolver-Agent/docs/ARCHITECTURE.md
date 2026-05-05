# AutoSolver Agent v3.0 — 系统架构文档

> **智能订单分配求解平台 | Intelligent Order Assignment with TAOR Architecture**
> 
> 文档版本: v3.1 | 更新日期: 2026-05-04

---

## 一、项目概述

AutoSolver Agent 是一个**自主决策型智能求解平台**，面向外卖/物流场景的骑手-订单分配问题（Assignment Problem）。系统采用 **TAOR（Think-Act-Observe-Reflect）** 认知架构，能够自主分析问题特征、选择求解策略、评估结果并迭代优化，在 **10 秒内** 输出最优分配方案。

### 核心能力

| 能力维度 | 描述 |
|---------|------|
| 🧠 自主决策 | 无需人工指定策略，Agent 自主探索 7 种求解引擎 |
| 🔄 迭代优化 | TAOR 循环：Think → Act → Observe → Reflect |
| 📊 可解释性 | 每轮决策附带中英文理由，支持自然语言叙事报告 |
| ⏱️ 实时约束 | 10s 硬性时间限制，自适应时间预算分配 |
| 🌐 可视化 | Solar Warmth 风格 Web Dashboard，实时展示决策过程 |

---

## 二、系统架构

### 2.1 总体架构图

```
┌─────────────────────────────────────────────────────────┐
│                    Web Dashboard (Flask)                  │
│              Solar Warmth UI · Chart.js                   │
│         /static/index.html + /report 报告页                │
└──────────────────────┬──────────────────────────────────┘
                       │ REST API
┌──────────────────────▼──────────────────────────────────┐
│                  Web Server (web_server.py)               │
│          /api/solve · /api/compare · /api/upload          │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│              AutoSolverAgent (TAOR Core)                  │
│  ┌─────────┐  ┌──────────────┐  ┌───────────────────┐   │
│  │ Problem  │  │   Decision   │  │   Experiment      │   │
│  │ Analyzer │→ │   Engine     │→ │   Log             │   │
│  └─────────┘  └──────┬───────┘  └───────────────────┘   │
│                      │                                    │
│  ┌───────────────────▼───────────────────────────────┐   │
│  │           Strategy Registry (7 Solvers)            │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐          │   │
│  │  │Greedy    │ │Adaptive  │ │Hungarian │          │   │
│  │  │         │ │Greedy    │ │          │          │   │
│  │  └──────────┘ └──────────┘ └──────────┘          │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐          │   │
│  │  │ILP      │ │Simulated │ │Local     │          │   │
│  │  │(PuLP)   │ │Annealing │ │Search    │          │   │
│  │  └──────────┘ └──────────┘ └──────────┘          │   │
│  │  ┌──────────┐                                     │   │
│  │  │Genetic   │  ← NEW: 岛屿模型遗传算法             │   │
│  │  │Algorithm │                                     │   │
│  │  └──────────┘                                     │   │
│  └───────────────────────────────────────────────────┘   │
└──────────────────────┬──────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────┐
│                  Core Domain Layer                        │
│   ScoreMatrix · Task · Rider · Assignment · Solution      │
│                  Evaluator                                │
└─────────────────────────────────────────────────────────┘
```

### 2.2 TAOR 认知循环

```
    ┌──────────┐
    │  THINK   │  DecisionEngine 分析特征 + 历史
    │          │  → 自主选择下一策略 + 决策理由
    └────┬─────┘
         │
    ┌────▼─────┐
    │   ACT    │  StrategyRegistry 实例化 Solver
    │          │  → 执行求解（warm-start 可选）
    └────┬─────┘
         │
    ┌────▼─────┐
    │ OBSERVE  │  Evaluator 评估方案质量
    │          │  → 保留/丢弃判定
    └────┬─────┘
         │
    ┌────▼─────┐
    │ REFLECT  │  ExperimentLog 记录本轮结果
    │          │  → 下一轮 THINK 自动读取调整
    └────┬─────┘
         │
         └──→ 回到 THINK（循环直到时间耗尽/策略穷尽）
```

### 2.3 决策引擎三阶段

| 阶段 | 名称 | 策略 | 触发条件 |
|------|------|------|---------|
| Phase 1 | 基线构建 | 构造型策略优先 | 无可行解时 |
| Phase 2 | 精确探索 | ILP/Hungarian | 小/中规模 + 未尝试 |
| Phase 3 | 自适应改进 | SA/LS/GA 循环 | 有初始解 + 有剩余时间 |

Phase 3 子策略：
- **A. 探索未知** — 优先尝试未使用过的改进型算法
- **B. 延续成功** — 上一轮有效则继续同类策略
- **C. 切换方向** — 连续无改进则换策略类型
- **D. 重试最佳** — 历史最佳类型再次优化
- **E. 终止** — 所有策略充分探索

---

## 三、七大求解引擎

### 3.1 算法矩阵

| # | 算法 | 类型 | 速度 | 规模适用 | 需初始解 | 核心创新 |
|---|------|------|------|---------|---------|---------|
| 1 | Greedy | 构造型 | ⚡ 极快 | 全规模 | ❌ | 基础分数排序贪心 |
| 2 | Adaptive Greedy | 构造型 | ⚡ 极快 | 全规模 | ❌ | 多因素加权 + 特征自适应权重 |
| 3 | Hungarian | 精确型 | 🟡 中速 | 小/中 | ❌ | 多项式最优匹配 |
| 4 | ILP (PuLP) | 精确型 | 🔴 慢 | 小 | ❌ | 整数线性规划全局最优 |
| 5 | Simulated Annealing | 元启发 | 🟡 中速 | 全规模 | ✅ | 自适应冷却 + 自适应邻域 + 重启 |
| 6 | Local Search | 局部搜索 | 🟡 中速 | 全规模 | ✅ | 多邻域加权 + 链式交换 + 渐进半径 |
| 7 | **Genetic Algorithm** | 元启发 | 🟡 中速 | 全规模 | ✅ | **岛屿模型 + 领域特化交叉 + 灾变重置** |

### 3.2 新增: 遗传算法 (Genetic Algorithm)

**文件**: `solvers/genetic_solver.py`

#### 算法架构

```
种群初始化（warm-start 精英种子 + 随机个体）
    │
    ▼
┌─────────── 岛屿 1 ───────────┐  ┌─────────── 岛屿 2 ───────────┐
│  锦标赛选择                    │  │  锦标赛选择                    │
│      │                        │  │      │                        │
│  领域特化交叉                  │  │  领域特化交叉                  │
│  (按骑手负载块交叉)             │  │  (按骑手负载块交叉)             │
│      │                        │  │      │                        │
│  多类型变异                    │  │  多类型变异                    │
│  (reassign/swap/remove_add)   │  │  (reassign/swap/remove_add)   │
│      │                        │  │      │                        │
│  精英保留 (top 15%)            │  │  精英保留 (top 15%)            │
└──────────┬────────────────────┘  └──────────┬────────────────────┘
           │                                   │
           └──── 环形迁移（每 10 代） ────────────┘
                      │
                 全局最优追踪
                      │
              灾变重置（连续 30 代无改进）
```

#### 四大创新点

1. **岛屿模型 (Island Model)**
   - 种群分为 N 个独立进化的子群
   - 环形拓扑定期迁移最优个体
   - 有效对抗早熟收敛

2. **自适应进化参数**
   - 种群适应度变异系数（CV）实时监控
   - CV < 0.01 → 增大变异率（打破停滞）
   - CV > 0.3 → 减小变异率（保护多样性）

3. **领域特化交叉 (Order-Aware Crossover)**
   - 按骑手负载块继承父代基因
   - 自动满足容量约束
   - 贪心补全未分配任务

4. **灾变重置 (Cataclysm Reset)**
   - 连续 30 代无全局最优改进时触发
   - 保留全局最优个体，重置其余种群
   - 高变异率重启，跳出局部最优

#### 与现有引擎的协同

| 引擎 | 搜索特性 | 互补角色 |
|------|---------|---------|
| SA | 单轨迹随机游走 | 局部精炼 |
| LS | 确定性邻域搜索 | 精细调优 |
| **GA** | **种群并行探索** | **全局发现** |

---

## 四、目录结构

```
AutoSolver-Agent/
├── main.py                      # CLI 入口
├── config.json                  # 全局配置
├── requirements.txt             # 依赖
│
├── core/                        # 核心领域模型
│   ├── models.py                # Task, Rider, Assignment, ScoreMatrix
│   ├── solution.py              # Solution 方案对象
│   └── constants.py             # 常量定义
│
├── agent/                       # TAOR 智能体
│   ├── auto_solver.py           # AutoSolverAgent 主控
│   ├── decision_engine.py       # 决策引擎（三阶段策略）
│   ├── strategy_registry.py     # 策略注册表（7 策略）
│   ├── experiment_log.py        # 实验日志（反思记忆）
│   └── analyzer.py              # 问题特征分析器
│
├── solvers/                     # 七大求解引擎
│   ├── base_solver.py           # 求解器基类
│   ├── greedy_solver.py         # 基础贪心
│   ├── adaptive_greedy_solver.py # 自适应多因素贪心
│   ├── hungarian_solver.py      # 匈牙利算法
│   ├── ilp_solver.py            # 整数线性规划
│   ├── heuristic_solver.py      # 自适应模拟退火
│   ├── local_search_solver.py   # 自适应局部搜索
│   └── genetic_solver.py        # ★ 遗传算法（岛屿模型）
│
├── evaluation/                  # 评估系统
│   └── evaluator.py             # 方案评估器
│
├── loader/                      # 数据加载
│   ├── data_loader.py           # CSV / Mock 数据加载
│   └── mock_generator.py        # 模拟数据生成器
│
├── visualization/               # Web 可视化平台
│   ├── web_server.py            # Flask API Server
│   ├── dashboard.py             # 报告渲染
│   └── static/                  # 前端资源
│       ├── index.html           # 主页面
│       ├── css/                 # Solar Warmth 设计系统
│       │   ├── tokens.css       # 设计令牌
│       │   ├── base.css         # 基础样式
│       │   └── components.css   # 组件库
│       ├── js/
│       │   ├── app.js           # 应用逻辑
│       │   └── charts.js        # Chart.js 图表
│       └── img/
│           └── logo-icon.png    # 品牌标识
│
├── data/                        # 数据目录
│   └── mock/                    # 模拟数据集
│
├── tests/                       # 测试
│   └── test_solvers.py
│
└── docs/                        # 文档
    ├── 项目介绍方案.md
    ├── 操作手册.md
    └── ARCHITECTURE.md           # ← 本文档
```

---

## 五、核心数据流

### 5.1 ScoreMatrix（分数矩阵）

```
           骑手 R0   R1   R2   R3   R4
任务 T0  [  2.5  3.1  inf  1.8  4.2 ]
     T1  [  inf  2.0  3.5  inf  1.5 ]
     T2  [  1.2  inf  2.8  3.0  inf ]
     ...
```

- `score_matrix[i][j]` = 任务 i 分配给骑手 j 的代价
- **越低越好**，`inf` = 不可分配
- 每个骑手有容量上限（默认 capacity=5）

### 5.2 问题特征 (ProblemFeatures)

| 特征 | 含义 | 影响策略选择 |
|------|------|------------|
| `scale` | small/medium/large | 决定是否尝试精确算法 |
| `n_tasks × n_riders` | 矩阵维度 | 影响复杂度预估 |
| `sparsity` | inf 占比 | 高稀疏度优先保障可行性 |
| `score_cv` | 分数变异系数 | 高变异提高分数权重 |
| `is_capacity_tight` | 容量紧张度 | 提高负载均衡权重 |
| `capacity_ratio` | 总容量/总任务 | 评估可行性风险 |

### 5.3 Solution 输出

```json
{
  "solver_name": "agent",
  "total_score": 156.3,
  "assigned_count": 100,
  "total_tasks": 100,
  "solve_time": 3.42,
  "iteration": 5,
  "assignments": [
    {"task_id": "T001", "rider_id": "R003", "score": 1.8}
  ],
  "explanation": "[TAOR-Agent] medium(100x20) | 5 rounds in 3.42s ..."
}
```

---

## 六、API 参考

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | Dashboard 主页 |
| `/report` | GET | 分析报告页 |
| `/api/solve` | POST | 执行求解 |
| `/api/compare` | POST | 全策略对比 |
| `/api/upload` | POST | 上传 CSV 数据 |
| `/api/health` | GET | 健康检查 |
| `/api/heatmap` | GET | 热力图数据 |
| `/api/strategies` | GET | 可用策略列表 |

### `/api/solve` 请求体

```json
{
  "scale": "medium",      // small | medium | large | uploaded
  "solver": "agent",      // agent | greedy | adaptive_greedy | ...
  "time_limit": 10        // 秒
}
```

---

## 七、设计决策记录 (ADR)

### ADR-001: 采用 TAOR 认知架构

- **状态**: Accepted
- **背景**: 比赛要求"自主策略探索"，传统固定 pipeline 不满足
- **决策**: 引入 TAOR 循环，DecisionEngine 基于特征+历史做实时决策
- **代价**: 架构复杂度增加，但换来了真正的自主性和可解释性

### ADR-002: Strategy Registry 模式

- **状态**: Accepted
- **背景**: 需要支持动态添加/筛选求解策略
- **决策**: 注册表模式，每个策略携带元信息（类型/速度/适用规模）
- **代价**: 比直接 if-else 多一层抽象，但支持运行时策略发现

### ADR-003: 新增遗传算法引擎

- **状态**: Accepted
- **背景**: SA 和 LS 都是单轨迹搜索，缺乏种群级全局探索能力
- **决策**: 引入岛屿模型 GA，与 SA/LS 形成"探索-开发"互补
- **代价**: 计算开销略高（种群并行），但通过 island migration 提高解质量

### ADR-004: Solar Warmth 设计系统

- **状态**: Accepted
- **背景**: 技术 Dashboard 不应只追求功能，视觉品质体现专业度
- **决策**: Honey-Amber-Stone 色系 + Playfair Display/DM Sans 字体
- **代价**: CSS 体积增大，但提升了演示效果和用户体验

---

## 八、部署与运行

### 环境要求

```
Python 3.9+
Flask, NumPy, SciPy, PuLP
```

### 快速启动

```bash
# 安装依赖
pip install -r requirements.txt

# 启动 Web Server
python visualization/web_server.py

# 访问 Dashboard
open http://127.0.0.1:5000
```

### CLI 模式

```bash
python main.py --scale medium --solver agent --time-limit 10
```

---

## 九、性能基准

| 规模 | 任务数 | 骑手数 | Agent 耗时 | 分配率 | 最优策略 |
|------|-------|-------|-----------|-------|---------|
| Small | 20 | 5 | ~0.5s | 100% | ILP (精确最优) |
| Medium | 100 | 20 | ~3.5s | 100% | SA → LS 协同 |
| Large | 500 | 50 | ~8.0s | 99%+ | Adaptive Greedy → SA |

---

*AutoSolver Agent v3.0 — TAOR Autonomous Architecture*
*Think-Act-Observe-Reflect · 自主策略探索 · 自适应迭代优化*
