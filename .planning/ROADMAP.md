# Roadmap — AutoSolver Agent

**Milestone:** v1.0 — 竞赛提交版本
**Phases:** 7
**Requirements:** 22 mapped

---

## Phase 1: 基础框架与数据层
**Goal:** 搭建项目骨架，实现数据模型和 Mock 数据生成
**Requirements:** DATA-01, DATA-02, DATA-03
**Depends on:** —
**UI hint:** no

### Success Criteria
1. `python -m loader.mock_generator` 能生成三种规模的 Mock 分数矩阵
2. `DataLoader` 能正确读取 CSV 分数矩阵并返回 numpy 数组
3. 所有数据模型（Task, Rider, Solution）能正确实例化和序列化
4. `pytest tests/test_models.py` 全部通过

---

## Phase 2: Greedy Solver + 评分系统
**Goal:** 实现第一个可运行的求解器和统一评分函数
**Requirements:** SOLVER-01, EVAL-01, EVAL-02
**Depends on:** Phase 1
**UI hint:** no

### Success Criteria
1. `GreedySolver.solve()` 在小规模数据上 < 0.1 秒返回合法方案
2. 评分函数正确计算接单数和总分
3. 约束检查器能检测非法分配（重复分配/超容量）
4. `python main.py --data small --solver greedy` 端到端运行成功

---

## Phase 3: ILP + Hungarian 精确求解器
**Goal:** 实现精确求解能力，作为中小规模最优方案基准
**Requirements:** SOLVER-02, SOLVER-05
**Depends on:** Phase 2
**UI hint:** no

### Success Criteria
1. ILP Solver 在小规模(20×5)数据上找到全局最优解
2. Hungarian Solver 在标准分配场景下结果与 ILP 一致
3. 两个 Solver 在中规模(100×20)数据上 < 5 秒完成
4. 精确解得分优于 Greedy 方案

---

## Phase 4: Agent 策略调度核心
**Goal:** 实现 Agent 主控循环——分析、选策略、运行、评分、迭代
**Requirements:** AGENT-01, AGENT-02, AGENT-03, AGENT-04, AGENT-05
**Depends on:** Phase 3
**UI hint:** no

### Success Criteria
1. `ProblemAnalyzer` 能正确分类问题规模和特征
2. `StrategySelector` 根据特征推荐合理 Solver
3. Agent 在 10 秒内完成至少 3 轮策略尝试
4. Agent 最终方案得分 ≥ 单个最优 Solver 得分
5. 输出包含策略选择说明文本

---

## Phase 5: 高级 Solver（启发式 + 局部搜索 + LLM）
**Goal:** 丰富策略库，提升大规模场景求解质量
**Requirements:** SOLVER-03, SOLVER-04, SOLVER-06
**Depends on:** Phase 4
**UI hint:** no

### Success Criteria
1. 模拟退火 Solver 在大规模数据上持续改进得分
2. Local Search 在已有方案上 Swap/Reinsert 能提升 5%+
3. LLM Solver 在 ≤10 任务场景能生成合法方案
4. Agent 综合得分比纯 Greedy 提升 15%+

---

## Phase 6: 可视化 Demo
**Goal:** Streamlit 仪表盘展示求解过程和结果，支持答辩演示
**Requirements:** VIS-01, VIS-02, VIS-03
**Depends on:** Phase 4
**UI hint:** yes

### Success Criteria
1. `streamlit run visualization/dashboard.py` 正常启动
2. 能上传数据文件并一键触发求解
3. 展示各 Solver 得分对比柱状图
4. 展示分配结果表格（含策略说明）

---

## Phase 7: 实验对比与文档
**Goal:** 完成基准对比实验，产出设计文档和实验报告
**Requirements:** EXP-01, EXP-02, EXP-03
**Depends on:** Phase 5, Phase 6
**UI hint:** no

### Success Criteria
1. 四种策略(Random/Greedy/ILP/Agent)在三组数据上的对比表格
2. 实验报告包含图表和分析结论
3. 设计文档覆盖系统架构、算法设计、创新点
4. README.md 包含快速运行指南
