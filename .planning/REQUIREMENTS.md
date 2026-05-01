# v1 Requirements — AutoSolver Agent

## 数据层 (DATA)

- [ ] **DATA-01**: 系统能读取任务-骑手预计算分数矩阵（CSV/JSON 格式）
- [ ] **DATA-02**: 系统能生成 Mock 分数矩阵数据（20×5 / 100×20 / 500×50 三种规模）
- [ ] **DATA-03**: 数据加载模块能适配正式赛题脱敏数据格式

## 求解器层 (SOLVER)

- [ ] **SOLVER-01**: Greedy Solver — 按分数升序贪心分配，保证快速可行解
- [ ] **SOLVER-02**: ILP Solver — 整数线性规划精确求解（PuLP/OR-Tools）
- [ ] **SOLVER-03**: Heuristic Solver — 模拟退火启发式求解
- [ ] **SOLVER-04**: Local Search Solver — Swap/Reinsert 局部搜索优化已有方案
- [ ] **SOLVER-05**: Hungarian Solver — 匈牙利算法（scipy.linear_sum_assignment）迭代匹配
- [ ] **SOLVER-06**: LLM Reasoning Solver — 小规模（≤10 任务）LLM 直接推理

## Agent 层 (AGENT)

- [ ] **AGENT-01**: 问题特征分析模块（规模/稀疏度/分数分布）
- [ ] **AGENT-02**: 策略选择器（基于问题特征推荐 Solver）
- [ ] **AGENT-03**: 迭代优化主循环（10 秒限时 Anytime 机制）
- [ ] **AGENT-04**: 历史记忆模块（记录策略表现，避免重复低效尝试）
- [ ] **AGENT-05**: 可解释输出（策略选择说明文本）

## 评估层 (EVAL)

- [ ] **EVAL-01**: 双目标评分函数（字典序：先最大化接单数，再最小化总分）
- [ ] **EVAL-02**: 约束合法性检查（每任务最多一个骑手，骑手不超容量）

## 可视化层 (VIS)

- [ ] **VIS-01**: Streamlit 仪表盘（数据概览 + 一键求解 + 结果展示）
- [ ] **VIS-02**: 策略对比图表（各 Solver 得分柱状图）
- [ ] **VIS-03**: 分配结果表格（任务-骑手匹配 + 超时高亮）

## 实验与文档 (EXP)

- [ ] **EXP-01**: 基准对比实验（Random / Greedy / ILP / AutoSolver Agent）
- [ ] **EXP-02**: 实验报告（数据表格 + 对比图）
- [ ] **EXP-03**: 设计文档（系统架构 + 算法说明 + 创新点）

---

## v2 Requirements (Deferred)

- LLM 多轮推理 Solver（需要 API 稳定性验证）
- 实时在线派单模式（竞赛不需要）
- 多目标帕累托前沿可视化

## Out of Scope

- 真实地理位置路线规划 — 赛题直接给出分数矩阵
- 移动端 App — 仅需命令行 + Web Demo
- 生产环境部署 — 竞赛项目

## Traceability

| REQ-ID | Phase |
|--------|-------|
| DATA-01, DATA-02, DATA-03 | Phase 1 |
| SOLVER-01, EVAL-01, EVAL-02 | Phase 2 |
| SOLVER-02, SOLVER-05 | Phase 3 |
| AGENT-01, AGENT-02, AGENT-03, AGENT-04, AGENT-05 | Phase 4 |
| SOLVER-03, SOLVER-04 | Phase 5 |
| SOLVER-06 | Phase 5 |
| VIS-01, VIS-02, VIS-03 | Phase 6 |
| EXP-01, EXP-02, EXP-03 | Phase 7 |
