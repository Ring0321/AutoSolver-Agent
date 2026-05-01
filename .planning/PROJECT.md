# AutoSolver Agent

## What This Is

面向即时配送场景的智能订单分配求解系统。给定一组配送任务和可用骑手的预计算分数矩阵，通过 Agent 自主策略探索（贪心、ILP、启发式、LLM 推理），在 10 秒限时内输出最优分配方案，最大化接单数量并最小化总分数。竞赛项目。

## Core Value

Agent 能在 10 秒内自主尝试多种求解策略并输出当前最优的订单分配方案——先保证可行解，再持续优化。

## Requirements

### Validated

(None yet — ship to validate)

### Active

- [ ] REQ-DATA-01: 系统能读取任务-骑手预计算分数矩阵（CSV/JSON）
- [ ] REQ-DATA-02: 系统能生成 Mock 分数矩阵数据（小/中/大规模）
- [ ] REQ-SOLVER-01: Greedy Solver — 按最小分数优先贪心分配
- [ ] REQ-SOLVER-02: ILP Solver — 整数线性规划精确求解
- [ ] REQ-SOLVER-03: Heuristic Solver — 模拟退火/遗传算法启发式求解
- [ ] REQ-SOLVER-04: Local Search Solver — Swap/Reinsert 局部搜索优化
- [ ] REQ-SOLVER-05: Hungarian Solver — 匈牙利算法迭代匹配
- [ ] REQ-SOLVER-06: LLM Reasoning Solver — 小规模场景 LLM 直接推理
- [ ] REQ-AGENT-01: Agent 自主选择和切换求解策略
- [ ] REQ-AGENT-02: Agent 自动评分比较候选方案
- [ ] REQ-AGENT-03: Agent 记忆历史结果避免重复低效策略
- [ ] REQ-AGENT-04: Agent 在限时内持续迭代优化
- [ ] REQ-EVAL-01: 双目标评分函数（最大化接单数 + 最小化总分）
- [ ] REQ-EVAL-02: 约束合法性检查（容量、唯一分配）
- [ ] REQ-VIS-01: Streamlit 可视化仪表盘展示求解过程和结果
- [ ] REQ-VIS-02: 策略对比图表和方案解释输出
- [ ] REQ-EXP-01: 多策略基准对比实验
- [ ] REQ-DOC-01: 设计文档和实验报告

### Out of Scope

- 真实地理位置路线规划 — 赛题直接给出分数矩阵，无需建模地理
- 实时在线派单系统 — 这是离线优化竞赛，非生产系统
- 移动端 App — 仅需命令行 + Web Demo
- 多目标帕累托优化 — 采用字典序（先最大化接单、再最小化总分）

## Context

- 竞赛项目，赛题提供脱敏数据（报名后一个工作日内发至队长邮箱）
- 问题本质：加权二部图匹配 / 广义分配问题（GAP）
- 输入：N 个任务 × M 个骑手的预计算分数矩阵
- 目标：最大化接单数量 + 最小化总分数（字典序双目标）
- 时间限制：10 秒/测试用例
- 赛题明确要求实现：贪心、ILP、启发式、LLM 直接推理

## Constraints

- **时间限制**: 10 秒/测试用例 — 赛题硬性要求
- **语言**: Python — 算法生态成熟，赛题适配
- **依赖**: 待确认赛题环境允许哪些第三方库（OR-Tools/PuLP/scipy）
- **数据格式**: 待赛题脱敏数据确认具体格式
- **开发周期**: 16 天 — 从基础框架到最终提交

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Python 作为主开发语言 | Pandas/NumPy/scipy/PuLP 生态成熟 | — Pending |
| 字典序双目标（先接单数后总分） | 赛题要求"最大化接单数量同时总分数最小化" | — Pending |
| 策略模式架构（多 Solver + Agent 调度） | 赛题明确要求"自主策略探索" | — Pending |
| Anytime 机制（先可行解再优化） | 10 秒限时要求必须随时可输出 | — Pending |
| Streamlit 作为可视化方案 | 快速搭建 Demo，支持交互式展示 | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition:**
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone:**
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-05-02 after initialization*
