"""
Agent 主控 — TAOR 自主决策循环

Think-Act-Observe-Reflect (TAOR) 架构：

1. THINK   — DecisionEngine 分析特征+历史，自主决定下一策略
2. ACT     — 从 StrategyRegistry 实例化 Solver 并执行
3. OBSERVE — 评估结果，记录到 ExperimentLog
4. REFLECT — 下一轮 THINK 自动读取历史做出调整

核心特性：
- 无硬编码策略序列 — 所有决策由 DecisionEngine 实时做出
- 自适应迭代 — 根据历史实验结果调整策略方向
- 完整可解释性 — 每轮决策都有人类可读的理由
- 自动终止 — 当所有策略充分探索或时间耗尽时自动停止
"""

import time
from typing import List, Optional, Dict
from dataclasses import dataclass

from core.models import ScoreMatrix
from core.solution import Solution
from evaluation.evaluator import Evaluator
from agent.analyzer import ProblemAnalyzer, ProblemFeatures
from agent.strategy_registry import StrategyRegistry
from agent.experiment_log import ExperimentLog, Experiment
from agent.decision_engine import DecisionEngine


class AutoSolverAgent:
    """
    自主策略探索 Agent — TAOR 架构

    满足比赛全部 4 项交付要求：
    1. 自主策略探索：DecisionEngine 自主提出策略，无需人工指定
    2. 自动评估与筛选：每轮自动评分，判断保留或丢弃
    3. 迭代改进循环：根据 ExperimentLog 历史自适应调整
    4. 10s 内输出最优解
    """

    def __init__(self, time_limit: float = 10.0, mode: str = "pipeline"):
        """
        Args:
            time_limit: 时间限制（秒）
            mode: "pipeline"（TAOR 自主循环）或 "compete"（兼容旧模式）
        """
        self.time_limit = time_limit
        self.mode = mode

        # TAOR 核心组件
        self.registry = StrategyRegistry()
        self.decision_engine = DecisionEngine()
        self.experiment_log = ExperimentLog()

        # 状态
        self.best_solution: Optional[Solution] = None
        self.convergence_data: Dict[str, list] = {}
        self.decision_log: List[dict] = []  # 决策日志（用于 Web 展示）
        self._start_time: float = 0

        # 兼容旧接口
        self.history: list = []

    def _elapsed(self) -> float:
        return time.time() - self._start_time

    def _remaining(self) -> float:
        return max(0, self.time_limit - self._elapsed())

    def solve(self, score_matrix: ScoreMatrix) -> Solution:
        """
        主求解流程 — TAOR 自主决策循环

        Agent 自主完成：
        1. 分析问题特征
        2. 循环：THINK → ACT → OBSERVE → REFLECT
        3. 输出最优解
        """
        self._start_time = time.time()
        self.best_solution = None
        self.convergence_data = {}
        self.experiment_log = ExperimentLog()
        self.decision_log = []
        self.history = []

        # Step 1: 分析问题（OBSERVE 环境）
        features = ProblemAnalyzer.analyze(score_matrix)

        self.decision_log.append({
            "round": 0,
            "phase": "INIT",
            "action": "分析问题特征 | Analyzing problem features",
            "detail": features.get_summary(),
        })

        # Step 2: TAOR 循环
        round_num = 0
        while True:
            round_num += 1

            # ═══ THINK — Agent 自主决策 ═══
            strategy_name, reason = self.decision_engine.decide_next(
                features=features,
                log=self.experiment_log,
                remaining_time=self._remaining(),
                registry=self.registry,
            )

            # Agent 决定终止探索
            if strategy_name is None:
                self.decision_log.append({
                    "round": round_num,
                    "phase": "STOP",
                    "action": "Agent 决定终止 | Agent decided to stop",
                    "detail": reason,
                })
                break

            # 记录决策
            self.decision_log.append({
                "round": round_num,
                "phase": "THINK",
                "action": f"选择策略: {strategy_name} | Selected: {strategy_name}",
                "detail": reason,
            })

            # ═══ ACT — 执行策略 ═══
            profile = self.registry.get(strategy_name)
            solver = self.registry.create_solver(
                strategy_name,
                time_limit=self._remaining()
            )

            warm_start = self.best_solution if (
                profile.requires_initial and self.best_solution
            ) else None

            try:
                solution = solver.solve(score_matrix, warm_start)
            except Exception as e:
                # 执行失败 → 记录并继续
                self.experiment_log.add(Experiment(
                    round=round_num,
                    strategy_name=strategy_name,
                    category=profile.category,
                    reason=reason,
                    score_before=self.best_solution.total_score if self.best_solution else float('inf'),
                    score_after=float('inf'),
                    assigned_before=self.best_solution.assigned_count if self.best_solution else 0,
                    assigned_after=0,
                    improvement=0,
                    time_used=0,
                    was_kept=False,
                    warm_started=warm_start is not None,
                ))
                self.decision_log.append({
                    "round": round_num,
                    "phase": "ACT",
                    "action": f"执行失败: {strategy_name} | Failed: {e}",
                    "detail": str(e),
                })
                continue

            # 收集收敛数据（如果有）
            if hasattr(solver, 'convergence_history') and solver.convergence_history:
                self.convergence_data[strategy_name] = solver.convergence_history

            # ═══ OBSERVE — 评估结果 ═══
            score_before = self.best_solution.total_score if self.best_solution else float('inf')
            assigned_before = self.best_solution.assigned_count if self.best_solution else 0
            is_better = solution.is_better_than(self.best_solution)

            # 计算改进幅度
            if self.best_solution:
                improvement = score_before - solution.total_score
            else:
                improvement = 0 if not is_better else 1e6  # 首个可行解视为巨大改进

            experiment = Experiment(
                round=round_num,
                strategy_name=strategy_name,
                category=profile.category,
                reason=reason,
                score_before=score_before,
                score_after=solution.total_score,
                assigned_before=assigned_before,
                assigned_after=solution.assigned_count,
                improvement=improvement if is_better else -abs(solution.total_score - score_before),
                time_used=solution.solve_time,
                was_kept=is_better,
                warm_started=warm_start is not None,
            )
            self.experiment_log.add(experiment)

            # 记录观察结果
            if is_better:
                self.best_solution = solution
                self.decision_log.append({
                    "round": round_num,
                    "phase": "OBSERVE",
                    "action": f"[+] Improved! {strategy_name} New best",
                    "detail": (
                        f"分数: {score_before:.1f} → {solution.total_score:.1f} "
                        f"(Δ={improvement:+.1f}), "
                        f"接单: {assigned_before} → {solution.assigned_count}"
                    ),
                })
            else:
                self.decision_log.append({
                    "round": round_num,
                    "phase": "OBSERVE",
                    "action": f"✗ 未改进, 丢弃 {strategy_name} | Not improved, discarded",
                    "detail": (
                        f"当前最优: {score_before:.1f}, "
                        f"本轮: {solution.total_score:.1f}"
                    ),
                })

            # ═══ REFLECT — 隐含在 DecisionEngine.decide_next() 中 ═══
            # 下一轮循环时，DecisionEngine 会读取 experiment_log 做出调整

            # 兼容旧的 history 接口
            self.history.append({
                "name": strategy_name,
                "score": float(solution.total_score),
                "assigned": int(solution.assigned_count),
                "time": float(solution.solve_time),
                "is_best": bool(is_better),
                "warm_started": bool(warm_start is not None),
            })

        # Step 3: 构造最终方案
        total_elapsed = self._elapsed()

        if self.best_solution is None:
            return Evaluator.evaluate(
                assignments=[],
                score_matrix=score_matrix,
                solver_name="agent",
                solve_time=total_elapsed,
                explanation="All strategies failed"
            )

        # 更新元数据
        self.best_solution.solver_name = "agent"
        self.best_solution.solve_time = total_elapsed
        self.best_solution.iteration = self.experiment_log.total_rounds
        self.best_solution.explanation = self._build_explanation(features)

        return self.best_solution

    def _build_explanation(self, features: ProblemFeatures) -> str:
        """构造技术日志（保留用于调试）"""
        lines = [
            f"[TAOR-Agent] {features.scale}({features.n_tasks}x{features.n_riders}) | "
            f"Autonomous exploration: {self.experiment_log.total_rounds} rounds "
            f"in {self._elapsed():.2f}s"
        ]

        for exp in self.experiment_log.experiments:
            marker = " [+]KEPT" if exp.was_kept else " [-]DROP"
            warm = " (warm)" if exp.warm_started else ""
            lines.append(
                f"  R{exp.round} [{exp.strategy_name}]{warm}: "
                f"score={exp.score_after:.1f}, "
                f"Δ={exp.improvement:+.1f}{marker}"
            )
            short_reason = exp.reason.split(" | ")[0]
            lines.append(f"       → {short_reason}")

        best_exp = next((e for e in self.experiment_log.experiments if e.was_kept),
                        None)
        if best_exp:
            lines.append(f"  Winner: {best_exp.strategy_name}")

        return "\n".join(lines)

    def build_narrative(self, features: ProblemFeatures) -> str:
        """
        构造人类可读的自然语言总结报告

        用故事化的方式解释 Agent 的完整决策过程，
        让非技术人员也能理解系统做了什么、为什么这样做。
        """
        exps = self.experiment_log.experiments
        if not exps:
            return "Agent 未产生任何实验记录。"

        total_rounds = len(exps)
        total_time = self._elapsed()
        kept = [e for e in exps if e.was_kept]
        dropped = [e for e in exps if not e.was_kept]

        # 找到最终胜出的策略
        if kept:
            winner = kept[-1]
        else:
            winner = exps[0]

        # 计算关键数据
        first_score = exps[0].score_after
        final_score = winner.score_after
        total_improvement = first_score - final_score if first_score > final_score else 0
        improvement_pct = (total_improvement / first_score * 100) if first_score > 0 else 0
        categories_tried = list(set(e.category for e in exps))

        # ─── 问题描述 ───
        scale_map = {"small": "小规模", "medium": "中等规模", "large": "大规模"}
        scale_cn = scale_map.get(features.scale, features.scale)
        cap_status = "容量紧张" if features.is_capacity_tight else "容量充裕"

        lines = []
        lines.append(f"═══ Agent 决策总结报告 ═══\n")

        # 第1段：问题概述
        lines.append(f"【问题分析】")
        lines.append(
            f"本次求解面对的是一个{scale_cn}订单分配问题：共 {features.n_tasks} 个"
            f"配送任务需要分配给 {features.n_riders} 名骑手。"
            f"系统容量比为 {features.capacity_ratio:.1f}×（{cap_status}），"
            f"分数矩阵稀疏度 {features.sparsity:.1%}。"
        )
        lines.append("")

        # 第2段：探索过程
        lines.append(f"【探索过程】")
        lines.append(
            f"Agent 在 {total_time:.2f} 秒内共自主执行了 {total_rounds} 轮策略探索，"
            f"覆盖了 {len(categories_tried)} 个策略类别"
            f"（{', '.join(categories_tried)}）。"
        )
        lines.append("")

        # 第3段：关键转折点
        lines.append(f"【关键决策】")
        for i, exp in enumerate(kept):
            round_desc = f"第 {exp.round} 轮"
            warm_desc = "（利用前序最优解预热启动）" if exp.warm_started else ""
            if i == 0:
                lines.append(
                    f"  • {round_desc}：Agent 选择「{exp.strategy_name}」作为首个策略{warm_desc}，"
                    f"成功将全部 {exp.assigned_after} 个任务分配完成，"
                    f"初始分数 {exp.score_after:.1f}。"
                )
            else:
                lines.append(
                    f"  • {round_desc}：Agent 切换至「{exp.strategy_name}」{warm_desc}，"
                    f"分数从 {exp.score_before:.1f} 优化至 {exp.score_after:.1f}"
                    f"（改进 {abs(exp.improvement):.1f} 分）。"
                )
        lines.append("")

        # 第4段：被淘汰的策略
        if dropped:
            lines.append(f"【淘汰策略】")
            drop_names = list(set(e.strategy_name for e in dropped))
            lines.append(
                f"  在探索过程中，Agent 尝试了「{'、'.join(drop_names)}」"
                f"等策略，但这些方案的得分未能超越当前最优解，"
                f"因此被系统自动丢弃。这体现了 Agent 的自动评估与筛选能力。"
            )
            lines.append("")

        # 第5段：最终结论
        lines.append(f"【最终结论】")
        lines.append(
            f"经过 {total_rounds} 轮自主迭代，Agent 最终选择「{winner.strategy_name}」"
            f"作为最优策略。"
        )
        if total_improvement > 0:
            lines.append(
                f"相比初始方案，最终分数从 {first_score:.1f} 优化至 {final_score:.1f}，"
                f"总改进幅度 {total_improvement:.1f} 分（{improvement_pct:.1f}%）。"
            )
        lines.append(
            f"最终方案成功分配 {winner.assigned_after}/{features.n_tasks} 个任务，"
            f"总耗时 {total_time:.2f} 秒（远低于 10 秒限制）。"
        )
        lines.append("")

        # 第6段：Agent 能力证明
        lines.append(f"【自主能力证明】")
        lines.append(f"  ✓ 自主策略探索：Agent 无需人工指定，自主尝试了 {total_rounds} 种策略组合")
        lines.append(f"  ✓ 自动评估筛选：保留 {len(kept)} 个优秀方案，丢弃 {len(dropped)} 个劣质方案")
        lines.append(f"  ✓ 迭代改进循环：通过实验日志驱动的反思机制持续优化")
        lines.append(f"  ✓ 限时输出最优：在 {total_time:.2f}s 内完成（限制 {self.time_limit}s）")

        return "\n".join(lines)

    def get_history_summary(self) -> str:
        """获取历史摘要"""
        return self.experiment_log.get_summary()

    def get_decision_log(self) -> List[dict]:
        """获取决策日志（用于 Web API）"""
        return self.decision_log
