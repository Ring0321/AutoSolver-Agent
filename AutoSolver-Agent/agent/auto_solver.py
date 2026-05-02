"""
Agent 主控 — 策略调度核心

实现 Anytime 机制：
1. 分析问题特征
2. 根据特征选择策略序列
3. 在限时内依次执行策略，保留最优方案
4. 记录历史，输出可解释说明
"""

import time
from typing import List, Optional, Dict
from dataclasses import dataclass, field

from core.models import ScoreMatrix
from core.solution import Solution
from solvers.base_solver import BaseSolver
from solvers.greedy_solver import GreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from evaluation.evaluator import Evaluator
from agent.analyzer import ProblemAnalyzer, ProblemFeatures


@dataclass
class StrategyRecord:
    """策略执行记录"""
    solver_name: str
    assigned_count: int
    total_score: float
    solve_time: float
    is_best: bool = False


class AutoSolverAgent:
    """
    自主策略探索 Agent

    核心流程：
    1. 分析问题 → ProblemFeatures
    2. 生成策略序列（根据特征优先排序）
    3. 限时循环：执行策略 → 评分 → 保留最优
    4. 输出最终方案 + 策略说明
    """

    def __init__(self, time_limit: float = 10.0):
        self.time_limit = time_limit
        self.history: List[StrategyRecord] = []
        self.best_solution: Optional[Solution] = None
        self._start_time: float = 0

    def _elapsed(self) -> float:
        return time.time() - self._start_time

    def _remaining(self) -> float:
        return max(0, self.time_limit - self._elapsed())

    def _is_timeout(self, margin: float = 1.0) -> bool:
        return self._remaining() < margin

    def _get_strategy_sequence(self, features: ProblemFeatures) -> List[BaseSolver]:
        """根据问题特征生成策略执行序列"""
        strategies = []

        # 始终先运行 Greedy（极快，保证可行解）
        strategies.append(GreedySolver(time_limit=self._remaining()))

        if features.scale == "small":
            # 小规模：ILP 精确求解 + Hungarian + 局部优化
            strategies.append(ILPSolver(time_limit=self._remaining()))
            strategies.append(HungarianSolver(time_limit=self._remaining()))
            strategies.append(LocalSearchSolver(time_limit=self._remaining()))

        elif features.scale == "medium":
            # 中规模：Hungarian + ILP + SA + LocalSearch
            strategies.append(HungarianSolver(time_limit=self._remaining()))
            strategies.append(ILPSolver(time_limit=min(5.0, self._remaining())))
            strategies.append(HeuristicSolver(time_limit=self._remaining()))
            strategies.append(LocalSearchSolver(time_limit=self._remaining()))

        else:
            # 大规模：Hungarian + SA + LocalSearch（跳过 ILP）
            strategies.append(HungarianSolver(time_limit=self._remaining()))
            strategies.append(HeuristicSolver(time_limit=self._remaining()))
            strategies.append(LocalSearchSolver(time_limit=self._remaining()))

        return strategies

    def solve(self, score_matrix: ScoreMatrix) -> Solution:
        """主求解流程"""
        self._start_time = time.time()
        self.history = []
        self.best_solution = None

        # Step 1: 分析问题
        features = ProblemAnalyzer.analyze(score_matrix)

        # Step 2: 生成策略序列
        strategies = self._get_strategy_sequence(features)

        # Step 3: 限时循环执行
        for idx, solver in enumerate(strategies):
            if self._is_timeout(margin=1.0):
                break

            # 更新 solver 的时间限制
            solver.time_limit = self._remaining()

            try:
                solution = solver.solve(score_matrix, self.best_solution)
            except Exception as e:
                self.history.append(StrategyRecord(
                    solver_name=solver.name,
                    assigned_count=0,
                    total_score=float('inf'),
                    solve_time=0,
                    is_best=False,
                ))
                continue

            # 评分比较
            is_new_best = solution.is_better_than(self.best_solution)

            record = StrategyRecord(
                solver_name=solver.name,
                assigned_count=solution.assigned_count,
                total_score=solution.total_score,
                solve_time=solution.solve_time,
                is_best=is_new_best,
            )
            self.history.append(record)

            if is_new_best:
                # 标记旧记录为非最优
                for h in self.history[:-1]:
                    h.is_best = False
                record.is_best = True
                self.best_solution = solution

        # Step 4: 构造最终方案
        total_elapsed = self._elapsed()

        if self.best_solution is None:
            # 完全失败，返回空方案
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
        self.best_solution.iteration = len(self.history)
        self.best_solution.explanation = self._build_explanation(features)

        return self.best_solution

    def _build_explanation(self, features: ProblemFeatures) -> str:
        """构造可解释性说明"""
        lines = [
            f"[Agent] {features.scale}({features.n_tasks}x{features.n_riders}) | "
            f"Tried {len(self.history)} strategies in {self._elapsed():.2f}s"
        ]

        for h in self.history:
            marker = " *BEST*" if h.is_best else ""
            lines.append(
                f"  [{h.solver_name}] {h.assigned_count} assigned, "
                f"score={h.total_score:.1f}, {h.solve_time:.3f}s{marker}"
            )

        best_record = next((h for h in self.history if h.is_best), None)
        if best_record:
            lines.append(f"  Winner: {best_record.solver_name}")

        return "\n".join(lines)

    def get_history_summary(self) -> str:
        """获取历史摘要"""
        lines = ["=== Agent History ==="]
        for i, h in enumerate(self.history):
            marker = " << BEST" if h.is_best else ""
            lines.append(
                f"  #{i+1} [{h.solver_name}] "
                f"assigned={h.assigned_count}, score={h.total_score:.1f}, "
                f"time={h.solve_time:.3f}s{marker}"
            )
        return "\n".join(lines)
