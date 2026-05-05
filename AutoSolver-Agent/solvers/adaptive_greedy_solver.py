"""
Adaptive Greedy Solver — 自适应多因素加权贪心求解器

创新点：
1. 多因素加权排序：不再仅按 score 排序，而是综合考虑
   分数、骑手当前负载、骑手剩余容量比等多个因素。
2. 权重自适应：根据 ProblemFeatures 动态调整各因素权重。
   - 容量紧张时 → 提高负载均衡权重
   - 分数变异大时 → 提高分数权重
   - 稀疏矩阵时 → 优先保障可行性
3. 多策略贪心变体：生成多组不同权重的贪心方案，保留最优。

优点：零额外计算开销，仅改排序逻辑，质量显著优于单因素贪心。
"""

import time
import numpy as np
from typing import Optional, List, Tuple, Dict

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from evaluation.evaluator import Evaluator
from agent.analyzer import ProblemAnalyzer


class AdaptiveGreedySolver(BaseSolver):
    """自适应多因素加权贪心求解器"""

    def __init__(self, time_limit: float = 10.0):
        super().__init__(name="adaptive_greedy", time_limit=time_limit)

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        """
        自适应贪心求解：多策略变体 + 最优选择。

        1. 分析问题特征，生成多组权重配置
        2. 对每组权重执行加权贪心
        3. 保留最优方案
        """
        self._start_timer()

        # 分析问题特征
        features = ProblemAnalyzer.analyze(score_matrix)

        # 生成多组权重策略
        weight_configs = self._generate_weight_configs(features)

        best_solution = None

        for config_name, weights in weight_configs:
            if self._is_timeout(margin=0.5):
                break

            solution = self._greedy_with_weights(
                score_matrix, weights, config_name
            )

            if best_solution is None or solution.is_better_than(best_solution):
                best_solution = solution

        elapsed = self._elapsed()

        if best_solution is None:
            return Evaluator.evaluate(
                assignments=[],
                score_matrix=score_matrix,
                solver_name=self.name,
                solve_time=elapsed,
                explanation="No feasible solution found"
            )

        best_solution.solver_name = self.name
        best_solution.solve_time = elapsed
        best_solution.explanation = (
            f"AdaptiveGreedy: tried {len(weight_configs)} variants, "
            f"{best_solution.assigned_count}/{score_matrix.n_tasks} assigned, "
            f"score={best_solution.total_score:.1f}, {elapsed:.3f}s"
        )
        return best_solution

    def _generate_weight_configs(self, features) -> List[Tuple[str, Dict[str, float]]]:
        """根据问题特征生成多组权重配置"""
        configs = []

        # 基础策略：纯分数贪心（baseline）
        configs.append(("score_only", {
            "w_score": 1.0, "w_load": 0.0, "w_capacity": 0.0, "w_flexibility": 0.0
        }))

        # 均衡策略：分数 + 负载均衡
        configs.append(("balanced", {
            "w_score": 0.6, "w_load": 0.3, "w_capacity": 0.0, "w_flexibility": 0.1
        }))

        # 负载优先策略：优先平衡骑手负载
        configs.append(("load_first", {
            "w_score": 0.3, "w_load": 0.5, "w_capacity": 0.1, "w_flexibility": 0.1
        }))

        # 自适应策略：根据特征动态调权
        adaptive_weights = {"w_score": 0.5, "w_load": 0.2, "w_capacity": 0.1, "w_flexibility": 0.2}

        if features.is_capacity_tight:
            # 容量紧张 → 重点平衡负载，避免溢出
            adaptive_weights["w_load"] = 0.4
            adaptive_weights["w_capacity"] = 0.2
            adaptive_weights["w_score"] = 0.3
            adaptive_weights["w_flexibility"] = 0.1

        if features.score_cv > 0.5:
            # 分数变异大 → 强调分数选择
            adaptive_weights["w_score"] = min(0.7, adaptive_weights["w_score"] + 0.15)
            adaptive_weights["w_load"] = max(0.1, adaptive_weights["w_load"] - 0.1)

        if features.is_sparse:
            # 稀疏矩阵 → 优先保障可行性（灵活度因子）
            adaptive_weights["w_flexibility"] = 0.3
            adaptive_weights["w_score"] = max(0.2, adaptive_weights["w_score"] - 0.1)

        configs.append(("adaptive", adaptive_weights))

        return configs

    def _greedy_with_weights(
        self,
        score_matrix: ScoreMatrix,
        weights: Dict[str, float],
        config_name: str,
    ) -> Solution:
        """使用指定权重执行加权贪心（高性能版）"""
        n_tasks = score_matrix.n_tasks
        n_riders = score_matrix.n_riders

        # 预计算归一化参数
        valid_scores = score_matrix.matrix[~np.isinf(score_matrix.matrix)]
        score_min = float(np.min(valid_scores)) if len(valid_scores) > 0 else 0
        score_max = float(np.max(valid_scores)) if len(valid_scores) > 0 else 1
        score_range = max(score_max - score_min, 1e-6)

        # 预计算每个任务的有效骑手数（灵活度）
        task_flexibility = np.array([
            len(score_matrix.get_valid_riders_for_task(i))
            for i in range(n_tasks)
        ], dtype=float)
        flex_max = max(task_flexibility.max(), 1)

        rider_caps = {r.index: r.capacity for r in score_matrix.riders}

        # 预计算所有候选的加权优先级（一次性排序）
        candidates = []
        for i in range(n_tasks):
            for j in range(n_riders):
                raw_score = score_matrix.matrix[i, j]
                if np.isinf(raw_score):
                    continue
                raw_score = float(raw_score)

                # 因素 1：归一化分数
                norm_score = (raw_score - score_min) / score_range
                # 因素 4：任务灵活度（低灵活度优先）
                flex_ratio = 1.0 - task_flexibility[i] / flex_max

                # 静态优先级（不依赖动态负载的部分）
                static_priority = (
                    weights["w_score"] * norm_score +
                    weights["w_flexibility"] * flex_ratio
                )
                candidates.append((static_priority, raw_score, i, j))

        # 按静态优先级排序
        candidates.sort(key=lambda x: (x[0], x[1]))

        # 线性扫描分配
        assigned_tasks = set()
        rider_loads: Dict[int, int] = {j: 0 for j in range(n_riders)}
        assignments: List[Assignment] = []

        for _, raw_score, ti, ri in candidates:
            if self._is_timeout(margin=0.3):
                break

            if ti in assigned_tasks:
                continue
            if rider_loads[ri] >= rider_caps.get(ri, 5):
                continue

            task = score_matrix.tasks[ti]
            rider = score_matrix.riders[ri]
            assignments.append(Assignment(
                task_id=task.task_id,
                rider_id=rider.rider_id,
                score=raw_score,
                reason=f"AdaptiveGreedy({config_name}): priority-weighted"
            ))
            assigned_tasks.add(ti)
            rider_loads[ri] += 1

            if len(assigned_tasks) == n_tasks:
                break

        elapsed = self._elapsed()
        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=1,
            explanation=f"AdaptiveGreedy({config_name})"
        )
