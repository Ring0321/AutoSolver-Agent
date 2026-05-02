"""
Greedy Solver — 贪心求解器

策略：按分数升序遍历所有有效的(任务, 骑手)对，
依次分配分数最低的组合，跳过已分配的任务或已满的骑手。

优点：速度极快（O(NM log NM)），保证可行解。
缺点：可能不是全局最优。
"""

import time
import numpy as np
from typing import Optional, List, Tuple

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from evaluation.evaluator import Evaluator


class GreedySolver(BaseSolver):
    """贪心求解器"""

    def __init__(self, time_limit: float = 10.0):
        super().__init__(name="greedy", time_limit=time_limit)

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        """
        贪心求解：按分数从低到高分配。

        1. 展开所有有效 (task_idx, rider_idx, score) 三元组
        2. 按 score 升序排列
        3. 依次尝试分配：跳过已分配的任务和已满的骑手
        """
        self._start_timer()

        n_tasks = score_matrix.n_tasks
        n_riders = score_matrix.n_riders

        # 展开所有有效分配候选
        candidates: List[Tuple[float, int, int]] = []
        for i in range(n_tasks):
            for j in range(n_riders):
                score = score_matrix.matrix[i, j]
                if not np.isinf(score):
                    candidates.append((score, i, j))

        # 按分数升序排列
        candidates.sort(key=lambda x: x[0])

        # 贪心分配
        assigned_tasks = set()
        rider_loads = {}  # rider_idx -> current load
        rider_caps = {r.index: r.capacity for r in score_matrix.riders}
        assignments: List[Assignment] = []

        for score, ti, ri in candidates:
            if self._is_timeout():
                break

            # 跳过已分配的任务
            if ti in assigned_tasks:
                continue

            # 跳过已满的骑手
            current_load = rider_loads.get(ri, 0)
            if current_load >= rider_caps.get(ri, 5):
                continue

            # 分配
            task = score_matrix.tasks[ti]
            rider = score_matrix.riders[ri]
            assignments.append(Assignment(
                task_id=task.task_id,
                rider_id=rider.rider_id,
                score=score,
                reason=f"贪心选择: 分数={score:.2f} (最低可用)"
            ))
            assigned_tasks.add(ti)
            rider_loads[ri] = current_load + 1

            # 所有任务都分配完了
            if len(assigned_tasks) == n_tasks:
                break

        elapsed = self._elapsed()

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=1,
            explanation=f"贪心策略: 按分数升序分配 {len(assignments)}/{n_tasks} 个任务, "
                        f"耗时 {elapsed:.3f}s"
        )
