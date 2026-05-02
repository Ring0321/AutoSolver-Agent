"""
Hungarian Solver — 匈牙利算法求解器

使用 scipy.optimize.linear_sum_assignment 进行最优分配。
迭代匹配：每轮为尽可能多的任务分配最优骑手，
骑手满后移除，重复直到无法继续。

适用场景：标准分配问题，中规模高效。
"""

import time
import numpy as np
from typing import Optional, List

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from core.constants import INVALID_SCORE
from solvers.base_solver import BaseSolver
from evaluation.evaluator import Evaluator

from scipy.optimize import linear_sum_assignment


class HungarianSolver(BaseSolver):
    """匈牙利算法求解器（迭代匹配）"""

    def __init__(self, time_limit: float = 10.0):
        super().__init__(name="hungarian", time_limit=time_limit)

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        self._start_timer()

        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        # 骑手剩余容量
        remaining_cap = {j: score_matrix.riders[j].capacity for j in range(m)}
        assigned_tasks = set()
        assignments: List[Assignment] = []

        # 迭代匹配：每轮用匈牙利算法分配一批
        max_rounds = max(r.capacity for r in score_matrix.riders)

        for round_idx in range(max_rounds):
            if self._is_timeout(margin=0.5):
                break

            # 找出未分配的任务和有剩余容量的骑手
            free_tasks = [i for i in range(n) if i not in assigned_tasks]
            free_riders = [j for j in range(m) if remaining_cap[j] > 0]

            if not free_tasks or not free_riders:
                break

            # 构建子矩阵
            sub_n = len(free_tasks)
            sub_m = len(free_riders)

            # 填充代价矩阵（inf 值替换为一个非常大的数作为惩罚）
            big_val = 1e9
            cost = np.full((sub_n, sub_m), big_val)
            for si, ti in enumerate(free_tasks):
                for sj, rj in enumerate(free_riders):
                    val = score_matrix.matrix[ti, rj]
                    if not np.isinf(val):
                        cost[si, sj] = val

            # 匈牙利算法
            try:
                row_ind, col_ind = linear_sum_assignment(cost)
            except Exception:
                break

            # 提取有效分配
            new_assignments = 0
            for si, sj in zip(row_ind, col_ind):
                if cost[si, sj] >= big_val:
                    continue  # 跳过无效分配

                ti = free_tasks[si]
                rj = free_riders[sj]

                task = score_matrix.tasks[ti]
                rider = score_matrix.riders[rj]
                score_val = score_matrix.matrix[ti, rj]

                assignments.append(Assignment(
                    task_id=task.task_id,
                    rider_id=rider.rider_id,
                    score=float(score_val),
                    reason=f"Hungarian round {round_idx + 1}"
                ))
                assigned_tasks.add(ti)
                remaining_cap[rj] -= 1
                new_assignments += 1

            if new_assignments == 0:
                break  # 无新分配，结束

        elapsed = self._elapsed()

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=1,
            explanation=f"Hungarian iterative: {len(assignments)}/{n} assigned, "
                        f"{elapsed:.3f}s"
        )
