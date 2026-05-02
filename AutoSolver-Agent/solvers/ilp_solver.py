"""
ILP Solver — 整数线性规划求解器

使用 PuLP 建模精确求解分配问题。
双目标处理：先最大化接单数，再最小化总分数（大 M 法）。

适用场景：小到中规模（≤200 任务），能找到全局最优解。
"""

import time
import numpy as np
from typing import Optional, List

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from evaluation.evaluator import Evaluator

try:
    import pulp
    HAS_PULP = True
except ImportError:
    HAS_PULP = False


class ILPSolver(BaseSolver):
    """整数线性规划求解器"""

    def __init__(self, time_limit: float = 10.0, max_scale: int = 200):
        super().__init__(name="ilp", time_limit=time_limit)
        self.max_scale = max_scale

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        if not HAS_PULP:
            return self._fallback(score_matrix, "PuLP not installed")

        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        if n * m > self.max_scale * self.max_scale:
            return self._fallback(score_matrix,
                f"Scale {n}x{m} exceeds max {self.max_scale}x{self.max_scale}")

        self._start_timer()

        # 大 M 值：用于将双目标转化为单目标
        M = float(np.nanmax(score_matrix.matrix[~np.isinf(score_matrix.matrix)])) * n + 1

        # 建模
        prob = pulp.LpProblem("Assignment", pulp.LpMinimize)

        # 决策变量：x[i][j] = 1 表示任务 i 分配给骑手 j
        x = {}
        for i in range(n):
            for j in range(m):
                if score_matrix.is_valid_assignment(i, j):
                    x[i, j] = pulp.LpVariable(f"x_{i}_{j}", cat=pulp.LpBinary)

        # y[i] = 1 表示任务 i 被分配
        y = {}
        for i in range(n):
            y[i] = pulp.LpVariable(f"y_{i}", cat=pulp.LpBinary)

        # 目标函数：最小化 (-M * sum(y) + sum(score * x))
        # 等价于：先最大化接单数（-M权重），再最小化总分
        prob += (
            -M * pulp.lpSum(y[i] for i in range(n)) +
            pulp.lpSum(
                score_matrix.matrix[i, j] * x[i, j]
                for (i, j) in x
            )
        )

        # 约束1：每个任务最多分配给一个骑手
        for i in range(n):
            valid_vars = [x[i, j] for j in range(m) if (i, j) in x]
            if valid_vars:
                prob += pulp.lpSum(valid_vars) == y[i]
            else:
                prob += y[i] == 0

        # 约束2：每个骑手不超过容量
        for j in range(m):
            rider_vars = [x[i, j] for i in range(n) if (i, j) in x]
            if rider_vars:
                cap = score_matrix.riders[j].capacity
                prob += pulp.lpSum(rider_vars) <= cap

        # 求解
        solver_time = max(1, self.time_limit - self._elapsed() - 1)
        solver = pulp.PULP_CBC_CMD(
            msg=0,
            timeLimit=solver_time,
        )

        try:
            prob.solve(solver)
        except Exception as e:
            return self._fallback(score_matrix, f"Solver error: {e}")

        # 提取结果
        if prob.status != pulp.constants.LpStatusOptimal:
            # 即使非最优，也尝试提取可行解
            pass

        assignments: List[Assignment] = []
        for (i, j), var in x.items():
            if var.varValue and var.varValue > 0.5:
                task = score_matrix.tasks[i]
                rider = score_matrix.riders[j]
                score = score_matrix.matrix[i, j]
                assignments.append(Assignment(
                    task_id=task.task_id,
                    rider_id=rider.rider_id,
                    score=float(score),
                    reason=f"ILP optimal assignment"
                ))

        elapsed = self._elapsed()
        status = "optimal" if prob.status == 1 else "feasible"

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=1,
            explanation=f"ILP ({status}): {len(assignments)}/{n} assigned, {elapsed:.3f}s"
        )

    def _fallback(self, score_matrix: ScoreMatrix, reason: str) -> Solution:
        """回退到空方案"""
        from solvers.greedy_solver import GreedySolver
        greedy = GreedySolver(time_limit=self._remaining())
        sol = greedy.solve(score_matrix)
        sol.explanation = f"ILP fallback ({reason}), used greedy: {sol.explanation}"
        sol.solver_name = "ilp(greedy-fallback)"
        return sol
