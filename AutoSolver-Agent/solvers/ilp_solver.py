"""
ILP Solver — 整数线性规划求解器（Warm-Start 增强版）

使用 PuLP 建模精确求解分配问题。
双目标处理：先最大化接单数，再最小化总分数（大 M 法）。

创新改进：
1. Warm-Start 注入：将前序 Solver 的解设为 CBC 初始值，加速收敛
2. 改进的 fallback：规模超限时退回前序解而非重新贪心

适用场景：小到中规模（≤200 任务），能找到全局最优解。
"""

import time
import numpy as np
from typing import Optional, List, Dict, Tuple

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
    """整数线性规划求解器（Warm-Start 增强版）"""

    def __init__(self, time_limit: float = 10.0, max_scale: int = 200):
        super().__init__(name="ilp", time_limit=time_limit)
        self.max_scale = max_scale

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        if not HAS_PULP:
            return self._fallback(score_matrix, "PuLP not installed", initial_solution)

        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        if n * m > self.max_scale * self.max_scale:
            return self._fallback(score_matrix,
                f"Scale {n}x{m} exceeds max {self.max_scale}x{self.max_scale}",
                initial_solution)

        self._start_timer()

        # === 创新：提取前序解的分配关系用于 warm-start ===
        hint_assignments = self._extract_hint(initial_solution, score_matrix)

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

        # === 创新：Warm-Start 初始值注入 ===
        if hint_assignments:
            for (i, j), var in x.items():
                if (i, j) in hint_assignments:
                    var.setInitialValue(1)
                else:
                    var.setInitialValue(0)
            for i in range(n):
                assigned = any((i, j) in hint_assignments for j in range(m))
                y[i].setInitialValue(1 if assigned else 0)

        # 求解
        solver_time = max(1, self.time_limit - self._elapsed() - 1)
        solver = pulp.PULP_CBC_CMD(
            msg=0,
            timeLimit=solver_time,
            warmStart=bool(hint_assignments),
            keepFiles=bool(hint_assignments),  # CBC on Windows requires keepFiles for warmStart
        )

        try:
            prob.solve(solver)
        except Exception as e:
            return self._fallback(score_matrix, f"Solver error: {e}", initial_solution)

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
        warm_info = f", warm-start({len(hint_assignments)} hints)" if hint_assignments else ""

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=1,
            explanation=f"ILP ({status}{warm_info}): {len(assignments)}/{n} assigned, {elapsed:.3f}s"
        )

    def _extract_hint(
        self, solution: Optional[Solution], sm: ScoreMatrix
    ) -> set:
        """从前序解中提取 (task_idx, rider_idx) 分配集合"""
        if not solution or solution.assigned_count == 0:
            return set()

        task_map = {t.task_id: t.index for t in sm.tasks}
        rider_map = {r.rider_id: r.index for r in sm.riders}
        hints = set()
        for a in solution.assignments:
            ti = task_map.get(a.task_id)
            ri = rider_map.get(a.rider_id)
            if ti is not None and ri is not None:
                hints.add((ti, ri))
        return hints

    def _fallback(self, score_matrix: ScoreMatrix, reason: str,
                  initial_solution: Optional[Solution] = None) -> Solution:
        """回退：优先使用前序解，否则用 Greedy"""
        if initial_solution and initial_solution.assigned_count > 0:
            sol = initial_solution
            sol.explanation = f"ILP skipped ({reason}), kept warm-start solution"
            sol.solver_name = "ilp(warm-fallback)"
            return sol

        from solvers.greedy_solver import GreedySolver
        greedy = GreedySolver(time_limit=self._remaining())
        sol = greedy.solve(score_matrix)
        sol.explanation = f"ILP fallback ({reason}), used greedy: {sol.explanation}"
        sol.solver_name = "ilp(greedy-fallback)"
        return sol
