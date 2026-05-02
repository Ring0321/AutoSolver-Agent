"""
Heuristic Solver — 模拟退火求解器

从初始解（Greedy）出发，通过模拟退火搜索更优方案。
每步：随机选择一个分配进行变换（swap/reassign），
按 Metropolis 准则接受或拒绝。

适用场景：大规模数据，持续迭代改进。
"""

import time
import math
import random
import numpy as np
from typing import Optional, List, Dict, Tuple
from copy import deepcopy

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from solvers.greedy_solver import GreedySolver
from evaluation.evaluator import Evaluator


class HeuristicSolver(BaseSolver):
    """模拟退火求解器"""

    def __init__(
        self,
        time_limit: float = 10.0,
        initial_temp: float = 1000.0,
        cooling_rate: float = 0.995,
        min_temp: float = 0.1,
    ):
        super().__init__(name="heuristic", time_limit=time_limit)
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.min_temp = min_temp

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        self._start_timer()

        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        # 获取初始解
        if initial_solution and initial_solution.assigned_count > 0:
            current = self._solution_to_state(initial_solution, score_matrix)
        else:
            greedy = GreedySolver(time_limit=min(1.0, self._remaining()))
            greedy_sol = greedy.solve(score_matrix)
            current = self._solution_to_state(greedy_sol, score_matrix)

        best = deepcopy(current)
        best_score = self._calc_objective(best, score_matrix)
        current_score = best_score

        temp = self.initial_temp
        iterations = 0

        while temp > self.min_temp and not self._is_timeout(margin=0.5):
            # 邻域操作
            neighbor = self._get_neighbor(current, score_matrix)
            if neighbor is None:
                temp *= self.cooling_rate
                continue

            neighbor_score = self._calc_objective(neighbor, score_matrix)

            # Metropolis 准则
            delta = neighbor_score - current_score
            if delta < 0 or random.random() < math.exp(-delta / temp):
                current = neighbor
                current_score = neighbor_score

                if current_score < best_score:
                    best = deepcopy(current)
                    best_score = current_score

            temp *= self.cooling_rate
            iterations += 1

        # 转换回 Solution
        elapsed = self._elapsed()
        assignments = self._state_to_assignments(best, score_matrix)

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=iterations,
            explanation=f"SA: {iterations} iters, temp {self.initial_temp:.0f}→{temp:.2f}, {elapsed:.3f}s"
        )

    def _solution_to_state(self, sol: Solution, sm: ScoreMatrix) -> Dict[int, int]:
        """Solution → {task_idx: rider_idx}"""
        task_map = {t.task_id: t.index for t in sm.tasks}
        rider_map = {r.rider_id: r.index for r in sm.riders}
        state = {}
        for a in sol.assignments:
            ti = task_map.get(a.task_id)
            ri = rider_map.get(a.rider_id)
            if ti is not None and ri is not None:
                state[ti] = ri
        return state

    def _state_to_assignments(self, state: Dict[int, int], sm: ScoreMatrix) -> List[Assignment]:
        """state → Assignment list"""
        assignments = []
        for ti, ri in state.items():
            task = sm.tasks[ti]
            rider = sm.riders[ri]
            score = sm.matrix[ti, ri]
            assignments.append(Assignment(
                task_id=task.task_id,
                rider_id=rider.rider_id,
                score=float(score),
                reason="SA optimized"
            ))
        return assignments

    def _calc_objective(self, state: Dict[int, int], sm: ScoreMatrix) -> float:
        """计算目标值（越小越好）: -M*assigned + total_score"""
        M = 1e6
        assigned = len(state)
        total = sum(sm.matrix[ti, ri] for ti, ri in state.items())
        return -M * assigned + total

    def _get_neighbor(self, state: Dict[int, int], sm: ScoreMatrix) -> Optional[Dict[int, int]]:
        """生成邻域解"""
        n = sm.n_tasks
        m = sm.n_riders
        neighbor = dict(state)

        op = random.choice(["reassign", "swap", "add"])

        if op == "reassign" and neighbor:
            # 重新分配一个已分配的任务
            ti = random.choice(list(neighbor.keys()))
            valid = sm.get_valid_riders_for_task(ti)
            if valid:
                new_ri = random.choice(valid)
                # 检查容量
                if self._check_capacity(neighbor, new_ri, sm, exclude_task=ti):
                    neighbor[ti] = new_ri
                    return neighbor

        elif op == "swap" and len(neighbor) >= 2:
            # 交换两个任务的骑手
            tasks = random.sample(list(neighbor.keys()), 2)
            t1, t2 = tasks[0], tasks[1]
            r1, r2 = neighbor[t1], neighbor[t2]
            # 检查交叉有效性
            if sm.is_valid_assignment(t1, r2) and sm.is_valid_assignment(t2, r1):
                neighbor[t1] = r2
                neighbor[t2] = r1
                return neighbor

        elif op == "add":
            # 尝试添加一个未分配的任务
            unassigned = [i for i in range(n) if i not in neighbor]
            if unassigned:
                ti = random.choice(unassigned)
                valid = sm.get_valid_riders_for_task(ti)
                for ri in valid:
                    if self._check_capacity(neighbor, ri, sm):
                        neighbor[ti] = ri
                        return neighbor

        return None

    def _check_capacity(self, state: Dict[int, int], rider_idx: int,
                        sm: ScoreMatrix, exclude_task: int = -1) -> bool:
        """检查骑手容量"""
        cap = sm.riders[rider_idx].capacity
        load = sum(1 for ti, ri in state.items()
                   if ri == rider_idx and ti != exclude_task)
        return load < cap
