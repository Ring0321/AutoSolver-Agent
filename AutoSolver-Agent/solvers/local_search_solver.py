"""
Local Search Solver — 局部搜索优化

在已有方案上执行 Swap 和 Reinsert 操作寻找改进。
与模拟退火不同，只接受改进的移动（贪心局部搜索）。

适用场景：在已有较好方案上做精细化优化。
"""

import time
import random
import numpy as np
from typing import Optional, List, Dict
from copy import deepcopy

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from solvers.greedy_solver import GreedySolver
from evaluation.evaluator import Evaluator


class LocalSearchSolver(BaseSolver):
    """局部搜索求解器"""

    def __init__(self, time_limit: float = 10.0, max_no_improve: int = 200):
        super().__init__(name="local_search", time_limit=time_limit)
        self.max_no_improve = max_no_improve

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
            state = self._solution_to_state(initial_solution, score_matrix)
        else:
            greedy = GreedySolver(time_limit=min(1.0, self._remaining()))
            greedy_sol = greedy.solve(score_matrix)
            state = self._solution_to_state(greedy_sol, score_matrix)

        best_state = deepcopy(state)
        best_obj = self._calc_objective(best_state, score_matrix)
        no_improve = 0
        iterations = 0

        while no_improve < self.max_no_improve and not self._is_timeout(margin=0.5):
            improved = False

            # 尝试 swap
            if len(state) >= 2:
                tasks = list(state.keys())
                random.shuffle(tasks)
                for idx in range(min(len(tasks) - 1, 50)):
                    t1, t2 = tasks[idx], tasks[idx + 1]
                    r1, r2 = state[t1], state[t2]
                    if (score_matrix.is_valid_assignment(t1, r2) and
                        score_matrix.is_valid_assignment(t2, r1)):
                        old_cost = score_matrix.matrix[t1, r1] + score_matrix.matrix[t2, r2]
                        new_cost = score_matrix.matrix[t1, r2] + score_matrix.matrix[t2, r1]
                        if new_cost < old_cost:
                            state[t1] = r2
                            state[t2] = r1
                            improved = True
                            break

            # 尝试 reinsert（更换骑手）
            if not improved:
                tasks = list(state.keys())
                random.shuffle(tasks)
                for ti in tasks[:50]:
                    current_ri = state[ti]
                    current_score = score_matrix.matrix[ti, current_ri]
                    valid = score_matrix.get_valid_riders_for_task(ti)
                    for ri in valid:
                        if ri == current_ri:
                            continue
                        new_score = score_matrix.matrix[ti, ri]
                        if new_score < current_score:
                            # 检查容量
                            load = sum(1 for t, r in state.items() if r == ri and t != ti)
                            if load < score_matrix.riders[ri].capacity:
                                state[ti] = ri
                                improved = True
                                break
                    if improved:
                        break

            # 尝试添加未分配任务
            if not improved:
                unassigned = [i for i in range(n) if i not in state]
                random.shuffle(unassigned)
                for ti in unassigned[:20]:
                    valid = score_matrix.get_valid_riders_for_task(ti)
                    best_ri = None
                    best_s = float('inf')
                    for ri in valid:
                        load = sum(1 for t, r in state.items() if r == ri)
                        if load < score_matrix.riders[ri].capacity:
                            s = score_matrix.matrix[ti, ri]
                            if s < best_s:
                                best_s = s
                                best_ri = ri
                    if best_ri is not None:
                        state[ti] = best_ri
                        improved = True
                        break

            current_obj = self._calc_objective(state, score_matrix)
            if current_obj < best_obj:
                best_state = deepcopy(state)
                best_obj = current_obj
                no_improve = 0
            else:
                no_improve += 1

            iterations += 1

        # 转换
        elapsed = self._elapsed()
        assignments = self._state_to_assignments(best_state, score_matrix)

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=iterations,
            explanation=f"LocalSearch: {iterations} iters, {elapsed:.3f}s"
        )

    def _solution_to_state(self, sol: Solution, sm: ScoreMatrix) -> Dict[int, int]:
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
        assignments = []
        for ti, ri in state.items():
            task = sm.tasks[ti]
            rider = sm.riders[ri]
            score = sm.matrix[ti, ri]
            assignments.append(Assignment(
                task_id=task.task_id, rider_id=rider.rider_id,
                score=float(score), reason="LS optimized"
            ))
        return assignments

    def _calc_objective(self, state: Dict[int, int], sm: ScoreMatrix) -> float:
        M = 1e6
        assigned = len(state)
        total = sum(sm.matrix[ti, ri] for ti, ri in state.items())
        return -M * assigned + total
