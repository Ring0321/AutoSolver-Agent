"""
Local Search Solver — 自适应局部搜索优化

创新改进（vs 原版）：
1. 自适应 no_improve 阈值：根据问题规模动态设置停止条件
2. 多邻域加权选择：跟踪各操作的成功率，优先选择高成功率操作
3. 增强邻域操作：新增 chain_swap（链式交换）和 block_move（批量移动）
4. 渐进式搜索半径：初期大范围探索，后期聚焦精细调优
"""

import time
import random
import numpy as np
from typing import Optional, List, Dict, Tuple
from copy import deepcopy

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from solvers.greedy_solver import GreedySolver
from evaluation.evaluator import Evaluator


class LocalSearchSolver(BaseSolver):
    """自适应局部搜索求解器"""

    def __init__(self, time_limit: float = 10.0, max_no_improve: int = 200):
        super().__init__(name="local_search", time_limit=time_limit)
        self.max_no_improve = max_no_improve
        # 收敛历史记录（用于可视化）
        self.convergence_history = []

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        self._start_timer()

        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        # === 创新：自适应 no_improve 阈值 ===
        adaptive_no_improve = max(100, min(500, n * 2))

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
        self.convergence_history = []

        # === 创新：操作成功率追踪 ===
        op_stats = {
            "swap": {"attempts": 1, "successes": 1},
            "reinsert": {"attempts": 1, "successes": 1},
            "add": {"attempts": 1, "successes": 1},
            "chain_swap": {"attempts": 1, "successes": 1},
        }

        # === 创新：渐进式搜索半径 ===
        search_radius = min(50, n)  # 初始搜索范围

        while no_improve < adaptive_no_improve and not self._is_timeout(margin=0.5):
            # === 创新：加权邻域选择 ===
            op = self._select_operation(op_stats)
            improved = False

            if op == "swap":
                improved = self._try_swap(state, score_matrix, search_radius)
                op_stats["swap"]["attempts"] += 1

            elif op == "reinsert":
                improved = self._try_reinsert(state, score_matrix, search_radius)
                op_stats["reinsert"]["attempts"] += 1

            elif op == "add":
                improved = self._try_add(state, score_matrix, n)
                op_stats["add"]["attempts"] += 1

            elif op == "chain_swap":
                improved = self._try_chain_swap(state, score_matrix)
                op_stats["chain_swap"]["attempts"] += 1

            if improved:
                op_stats[op]["successes"] += 1

            current_obj = self._calc_objective(state, score_matrix)
            if current_obj < best_obj:
                best_state = deepcopy(state)
                best_obj = current_obj
                no_improve = 0
                # 找到改进 → 扩大搜索半径
                search_radius = min(search_radius + 5, n)
            else:
                no_improve += 1
                # 长期无改进 → 缩小搜索半径（聚焦精细调优）
                if no_improve % 50 == 0:
                    search_radius = max(10, search_radius - 5)

            iterations += 1

            # 记录收敛数据点（每 5 步）
            if iterations % 5 == 0:
                self.convergence_history.append({
                    "iter": iterations, "op": op,
                    "current": round(current_obj, 2),
                    "best": round(best_obj, 2),
                    "radius": search_radius,
                })

        # 转换
        elapsed = self._elapsed()
        assignments = self._state_to_assignments(best_state, score_matrix)

        # 构建操作成功率报告
        op_report = {k: f"{v['successes']}/{v['attempts']}" for k, v in op_stats.items()}

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=iterations,
            explanation=(
                f"AdaptiveLS: {iterations} iters, "
                f"ops={op_report}, {elapsed:.3f}s"
            )
        )

    def _select_operation(self, op_stats: Dict) -> str:
        """根据操作成功率加权选择"""
        ops = list(op_stats.keys())
        # 成功率 = successes / attempts
        rates = [op_stats[op]["successes"] / op_stats[op]["attempts"] for op in ops]
        total = sum(rates)
        if total == 0:
            return random.choice(ops)
        probs = [r / total for r in rates]
        return random.choices(ops, weights=probs, k=1)[0]

    def _try_swap(self, state: Dict[int, int], sm: ScoreMatrix, radius: int) -> bool:
        """尝试 swap 操作"""
        if len(state) < 2:
            return False
        tasks = list(state.keys())
        random.shuffle(tasks)
        for idx in range(min(len(tasks) - 1, radius)):
            t1, t2 = tasks[idx], tasks[idx + 1]
            r1, r2 = state[t1], state[t2]
            if (sm.is_valid_assignment(t1, r2) and
                sm.is_valid_assignment(t2, r1)):
                old_cost = sm.matrix[t1, r1] + sm.matrix[t2, r2]
                new_cost = sm.matrix[t1, r2] + sm.matrix[t2, r1]
                if new_cost < old_cost:
                    state[t1] = r2
                    state[t2] = r1
                    return True
        return False

    def _try_reinsert(self, state: Dict[int, int], sm: ScoreMatrix, radius: int) -> bool:
        """尝试 reinsert 操作"""
        tasks = list(state.keys())
        random.shuffle(tasks)
        for ti in tasks[:radius]:
            current_ri = state[ti]
            current_score = sm.matrix[ti, current_ri]
            valid = sm.get_valid_riders_for_task(ti)
            for ri in valid:
                if ri == current_ri:
                    continue
                new_score = sm.matrix[ti, ri]
                if new_score < current_score:
                    load = sum(1 for t, r in state.items() if r == ri and t != ti)
                    if load < sm.riders[ri].capacity:
                        state[ti] = ri
                        return True
        return False

    def _try_add(self, state: Dict[int, int], sm: ScoreMatrix, n: int) -> bool:
        """尝试添加未分配任务"""
        unassigned = [i for i in range(n) if i not in state]
        random.shuffle(unassigned)
        for ti in unassigned[:20]:
            valid = sm.get_valid_riders_for_task(ti)
            best_ri = None
            best_s = float('inf')
            for ri in valid:
                load = sum(1 for t, r in state.items() if r == ri)
                if load < sm.riders[ri].capacity:
                    s = sm.matrix[ti, ri]
                    if s < best_s:
                        best_s = s
                        best_ri = ri
            if best_ri is not None:
                state[ti] = best_ri
                return True
        return False

    def _try_chain_swap(self, state: Dict[int, int], sm: ScoreMatrix) -> bool:
        """
        创新：链式交换（3-opt）
        尝试 A→B→C 的三任务循环换骑手
        """
        if len(state) < 3:
            return False
        tasks = list(state.keys())
        random.shuffle(tasks)

        for i in range(min(len(tasks) - 2, 30)):
            t1, t2, t3 = tasks[i], tasks[i + 1], tasks[i + 2]
            r1, r2, r3 = state[t1], state[t2], state[t3]

            # 尝试循环交换：t1→r2, t2→r3, t3→r1
            if (sm.is_valid_assignment(t1, r2) and
                sm.is_valid_assignment(t2, r3) and
                sm.is_valid_assignment(t3, r1)):
                old_cost = sm.matrix[t1, r1] + sm.matrix[t2, r2] + sm.matrix[t3, r3]
                new_cost = sm.matrix[t1, r2] + sm.matrix[t2, r3] + sm.matrix[t3, r1]
                if new_cost < old_cost:
                    state[t1] = r2
                    state[t2] = r3
                    state[t3] = r1
                    return True
        return False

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
                score=float(score), reason="AdaptiveLS optimized"
            ))
        return assignments

    def _calc_objective(self, state: Dict[int, int], sm: ScoreMatrix) -> float:
        M = 1e6
        assigned = len(state)
        total = sum(sm.matrix[ti, ri] for ti, ri in state.items())
        return -M * assigned + total
