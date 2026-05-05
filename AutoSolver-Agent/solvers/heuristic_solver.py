"""
Heuristic Solver — 自适应模拟退火求解器

创新改进（vs 原版）：
1. 自适应冷却率：根据最近接受率动态调整 cooling_rate
   - 接受率 > 50% → 加速冷却（当前温度太高，浪费搜索）
   - 接受率 < 10% → 减缓冷却（当前温度太低，困在局部）
2. 自适应邻域选择：统计各操作的改进次数，动态调整选择概率
   - 哪种操作产生改进多 → 提高该操作被选中的概率
3. 重启机制：连续 N 步无改进时，从当前最优解附近重启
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
    """自适应模拟退火求解器"""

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
        self.convergence_history = []
        _record_interval = 10  # 每 N 步记录一次

        temp = self.initial_temp
        cooling_rate = self.cooling_rate
        iterations = 0

        # === 创新：自适应参数追踪 ===
        # 邻域操作改进计数
        op_improvements = {"reassign": 1, "swap": 1, "add": 1}
        # 最近 N 步的接受/拒绝记录
        accept_window = []
        window_size = 50
        # 重启计数
        no_improve_count = 0
        restart_threshold = 200

        while temp > self.min_temp and not self._is_timeout(margin=0.5):
            # === 创新：自适应邻域选择（按改进频率加权） ===
            op = self._adaptive_select_op(op_improvements)

            # 邻域操作
            neighbor = self._get_neighbor(current, score_matrix, op)
            if neighbor is None:
                temp *= cooling_rate
                continue

            neighbor_score = self._calc_objective(neighbor, score_matrix)

            # Metropolis 准则
            delta = neighbor_score - current_score
            accepted = False
            if delta < 0:
                accepted = True
            elif temp > 0 and random.random() < math.exp(-delta / temp):
                accepted = True

            if accepted:
                current = neighbor
                current_score = neighbor_score
                accept_window.append(1)

                if current_score < best_score:
                    best = deepcopy(current)
                    best_score = current_score
                    no_improve_count = 0
                    # 记录哪种操作产生了改进
                    op_improvements[op] += 1
                else:
                    no_improve_count += 1
            else:
                accept_window.append(0)
                no_improve_count += 1

            # 维护滑动窗口
            if len(accept_window) > window_size:
                accept_window.pop(0)

            # === 创新：自适应冷却率调整 ===
            if len(accept_window) >= window_size:
                accept_rate = sum(accept_window) / window_size
                if accept_rate > 0.5:
                    # 接受太多 → 温度降得不够快 → 加速冷却
                    cooling_rate = max(0.90, cooling_rate - 0.005)
                elif accept_rate < 0.1:
                    # 接受太少 → 温度降得太快 → 减缓冷却
                    cooling_rate = min(0.999, cooling_rate + 0.003)
                else:
                    # 正常范围 → 缓慢回归默认值
                    cooling_rate = cooling_rate * 0.99 + self.cooling_rate * 0.01

            # === 创新：重启机制 ===
            if no_improve_count >= restart_threshold:
                # 从最优解出发，用轻微扰动重启
                current = deepcopy(best)
                current_score = best_score
                temp = max(temp, self.initial_temp * 0.3)  # 重置温度到 30%
                no_improve_count = 0
                # 重置接受窗口
                accept_window = []

            temp *= cooling_rate
            iterations += 1

            # 记录收敛数据点
            if iterations % _record_interval == 0:
                self.convergence_history.append({
                    "iter": iterations, "temp": round(temp, 4),
                    "current": round(current_score, 2),
                    "best": round(best_score, 2),
                })

        # 转换回 Solution
        elapsed = self._elapsed()
        assignments = self._state_to_assignments(best, score_matrix)

        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=iterations,
            explanation=(
                f"AdaptiveSA: {iterations} iters, "
                f"temp {self.initial_temp:.0f}→{temp:.2f}, "
                f"cooling {self.cooling_rate:.3f}→{cooling_rate:.3f}, "
                f"ops={dict(op_improvements)}, {elapsed:.3f}s"
            )
        )

    def _adaptive_select_op(self, op_improvements: Dict[str, int]) -> str:
        """根据历史改进频率加权选择邻域操作"""
        ops = list(op_improvements.keys())
        weights = [op_improvements[op] for op in ops]
        total = sum(weights)
        probs = [w / total for w in weights]
        return random.choices(ops, weights=probs, k=1)[0]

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
                reason="AdaptiveSA optimized"
            ))
        return assignments

    def _calc_objective(self, state: Dict[int, int], sm: ScoreMatrix) -> float:
        """计算目标值（越小越好）: -M*assigned + total_score"""
        M = 1e6
        assigned = len(state)
        total = sum(sm.matrix[ti, ri] for ti, ri in state.items())
        return -M * assigned + total

    def _get_neighbor(self, state: Dict[int, int], sm: ScoreMatrix,
                      op: str = "reassign") -> Optional[Dict[int, int]]:
        """生成邻域解（指定操作类型）"""
        n = sm.n_tasks
        m = sm.n_riders
        neighbor = dict(state)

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
