"""
评分与约束检查模块

双目标评分：(最大化接单数, 最小化总分数)
约束检查：每任务最多一骑手，骑手不超容量
"""

from typing import List, Tuple, Optional
import numpy as np

from core.models import ScoreMatrix, Assignment
from core.solution import Solution


class Evaluator:
    """方案评分和约束检查"""

    @staticmethod
    def evaluate(
        assignments: List[Assignment],
        score_matrix: ScoreMatrix,
        solver_name: str = "",
        solve_time: float = 0.0,
        iteration: int = 0,
        explanation: str = "",
    ) -> Solution:
        """
        对一组分配结果进行评分和封装。

        Args:
            assignments: 分配结果列表
            score_matrix: 分数矩阵
            solver_name: 求解器名称
            solve_time: 求解耗时
            iteration: 迭代轮次
            explanation: 策略说明

        Returns:
            Solution 对象（含评分结果）
        """
        assigned_task_ids = {a.task_id for a in assignments}
        all_task_ids = {t.task_id for t in score_matrix.tasks}
        unassigned = list(all_task_ids - assigned_task_ids)

        # 计算骑手负载
        rider_loads = {}
        for a in assignments:
            rider_loads[a.rider_id] = rider_loads.get(a.rider_id, 0) + 1

        return Solution(
            assignments=assignments,
            unassigned_tasks=sorted(unassigned),
            assigned_count=len(assignments),
            total_score=sum(a.score for a in assignments),
            total_tasks=score_matrix.n_tasks,
            total_riders=score_matrix.n_riders,
            solver_name=solver_name,
            solve_time=solve_time,
            iteration=iteration,
            explanation=explanation,
            rider_loads=rider_loads,
        )

    @staticmethod
    def check_constraints(
        solution: Solution,
        score_matrix: ScoreMatrix,
    ) -> Tuple[bool, List[str]]:
        """
        检查方案是否满足所有约束。

        约束规则：
        1. 每个任务最多分配给一个骑手
        2. 每个骑手不超过其容量上限
        3. 分配的分数必须有效（非 inf）

        Returns:
            (is_valid, list_of_violations)
        """
        violations = []

        # 检查1：任务唯一分配
        task_counts = {}
        for a in solution.assignments:
            task_counts[a.task_id] = task_counts.get(a.task_id, 0) + 1
        for tid, cnt in task_counts.items():
            if cnt > 1:
                violations.append(f"任务 {tid} 被重复分配 {cnt} 次")

        # 检查2：骑手容量
        rider_cap_map = {r.rider_id: r.capacity for r in score_matrix.riders}
        for rid, load in solution.rider_loads.items():
            cap = rider_cap_map.get(rid, 5)
            if load > cap:
                violations.append(f"骑手 {rid} 超容量: {load}/{cap}")

        # 检查3：分数有效性
        task_idx_map = {t.task_id: t.index for t in score_matrix.tasks}
        rider_idx_map = {r.rider_id: r.index for r in score_matrix.riders}
        for a in solution.assignments:
            ti = task_idx_map.get(a.task_id)
            ri = rider_idx_map.get(a.rider_id)
            if ti is not None and ri is not None:
                if np.isinf(score_matrix.matrix[ti, ri]):
                    violations.append(f"无效分配: {a.task_id}→{a.rider_id} (分数=inf)")

        is_valid = len(violations) == 0
        return is_valid, violations
