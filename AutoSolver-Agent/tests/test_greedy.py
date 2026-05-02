"""
Greedy Solver 和评分系统测试
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import Task, Rider, ScoreMatrix, Assignment
from core.solution import Solution
from solvers.greedy_solver import GreedySolver
from evaluation.evaluator import Evaluator
from loader.mock_generator import generate_score_matrix


class TestGreedySolver:
    def test_small_solve(self):
        """小规模数据求解"""
        sm = generate_score_matrix(n_tasks=10, n_riders=3, sparsity=0, seed=42)
        solver = GreedySolver(time_limit=10.0)
        sol = solver.solve(sm)

        assert sol.assigned_count > 0
        assert sol.assigned_count <= 10
        assert sol.total_score > 0
        assert sol.solver_name == "greedy"
        assert sol.solve_time >= 0

    def test_all_tasks_assigned_when_capacity_enough(self):
        """容量足够时所有任务应被分配"""
        # 5个任务，3个骑手每人容量5 → 总容量15 >> 5
        sm = generate_score_matrix(n_tasks=5, n_riders=3, sparsity=0, seed=42)
        solver = GreedySolver()
        sol = solver.solve(sm)
        assert sol.assigned_count == 5  # 所有任务都应该分配

    def test_capacity_constraint(self):
        """容量约束测试"""
        # 10个任务，2个骑手每人容量3 → 总容量6 < 10
        matrix = np.random.uniform(1, 50, size=(10, 2))
        tasks = [Task(f"T{i}", i) for i in range(10)]
        riders = [Rider(f"R{j}", j, capacity=3) for j in range(2)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        solver = GreedySolver()
        sol = solver.solve(sm)
        assert sol.assigned_count <= 6  # 最多6个（每骑手3个）

    def test_selects_lowest_scores(self):
        """验证贪心选择最低分"""
        matrix = np.array([
            [100.0, 1.0],
            [2.0, 200.0],
        ])
        tasks = [Task("T1", 0), Task("T2", 1)]
        riders = [Rider("R1", 0, capacity=5), Rider("R2", 1, capacity=5)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        solver = GreedySolver()
        sol = solver.solve(sm)

        assert sol.assigned_count == 2
        # T1 应该分给 R2 (score=1), T2 应该分给 R1 (score=2)
        assignment_map = {a.task_id: a for a in sol.assignments}
        assert assignment_map["T1"].rider_id == "R2"
        assert assignment_map["T1"].score == 1.0
        assert assignment_map["T2"].rider_id == "R1"
        assert assignment_map["T2"].score == 2.0

    def test_handles_inf_scores(self):
        """处理无效分配"""
        matrix = np.array([
            [10.0, np.inf],
            [np.inf, 20.0],
        ])
        tasks = [Task("T1", 0), Task("T2", 1)]
        riders = [Rider("R1", 0), Rider("R2", 1)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        solver = GreedySolver()
        sol = solver.solve(sm)
        assert sol.assigned_count == 2
        assert sol.total_score == 30.0

    def test_medium_scale_performance(self):
        """中规模数据性能"""
        sm = generate_score_matrix(n_tasks=100, n_riders=20, seed=42)
        solver = GreedySolver(time_limit=10.0)
        sol = solver.solve(sm)

        assert sol.assigned_count > 0
        assert sol.solve_time < 1.0  # 贪心应该很快

    def test_large_scale_performance(self):
        """大规模数据性能"""
        sm = generate_score_matrix(n_tasks=500, n_riders=50, seed=42)
        solver = GreedySolver(time_limit=10.0)
        sol = solver.solve(sm)

        assert sol.assigned_count > 0
        assert sol.solve_time < 5.0


class TestEvaluator:
    def test_evaluate_basic(self):
        matrix = np.array([[10.0, 20.0], [30.0, 40.0]])
        tasks = [Task("T1", 0), Task("T2", 1)]
        riders = [Rider("R1", 0), Rider("R2", 1)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        assignments = [
            Assignment("T1", "R1", 10.0),
            Assignment("T2", "R2", 40.0),
        ]
        sol = Evaluator.evaluate(assignments, sm, solver_name="test")
        assert sol.assigned_count == 2
        assert sol.total_score == 50.0
        assert sol.assignment_rate == 1.0
        assert len(sol.unassigned_tasks) == 0

    def test_evaluate_partial(self):
        matrix = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        tasks = [Task("T1", 0), Task("T2", 1), Task("T3", 2)]
        riders = [Rider("R1", 0), Rider("R2", 1)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        assignments = [Assignment("T1", "R1", 10.0)]
        sol = Evaluator.evaluate(assignments, sm)
        assert sol.assigned_count == 1
        assert len(sol.unassigned_tasks) == 2

    def test_constraint_check_valid(self):
        matrix = np.array([[10.0, 20.0], [30.0, 40.0]])
        tasks = [Task("T1", 0), Task("T2", 1)]
        riders = [Rider("R1", 0, capacity=5), Rider("R2", 1, capacity=5)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        sol = Solution(
            assignments=[
                Assignment("T1", "R1", 10.0),
                Assignment("T2", "R2", 40.0),
            ],
            rider_loads={"R1": 1, "R2": 1}
        )
        valid, violations = Evaluator.check_constraints(sol, sm)
        assert valid is True
        assert len(violations) == 0

    def test_constraint_check_duplicate_task(self):
        matrix = np.array([[10.0, 20.0]])
        tasks = [Task("T1", 0)]
        riders = [Rider("R1", 0), Rider("R2", 1)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        sol = Solution(
            assignments=[
                Assignment("T1", "R1", 10.0),
                Assignment("T1", "R2", 20.0),  # duplicate!
            ],
            rider_loads={"R1": 1, "R2": 1}
        )
        valid, violations = Evaluator.check_constraints(sol, sm)
        assert valid is False
        assert any("重复分配" in v for v in violations)

    def test_constraint_check_over_capacity(self):
        matrix = np.array([[10.0], [20.0], [30.0]])
        tasks = [Task(f"T{i}", i) for i in range(3)]
        riders = [Rider("R1", 0, capacity=2)]
        sm = ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

        sol = Solution(
            assignments=[
                Assignment("T0", "R1", 10.0),
                Assignment("T1", "R1", 20.0),
                Assignment("T2", "R1", 30.0),
            ],
            rider_loads={"R1": 3}
        )
        valid, violations = Evaluator.check_constraints(sol, sm)
        assert valid is False
        assert any("超容量" in v for v in violations)

    def test_greedy_solution_passes_constraints(self):
        """验证贪心求解结果通过约束检查"""
        sm = generate_score_matrix(n_tasks=50, n_riders=10, seed=42)
        solver = GreedySolver()
        sol = solver.solve(sm)

        valid, violations = Evaluator.check_constraints(sol, sm)
        assert valid is True, f"Violations: {violations}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
