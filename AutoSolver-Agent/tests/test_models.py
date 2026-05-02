"""
核心数据模型测试
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.models import Task, Rider, Assignment, ScoreMatrix
from core.solution import Solution
from core.constants import INVALID_SCORE


class TestTask:
    def test_create_task(self):
        t = Task(task_id="T0001", index=0)
        assert t.task_id == "T0001"
        assert t.index == 0

    def test_task_repr(self):
        t = Task(task_id="T0001", index=0)
        assert "T0001" in repr(t)


class TestRider:
    def test_create_rider(self):
        r = Rider(rider_id="R001", index=0, capacity=5)
        assert r.rider_id == "R001"
        assert r.capacity == 5

    def test_default_capacity(self):
        r = Rider(rider_id="R001", index=0)
        assert r.capacity == 5


class TestAssignment:
    def test_create_assignment(self):
        a = Assignment(task_id="T0001", rider_id="R001", score=15.5, reason="closest")
        assert a.task_id == "T0001"
        assert a.rider_id == "R001"
        assert a.score == 15.5
        assert a.reason == "closest"


class TestScoreMatrix:
    def setup_method(self):
        """创建测试用的分数矩阵"""
        self.matrix = np.array([
            [10.0, 20.0, 30.0],
            [15.0, np.inf, 25.0],
            [np.inf, 12.0, 18.0],
        ])
        self.tasks = [Task(f"T{i+1}", i) for i in range(3)]
        self.riders = [Rider(f"R{j+1}", j) for j in range(3)]
        self.sm = ScoreMatrix(matrix=self.matrix, tasks=self.tasks, riders=self.riders)

    def test_shape(self):
        assert self.sm.n_tasks == 3
        assert self.sm.n_riders == 3
        assert self.sm.shape == (3, 3)

    def test_get_score(self):
        assert self.sm.get_score(0, 0) == 10.0
        assert self.sm.get_score(0, 2) == 30.0

    def test_is_valid_assignment(self):
        assert self.sm.is_valid_assignment(0, 0) is True
        assert self.sm.is_valid_assignment(1, 1) is False  # inf
        assert self.sm.is_valid_assignment(2, 0) is False  # inf

    def test_get_valid_riders(self):
        valid = self.sm.get_valid_riders_for_task(1)
        assert 0 in valid      # 15.0
        assert 1 not in valid   # inf
        assert 2 in valid      # 25.0

    def test_get_valid_tasks(self):
        valid = self.sm.get_valid_tasks_for_rider(0)
        assert 0 in valid      # 10.0
        assert 1 in valid      # 15.0
        assert 2 not in valid   # inf

    def test_sparsity(self):
        sp = self.sm.get_sparsity()
        assert abs(sp - 2/9) < 0.01  # 2 个 inf / 9 个值

    def test_score_stats(self):
        stats = self.sm.get_score_stats()
        assert stats["min"] == 10.0
        assert stats["max"] == 30.0
        assert stats["mean"] > 0


class TestSolution:
    def test_empty_solution(self):
        s = Solution(total_tasks=10)
        assert s.assigned_count == 0
        assert s.assignment_rate == 0.0
        assert s.total_score == 0.0

    def test_fitness_comparison(self):
        """测试双目标比较"""
        s1 = Solution(assigned_count=8, total_score=100.0, total_tasks=10)
        s2 = Solution(assigned_count=7, total_score=50.0, total_tasks=10)
        # s1 接单数更多，即使总分更高也应该更好
        assert s1.is_better_than(s2)

    def test_fitness_tiebreak(self):
        """接单数相同时比较总分"""
        s1 = Solution(assigned_count=8, total_score=80.0, total_tasks=10)
        s2 = Solution(assigned_count=8, total_score=100.0, total_tasks=10)
        # 接单数相同，s1 总分更低所以更好
        assert s1.is_better_than(s2)
        assert not s2.is_better_than(s1)

    def test_is_better_than_none(self):
        s = Solution(assigned_count=5, total_score=50.0, total_tasks=10)
        assert s.is_better_than(None)

    def test_summary(self):
        s = Solution(
            assigned_count=8, total_score=120.0, total_tasks=10,
            solver_name="greedy", solve_time=0.5
        )
        summary = s.get_summary()
        assert "greedy" in summary
        assert "8/10" in summary

    def test_to_dict(self):
        s = Solution(
            assigned_count=5, total_score=50.0, total_tasks=10,
            solver_name="test", solve_time=1.0
        )
        d = s.to_dict()
        assert d["solver_name"] == "test"
        assert d["assigned_count"] == 5
        assert d["total_score"] == 50.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
