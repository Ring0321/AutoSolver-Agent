"""
方案表示

Solution 类统一表示一个求解方案，包含分配结果、得分、元数据。
支持双目标比较：先比较接单数（越多越好），再比较总分（越低越好）。
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import time

from core.models import Assignment


@dataclass
class Solution:
    """
    求解方案

    统一表示所有 Solver 的输出结果。
    """
    # 分配结果
    assignments: List[Assignment] = field(default_factory=list)
    unassigned_tasks: List[str] = field(default_factory=list)

    # 双目标得分
    assigned_count: int = 0          # 主目标：成功分配的任务数（越多越好）
    total_score: float = 0.0         # 次目标：总分数（越低越好）

    # 元数据
    total_tasks: int = 0             # 总任务数
    total_riders: int = 0            # 总骑手数
    solver_name: str = ""            # 使用的求解策略名称
    solve_time: float = 0.0          # 求解耗时（秒）
    explanation: str = ""            # 策略选择说明（可解释性）
    iteration: int = 0               # 迭代轮次

    # 骑手负载详情
    rider_loads: Dict[str, int] = field(default_factory=dict)

    @property
    def assignment_rate(self) -> float:
        """接单率"""
        return self.assigned_count / self.total_tasks if self.total_tasks > 0 else 0.0

    @property
    def avg_score(self) -> float:
        """平均分配分数"""
        return self.total_score / self.assigned_count if self.assigned_count > 0 else 0.0

    @property
    def fitness(self) -> Tuple[int, float]:
        """
        适应度值，用于方案比较。

        返回 (接单数, -总分) 的元组，支持字典序比较：
        - 先比较接单数（越多越好）
        - 接单数相同时比较总分（越低越好，所以取负）
        """
        return (self.assigned_count, -self.total_score)

    def is_better_than(self, other: Optional['Solution']) -> bool:
        """
        判断当前方案是否优于另一个方案。

        规则：
        1. other 为 None → 当前方案更好
        2. 接单数更多 → 当前方案更好
        3. 接单数相同，总分更低 → 当前方案更好
        """
        if other is None:
            return True
        return self.fitness > other.fitness

    def get_summary(self) -> str:
        """获取方案摘要文本"""
        lines = [
            f"=== 求解方案 [{self.solver_name}] ===",
            f"接单数: {self.assigned_count}/{self.total_tasks} ({self.assignment_rate:.1%})",
            f"总分数: {self.total_score:.2f}",
            f"平均分: {self.avg_score:.2f}",
            f"耗时:   {self.solve_time:.3f}s",
            f"迭代:   第{self.iteration}轮",
        ]
        if self.rider_loads:
            loads = list(self.rider_loads.values())
            lines.append(f"骑手负载: avg={sum(loads)/len(loads):.1f}, "
                         f"max={max(loads)}, min={min(loads)}")
        if self.explanation:
            lines.append(f"策略说明: {self.explanation}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """序列化为字典"""
        return {
            "solver_name": self.solver_name,
            "assigned_count": self.assigned_count,
            "total_tasks": self.total_tasks,
            "total_score": self.total_score,
            "assignment_rate": round(self.assignment_rate, 4),
            "avg_score": round(self.avg_score, 4),
            "solve_time": round(self.solve_time, 4),
            "iteration": self.iteration,
            "explanation": self.explanation,
            "assignments": [
                {"task_id": a.task_id, "rider_id": a.rider_id,
                 "score": a.score, "reason": a.reason}
                for a in self.assignments
            ],
            "unassigned_tasks": self.unassigned_tasks,
            "rider_loads": self.rider_loads,
        }

    def __repr__(self) -> str:
        return (f"Solution({self.solver_name}: "
                f"{self.assigned_count}/{self.total_tasks} assigned, "
                f"score={self.total_score:.2f}, "
                f"time={self.solve_time:.3f}s)")
