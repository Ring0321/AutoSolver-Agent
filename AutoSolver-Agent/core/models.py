"""
核心数据模型

定义 AutoSolver Agent 系统中的核心数据结构：
- Task: 配送任务
- Rider: 骑手
- Assignment: 单个任务分配结果
- ScoreMatrix: 分数矩阵封装
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
import numpy as np


@dataclass
class Task:
    """配送任务"""
    task_id: str                 # 任务 ID
    index: int                   # 在分数矩阵中的行索引

    def __repr__(self) -> str:
        return f"Task({self.task_id})"


@dataclass
class Rider:
    """骑手"""
    rider_id: str                # 骑手 ID
    index: int                   # 在分数矩阵中的列索引
    capacity: int = 5            # 最大接单数

    def __repr__(self) -> str:
        return f"Rider({self.rider_id}, cap={self.capacity})"


@dataclass
class Assignment:
    """单个任务的分配结果"""
    task_id: str                 # 任务 ID
    rider_id: str                # 骑手 ID
    score: float                 # 该分配的分数
    reason: str = ""             # 分配原因（可解释性）

    def __repr__(self) -> str:
        return f"Assignment({self.task_id}→{self.rider_id}, score={self.score:.2f})"


@dataclass
class ScoreMatrix:
    """
    分数矩阵封装

    score_matrix[i][j] 表示任务 i 分配给骑手 j 的预计算分数。
    分数越低越好。inf 表示不可分配。
    """
    matrix: np.ndarray                    # shape: (n_tasks, n_riders)
    tasks: List[Task] = field(default_factory=list)
    riders: List[Rider] = field(default_factory=list)

    @property
    def n_tasks(self) -> int:
        """任务数量"""
        return self.matrix.shape[0]

    @property
    def n_riders(self) -> int:
        """骑手数量"""
        return self.matrix.shape[1]

    @property
    def shape(self) -> tuple:
        """矩阵形状"""
        return self.matrix.shape

    def get_score(self, task_idx: int, rider_idx: int) -> float:
        """获取指定任务-骑手组合的分数"""
        return self.matrix[task_idx, rider_idx]

    def is_valid_assignment(self, task_idx: int, rider_idx: int) -> bool:
        """判断该分配是否有效（分数非 inf）"""
        return not np.isinf(self.matrix[task_idx, rider_idx])

    def get_valid_riders_for_task(self, task_idx: int) -> List[int]:
        """获取某任务所有可分配的骑手索引"""
        return [j for j in range(self.n_riders)
                if not np.isinf(self.matrix[task_idx, j])]

    def get_valid_tasks_for_rider(self, rider_idx: int) -> List[int]:
        """获取某骑手所有可接的任务索引"""
        return [i for i in range(self.n_tasks)
                if not np.isinf(self.matrix[i, rider_idx])]

    def get_sparsity(self) -> float:
        """获取矩阵稀疏度（inf 值占比）"""
        total = self.matrix.size
        invalid = np.isinf(self.matrix).sum()
        return invalid / total if total > 0 else 0.0

    def get_score_stats(self) -> Dict[str, float]:
        """获取有效分数的统计信息"""
        valid_scores = self.matrix[~np.isinf(self.matrix)]
        if len(valid_scores) == 0:
            return {"min": 0, "max": 0, "mean": 0, "std": 0}
        return {
            "min": float(np.min(valid_scores)),
            "max": float(np.max(valid_scores)),
            "mean": float(np.mean(valid_scores)),
            "std": float(np.std(valid_scores)),
        }

    def __repr__(self) -> str:
        stats = self.get_score_stats()
        return (f"ScoreMatrix({self.n_tasks} tasks × {self.n_riders} riders, "
                f"sparsity={self.get_sparsity():.1%}, "
                f"score_range=[{stats['min']:.1f}, {stats['max']:.1f}])")
