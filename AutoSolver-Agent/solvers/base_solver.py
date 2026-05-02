"""
Solver 基类

所有求解器必须继承 BaseSolver 并实现 solve() 方法。
"""

import time
from abc import ABC, abstractmethod
from typing import Optional

from core.models import ScoreMatrix
from core.solution import Solution


class BaseSolver(ABC):
    """求解器基类"""

    def __init__(self, name: str, time_limit: float = 10.0):
        self.name = name
        self.time_limit = time_limit
        self._start_time: float = 0

    def _start_timer(self):
        """开始计时"""
        self._start_time = time.time()

    def _elapsed(self) -> float:
        """已用时间"""
        return time.time() - self._start_time

    def _remaining(self) -> float:
        """剩余时间"""
        return max(0, self.time_limit - self._elapsed())

    def _is_timeout(self, margin: float = 0.5) -> bool:
        """是否即将超时（预留 margin 秒安全边际）"""
        return self._remaining() < margin

    @abstractmethod
    def solve(self, score_matrix: ScoreMatrix, initial_solution: Optional[Solution] = None) -> Solution:
        """
        求解方法。

        Args:
            score_matrix: 分数矩阵
            initial_solution: 初始方案（用于改进型 Solver）

        Returns:
            Solution 对象
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name}, limit={self.time_limit}s)"
