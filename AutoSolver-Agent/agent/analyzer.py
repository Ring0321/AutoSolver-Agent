"""
问题特征分析器

分析分数矩阵的特征，为策略选择提供依据：
- 规模分类（小/中/大）
- 稀疏度分析
- 分数分布特征
- 容量紧张度
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict

from core.models import ScoreMatrix
from core.constants import SCALE_SMALL_THRESHOLD, SCALE_MEDIUM_THRESHOLD, SPARSE_THRESHOLD


@dataclass
class ProblemFeatures:
    """问题特征"""
    n_tasks: int
    n_riders: int
    scale: str                    # "small", "medium", "large"
    sparsity: float               # 稀疏度
    is_sparse: bool               # 是否稀疏
    total_capacity: int           # 总容量
    capacity_ratio: float         # 容量/任务比
    is_capacity_tight: bool       # 容量是否紧张
    score_stats: Dict[str, float] # 分数统计
    score_cv: float               # 变异系数（标准差/均值）

    def get_summary(self) -> str:
        lines = [
            f"[ProblemAnalyzer]",
            f"  Scale: {self.scale} ({self.n_tasks}x{self.n_riders})",
            f"  Sparsity: {self.sparsity:.1%} {'(sparse)' if self.is_sparse else ''}",
            f"  Capacity: {self.total_capacity} (ratio={self.capacity_ratio:.1f}x) "
            f"{'[TIGHT]' if self.is_capacity_tight else '[OK]'}",
            f"  Scores: [{self.score_stats['min']:.1f}, {self.score_stats['max']:.1f}] "
            f"mean={self.score_stats['mean']:.1f} cv={self.score_cv:.2f}",
        ]
        return "\n".join(lines)


class ProblemAnalyzer:
    """分析问题特征"""

    @staticmethod
    def analyze(score_matrix: ScoreMatrix) -> ProblemFeatures:
        n = score_matrix.n_tasks
        m = score_matrix.n_riders

        # 规模分类
        if n <= SCALE_SMALL_THRESHOLD:
            scale = "small"
        elif n <= SCALE_MEDIUM_THRESHOLD:
            scale = "medium"
        else:
            scale = "large"

        # 稀疏度
        sparsity = score_matrix.get_sparsity()
        is_sparse = sparsity > SPARSE_THRESHOLD

        # 容量分析
        total_cap = sum(r.capacity for r in score_matrix.riders)
        cap_ratio = total_cap / n if n > 0 else float('inf')
        is_tight = cap_ratio < 1.2  # 容量余裕不足 20%

        # 分数统计
        stats = score_matrix.get_score_stats()
        score_cv = stats['std'] / stats['mean'] if stats['mean'] > 0 else 0

        return ProblemFeatures(
            n_tasks=n,
            n_riders=m,
            scale=scale,
            sparsity=sparsity,
            is_sparse=is_sparse,
            total_capacity=total_cap,
            capacity_ratio=cap_ratio,
            is_capacity_tight=is_tight,
            score_stats=stats,
            score_cv=score_cv,
        )
