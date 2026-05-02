"""
数据加载器

从 CSV/JSON 文件加载分数矩阵数据，转换为 ScoreMatrix 对象。
支持 Mock 数据格式和后续赛题数据适配。
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Optional, List

from core.models import Task, Rider, ScoreMatrix
from core.constants import INVALID_SCORE, DEFAULT_RIDER_CAPACITY


class DataLoader:
    """数据加载器"""

    @staticmethod
    def load_score_matrix(
        scores_path: str,
        riders_path: Optional[str] = None,
    ) -> ScoreMatrix:
        """
        从 CSV 文件加载分数矩阵。

        CSV 格式：
        - 第一列为 task_id
        - 其余列名为 rider_id
        - 值为分数，-1 表示不可分配

        Args:
            scores_path: 分数矩阵 CSV 路径
            riders_path: 骑手信息 CSV 路径（可选，含 capacity）

        Returns:
            ScoreMatrix 对象
        """
        # 读取分数矩阵
        df = pd.read_csv(scores_path, index_col=0)

        # 提取任务和骑手 ID
        task_ids = list(df.index.astype(str))
        rider_ids = list(df.columns)

        # 转换为 numpy 数组，-1 替换为 inf
        matrix = df.values.astype(float)
        matrix[matrix < 0] = INVALID_SCORE

        # 创建 Task 对象
        tasks = [Task(task_id=tid, index=i) for i, tid in enumerate(task_ids)]

        # 创建 Rider 对象（带容量信息）
        capacities = {}
        if riders_path and os.path.exists(riders_path):
            riders_df = pd.read_csv(riders_path)
            for _, row in riders_df.iterrows():
                capacities[str(row['rider_id'])] = int(row.get('capacity', DEFAULT_RIDER_CAPACITY))

        riders = []
        for j, rid in enumerate(rider_ids):
            cap = capacities.get(rid, DEFAULT_RIDER_CAPACITY)
            riders.append(Rider(rider_id=rid, index=j, capacity=cap))

        return ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)

    @staticmethod
    def load_from_numpy(
        matrix: np.ndarray,
        capacities: Optional[List[int]] = None,
    ) -> ScoreMatrix:
        """
        从 numpy 数组直接创建 ScoreMatrix。

        Args:
            matrix: 分数矩阵 (n_tasks × n_riders)
            capacities: 每个骑手的容量列表

        Returns:
            ScoreMatrix 对象
        """
        n_tasks, n_riders = matrix.shape

        tasks = [Task(task_id=f"T{i+1:04d}", index=i) for i in range(n_tasks)]

        riders = []
        for j in range(n_riders):
            cap = capacities[j] if capacities and j < len(capacities) else DEFAULT_RIDER_CAPACITY
            riders.append(Rider(rider_id=f"R{j+1:03d}", index=j, capacity=cap))

        return ScoreMatrix(matrix=matrix.copy(), tasks=tasks, riders=riders)

    @staticmethod
    def load_mock(scale: str = "small", data_dir: Optional[str] = None) -> ScoreMatrix:
        """
        加载 Mock 数据。

        Args:
            scale: 规模 ("small", "medium", "large")
            data_dir: 数据目录（默认 data/mock/）

        Returns:
            ScoreMatrix 对象
        """
        if data_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_dir = os.path.join(project_root, "data", "mock")

        scores_path = os.path.join(data_dir, f"{scale}.csv")
        riders_path = os.path.join(data_dir, f"{scale}_riders.csv")

        if not os.path.exists(scores_path):
            raise FileNotFoundError(
                f"Mock 数据不存在: {scores_path}\n"
                f"请先运行: python -m loader.mock_generator"
            )

        return DataLoader.load_score_matrix(scores_path, riders_path)
