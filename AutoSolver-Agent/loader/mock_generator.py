"""
Mock 数据生成器

生成模拟的任务-骑手分数矩阵数据，用于开发和测试。
支持三种规模：small(20×5), medium(100×20), large(500×50)。
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Tuple, Optional

from core.models import Task, Rider, ScoreMatrix
from core.constants import INVALID_SCORE


def generate_score_matrix(
    n_tasks: int,
    n_riders: int,
    score_range: Tuple[float, float] = (1.0, 100.0),
    sparsity: float = 0.1,
    seed: Optional[int] = None
) -> ScoreMatrix:
    """
    生成模拟分数矩阵。

    Args:
        n_tasks: 任务数量
        n_riders: 骑手数量
        score_range: 分数范围 (min, max)
        sparsity: 稀疏度（无效分配的比例，0~1）
        seed: 随机种子

    Returns:
        ScoreMatrix 对象
    """
    if seed is not None:
        np.random.seed(seed)

    # 生成基础分数矩阵
    low, high = score_range
    matrix = np.random.uniform(low, high, size=(n_tasks, n_riders))

    # 添加稀疏性（部分分配标记为无效）
    if sparsity > 0:
        mask = np.random.random(size=(n_tasks, n_riders)) < sparsity
        # 确保每个任务至少有一个有效骑手
        for i in range(n_tasks):
            if mask[i].all():
                # 随机保留一个有效骑手
                valid_j = np.random.randint(0, n_riders)
                mask[i, valid_j] = False
        matrix[mask] = INVALID_SCORE

    # 创建 Task 和 Rider 对象
    tasks = [Task(task_id=f"T{i+1:04d}", index=i) for i in range(n_tasks)]
    riders = [Rider(rider_id=f"R{j+1:03d}", index=j) for j in range(n_riders)]

    return ScoreMatrix(matrix=matrix, tasks=tasks, riders=riders)


def generate_mock_datasets(
    output_dir: str,
    config_path: Optional[str] = None,
    seed: int = 42
) -> dict:
    """
    生成三组标准 Mock 数据集并保存到文件。

    Args:
        output_dir: 输出目录
        config_path: 配置文件路径（可选）
        seed: 随机种子

    Returns:
        各数据集的路径字典
    """
    # 读取配置
    scales = {
        "small": {"tasks": 20, "riders": 5},
        "medium": {"tasks": 100, "riders": 20},
        "large": {"tasks": 500, "riders": 50},
    }

    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
            if "mock" in config:
                scales.update(config["mock"])

    os.makedirs(output_dir, exist_ok=True)
    result_paths = {}

    for scale_name, params in scales.items():
        n_tasks = params["tasks"]
        n_riders = params["riders"]

        # 生成分数矩阵
        sm = generate_score_matrix(
            n_tasks=n_tasks,
            n_riders=n_riders,
            score_range=(1.0, 100.0),
            sparsity=0.05 if scale_name == "small" else 0.1,
            seed=seed + hash(scale_name) % 1000
        )

        # 保存为 CSV：行=任务，列=骑手，值=分数
        df = pd.DataFrame(
            sm.matrix,
            index=[t.task_id for t in sm.tasks],
            columns=[r.rider_id for r in sm.riders]
        )
        # 将 inf 替换为 -1 用于 CSV 存储
        df_save = df.replace(np.inf, -1)

        csv_path = os.path.join(output_dir, f"{scale_name}.csv")
        df_save.to_csv(csv_path, index_label="task_id")

        # 保存骑手容量信息
        riders_info = pd.DataFrame({
            "rider_id": [r.rider_id for r in sm.riders],
            "capacity": [r.capacity for r in sm.riders]
        })
        riders_path = os.path.join(output_dir, f"{scale_name}_riders.csv")
        riders_info.to_csv(riders_path, index=False)

        result_paths[scale_name] = {
            "scores": csv_path,
            "riders": riders_path,
            "tasks": n_tasks,
            "riders_count": n_riders
        }

        print(f"[MockGenerator] {scale_name}: {n_tasks}×{n_riders} → {csv_path}")

    return result_paths


if __name__ == "__main__":
    import sys

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(project_root, "data", "mock")
    config_path = os.path.join(project_root, "config.json")

    print("=" * 50)
    print("AutoSolver Agent — Mock 数据生成器")
    print("=" * 50)

    paths = generate_mock_datasets(output_dir, config_path)

    print("\n生成完成！")
    for name, info in paths.items():
        print(f"  {name}: {info['tasks']}任务 × {info['riders_count']}骑手 → {info['scores']}")
