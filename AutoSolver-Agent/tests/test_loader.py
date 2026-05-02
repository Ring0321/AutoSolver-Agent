"""
数据加载器测试
"""

import sys
import os
import tempfile
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader.data_loader import DataLoader
from loader.mock_generator import generate_score_matrix, generate_mock_datasets
from core.constants import INVALID_SCORE


class TestMockGenerator:
    def test_generate_basic(self):
        sm = generate_score_matrix(n_tasks=10, n_riders=3, seed=42)
        assert sm.n_tasks == 10
        assert sm.n_riders == 3
        assert sm.matrix.shape == (10, 3)

    def test_generate_with_sparsity(self):
        sm = generate_score_matrix(n_tasks=100, n_riders=20, sparsity=0.2, seed=42)
        sp = sm.get_sparsity()
        # 稀疏度应该接近 0.2（不完全精确因为确保每行至少一个有效值）
        assert sp > 0.05
        assert sp < 0.4

    def test_every_task_has_valid_rider(self):
        """确保每个任务至少有一个可分配的骑手"""
        sm = generate_score_matrix(n_tasks=50, n_riders=5, sparsity=0.5, seed=123)
        for i in range(sm.n_tasks):
            valid_riders = sm.get_valid_riders_for_task(i)
            assert len(valid_riders) > 0, f"Task {i} has no valid riders"

    def test_score_range(self):
        sm = generate_score_matrix(n_tasks=20, n_riders=5, score_range=(10.0, 50.0), seed=42)
        valid = sm.matrix[~np.isinf(sm.matrix)]
        assert valid.min() >= 10.0
        assert valid.max() <= 50.0

    def test_generate_mock_datasets(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = generate_mock_datasets(tmpdir, seed=42)
            assert "small" in paths
            assert "medium" in paths
            assert "large" in paths
            assert os.path.exists(paths["small"]["scores"])


class TestDataLoader:
    def test_load_from_csv(self):
        """测试从 CSV 加载"""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 先生成 Mock 数据
            generate_mock_datasets(tmpdir, seed=42)
            # 再加载
            sm = DataLoader.load_score_matrix(
                os.path.join(tmpdir, "small.csv"),
                os.path.join(tmpdir, "small_riders.csv")
            )
            assert sm.n_tasks == 20
            assert sm.n_riders == 5
            assert len(sm.tasks) == 20
            assert len(sm.riders) == 5

    def test_load_from_numpy(self):
        matrix = np.array([[10, 20], [30, 40], [50, 60]], dtype=float)
        sm = DataLoader.load_from_numpy(matrix)
        assert sm.n_tasks == 3
        assert sm.n_riders == 2
        assert sm.get_score(0, 0) == 10.0

    def test_invalid_scores_converted(self):
        """测试 -1 值被正确转换为 inf"""
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame(
                {"R1": [10.0, -1, 30.0], "R2": [-1, 20.0, 40.0]},
                index=["T1", "T2", "T3"]
            )
            csv_path = os.path.join(tmpdir, "test.csv")
            df.to_csv(csv_path, index_label="task_id")

            sm = DataLoader.load_score_matrix(csv_path)
            assert np.isinf(sm.get_score(0, 1))  # T1-R2 was -1
            assert np.isinf(sm.get_score(1, 0))  # T2-R1 was -1
            assert sm.get_score(0, 0) == 10.0     # T1-R1 valid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
