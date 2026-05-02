"""
AutoSolver Agent — 主入口

面向即时配送场景的智能订单分配求解系统。
"""

import argparse
import json
import os
import sys
import time

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from core.solution import Solution
from loader.data_loader import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(
        description="AutoSolver Agent — 智能订单分配求解系统"
    )
    parser.add_argument(
        "--data", type=str, default="small",
        help="数据规模或路径 (small/medium/large 或 CSV 文件路径)"
    )
    parser.add_argument(
        "--solver", type=str, default="greedy",
        help="求解器 (greedy/ilp/hungarian/heuristic/local_search/agent)"
    )
    parser.add_argument(
        "--time-limit", type=float, default=10.0,
        help="时间限制（秒）"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="输出文件路径（JSON）"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="详细输出模式"
    )
    return parser.parse_args()


def load_data(data_arg: str):
    """根据参数加载数据"""
    if data_arg in ("small", "medium", "large"):
        return DataLoader.load_mock(data_arg)
    elif os.path.exists(data_arg):
        return DataLoader.load_score_matrix(data_arg)
    else:
        print(f"错误: 数据不存在 — {data_arg}")
        print("使用 --data small/medium/large 加载 Mock 数据")
        print("或指定 CSV 文件路径")
        sys.exit(1)


def main():
    args = parse_args()

    print("=" * 60)
    print("  AutoSolver Agent — 智能订单分配求解系统")
    print("=" * 60)

    # 加载数据
    print(f"\n[1] 加载数据: {args.data}")
    score_matrix = load_data(args.data)
    print(f"    {score_matrix}")

    # 选择求解器
    print(f"\n[2] 求解器: {args.solver}")
    print(f"    时间限制: {args.time_limit}s")

    start_time = time.time()

    # Phase 2+ 将在这里集成具体 Solver
    # 目前只输出数据信息
    if args.solver == "greedy":
        print("\n    [提示] Greedy Solver 将在 Phase 2 实现")
        print(f"    数据已就绪: {score_matrix.n_tasks} 任务 × {score_matrix.n_riders} 骑手")
        stats = score_matrix.get_score_stats()
        print(f"    分数范围: [{stats['min']:.1f}, {stats['max']:.1f}]")
        print(f"    分数均值: {stats['mean']:.1f} ± {stats['std']:.1f}")
        print(f"    稀疏度:   {score_matrix.get_sparsity():.1%}")
    else:
        print(f"\n    [提示] {args.solver} Solver 将在后续阶段实现")

    elapsed = time.time() - start_time
    print(f"\n[3] 耗时: {elapsed:.3f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
