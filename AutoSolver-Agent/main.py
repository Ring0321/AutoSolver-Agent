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
from solvers.greedy_solver import GreedySolver
from solvers.adaptive_greedy_solver import AdaptiveGreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from evaluation.evaluator import Evaluator
from agent.auto_solver import AutoSolverAgent


# 注册可用的 Solver
def _make_agent(tl):
    agent = AutoSolverAgent(time_limit=tl)
    return type('AgentWrapper', (), {'solve': lambda self, sm, init=None: agent.solve(sm), 'agent': agent})()

SOLVERS = {
    "greedy": lambda tl: GreedySolver(time_limit=tl),
    "adaptive_greedy": lambda tl: AdaptiveGreedySolver(time_limit=tl),
    "ilp": lambda tl: ILPSolver(time_limit=tl),
    "hungarian": lambda tl: HungarianSolver(time_limit=tl),
    "heuristic": lambda tl: HeuristicSolver(time_limit=tl),
    "local_search": lambda tl: LocalSearchSolver(time_limit=tl),
    "agent": lambda tl: _make_agent(tl),
}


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
        choices=list(SOLVERS.keys()),
        help="求解器 (greedy)"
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

    # 创建 Solver
    print(f"\n[2] 求解器: {args.solver}")
    print(f"    时间限制: {args.time_limit}s")

    solver = SOLVERS[args.solver](args.time_limit)

    # 求解
    print("\n[3] 求解中...")
    solution = solver.solve(score_matrix)

    # 约束检查
    valid, violations = Evaluator.check_constraints(solution, score_matrix)

    # 输出结果
    print(f"\n{solution.get_summary()}")
    print(f"\n约束检查: {'[PASS] 通过' if valid else '[FAIL] 失败'}")
    if violations:
        for v in violations:
            print(f"  - {v}")

    # 保存结果
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(solution.to_dict(), f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {args.output}")

    # 详细模式：显示每个分配
    if args.verbose:
        print("\n--- 分配详情 ---")
        for a in solution.assignments:
            print(f"  {a}")
        if solution.unassigned_tasks:
            print(f"\n未分配任务: {solution.unassigned_tasks}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
