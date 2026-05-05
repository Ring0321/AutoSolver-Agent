"""
策略注册表 — Strategy Registry

管理所有可用的求解策略及其元信息。
Agent 从注册表中自主发现、筛选和实例化策略，
而不是硬编码固定的策略序列。

每个策略包含：
- name: 唯一标识
- category: 策略类型（constructive/exact/metaheuristic/local）
- speed: 预期速度（fast/medium/slow）
- best_for: 擅长的问题特征
- requires_initial: 是否需要初始解
- solver_factory: 创建 Solver 实例的工厂函数
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict

from solvers.base_solver import BaseSolver
from solvers.greedy_solver import GreedySolver
from solvers.adaptive_greedy_solver import AdaptiveGreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from solvers.genetic_solver import GeneticSolver


@dataclass
class StrategyProfile:
    """策略元信息"""
    name: str
    category: str          # "constructive" | "exact" | "metaheuristic" | "local"
    speed: str             # "fast" | "medium" | "slow"
    best_for: List[str]    # 适用的问题特征标签
    requires_initial: bool # 是否需要初始解才能工作
    solver_factory: Callable[..., BaseSolver]  # 创建 solver 实例
    description: str = ""  # 人类可读描述
    min_time_needed: float = 0.5  # 最少需要的时间预算

    def matches_scale(self, scale: str) -> bool:
        """判断是否适合该规模"""
        return scale in self.best_for or "all" in self.best_for

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "category": self.category,
            "speed": self.speed,
            "best_for": self.best_for,
            "requires_initial": self.requires_initial,
            "description": self.description,
        }


class StrategyRegistry:
    """
    策略注册表 — Agent 的策略知识库

    Agent 通过注册表了解所有可用策略，
    根据问题特征和历史表现自主选择策略。
    """

    def __init__(self):
        self._profiles: Dict[str, StrategyProfile] = {}
        self._register_defaults()

    def _register_defaults(self):
        """注册所有默认策略"""

        self.register(StrategyProfile(
            name="adaptive_greedy",
            category="constructive",
            speed="fast",
            best_for=["all"],
            requires_initial=False,
            solver_factory=lambda tl: AdaptiveGreedySolver(time_limit=tl),
            description="自适应贪心：多维度评分排序，快速构造可行解",
            min_time_needed=0.3,
        ))

        self.register(StrategyProfile(
            name="greedy",
            category="constructive",
            speed="fast",
            best_for=["all"],
            requires_initial=False,
            solver_factory=lambda tl: GreedySolver(time_limit=tl),
            description="基础贪心：按分数排序依次分配",
            min_time_needed=0.2,
        ))

        self.register(StrategyProfile(
            name="hungarian",
            category="exact",
            speed="medium",
            best_for=["small", "medium"],
            requires_initial=False,
            solver_factory=lambda tl: HungarianSolver(time_limit=tl),
            description="匈牙利算法：多项式最优匹配（忽略容量则精确）",
            min_time_needed=0.5,
        ))

        self.register(StrategyProfile(
            name="ilp",
            category="exact",
            speed="slow",
            best_for=["small"],
            requires_initial=False,
            solver_factory=lambda tl: ILPSolver(time_limit=tl),
            description="整数线性规划：精确最优解（NP-hard，小规模适用）",
            min_time_needed=1.0,
        ))

        self.register(StrategyProfile(
            name="heuristic",
            category="metaheuristic",
            speed="medium",
            best_for=["all"],
            requires_initial=True,
            solver_factory=lambda tl: HeuristicSolver(time_limit=tl),
            description="自适应模拟退火：全局搜索 + 自适应冷却 + 重启机制",
            min_time_needed=1.0,
        ))

        self.register(StrategyProfile(
            name="local_search",
            category="local",
            speed="medium",
            best_for=["all"],
            requires_initial=True,
            solver_factory=lambda tl: LocalSearchSolver(time_limit=tl),
            description="局部搜索：多邻域操作迭代改进",
            min_time_needed=0.8,
        ))

        self.register(StrategyProfile(
            name="genetic",
            category="metaheuristic",
            speed="medium",
            best_for=["all"],
            requires_initial=True,
            solver_factory=lambda tl: GeneticSolver(time_limit=tl),
            description="遗传算法：岛屿模型种群进化，自适应交叉变异，全局搜索能力强",
            min_time_needed=1.5,
        ))

    def register(self, profile: StrategyProfile):
        """注册一个策略"""
        self._profiles[profile.name] = profile

    def get(self, name: str) -> Optional[StrategyProfile]:
        """获取策略元信息"""
        return self._profiles.get(name)

    def create_solver(self, name: str, time_limit: float) -> Optional[BaseSolver]:
        """创建 Solver 实例"""
        profile = self._profiles.get(name)
        if profile is None:
            return None
        return profile.solver_factory(time_limit)

    def all_names(self) -> List[str]:
        """所有策略名"""
        return list(self._profiles.keys())

    def filter_by_category(self, category: str) -> List[StrategyProfile]:
        """按类型筛选"""
        return [p for p in self._profiles.values() if p.category == category]

    def filter_by_scale(self, scale: str) -> List[StrategyProfile]:
        """按规模筛选适用策略"""
        return [p for p in self._profiles.values() if p.matches_scale(scale)]

    def filter_available(self, scale: str, has_initial: bool,
                         remaining_time: float) -> List[StrategyProfile]:
        """筛选当前可用的策略（综合考虑规模、初始解、时间）"""
        results = []
        for p in self._profiles.values():
            # 规模不匹配 → 跳过
            if not p.matches_scale(scale):
                continue
            # 需要初始解但没有 → 跳过
            if p.requires_initial and not has_initial:
                continue
            # 时间不够 → 跳过
            if remaining_time < p.min_time_needed:
                continue
            results.append(p)
        return results

    def to_dict_list(self) -> List[dict]:
        """所有策略的字典列表（用于 API 返回）"""
        return [p.to_dict() for p in self._profiles.values()]
