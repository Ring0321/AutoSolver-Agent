"""
实验日志 — Experiment Log

记录 Agent 每一轮策略执行的完整上下文：
- 选择了什么策略
- 为什么选择（决策理由）
- 执行结果如何
- 是否改进了当前最优解
- 改进幅度

提供分析方法，帮助 DecisionEngine 做出反思决策。
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class Experiment:
    """单次实验记录"""
    round: int               # 第几轮
    strategy_name: str        # 策略名称
    category: str             # 策略类型
    reason: str               # Agent 选择该策略的决策理由
    score_before: float       # 执行前最优分（inf 表示无解）
    score_after: float        # 该策略产生的分数
    assigned_before: int      # 执行前最优解的接单数
    assigned_after: int       # 该策略的接单数
    improvement: float        # 分数改进幅度 (正=改善, 负=变差)
    time_used: float          # 执行耗时
    was_kept: bool            # 是否被保留为新的最优解
    warm_started: bool        # 是否使用了预热解

    def to_dict(self) -> dict:
        return {
            "round": self.round,
            "strategy": self.strategy_name,
            "category": self.category,
            "reason": self.reason,
            "score_before": round(self.score_before, 2) if self.score_before < 1e9 else "N/A",
            "score_after": round(self.score_after, 2),
            "assigned": self.assigned_after,
            "improvement": round(self.improvement, 2),
            "time": round(self.time_used, 4),
            "kept": self.was_kept,
            "warm_start": self.warm_started,
        }


class ExperimentLog:
    """
    实验日志管理器

    提供历史分析能力，帮助 DecisionEngine 做出自适应决策。
    """

    def __init__(self):
        self.experiments: List[Experiment] = []

    def add(self, exp: Experiment):
        self.experiments.append(exp)

    @property
    def total_rounds(self) -> int:
        return len(self.experiments)

    @property
    def has_feasible_solution(self) -> bool:
        """是否已经有可行解"""
        return any(e.was_kept for e in self.experiments)

    def get_tried_strategies(self) -> List[str]:
        """已尝试过的策略名列表"""
        return [e.strategy_name for e in self.experiments]

    def get_tried_categories(self) -> set:
        """已尝试过的策略类型集合"""
        return {e.category for e in self.experiments}

    def get_untried_from(self, available_names: List[str]) -> List[str]:
        """从可用策略中找出尚未尝试过的"""
        tried = set(self.get_tried_strategies())
        return [n for n in available_names if n not in tried]

    def count_strategy_attempts(self, strategy_name: str) -> int:
        """某策略被尝试的次数"""
        return sum(1 for e in self.experiments if e.strategy_name == strategy_name)

    def get_strategy_improvements(self, strategy_name: str) -> List[float]:
        """某策略历次的改进幅度列表"""
        return [e.improvement for e in self.experiments if e.strategy_name == strategy_name]

    def was_strategy_effective(self, strategy_name: str) -> bool:
        """某策略是否曾经产生过改进"""
        return any(e.improvement > 0 and e.strategy_name == strategy_name
                   for e in self.experiments)

    def get_best_category(self) -> Optional[str]:
        """历史中产生最大单次改进的策略类型"""
        kept = [e for e in self.experiments if e.was_kept and e.improvement > 0]
        if not kept:
            return None
        best_exp = max(kept, key=lambda e: e.improvement)
        return best_exp.category

    def get_consecutive_no_improve(self) -> int:
        """从最后一次往前数，连续无改进的轮数"""
        count = 0
        for e in reversed(self.experiments):
            if e.was_kept and e.improvement > 0:
                break
            count += 1
        return count

    def last_experiment(self) -> Optional[Experiment]:
        """最近一次实验"""
        return self.experiments[-1] if self.experiments else None

    def get_category_stats(self) -> Dict[str, Dict]:
        """各策略类型的统计汇总"""
        stats = {}
        for e in self.experiments:
            cat = e.category
            if cat not in stats:
                stats[cat] = {
                    "attempts": 0,
                    "improvements": 0,
                    "total_improvement": 0.0,
                    "total_time": 0.0,
                }
            stats[cat]["attempts"] += 1
            if e.improvement > 0:
                stats[cat]["improvements"] += 1
                stats[cat]["total_improvement"] += e.improvement
            stats[cat]["total_time"] += e.time_used
        return stats

    def to_dict_list(self) -> List[dict]:
        """所有实验的字典列表（用于 API 返回）"""
        return [e.to_dict() for e in self.experiments]

    def get_summary(self) -> str:
        """生成人类可读的实验摘要"""
        if not self.experiments:
            return "No experiments conducted."

        lines = [f"=== Experiment Log ({self.total_rounds} rounds) ==="]
        for e in self.experiments:
            marker = " [+]KEPT" if e.was_kept else " [-]discarded"
            warm = " (warm)" if e.warm_started else ""
            lines.append(
                f"  R{e.round} [{e.strategy_name}]{warm}: "
                f"score={e.score_after:.1f}, "
                f"Δ={e.improvement:+.1f}{marker}"
            )
            lines.append(f"       Reason: {e.reason}")

        return "\n".join(lines)
