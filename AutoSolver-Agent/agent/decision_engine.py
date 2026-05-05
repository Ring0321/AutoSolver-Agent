"""
决策引擎 — Decision Engine

Agent 的「大脑」，根据以下信息自主决定下一步策略：
1. 问题特征（ProblemFeatures）
2. 历史实验日志（ExperimentLog）
3. 剩余时间预算
4. 可用策略注册表（StrategyRegistry）

决策过程分三个阶段：
- Phase 1 (基线构建): 优先用快速构造策略建立初始可行解
- Phase 2 (精确探索): 根据规模尝试精确算法
- Phase 3 (自适应改进): 根据历史反馈迭代优化

每次决策输出：(策略名, 决策理由)
"""

from typing import Optional, Tuple, List

from agent.analyzer import ProblemFeatures
from agent.experiment_log import ExperimentLog
from agent.strategy_registry import StrategyRegistry, StrategyProfile


class DecisionEngine:
    """
    自主决策引擎 — THINK & REFLECT

    核心设计原则：
    - 无硬编码策略序列
    - 所有决策基于特征 + 历史 + 时间预算
    - 每个决策附带人类可读的理由
    """

    # 最大连续无改进轮数阈值（超过则切换策略方向）
    STALE_THRESHOLD = 2
    # 单个策略最大重复次数
    MAX_REPEATS = 3

    def decide_next(
        self,
        features: ProblemFeatures,
        log: ExperimentLog,
        remaining_time: float,
        registry: StrategyRegistry,
    ) -> Tuple[Optional[str], str]:
        """
        自主决定下一个要尝试的策略。

        Returns:
            (strategy_name, reason) — 如果 strategy_name=None 表示决定停止探索
        """

        # === 终止条件 ===
        if remaining_time < 0.5:
            return None, "剩余时间不足 0.5s，终止探索 | Remaining time < 0.5s, stopping"

        # 获取当前可用策略
        has_initial = log.has_feasible_solution
        available = registry.filter_available(
            scale=features.scale,
            has_initial=has_initial,
            remaining_time=remaining_time,
        )

        if not available:
            return None, "无可用策略（时间/规模限制） | No available strategies"

        # === Phase 1: 基线构建 ===
        if not has_initial:
            return self._phase_baseline(available, log, features)

        # === Phase 2: 精确探索 ===
        exact_result = self._phase_exact(available, log, features, remaining_time)
        if exact_result[0] is not None:
            return exact_result

        # === Phase 3: 自适应改进 ===
        return self._phase_adaptive(available, log, features, remaining_time, registry)

    def _phase_baseline(
        self,
        available: List[StrategyProfile],
        log: ExperimentLog,
        features: ProblemFeatures,
    ) -> Tuple[Optional[str], str]:
        """Phase 1: 快速建立初始可行解"""

        # 优先选未尝试过的构造型策略
        constructive = [p for p in available if p.category == "constructive"]
        untried = [p for p in constructive if p.name not in log.get_tried_strategies()]

        if untried:
            pick = untried[0]
            return pick.name, (
                f"[Phase1-基线构建] 尚无可行解，选择构造策略 '{pick.name}' 快速建立基线 | "
                f"No feasible solution yet, using constructive '{pick.name}' to build baseline"
            )

        # 构造策略都试过了但还没解 → 尝试 exact
        exact = [p for p in available if p.category == "exact"
                 and p.name not in log.get_tried_strategies()]
        if exact:
            pick = exact[0]
            return pick.name, (
                f"[Phase1-基线构建] 构造策略均未成功，尝试精确算法 '{pick.name}' | "
                f"Constructive failed, trying exact '{pick.name}'"
            )

        # 兜底：重试第一个可用策略
        pick = available[0]
        return pick.name, (
            f"[Phase1-兜底] 重试 '{pick.name}' | Fallback retry '{pick.name}'"
        )

    def _phase_exact(
        self,
        available: List[StrategyProfile],
        log: ExperimentLog,
        features: ProblemFeatures,
        remaining_time: float,
    ) -> Tuple[Optional[str], str]:
        """Phase 2: 尝试精确算法（如果规模允许且未尝试过）"""

        # 只在小/中规模尝试精确算法
        if features.scale == "large":
            return None, ""

        exact = [p for p in available if p.category == "exact"]
        untried = [p for p in exact if p.name not in log.get_tried_strategies()]

        if not untried:
            return None, ""  # 精确算法都试过了

        # 按优先级选：小规模优先 ILP, 中规模优先 Hungarian
        if features.scale == "small":
            priority = ["ilp", "hungarian"]
        else:
            priority = ["hungarian", "ilp"]

        for name in priority:
            pick = next((p for p in untried if p.name == name), None)
            if pick and remaining_time >= pick.min_time_needed:
                reason_scale = "小" if features.scale == "small" else "中"
                return pick.name, (
                    f"[Phase2-精确探索] {reason_scale}规模问题 "
                    f"({features.n_tasks}×{features.n_riders})，"
                    f"尝试精确算法 '{pick.name}' 寻找最优解 | "
                    f"{features.scale} scale, trying exact '{pick.name}'"
                )

        return None, ""

    def _phase_adaptive(
        self,
        available: List[StrategyProfile],
        log: ExperimentLog,
        features: ProblemFeatures,
        remaining_time: float,
        registry: StrategyRegistry,
    ) -> Tuple[Optional[str], str]:
        """
        Phase 3: 自适应改进循环

        核心逻辑：
        1. 有未尝试的策略 → 优先探索
        2. 上一轮有改进 → 继续同类策略
        3. 连续无改进 → 切换策略类型
        4. 某策略从未改善 → 永久跳过
        """

        tried = set(log.get_tried_strategies())
        stale_count = log.get_consecutive_no_improve()
        last = log.last_experiment()

        # ─── 策略 A: 探索未尝试的改进型策略 ───
        improvement_types = [p for p in available
                            if p.category in ("metaheuristic", "local")
                            and p.name not in tried]

        if improvement_types:
            pick = improvement_types[0]
            return pick.name, (
                f"[Phase3-探索] 尚未尝试改进策略 '{pick.name}'，首次探索 | "
                f"Haven't tried '{pick.name}' yet, exploring"
            )

        # ─── 策略 B: 根据上一轮结果决策 ───
        if last and last.was_kept and last.improvement > 0:
            # 上一轮有效 → 继续同类策略（换一个或重复）
            same_cat = [p for p in available
                       if p.category == last.category
                       and log.count_strategy_attempts(p.name) < self.MAX_REPEATS]

            if same_cat:
                # 优先选不同的同类策略
                different = [p for p in same_cat if p.name != last.strategy_name]
                pick = different[0] if different else same_cat[0]
                return pick.name, (
                    f"[Phase3-延续] 上轮 '{last.strategy_name}' 有效 "
                    f"(Δ={last.improvement:+.1f})，"
                    f"继续同类策略 '{pick.name}' 深入优化 | "
                    f"Last '{last.strategy_name}' improved, "
                    f"continuing with '{pick.name}'"
                )

        # ─── 策略 C: 连续无改进 → 切换策略方向 ───
        if stale_count >= self.STALE_THRESHOLD:
            # 找出历史上未产生改进的策略类型，跳过它们
            ineffective_cats = set()
            cat_stats = log.get_category_stats()
            for cat, stats in cat_stats.items():
                if stats["improvements"] == 0 and stats["attempts"] >= 2:
                    ineffective_cats.add(cat)

            # 选择一个不在无效类型中的策略
            candidates = [p for p in available
                         if p.category not in ineffective_cats
                         and log.count_strategy_attempts(p.name) < self.MAX_REPEATS]

            if candidates:
                # 优先选最近最少尝试的
                candidates.sort(key=lambda p: log.count_strategy_attempts(p.name))
                pick = candidates[0]

                skipped = ", ".join(ineffective_cats) if ineffective_cats else "无"
                return pick.name, (
                    f"[Phase3-切换] 连续 {stale_count} 轮无改进，"
                    f"跳过无效类型 [{skipped}]，切换至 '{pick.name}' | "
                    f"{stale_count} rounds stale, skipping [{skipped}], "
                    f"switching to '{pick.name}'"
                )

        # ─── 策略 D: 默认选择 — 重试最有效的策略 ───
        best_cat = log.get_best_category()
        if best_cat:
            candidates = [p for p in available
                         if p.category == best_cat
                         and log.count_strategy_attempts(p.name) < self.MAX_REPEATS]
            if candidates:
                pick = candidates[0]
                return pick.name, (
                    f"[Phase3-重试] 选择历史最佳类型 '{best_cat}' 的策略 "
                    f"'{pick.name}' 再次优化 | "
                    f"Retrying best category '{best_cat}' with '{pick.name}'"
                )

        # ─── 策略 E: 所有策略都达到重复上限 → 终止 ───
        return None, (
            f"[终止] 所有策略已充分探索 ({log.total_rounds} 轮)，"
            f"停止搜索 | All strategies exhausted after {log.total_rounds} rounds"
        )
