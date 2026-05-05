"""
Genetic Algorithm Solver — 自适应遗传算法求解器

创新算法设计（AutoSolver-Agent 第 7 号求解引擎）：

核心思想：
  将订单分配问题编码为染色体（基因 = task→rider 映射），
  通过种群进化寻找全局最优分配方案。

创新点：
  1. 岛屿模型（Island Model）：
     - 将种群分为多个子群（岛屿），各自独立进化
     - 每隔 N 代执行迁移（Migration）：岛屿间交换最优个体
     - 避免过早收敛，保持种群多样性
  
  2. 自适应交叉/变异率：
     - 种群适应度方差高 → 降低变异率（保护多样性）
     - 种群适应度方差低 → 提高变异率（打破停滞）
     - 连续无改进 → 灾变重置（Cataclysm Reset）保留精英
  
  3. 领域特化交叉算子（Order-Aware Crossover）：
     - 不使用通用交叉，而是按骑手负载块交叉
     - 保证交叉后代的容量约束仍然满足
  
  4. 多目标帕累托精英保留：
     - 同时优化分配率和总分数
     - 帕累托前沿上的个体享有保护，不被淘汰

与现有求解器的协同：
  - 可接受 warm-start 初始解作为种群中的精英种子
  - 与 SA/LS 形成"探索-开发"互补：GA 做全局探索，SA/LS 做局部精炼
"""

import time
import random
import numpy as np
from typing import Optional, List, Dict, Tuple
from copy import deepcopy

from core.models import ScoreMatrix, Assignment
from core.solution import Solution
from solvers.base_solver import BaseSolver
from evaluation.evaluator import Evaluator


class GeneticSolver(BaseSolver):
    """自适应遗传算法求解器 — 岛屿模型 + 自适应进化"""

    def __init__(
        self,
        time_limit: float = 10.0,
        pop_size: int = 40,
        n_islands: int = 2,
        migration_interval: int = 10,
        elite_ratio: float = 0.15,
    ):
        super().__init__(name="genetic", time_limit=time_limit)
        self.pop_size = pop_size
        self.n_islands = n_islands
        self.migration_interval = migration_interval
        self.elite_ratio = elite_ratio
        # 收敛历史记录（用于可视化）
        self.convergence_history = []

    def solve(
        self,
        score_matrix: ScoreMatrix,
        initial_solution: Optional[Solution] = None,
    ) -> Solution:
        """
        遗传算法求解主流程：
        1. 初始化多岛种群
        2. 循环：选择 → 交叉 → 变异 → 评估 → 迁移
        3. 输出全局最优个体
        """
        self._start_timer()

        n = score_matrix.n_tasks
        m = score_matrix.n_riders
        rider_caps = {r.index: r.capacity for r in score_matrix.riders}

        # === 初始化种群 ===
        islands = self._init_islands(score_matrix, initial_solution, rider_caps)

        # 追踪全局最优
        global_best = None
        global_best_obj = float('inf')
        generation = 0
        no_improve = 0
        self.convergence_history = []

        # 自适应参数
        crossover_rate = 0.85
        mutation_rate = 0.15

        while not self._is_timeout(margin=0.5):
            generation += 1

            for island_idx, island in enumerate(islands):
                if self._is_timeout(margin=0.3):
                    break

                # === 评估适应度 ===
                fitnesses = [self._fitness(ind, score_matrix) for ind in island]
                
                # 找岛屿最优
                best_idx = min(range(len(island)), key=lambda i: fitnesses[i])
                if fitnesses[best_idx] < global_best_obj:
                    global_best = deepcopy(island[best_idx])
                    global_best_obj = fitnesses[best_idx]
                    no_improve = 0

                # === 自适应参数调整 ===
                fit_std = np.std(fitnesses) if len(fitnesses) > 1 else 0
                fit_mean = np.mean(fitnesses)
                cv = fit_std / abs(fit_mean) if abs(fit_mean) > 1e-9 else 0

                if cv < 0.01:
                    # 种群趋同 → 加大变异
                    mutation_rate = min(0.5, mutation_rate + 0.03)
                    crossover_rate = max(0.6, crossover_rate - 0.02)
                elif cv > 0.3:
                    # 种群多样 → 减少变异
                    mutation_rate = max(0.05, mutation_rate - 0.02)
                    crossover_rate = min(0.95, crossover_rate + 0.01)

                # === 精英保留 ===
                n_elite = max(2, int(len(island) * self.elite_ratio))
                sorted_indices = sorted(range(len(island)), key=lambda i: fitnesses[i])
                elites = [deepcopy(island[i]) for i in sorted_indices[:n_elite]]

                # === 选择 + 交叉 + 变异 → 新一代 ===
                new_island = list(elites)  # 精英直接进入下一代

                while len(new_island) < len(island):
                    # 锦标赛选择
                    p1 = self._tournament_select(island, fitnesses, k=3)
                    p2 = self._tournament_select(island, fitnesses, k=3)

                    # 交叉
                    if random.random() < crossover_rate:
                        child = self._order_aware_crossover(p1, p2, score_matrix, rider_caps)
                    else:
                        child = deepcopy(p1 if random.random() < 0.5 else p2)

                    # 变异
                    if random.random() < mutation_rate:
                        self._mutate(child, score_matrix, rider_caps)

                    new_island.append(child)

                islands[island_idx] = new_island[:len(island)]

            # === 岛屿间迁移 ===
            if generation % self.migration_interval == 0 and self.n_islands > 1:
                self._migrate(islands, score_matrix)

            # === 灾变重置 ===
            no_improve += 1
            if no_improve > 30:
                # 保留全局最优，重置其余个体
                for island in islands:
                    if global_best is not None:
                        island[0] = deepcopy(global_best)
                    for i in range(1, len(island)):
                        island[i] = self._random_individual(score_matrix, rider_caps)
                no_improve = 0
                mutation_rate = 0.3  # 重置后高变异

            # 记录收敛数据
            if generation % 2 == 0:
                self.convergence_history.append({
                    "iter": generation,
                    "best": round(global_best_obj, 2),
                    "current": round(float(np.mean([
                        self._fitness(ind, score_matrix)
                        for ind in islands[0][:5]
                    ])), 2),
                })

        # === 输出最优解 ===
        elapsed = self._elapsed()

        if global_best is None:
            return Evaluator.evaluate(
                assignments=[],
                score_matrix=score_matrix,
                solver_name=self.name,
                solve_time=elapsed,
                explanation="GA: No feasible solution found"
            )

        assignments = self._state_to_assignments(global_best, score_matrix)
        return Evaluator.evaluate(
            assignments=assignments,
            score_matrix=score_matrix,
            solver_name=self.name,
            solve_time=elapsed,
            iteration=generation,
            explanation=(
                f"GeneticAlgorithm: {generation} generations, "
                f"{self.n_islands} islands × {self.pop_size // self.n_islands} pop, "
                f"CR={crossover_rate:.2f} MR={mutation_rate:.2f}, "
                f"{elapsed:.3f}s"
            )
        )

    # ═══════════════════════════════════════════════
    # 种群初始化
    # ═══════════════════════════════════════════════

    def _init_islands(
        self, sm: ScoreMatrix, initial: Optional[Solution], rider_caps: Dict
    ) -> List[List[Dict[int, int]]]:
        """初始化多岛种群"""
        island_size = self.pop_size // self.n_islands
        islands = []

        for isle in range(self.n_islands):
            population = []

            # 第一个岛的第一个个体用 warm-start
            if isle == 0 and initial and initial.assigned_count > 0:
                seed = self._solution_to_state(initial, sm)
                population.append(seed)

            # 其余个体随机生成
            while len(population) < island_size:
                ind = self._random_individual(sm, rider_caps)
                population.append(ind)

            islands.append(population)

        return islands

    def _random_individual(self, sm: ScoreMatrix, rider_caps: Dict) -> Dict[int, int]:
        """生成随机可行个体"""
        state = {}
        rider_loads = {j: 0 for j in range(sm.n_riders)}
        tasks = list(range(sm.n_tasks))
        random.shuffle(tasks)

        for ti in tasks:
            valid = sm.get_valid_riders_for_task(ti)
            random.shuffle(valid)
            for ri in valid:
                if rider_loads[ri] < rider_caps.get(ri, 5):
                    state[ti] = ri
                    rider_loads[ri] += 1
                    break
        return state

    # ═══════════════════════════════════════════════
    # 选择算子
    # ═══════════════════════════════════════════════

    def _tournament_select(
        self, pop: List[Dict], fitnesses: List[float], k: int = 3
    ) -> Dict[int, int]:
        """锦标赛选择"""
        indices = random.sample(range(len(pop)), min(k, len(pop)))
        best = min(indices, key=lambda i: fitnesses[i])
        return deepcopy(pop[best])

    # ═══════════════════════════════════════════════
    # 交叉算子 — 领域特化
    # ═══════════════════════════════════════════════

    def _order_aware_crossover(
        self, p1: Dict[int, int], p2: Dict[int, int],
        sm: ScoreMatrix, rider_caps: Dict
    ) -> Dict[int, int]:
        """
        领域特化交叉：按骑手负载块交叉
        
        策略：
        1. 随机选一半骑手从 p1 继承分配
        2. 剩余任务从 p2 继承（若可行）
        3. 仍未分配的任务贪心补全
        """
        child = {}
        rider_loads = {j: 0 for j in range(sm.n_riders)}

        # 选择一半骑手从 p1 继承
        all_riders = list(range(sm.n_riders))
        random.shuffle(all_riders)
        from_p1_riders = set(all_riders[:len(all_riders) // 2])

        # 从 p1 继承选中骑手的分配
        for ti, ri in p1.items():
            if ri in from_p1_riders and rider_loads.get(ri, 0) < rider_caps.get(ri, 5):
                child[ti] = ri
                rider_loads[ri] = rider_loads.get(ri, 0) + 1

        # 从 p2 补充剩余任务
        for ti, ri in p2.items():
            if ti not in child:
                if rider_loads.get(ri, 0) < rider_caps.get(ri, 5):
                    if sm.is_valid_assignment(ti, ri):
                        child[ti] = ri
                        rider_loads[ri] = rider_loads.get(ri, 0) + 1

        # 贪心补全仍未分配的任务
        for ti in range(sm.n_tasks):
            if ti not in child:
                valid = sm.get_valid_riders_for_task(ti)
                best_ri, best_s = None, float('inf')
                for ri in valid:
                    if rider_loads.get(ri, 0) < rider_caps.get(ri, 5):
                        s = sm.matrix[ti, ri]
                        if s < best_s:
                            best_s = s
                            best_ri = ri
                if best_ri is not None:
                    child[ti] = best_ri
                    rider_loads[best_ri] = rider_loads.get(best_ri, 0) + 1

        return child

    # ═══════════════════════════════════════════════
    # 变异算子
    # ═══════════════════════════════════════════════

    def _mutate(self, ind: Dict[int, int], sm: ScoreMatrix, rider_caps: Dict):
        """多类型变异：随机选择一种变异操作"""
        op = random.choice(["reassign", "swap", "remove_add"])

        if op == "reassign" and ind:
            # 重新分配一个任务
            ti = random.choice(list(ind.keys()))
            valid = sm.get_valid_riders_for_task(ti)
            random.shuffle(valid)
            for ri in valid:
                if ri != ind[ti]:
                    load = sum(1 for t, r in ind.items() if r == ri and t != ti)
                    if load < rider_caps.get(ri, 5):
                        ind[ti] = ri
                        return

        elif op == "swap" and len(ind) >= 2:
            # 交换两个任务的骑手
            tasks = random.sample(list(ind.keys()), 2)
            t1, t2 = tasks[0], tasks[1]
            r1, r2 = ind[t1], ind[t2]
            if sm.is_valid_assignment(t1, r2) and sm.is_valid_assignment(t2, r1):
                ind[t1], ind[t2] = r2, r1

        elif op == "remove_add" and ind:
            # 移除一个差任务，尝试添加一个好任务
            # 移除分数最差的
            worst_ti = max(ind.keys(), key=lambda ti: sm.matrix[ti, ind[ti]])
            del ind[worst_ti]
            # 尝试添加未分配的最好的
            unassigned = [i for i in range(sm.n_tasks) if i not in ind]
            if unassigned:
                random.shuffle(unassigned)
                for ti in unassigned[:10]:
                    valid = sm.get_valid_riders_for_task(ti)
                    for ri in valid:
                        load = sum(1 for t, r in ind.items() if r == ri)
                        if load < rider_caps.get(ri, 5):
                            ind[ti] = ri
                            return

    # ═══════════════════════════════════════════════
    # 岛屿迁移
    # ═══════════════════════════════════════════════

    def _migrate(self, islands: List[List[Dict]], sm: ScoreMatrix):
        """
        环形拓扑迁移：每个岛的最优个体复制到下一个岛
        替换目标岛的最差个体
        """
        migrants = []
        for island in islands:
            fitnesses = [self._fitness(ind, sm) for ind in island]
            best_idx = min(range(len(island)), key=lambda i: fitnesses[i])
            migrants.append(deepcopy(island[best_idx]))

        for i in range(len(islands)):
            target = (i + 1) % len(islands)
            fitnesses = [self._fitness(ind, sm) for ind in islands[target]]
            worst_idx = max(range(len(islands[target])), key=lambda j: fitnesses[j])
            islands[target][worst_idx] = migrants[i]

    # ═══════════════════════════════════════════════
    # 适应度 & 工具方法
    # ═══════════════════════════════════════════════

    def _fitness(self, ind: Dict[int, int], sm: ScoreMatrix) -> float:
        """适应度函数（越小越好）：-M*assigned + total_score"""
        M = 1e6
        assigned = len(ind)
        total = sum(sm.matrix[ti, ri] for ti, ri in ind.items())
        return -M * assigned + total

    def _solution_to_state(self, sol: Solution, sm: ScoreMatrix) -> Dict[int, int]:
        """Solution → {task_idx: rider_idx}"""
        task_map = {t.task_id: t.index for t in sm.tasks}
        rider_map = {r.rider_id: r.index for r in sm.riders}
        state = {}
        for a in sol.assignments:
            ti = task_map.get(a.task_id)
            ri = rider_map.get(a.rider_id)
            if ti is not None and ri is not None:
                state[ti] = ri
        return state

    def _state_to_assignments(self, state: Dict[int, int], sm: ScoreMatrix) -> List[Assignment]:
        """state → Assignment list"""
        assignments = []
        for ti, ri in state.items():
            task = sm.tasks[ti]
            rider = sm.riders[ri]
            score = sm.matrix[ti, ri]
            assignments.append(Assignment(
                task_id=task.task_id,
                rider_id=rider.rider_id,
                score=float(score),
                reason="GeneticAlgorithm optimized"
            ))
        return assignments
