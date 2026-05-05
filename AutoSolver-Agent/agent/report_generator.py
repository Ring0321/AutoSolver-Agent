"""
Report Generator — 求解结果 → DeepSeek → 专业分析报告

将 AutoSolver Agent 的求解数据打包发送给 DeepSeek，
生成 6 章节结构化 Markdown 分析报告。

Architecture:
  求解结果 → 数据摘要 → DeepSeek Prompt → Markdown Report
  (依赖 NLPBridge 的 DeepSeek 客户端配置)
"""

import json
import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)

REPORT_SYSTEM_PROMPT = """你是 AutoSolver Agent 的高级分析师，专门对订单/任务分配求解结果进行深度分析。

你将收到一份求解数据摘要（JSON），请根据数据生成一份 **专业级中文分析报告**（Markdown 格式），结构如下：

## 报告结构（必须严格遵循）

### 📋 问题概述
- 分析任务规模（任务数 × 骑手数）
- 描述约束条件（容量限制、稀疏度等）
- 评估问题的计算复杂度等级

### 🔍 求解过程分析
- 梳理 Agent 的策略探索路径（从历史记录中分析）
- 评估每轮策略选择的合理性
- 指出关键转折点（得分大幅提升/下降的轮次）

### 📊 结果质量评价
- 评价最终得分及其含义
- 解读 Gap 百分比（与理论最优的差距）
- 分析 Gini 系数反映的分配公平性
- 给出质量等级评价（结合 A-F 等级）

### ⚡ 性能效率评估
- 分析求解时间与问题规模的匹配度
- 评估时间-质量的权衡是否合理
- 与不同算法的性能预期对比

### 💡 优化建议
- 基于数据给出 3-5 条具体可行的改进建议
- 针对当前结果的薄弱环节提出方案
- 推荐适合此类问题的替代策略

### 🎯 总结与评级
- 给出综合评级（⭐⭐⭐⭐⭐ 满分5星）
- 一句话总结求解表现
- 指出最大亮点和最大短板

## 写作要求

1. **专业但易读**：使用专业术语但要给出解释
2. **数据驱动**：每个结论都要引用具体数据
3. **客观中立**：既说优点也说不足
4. **篇幅控制**：总长度 800-1200 字
5. **格式规范**：使用 Markdown 格式，支持粗体、列表、emoji
6. **中文为主**：正文用中文，专业术语保留英文原文"""


class ReportGenerator:
    """求解结果 → 专业分析报告 生成器"""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", timeout: int = 30):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self._client = None

    @property
    def client(self):
        """延迟初始化 OpenAI 客户端"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout
                )
            except ImportError:
                raise ImportError("需要安装 openai 库: pip install openai")
        return self._client

    def _build_data_summary(self, result: dict) -> str:
        """将求解结果构建为结构化数据摘要"""
        summary = {
            "problem_scale": {
                "total_tasks": result.get("total", "?"),
                "assigned_tasks": result.get("assigned", "?"),
                "assignment_rate": result.get("rate", "?"),
                "solver_used": result.get("solver", "unknown"),
            },
            "quality_metrics": {},
            "timing": {
                "wall_time_seconds": result.get("wall", "?"),
            },
            "constraints": {
                "all_valid": result.get("valid", False),
                "violations": result.get("violations", []),
            },
        }

        # Quality grade info
        q = result.get("quality")
        if q:
            summary["quality_metrics"] = {
                "grade": q.get("grade", "?"),
                "total_score": q.get("total_score", "?"),
                "gap_pct": q.get("gap_pct", "?"),
                "gini": q.get("gini", "?"),
            }

        # Total score
        summary["problem_scale"]["total_score"] = result.get("score", "?")
        summary["problem_scale"]["avg_score"] = result.get("avg", "?")

        # Agent exploration history
        history = result.get("history", [])
        if history:
            summary["agent_exploration"] = []
            for i, h in enumerate(history):
                entry = {
                    "round": i + 1,
                    "solver": h.get("solver", "?"),
                    "score": h.get("score", "?"),
                    "kept": h.get("kept", False),
                }
                if "delta" in h:
                    entry["improvement"] = h["delta"]
                summary["agent_exploration"].append(entry)

        # Decision log (truncated)
        decision_log = result.get("decision_log", [])
        if decision_log:
            log_entries = []
            for d in decision_log[:8]:  # Cap at 8 entries
                log_entries.append({
                    "phase": d.get("phase", "?"),
                    "action": d.get("action", "?"),
                    "detail": str(d.get("detail", ""))[:120],
                })
            summary["decision_log"] = log_entries

        # Narrative (truncated for context)
        narrative = result.get("narrative", "")
        if narrative:
            summary["agent_narrative"] = narrative[:500]

        # Rider loads
        loads = result.get("loads", {})
        if loads:
            load_vals = list(loads.values())
            summary["load_distribution"] = {
                "num_riders": len(load_vals),
                "min_load": min(load_vals) if load_vals else 0,
                "max_load": max(load_vals) if load_vals else 0,
                "avg_load": round(sum(load_vals) / len(load_vals), 2) if load_vals else 0,
            }

        return json.dumps(summary, ensure_ascii=False, indent=2)

    def generate(self, result: dict) -> dict:
        """
        生成深度分析报告。

        Args:
            result: 完整的求解结果字典

        Returns:
            {"report": str, "tokens": dict, "time": float}
        """
        if not result:
            raise ReportError("求解结果为空，无法生成报告")

        data_summary = self._build_data_summary(result)

        user_prompt = f"""请根据以下 AutoSolver Agent 的求解结果数据，生成一份专业的深度分析报告：

```json
{data_summary}
```

请严格按照系统提示中的 6 章节结构输出 Markdown 报告。"""

        start = time.time()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": REPORT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.4,
                max_tokens=2000,
            )

            content = response.choices[0].message.content
            elapsed = round(time.time() - start, 2)

            usage = {}
            if response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }
                logger.info(
                    f"[ReportGenerator] tokens: in={usage.get('prompt_tokens')}, "
                    f"out={usage.get('completion_tokens')}, "
                    f"total={usage.get('total_tokens')}, time={elapsed}s"
                )

            return {
                "report": content,
                "tokens": usage,
                "time": elapsed,
            }

        except Exception as e:
            logger.error(f"[ReportGenerator] API 调用失败: {e}")
            raise ReportError(f"DeepSeek API 错误: {e}")


class ReportError(Exception):
    """报告生成异常"""
    pass
