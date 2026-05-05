"""
NLP Bridge — 自然语言 → 求解参数 智能转换层

通过 DeepSeek API (OpenAI-compatible) 将用户的自然语言描述
解析为 AutoSolver Agent 可执行的结构化求解参数。

Architecture:
  用户输入 → DeepSeek JSON Mode → 参数校验 → 结构化参数
  (纯翻译层，不参与求解逻辑)
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# 可用求解器白名单
VALID_SOLVERS = {
    "agent", "greedy", "adaptive_greedy", "hungarian",
    "ilp", "heuristic", "local_search", "genetic"
}

SYSTEM_PROMPT = """你是 AutoSolver Agent 的智能参数解析助手。
用户会用自然语言（中文或英文）描述一个「订单/任务分配」的需求。
你的任务是从中提取结构化求解参数，返回严格的 JSON 格式。

## 输出 JSON Schema

```json
{
  "n_tasks": <int|null, 任务/订单数量, 范围5~2000>,
  "n_riders": <int|null, 骑手/配送员/工人数量, 范围2~200>,
  "capacity": <int|null, 每个骑手的最大承载容量, 默认5>,
  "sparsity": <float|null, 稀疏度(不可分配比例), 0~0.5, 默认0.1>,
  "time_limit": <float|null, 求解时间上限(秒), 默认10>,
  "solver": <string|null, 求解引擎名称>,
  "mode": <string, "solve"单次求解 或 "compare"全引擎对比>,
  "scale": <string|null, "small"/"medium"/"large"/"custom">,
  "objective_hint": <string|null, 用户的优化偏好>,
  "confidence": <float, 0~1, 你对解析准确度的信心>
}
```

## 求解器映射规则

| 用户表述 | solver 值 |
|---------|-----------|
| 贪心/greedy | "greedy" |
| 自适应贪心 | "adaptive_greedy" |
| 匈牙利/指派 | "hungarian" |
| 线性规划/ILP/精确 | "ilp" |
| 模拟退火/启发式 | "heuristic" |
| 局部搜索/邻域 | "local_search" |
| 遗传算法/GA/进化 | "genetic" |
| 智能体/Agent/自动/自主 | "agent" |
| 全部对比/所有引擎 | mode="compare" |
| 未提及求解器 | "agent" |

## 规模映射

| 用户表述 | 映射 |
|---------|------|
| 小/小规模/small | scale="small" |
| 中/中等/medium | scale="medium" |
| 大/大规模/large | scale="large" |
| 给出了具体数字 | scale="custom" |

## 特殊规则

1. 未提及的参数输出 null
2. "均衡分配" / "公平" → objective_hint="balanced"
3. "最低成本" / "最优" → objective_hint="minimize_cost"
4. "最多分配" / "全覆盖" → objective_hint="maximize_assignments"
5. "快速" / "速度优先" → time_limit 设为 3~5
6. 当用户只说了规模名称(小/中/大)且未给数字时，用 scale 字段而非 n_tasks
7. confidence 反映你对解析准确度的自信程度，如果用户意图不明确就设低"""


class NLPBridge:
    """自然语言 → 求解参数 桥接器"""

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", temperature: float = 0.1,
                 timeout: int = 10):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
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
                raise ImportError(
                    "需要安装 openai 库: pip install openai"
                )
        return self._client

    def parse(self, user_input: str) -> dict:
        """
        解析自然语言输入为结构化求解参数。

        Args:
            user_input: 用户的自然语言描述

        Returns:
            结构化参数字典 + confidence + raw_text

        Raises:
            NLPBridgeError: 解析失败时
        """
        if not user_input or not user_input.strip():
            raise NLPBridgeError("输入不能为空")

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_input.strip()}
                ],
                response_format={"type": "json_object"},
                temperature=self.temperature,
                max_tokens=500,
            )

            content = response.choices[0].message.content
            result = json.loads(content)

            # 记录 token 用量
            usage = response.usage
            if usage:
                logger.info(
                    f"[NLPBridge] tokens: in={usage.prompt_tokens}, "
                    f"out={usage.completion_tokens}, "
                    f"total={usage.total_tokens}"
                )

            return self._validate(result, user_input)

        except json.JSONDecodeError as e:
            logger.error(f"[NLPBridge] JSON 解析失败: {e}")
            raise NLPBridgeError(f"模型返回了无效的 JSON: {e}")
        except Exception as e:
            logger.error(f"[NLPBridge] API 调用失败: {e}")
            raise NLPBridgeError(f"DeepSeek API 错误: {e}")

    def _validate(self, params: dict, raw_text: str) -> dict:
        """校验并修正参数范围，附加元数据"""

        # 数值范围钳制
        if params.get("n_tasks") is not None:
            params["n_tasks"] = max(5, min(2000, int(params["n_tasks"])))
        if params.get("n_riders") is not None:
            params["n_riders"] = max(2, min(200, int(params["n_riders"])))
        if params.get("capacity") is not None:
            params["capacity"] = max(1, min(20, int(params["capacity"])))
        if params.get("sparsity") is not None:
            params["sparsity"] = max(0.0, min(0.5, float(params["sparsity"])))
        if params.get("time_limit") is not None:
            params["time_limit"] = max(1.0, min(60.0, float(params["time_limit"])))

        # 求解器白名单校验
        if params.get("solver") and params["solver"] not in VALID_SOLVERS:
            logger.warning(
                f"[NLPBridge] 未知求解器 '{params['solver']}', 降级为 agent"
            )
            params["solver"] = "agent"

        # 规模自动推断
        if params.get("n_tasks") and not params.get("scale"):
            params["scale"] = "custom"

        # 模式默认值
        if not params.get("mode"):
            params["mode"] = "solve"

        # 求解器默认值
        if not params.get("solver"):
            params["solver"] = "agent"

        # 置信度范围
        confidence = params.get("confidence", 0.5)
        params["confidence"] = max(0.0, min(1.0, float(confidence)))

        # 附加原始文本
        params["raw_text"] = raw_text

        return params


class NLPBridgeError(Exception):
    """NLP 解析异常"""
    pass
