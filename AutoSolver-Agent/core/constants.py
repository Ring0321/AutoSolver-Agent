"""
核心常量定义

用于 AutoSolver Agent 系统全局常量。
"""

# 默认时间限制（秒）
DEFAULT_TIME_LIMIT = 10.0

# 安全边际时间（秒）- 预留给输出和清理
SAFETY_MARGIN = 1.0

# 默认骑手最大接单数
DEFAULT_RIDER_CAPACITY = 5

# 默认骑手速度 (km/h)
DEFAULT_RIDER_SPEED = 30.0

# 分数矩阵中的无效值标记（表示该任务不能分配给该骑手）
INVALID_SCORE = float('inf')

# 问题规模分类阈值
SCALE_SMALL_THRESHOLD = 30       # ≤30 为小规模
SCALE_MEDIUM_THRESHOLD = 200     # ≤200 为中规模，>200 为大规模

# 分数矩阵稀疏度阈值
SPARSE_THRESHOLD = 0.3           # 无效值占比 > 30% 为稀疏矩阵

# Solver 名称常量
SOLVER_GREEDY = "greedy"
SOLVER_ILP = "ilp"
SOLVER_HUNGARIAN = "hungarian"
SOLVER_HEURISTIC = "heuristic"
SOLVER_LOCAL_SEARCH = "local_search"
SOLVER_LLM = "llm"
SOLVER_REPAIR = "repair"
