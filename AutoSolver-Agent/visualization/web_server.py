"""AutoSolver Agent - Web API Server (v3.1 · 7 Engines)

新增功能：
- CSV 数据上传 (/api/upload)
- 分析报告生成 (/report)
- 收敛过程数据 (/api/convergence in solve result)
- 方案质量评级 (A/B/C/D)
- 热力图数据 (/api/heatmap)
"""
import os, sys, json, time, math, tempfile
import numpy as np
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.utils import secure_filename
from loader.data_loader import DataLoader
from loader.mock_generator import generate_mock_datasets
from solvers.greedy_solver import GreedySolver
from solvers.adaptive_greedy_solver import AdaptiveGreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from solvers.genetic_solver import GeneticSolver
from agent.auto_solver import AutoSolverAgent
from agent.nlp_bridge import NLPBridge, NLPBridgeError
from agent.report_generator import ReportGenerator, ReportError
from evaluation.evaluator import Evaluator
from loader.mock_generator import generate_score_matrix as _gen_score_matrix

# 加载 DeepSeek 配置
_config_path = os.path.join(PROJECT_ROOT, "config.json")
_app_config = {}
if os.path.exists(_config_path):
    with open(_config_path, 'r') as f:
        _app_config = json.load(f)
_ds_cfg = _app_config.get("deepseek", {})

app = Flask(__name__, static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# Custom JSON encoder to handle numpy types
from flask.json.provider import DefaultJSONProvider
class NumpyJSONProvider(DefaultJSONProvider):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)

app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)

SOLVER_MAP = {
    "greedy": GreedySolver,
    "adaptive_greedy": AdaptiveGreedySolver,
    "ilp": ILPSolver,
    "hungarian": HungarianSolver,
    "heuristic": HeuristicSolver,
    "local_search": LocalSearchSolver,
    "genetic": GeneticSolver,
}

# 全局状态：存储最近一次求解结果（用于报告生成）
_last_result = {}
_uploaded_data = {}  # 存储上传的 CSV 数据
_custom_data = {}    # 存储自定义规模数据


def _get_mock_dir():
    dd = os.path.join(PROJECT_ROOT, "data", "mock")
    if not os.path.exists(os.path.join(dd, "small.csv")):
        generate_mock_datasets(dd)
    return dd


def _load_score_matrix(scale):
    """加载分数矩阵（支持上传数据 + 自定义规模）"""
    if scale == "uploaded" and _uploaded_data.get("score_matrix"):
        return _uploaded_data["score_matrix"]
    if scale == "custom" and _custom_data.get("score_matrix"):
        return _custom_data["score_matrix"]
    dd = _get_mock_dir()
    return DataLoader.load_mock(scale, dd)


def _calc_quality_rating(sol, score_matrix):
    """
    方案质量评级（A/B/C/D）

    基于三个维度:
    1. 接单率 (权重 40%)
    2. 分数最优性 Gap (权重 40%)
    3. 负载均衡 Gini 系数 (权重 20%)
    """
    # 1. 接单率
    rate = sol.assigned_count / sol.total_tasks if sol.total_tasks > 0 else 0
    rate_score = rate * 100  # 0~100

    # 2. 最优性 Gap — 对比匈牙利松弛下界
    try:
        from scipy.optimize import linear_sum_assignment
        valid_matrix = score_matrix.matrix.copy()
        valid_matrix[np.isinf(valid_matrix)] = 1e8
        row_ind, col_ind = linear_sum_assignment(valid_matrix)
        lower_bound = sum(valid_matrix[r, c] for r, c in zip(row_ind, col_ind)
                          if valid_matrix[r, c] < 1e7)
        if lower_bound > 0 and sol.total_score > 0:
            gap = (sol.total_score - lower_bound) / lower_bound
            gap_score = max(0, 100 - gap * 200)  # gap=0 → 100, gap=50% → 0
        else:
            gap_score = 50
            gap = 0
    except Exception:
        gap_score = 50
        gap = 0
        lower_bound = 0

    # 3. 负载均衡 Gini 系数
    loads = list(sol.rider_loads.values()) if sol.rider_loads else [0]
    n = len(loads)
    if n > 0 and sum(loads) > 0:
        sorted_loads = sorted(loads)
        cum = np.cumsum(sorted_loads)
        gini = 1 - 2 * sum(cum) / (n * sum(sorted_loads)) + 1/n
        gini = max(0, min(1, gini))
        gini_score = (1 - gini) * 100  # gini=0 → 100 (完美均衡)
    else:
        gini = 0
        gini_score = 50

    # 综合评分
    total = rate_score * 0.4 + gap_score * 0.4 + gini_score * 0.2

    if total >= 90:
        grade = "A"
    elif total >= 75:
        grade = "B"
    elif total >= 60:
        grade = "C"
    else:
        grade = "D"

    return {
        "grade": grade,
        "total_score": round(total, 1),
        "rate_score": round(rate_score, 1),
        "gap_score": round(gap_score, 1),
        "gap_pct": round(gap * 100, 2),
        "gini_score": round(gini_score, 1),
        "gini": round(gini, 4),
        "lower_bound": round(lower_bound, 2),
    }


def _run_solver(solver_name, scale, time_limit):
    """Run a single solver and return result dict."""
    sm = _load_score_matrix(scale)

    if solver_name == "agent":
        solver = AutoSolverAgent(time_limit=time_limit)
    else:
        solver = SOLVER_MAP[solver_name](time_limit=time_limit)

    t0 = time.time()
    sol = solver.solve(sm)
    wall = time.time() - t0

    valid, viol = Evaluator.check_constraints(sol, sm)

    history = []
    convergence = {}
    decision_log = []
    experiment_log = []

    if solver_name == "agent":
        # TAOR Agent: history 已经是 dict list
        if hasattr(solver, 'history'):
            history = solver.history
        if hasattr(solver, 'convergence_data'):
            convergence = solver.convergence_data
        # 新增：决策日志和实验日志
        if hasattr(solver, 'decision_log'):
            decision_log = solver.decision_log
        if hasattr(solver, 'experiment_log'):
            experiment_log = solver.experiment_log.to_dict_list()

    # 单独 solver 也收集收敛数据
    if solver_name != "agent" and hasattr(solver, 'convergence_history'):
        convergence = {solver_name: solver.convergence_history}

    loads = dict(sol.rider_loads) if sol.rider_loads else {}
    quality = _calc_quality_rating(sol, sm)

    # 生成人类可读的叙事总结（仅 Agent 模式）
    narrative = ""
    if solver_name == "agent" and hasattr(solver, 'build_narrative'):
        from agent.analyzer import ProblemAnalyzer
        features = ProblemAnalyzer.analyze(sm)
        narrative = solver.build_narrative(features)

    result = {
        "assigned": sol.assigned_count, "total": sol.total_tasks,
        "rate": round(sol.assignment_rate, 4),
        "score": round(sol.total_score, 2), "avg": round(sol.avg_score, 4),
        "time": round(sol.solve_time, 4), "wall": round(wall, 4),
        "solver": sol.solver_name, "iteration": sol.iteration,
        "valid": valid, "violations": viol,
        "history": history, "loads": loads,
        "convergence": convergence,
        "quality": quality,
        "explanation": sol.explanation or "",
        "narrative": narrative,
        "n_tasks": sm.n_tasks, "n_riders": sm.n_riders,
        # TAOR Agent 决策日志
        "decision_log": decision_log,
        "experiment_log": experiment_log,
        # 分配详情（用于报告）
        "assignments": [
            {"task_id": a.task_id, "rider_id": a.rider_id,
             "score": round(a.score, 4), "reason": a.reason}
            for a in sol.assignments
        ],
    }

    global _last_result
    _last_result = result

    return result


# ─── Routes ───────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/report")
def report_page():
    return send_from_directory("static", "report.html")

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "version": "3.1",
        "solvers": len(SOLVER_MAP) + 1,
        "engine": "TAOR Autonomous · 7 Engines",
        "features": ["upload", "report", "convergence", "quality_rating", "heatmap"]
    })

@app.route("/api/config")
def config():
    has_upload = bool(_uploaded_data.get("score_matrix"))
    return jsonify({
        "solvers": list(SOLVER_MAP.keys()) + ["agent"],
        "scales": {
            "small":  {"tasks": 20,  "riders": 5,  "label": "Small (20×5)"},
            "medium": {"tasks": 100, "riders": 20, "label": "Medium (100×20)"},
            "large":  {"tasks": 500, "riders": 50, "label": "Large (500×50)"},
        },
        "has_uploaded": has_upload,
        "default_time_limit": 10.0,
        "version": "3.1"
    })

@app.route("/api/custom", methods=["POST"])
def custom_scale():
    """生成自定义规模的数据矩阵"""
    global _custom_data
    data = request.json
    n_tasks = int(data.get("n_tasks", 50))
    n_riders = int(data.get("n_riders", 10))
    sparsity = float(data.get("sparsity", 0.1))

    # 限制范围防止 OOM
    n_tasks = max(5, min(2000, n_tasks))
    n_riders = max(2, min(200, n_riders))
    sparsity = max(0.0, min(0.5, sparsity))

    from loader.mock_generator import generate_score_matrix
    sm = generate_score_matrix(
        n_tasks=n_tasks, n_riders=n_riders,
        score_range=(1.0, 100.0), sparsity=sparsity
    )
    _custom_data["score_matrix"] = sm

    return jsonify({
        "success": True,
        "n_tasks": n_tasks,
        "n_riders": n_riders,
        "sparsity": round(sparsity * 100, 1),
        "matrix_shape": list(sm.matrix.shape),
    })

@app.route("/api/nlp", methods=["POST"])
def nlp_parse():
    """自然语言 → 结构化参数 → 可选自动求解"""
    global _custom_data

    if not _ds_cfg.get("enabled"):
        return jsonify({"error": "DeepSeek NLP 功能未启用"}), 503

    data = request.json
    user_input = data.get("text", "").strip()
    auto_solve = data.get("auto_solve", False)

    if not user_input:
        return jsonify({"error": "输入不能为空"}), 400

    try:
        bridge = NLPBridge(
            api_key=_ds_cfg.get("api_key", ""),
            base_url=_ds_cfg.get("base_url", "https://api.deepseek.com"),
            model=_ds_cfg.get("model", "deepseek-chat"),
            temperature=_ds_cfg.get("temperature", 0.1),
            timeout=_ds_cfg.get("timeout", 10),
        )
        params = bridge.parse(user_input)
    except NLPBridgeError as e:
        return jsonify({"error": str(e)}), 502
    except Exception as e:
        return jsonify({"error": f"解析失败: {e}"}), 500

    # 如果需要自定义数据，自动生成
    if params.get("scale") == "custom" and params.get("n_tasks"):
        sm = _gen_score_matrix(
            n_tasks=params["n_tasks"],
            n_riders=params.get("n_riders", 10),
            score_range=(1.0, 100.0),
            sparsity=params.get("sparsity") or 0.1
        )
        _custom_data["score_matrix"] = sm
        params["data_generated"] = True

    # 可选：自动触发求解
    solve_result = None
    if auto_solve:
        solver = params.get("solver", "agent")
        scale = params.get("scale", "medium")
        tl = params.get("time_limit") or 10.0
        if params.get("mode") == "compare":
            solve_result = {"type": "compare", "note": "请使用全引擎对比按钮"}
        else:
            try:
                solve_result = _run_solver(solver, scale, tl)
            except Exception as e:
                solve_result = {"error": str(e)}

    return jsonify({
        "parsed_params": params,
        "solve_result": solve_result,
    })

@app.route("/api/solve", methods=["POST"])
def solve():
    data = request.json
    result = _run_solver(
        solver_name=data.get("solver", "agent"),
        scale=data.get("scale", "medium"),
        time_limit=float(data.get("time_limit", 10.0)),
    )
    return jsonify(result)

@app.route("/api/compare", methods=["POST"])
def compare():
    data = request.json
    scale = data.get("scale", "medium")
    time_limit = float(data.get("time_limit", 10.0))

    results = []
    for name in SOLVER_MAP:
        try:
            r = _run_solver(name, scale, time_limit)
            results.append({
                "solver": name,
                "assigned": r["assigned"], "total": r["total"],
                "score": r["score"], "time": r["time"],
                "valid": r["valid"], "quality": r["quality"],
            })
        except Exception as e:
            results.append({"solver": name, "error": str(e)})

    # Also run agent
    try:
        r = _run_solver("agent", scale, time_limit)
        results.append({
            "solver": "agent",
            "assigned": r["assigned"], "total": r["total"],
            "score": r["score"], "time": r["time"],
            "valid": r["valid"], "quality": r["quality"],
        })
    except Exception as e:
        results.append({"solver": "agent", "error": str(e)})

    return jsonify({"results": results, "scale": scale})


@app.route("/api/upload", methods=["POST"])
def upload_csv():
    """上传自定义 CSV 数据"""
    if 'scores' not in request.files:
        return jsonify({"error": "缺少 scores 文件"}), 400

    scores_file = request.files['scores']
    riders_file = request.files.get('riders')

    if scores_file.filename == '':
        return jsonify({"error": "文件名为空"}), 400

    try:
        # 保存临时文件
        upload_dir = os.path.join(PROJECT_ROOT, "data", "uploads")
        os.makedirs(upload_dir, exist_ok=True)

        scores_path = os.path.join(upload_dir, secure_filename(scores_file.filename))
        scores_file.save(scores_path)

        riders_path = None
        if riders_file and riders_file.filename:
            riders_path = os.path.join(upload_dir, secure_filename(riders_file.filename))
            riders_file.save(riders_path)

        # 加载为 ScoreMatrix
        sm = DataLoader.load_score_matrix(scores_path, riders_path)

        _uploaded_data["score_matrix"] = sm
        _uploaded_data["filename"] = scores_file.filename

        return jsonify({
            "success": True,
            "filename": scores_file.filename,
            "n_tasks": sm.n_tasks,
            "n_riders": sm.n_riders,
            "sparsity": round(sm.get_sparsity() * 100, 1),
            "stats": sm.get_score_stats(),
        })
    except Exception as e:
        return jsonify({"error": f"解析失败: {str(e)}"}), 400


@app.route("/api/heatmap")
def heatmap():
    """返回分数矩阵热力图数据"""
    scale = request.args.get("scale", "small")
    sm = _load_score_matrix(scale)

    # 截取前 30x30 避免数据量过大
    max_r = min(30, sm.n_tasks)
    max_c = min(30, sm.n_riders)
    sub = sm.matrix[:max_r, :max_c].copy()
    sub[np.isinf(sub)] = -1  # JSON 不支持 inf

    return jsonify({
        "matrix": sub.tolist(),
        "task_ids": [sm.tasks[i].task_id for i in range(max_r)],
        "rider_ids": [sm.riders[j].rider_id for j in range(max_c)],
        "full_shape": [sm.n_tasks, sm.n_riders],
        "stats": sm.get_score_stats(),
    })


@app.route("/api/report")
def report_data():
    """返回最近一次求解的完整报告数据"""
    if not _last_result:
        return jsonify({"error": "尚无求解结果，请先运行求解"}), 404
    return jsonify(_last_result)


@app.route("/api/ai-report", methods=["POST"])
def ai_report():
    """调用 DeepSeek 生成专业分析报告"""
    if not _ds_cfg.get("api_key"):
        return jsonify({"error": "DeepSeek API 未配置"}), 400

    if not _last_result:
        return jsonify({"error": "尚无求解结果，请先运行求解"}), 404

    try:
        gen = ReportGenerator(
            api_key=_ds_cfg["api_key"],
            base_url=_ds_cfg.get("base_url", "https://api.deepseek.com"),
            model=_ds_cfg.get("model", "deepseek-chat"),
            timeout=max(_ds_cfg.get("timeout", 30), 60),  # 报告生成需要更长超时
        )
        report = gen.generate(_last_result)
        return jsonify(report)

    except ReportError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"报告生成失败: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
