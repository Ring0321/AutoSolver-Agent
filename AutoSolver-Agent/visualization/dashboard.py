"""
AutoSolver Agent — Streamlit 可视化仪表盘

功能：
1. 数据概览（矩阵热力图、统计信息）
2. 一键求解（选择 Solver / Agent）
3. 结果展示（分配表格、策略对比图、骑手负载图）
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# 确保项目根目录在路径中
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.models import ScoreMatrix
from core.solution import Solution
from loader.data_loader import DataLoader
from loader.mock_generator import generate_mock_datasets
from solvers.greedy_solver import GreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from agent.auto_solver import AutoSolverAgent
from evaluation.evaluator import Evaluator


st.set_page_config(
    page_title="AutoSolver Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .stMetric > div {
        background: rgba(102, 126, 234, 0.05);
        border-radius: 10px;
        padding: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)


def get_solver(name: str, time_limit: float):
    solvers = {
        "greedy": GreedySolver,
        "ilp": ILPSolver,
        "hungarian": HungarianSolver,
        "heuristic": HeuristicSolver,
        "local_search": LocalSearchSolver,
    }
    if name == "agent":
        return AutoSolverAgent(time_limit=time_limit)
    return solvers[name](time_limit=time_limit)


def main():
    st.markdown('<p class="main-header">AutoSolver Agent</p>', unsafe_allow_html=True)
    st.caption("智能订单分配求解系统 — 多策略自主优化")

    # ===== Sidebar =====
    st.sidebar.header("Settings")

    data_source = st.sidebar.radio(
        "Data Source",
        ["Mock (Small 20x5)", "Mock (Medium 100x20)", "Mock (Large 500x50)", "Upload CSV"]
    )

    solver_name = st.sidebar.selectbox(
        "Solver",
        ["agent", "greedy", "ilp", "hungarian", "heuristic", "local_search"],
        format_func=lambda x: {
            "agent": "🤖 Agent (Auto)",
            "greedy": "🏃 Greedy",
            "ilp": "🎯 ILP (Exact)",
            "hungarian": "🔗 Hungarian",
            "heuristic": "🔥 Simulated Annealing",
            "local_search": "🔍 Local Search",
        }[x]
    )

    time_limit = st.sidebar.slider("Time Limit (s)", 1.0, 30.0, 10.0, 0.5)

    # ===== Load Data =====
    score_matrix = None

    if data_source.startswith("Mock"):
        scale = data_source.split("(")[1].split(" ")[0].lower()
        data_dir = os.path.join(PROJECT_ROOT, "data", "mock")
        if not os.path.exists(os.path.join(data_dir, f"{scale}.csv")):
            generate_mock_datasets(data_dir)
        try:
            score_matrix = DataLoader.load_mock(scale, data_dir)
        except Exception as e:
            st.error(f"Failed to load mock data: {e}")
    elif data_source == "Upload CSV":
        uploaded = st.sidebar.file_uploader("Upload Score Matrix CSV", type=["csv"])
        if uploaded:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='wb') as f:
                f.write(uploaded.getvalue())
                tmp_path = f.name
            score_matrix = DataLoader.load_score_matrix(tmp_path)

    if score_matrix is None:
        st.info("Please select a data source to begin.")
        return

    # ===== Data Overview =====
    st.header("1. Data Overview")
    col1, col2, col3, col4 = st.columns(4)
    stats = score_matrix.get_score_stats()
    total_cap = sum(r.capacity for r in score_matrix.riders)

    col1.metric("Tasks", score_matrix.n_tasks)
    col2.metric("Riders", score_matrix.n_riders)
    col3.metric("Total Capacity", total_cap)
    col4.metric("Sparsity", f"{score_matrix.get_sparsity():.1%}")

    with st.expander("Score Matrix Heatmap", expanded=False):
        display_matrix = score_matrix.matrix.copy()
        display_matrix[np.isinf(display_matrix)] = np.nan
        max_display = min(50, score_matrix.n_tasks)

        fig_heat = px.imshow(
            display_matrix[:max_display, :],
            labels=dict(x="Rider", y="Task", color="Score"),
            x=[r.rider_id for r in score_matrix.riders],
            y=[t.task_id for t in score_matrix.tasks[:max_display]],
            color_continuous_scale="Viridis",
            aspect="auto",
        )
        fig_heat.update_layout(height=400)
        st.plotly_chart(fig_heat, use_container_width=True)

    # ===== Solve =====
    st.header("2. Solve")

    if st.button("Run Solver", type="primary", use_container_width=True):
        with st.spinner(f"Running {solver_name}..."):
            solver = get_solver(solver_name, time_limit)

            if solver_name == "agent":
                solution = solver.solve(score_matrix)
                agent_obj = solver
            else:
                solution = solver.solve(score_matrix)
                agent_obj = None

        # ===== Results =====
        st.header("3. Results")

        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Assigned", f"{solution.assigned_count}/{solution.total_tasks}",
                     f"{solution.assignment_rate:.0%}")
        col2.metric("Total Score", f"{solution.total_score:.1f}")
        col3.metric("Avg Score", f"{solution.avg_score:.2f}")
        col4.metric("Solve Time", f"{solution.solve_time:.3f}s")

        # Constraint check
        valid, violations = Evaluator.check_constraints(solution, score_matrix)
        if valid:
            st.success("[PASS] All constraints satisfied")
        else:
            st.error(f"[FAIL] {len(violations)} constraint violations")
            for v in violations:
                st.warning(v)

        # Agent strategy comparison
        if agent_obj and hasattr(agent_obj, 'history'):
            st.subheader("Strategy Comparison")
            history_data = []
            for h in agent_obj.history:
                history_data.append({
                    "Strategy": h.solver_name,
                    "Assigned": h.assigned_count,
                    "Total Score": round(h.total_score, 1),
                    "Time (s)": round(h.solve_time, 3),
                    "Best": "Yes" if h.is_best else "",
                })

            df_hist = pd.DataFrame(history_data)
            st.dataframe(df_hist, use_container_width=True, hide_index=True)

            # Bar chart
            fig_bar = go.Figure()
            colors = ['#667eea' if not h.is_best else '#f5576c' for h in agent_obj.history]
            fig_bar.add_trace(go.Bar(
                x=[h.solver_name for h in agent_obj.history],
                y=[h.total_score for h in agent_obj.history],
                marker_color=colors,
                text=[f"{h.total_score:.0f}" for h in agent_obj.history],
                textposition='outside',
            ))
            fig_bar.update_layout(
                title="Total Score by Strategy (lower is better)",
                xaxis_title="Strategy",
                yaxis_title="Total Score",
                height=350,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Rider load chart
        if solution.rider_loads:
            st.subheader("Rider Load Distribution")
            load_df = pd.DataFrame(
                list(solution.rider_loads.items()),
                columns=["Rider", "Load"]
            )
            fig_load = px.bar(
                load_df, x="Rider", y="Load",
                color="Load",
                color_continuous_scale="Blues",
            )
            fig_load.update_layout(height=300)
            st.plotly_chart(fig_load, use_container_width=True)

        # Assignment table
        with st.expander("Assignment Details", expanded=False):
            if solution.assignments:
                assign_data = [{
                    "Task": a.task_id,
                    "Rider": a.rider_id,
                    "Score": round(a.score, 2),
                    "Reason": a.reason,
                } for a in solution.assignments]
                st.dataframe(pd.DataFrame(assign_data), use_container_width=True, hide_index=True)

        # Explanation
        if solution.explanation:
            with st.expander("Strategy Explanation"):
                st.code(solution.explanation, language="text")


if __name__ == "__main__":
    main()
