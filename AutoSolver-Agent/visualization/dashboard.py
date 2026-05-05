"""
AutoSolver Agent - Premium Dashboard
Design: Tech-Industrial Dark + Neon Gradient Accents
"""

import os, sys, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.models import ScoreMatrix
from core.solution import Solution
from loader.data_loader import DataLoader
from loader.mock_generator import generate_mock_datasets
from solvers.greedy_solver import GreedySolver
from solvers.adaptive_greedy_solver import AdaptiveGreedySolver
from solvers.ilp_solver import ILPSolver
from solvers.hungarian_solver import HungarianSolver
from solvers.heuristic_solver import HeuristicSolver
from solvers.local_search_solver import LocalSearchSolver
from agent.auto_solver import AutoSolverAgent
from evaluation.evaluator import Evaluator

st.set_page_config(page_title="AutoSolver Agent", page_icon="*", layout="wide",
                   initial_sidebar_state="expanded")

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
.stApp{background:linear-gradient(160deg,#0a0e1a 0%,#0d1321 40%,#111827 100%);font-family:'Space Grotesk',sans-serif}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0f1629,#1a1f3a);border-right:1px solid rgba(99,102,241,.15)}
section[data-testid="stSidebar"] *{color:#c7d2fe!important}
.hero-title{font-family:'Space Grotesk',sans-serif;font-size:2.8rem;font-weight:700;background:linear-gradient(135deg,#818cf8,#c084fc 40%,#f472b6);-webkit-background-clip:text;-webkit-text-fill-color:transparent;letter-spacing:-.03em;line-height:1.1;margin-bottom:0}
.hero-sub{font-family:'JetBrains Mono',monospace;font-size:.85rem;color:#6366f1;letter-spacing:.15em;text-transform:uppercase;margin-top:.3rem}
.metric-row{display:flex;gap:1rem;margin:1rem 0}
.metric-card{flex:1;background:linear-gradient(135deg,rgba(99,102,241,.08),rgba(139,92,246,.06));border:1px solid rgba(99,102,241,.2);border-radius:16px;padding:1.2rem 1.5rem;backdrop-filter:blur(12px);transition:all .3s ease}
.metric-card:hover{border-color:rgba(99,102,241,.5);transform:translateY(-2px);box-shadow:0 8px 32px rgba(99,102,241,.15)}
.metric-label{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:#818cf8;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.3rem}
.metric-value{font-family:'Space Grotesk',sans-serif;font-size:1.8rem;font-weight:700;color:#e0e7ff}
.metric-delta{font-family:'JetBrains Mono',monospace;font-size:.75rem;color:#34d399;margin-top:.2rem}
.section-hdr{font-family:'Space Grotesk',sans-serif;font-size:1.4rem;font-weight:600;color:#c7d2fe;border-left:3px solid #818cf8;padding-left:1rem;margin:2rem 0 1rem}
.pipe-box{background:rgba(15,22,41,.6);border:1px solid rgba(99,102,241,.15);border-radius:16px;padding:1.5rem;margin:1rem 0;overflow-x:auto}
.pipe-flow{display:flex;align-items:center;gap:.5rem;min-width:600px}
.pipe-node{background:linear-gradient(135deg,rgba(99,102,241,.12),rgba(139,92,246,.08));border:1px solid rgba(99,102,241,.3);border-radius:12px;padding:.8rem 1rem;text-align:center;min-width:110px;transition:all .3s ease}
.pipe-node.best{border-color:#34d399;background:linear-gradient(135deg,rgba(52,211,153,.15),rgba(16,185,129,.08));box-shadow:0 0 20px rgba(52,211,153,.2)}
.pipe-node .nn{font-family:'JetBrains Mono',monospace;font-size:.7rem;color:#818cf8;text-transform:uppercase}
.pipe-node .ns{font-size:1.1rem;font-weight:700;color:#e0e7ff;margin-top:.2rem}
.pipe-node .nt{font-family:'JetBrains Mono',monospace;font-size:.65rem;color:#6366f1}
.pipe-node.best .nn{color:#34d399}
.pipe-arrow{color:#4f46e5;font-size:1.2rem;flex-shrink:0}
.badge{display:inline-block;padding:.3rem .8rem;border-radius:20px;font-family:'JetBrains Mono',monospace;font-size:.75rem;font-weight:500}
.badge-pass{background:rgba(52,211,153,.15);color:#34d399;border:1px solid rgba(52,211,153,.3)}
.badge-fail{background:rgba(239,68,68,.15);color:#f87171;border:1px solid rgba(239,68,68,.3)}
div[data-testid="stMetric"]>div{display:none}
</style>
"""
st.markdown(THEME_CSS, unsafe_allow_html=True)

PLT = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(15,22,41,0.4)",
    font=dict(family="Space Grotesk", color="#c7d2fe"),
    xaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
    margin=dict(l=40, r=20, t=40, b=40))


def get_solver(name, tl):
    S = {"greedy": GreedySolver, "adaptive_greedy": AdaptiveGreedySolver,
         "ilp": ILPSolver, "hungarian": HungarianSolver,
         "heuristic": HeuristicSolver, "local_search": LocalSearchSolver}
    return AutoSolverAgent(time_limit=tl) if name == "agent" else S[name](time_limit=tl)


def mcard(items):
    c = ""
    for lb, val, d in items:
        dh = '<div class="metric-delta">' + d + '</div>' if d else ""
        c += '<div class="metric-card"><div class="metric-label">' + lb + '</div><div class="metric-value">' + str(val) + '</div>' + dh + '</div>'
    st.markdown('<div class="metric-row">' + c + '</div>', unsafe_allow_html=True)


def ppline(history):
    if not history:
        return
    bi = min(range(len(history)), key=lambda i: (-history[i].assigned_count, history[i].total_score))
    h = ""
    for i, s in enumerate(history):
        cls = "pipe-node best" if i == bi else "pipe-node"
        badge = " BEST" if i == bi else ""
        warm = " (warm)" if i > 0 else ""
        h += '<div class="' + cls + '"><div class="nn">' + s.solver_name + badge + '</div><div class="ns">' + f"{s.total_score:.1f}" + '</div><div class="nt">' + f"{s.solve_time:.3f}s" + warm + '</div></div>'
        if i < len(history) - 1:
            h += '<div class="pipe-arrow">&#8594;</div>'
    st.markdown('<div class="pipe-box"><div class="pipe-flow">' + h + '</div></div>', unsafe_allow_html=True)


def sec(title):
    st.markdown('<div class="section-hdr">' + title + '</div>', unsafe_allow_html=True)


def main():
    st.markdown('<p class="hero-title">AutoSolver Agent</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">Intelligent Order Assignment | Pipeline Warm-Start | 6-Engine Synergy</p>', unsafe_allow_html=True)

    st.sidebar.markdown("### Configuration")
    data_source = st.sidebar.radio("Data Scale", ["Small (20x5)", "Medium (100x20)", "Large (500x50)", "Upload CSV"], index=1)
    solver_name = st.sidebar.selectbox("Solver Engine",
        ["agent", "adaptive_greedy", "greedy", "ilp", "hungarian", "heuristic", "local_search"],
        format_func=lambda x: {"agent": "Agent (Pipeline Auto)", "adaptive_greedy": "Adaptive Greedy",
            "greedy": "Greedy", "ilp": "ILP (Exact + Warm-Start)", "hungarian": "Hungarian",
            "heuristic": "Adaptive SA", "local_search": "Adaptive LS"}[x])
    time_limit = st.sidebar.slider("Time Limit (s)", 1.0, 30.0, 10.0, 0.5)
    st.sidebar.markdown("---")
    st.sidebar.caption("v2.0 Pipeline Warm-Start | 6 Solvers | 39 Tests")

    score_matrix = None
    smap = {"Small (20x5)": "small", "Medium (100x20)": "medium", "Large (500x50)": "large"}
    if data_source in smap:
        dd = os.path.join(PROJECT_ROOT, "data", "mock")
        if not os.path.exists(os.path.join(dd, smap[data_source] + ".csv")):
            generate_mock_datasets(dd)
        try:
            score_matrix = DataLoader.load_mock(smap[data_source], dd)
        except Exception as e:
            st.error("Load error: " + str(e))
    elif data_source == "Upload CSV":
        up = st.sidebar.file_uploader("Score Matrix CSV", type=["csv"])
        if up:
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='wb') as f:
                f.write(up.getvalue())
            score_matrix = DataLoader.load_score_matrix(f.name)

    if score_matrix is None:
        st.info("Select a data source to begin.")
        return

    sec("Data Overview")
    stats = score_matrix.get_score_stats()
    tc = sum(r.capacity for r in score_matrix.riders)
    cr = tc / score_matrix.n_tasks if score_matrix.n_tasks > 0 else 0
    mcard([
        ("Tasks", str(score_matrix.n_tasks), None),
        ("Riders", str(score_matrix.n_riders), None),
        ("Total Capacity", str(tc), "Ratio: " + f"{cr:.1f}x"),
        ("Sparsity", f"{score_matrix.get_sparsity():.1%}", "Range: [" + f"{stats['min']:.0f}, {stats['max']:.0f}" + "]"),
    ])

    with st.expander("Score Matrix Heatmap", expanded=False):
        dm = score_matrix.matrix.copy()
        dm[np.isinf(dm)] = np.nan
        mx = min(60, score_matrix.n_tasks)
        fig = px.imshow(dm[:mx, :], labels=dict(x="Rider", y="Task", color="Score"),
            x=[r.rider_id for r in score_matrix.riders],
            y=[t.task_id for t in score_matrix.tasks[:mx]],
            color_continuous_scale=[[0,"#1e1b4b"],[0.3,"#4338ca"],[0.6,"#818cf8"],[1,"#c4b5fd"]], aspect="auto")
        fig.update_layout(**PLT, height=400)
        st.plotly_chart(fig, key="heat")

    sec("Solve")
    if st.button("Run Solver", type="primary", use_container_width=True):
        with st.spinner("Running " + solver_name + "..."):
            solver = get_solver(solver_name, time_limit)
            t0 = time.time()
            sol = solver.solve(score_matrix)
            wt = time.time() - t0
            ao = solver if solver_name == "agent" else None
        st.session_state['solution'] = sol
        st.session_state['agent_obj'] = ao
        st.session_state['wall_time'] = wt

    if 'solution' not in st.session_state:
        return

    sol = st.session_state['solution']
    ao = st.session_state.get('agent_obj')
    wt = st.session_state.get('wall_time', 0)

    sec("Results")
    mcard([
        ("Assigned", str(sol.assigned_count) + "/" + str(sol.total_tasks), "Rate: " + f"{sol.assignment_rate:.0%}"),
        ("Total Score", f"{sol.total_score:.1f}", "Avg: " + f"{sol.avg_score:.2f}"),
        ("Solve Time", f"{sol.solve_time:.3f}s", "Wall: " + f"{wt:.3f}s"),
        ("Strategies", str(sol.iteration), "Winner: " + sol.solver_name),
    ])

    valid, viol = Evaluator.check_constraints(sol, score_matrix)
    if valid:
        st.markdown('<span class="badge badge-pass">PASS ALL CONSTRAINTS</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge badge-fail">' + str(len(viol)) + ' VIOLATIONS</span>', unsafe_allow_html=True)
        for v in viol:
            st.warning(v)

    if ao and hasattr(ao, 'history') and ao.history:
        sec("Pipeline Flow")
        ppline(ao.history)

        sec("Strategy Comparison")
        hist = ao.history
        bs = min(h.total_score for h in hist)
        colors = ['#34d399' if h.total_score == bs else '#818cf8' for h in hist]
        fb = go.Figure()
        fb.add_trace(go.Bar(
            x=[h.solver_name for h in hist], y=[h.total_score for h in hist],
            marker=dict(color=colors, cornerradius=6),
            text=[f"{h.total_score:.0f}" for h in hist],
            textposition='outside', textfont=dict(color='#c7d2fe', size=12)))
        fb.update_layout(**PLT, height=350, yaxis_title="Total Score (lower = better)", showlegend=False)
        st.plotly_chart(fb, key="strat")

        with st.expander("Detailed Strategy Results"):
            df = pd.DataFrame([{
                "Strategy": h.solver_name, "Assigned": h.assigned_count,
                "Score": round(h.total_score, 2), "Time": f"{h.solve_time:.3f}s",
                "Warm": "Y" if i > 0 else "-", "Best": "*" if h.total_score == bs else "",
            } for i, h in enumerate(hist)])
            st.dataframe(df, hide_index=True)

    if sol.rider_loads:
        sec("Rider Load Distribution")
        ld = pd.DataFrame(list(sol.rider_loads.items()), columns=["Rider", "Load"]).sort_values("Load", ascending=False)
        ml = ld["Load"].max() if len(ld) > 0 else 5
        lc = ['rgba(' + str(int(99+(139-99)*l/ml)) + ',' + str(int(102+(92-102)*l/ml)) + ',' + str(int(241-(241-246)*l/ml)) + ',0.8)' for l in ld["Load"]]
        fl = go.Figure()
        fl.add_trace(go.Bar(x=ld["Rider"], y=ld["Load"], marker=dict(color=lc, cornerradius=8),
            text=ld["Load"], textposition='outside', textfont=dict(color='#c7d2fe')))
        fl.update_layout(**PLT, height=300, yaxis_title="Tasks Assigned", showlegend=False)
        st.plotly_chart(fl, key="load")

    with st.expander("Assignment Details"):
        if sol.assignments:
            da = pd.DataFrame([{"Task": a.task_id, "Rider": a.rider_id, "Score": round(a.score, 2), "Reason": a.reason} for a in sol.assignments])
            st.dataframe(da, hide_index=True)

    if sol.explanation:
        with st.expander("Agent Decision Log"):
            st.code(sol.explanation, language="text")


if __name__ == "__main__":
    main()
