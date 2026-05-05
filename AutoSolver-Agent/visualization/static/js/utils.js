/* ═══════════════════════════════════════════════════
   Utils — Helper functions
   ═══════════════════════════════════════════════════ */

const Utils = {
  /** Format number with locale */
  num(v, d = 2) {
    return Number(v).toFixed(d);
  },

  /** Format percentage */
  pct(v) {
    return (v * 100).toFixed(1) + '%';
  },

  /** Show toast notification */
  toast(msg, type = 'success', duration = 3000) {
    const container = document.getElementById('toast-container');
    const el = document.createElement('div');
    el.className = `toast toast-${type}`;
    el.textContent = msg;
    container.appendChild(el);
    setTimeout(() => {
      el.style.opacity = '0';
      el.style.transform = 'translateX(40px)';
      setTimeout(() => el.remove(), 300);
    }, duration);
  },

  /** Delay promise */
  sleep(ms) {
    return new Promise(r => setTimeout(r, ms));
  },

  /** Get solver display name */
  solverLabel(name) {
    const map = {
      'greedy': 'Greedy 贪心',
      'adaptive_greedy': 'Adaptive Greedy 自适应贪心',
      'ilp': 'ILP 整数规划',
      'hungarian': 'Hungarian 匈牙利',
      'heuristic': 'SA 模拟退火',
      'local_search': 'Local Search 局部搜索',
      'genetic': 'GA 遗传算法',
      'agent': 'Agent 智能管线',
    };
    return map[name] || name;
  },

  /** Truncate solver name for charts */
  shortName(name) {
    const map = {
      'adaptive_greedy': 'AdaptGreedy',
      'local_search': 'LocalSearch',
      'heuristic': 'SA',
      'hungarian': 'Hungarian',
      'greedy': 'Greedy',
      'ilp': 'ILP',
      'genetic': 'GA',
      'agent': 'Agent',
    };
    return map[name] || name;
  }
};
