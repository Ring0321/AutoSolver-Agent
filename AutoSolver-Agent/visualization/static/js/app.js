/* ═══════════════════════════════════════════════════
   App — Main application controller (v3.1 TAOR · 7 Engines)
   Modes: Agent Autonomous (TAOR) / Manual Select
   ═══════════════════════════════════════════════════ */

const App = {
  state: {
    solving: false,
    result: null,
    timer: null,
    countdown: 0,
    nlpResult: null,
    customReady: false,
  },

  init() {
    this.bindEvents();
    this.checkHealth();
    this.initTocObserver();
  },

  bindEvents() {
    document.getElementById('btn-solve').addEventListener('click', () => this.runSolver());
    document.getElementById('btn-compare').addEventListener('click', () => this.runCompare());
  },

  /* ─── Sidebar TOC Navigation ─── */
  scrollToSection(targetId, event) {
    if (event) event.preventDefault();
    const el = document.getElementById(targetId);
    if (!el) return;
    el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    // Update active state
    document.querySelectorAll('.toc-item').forEach(t => t.classList.remove('active'));
    const tocLink = document.querySelector(`.toc-item[data-target="${targetId}"]`);
    if (tocLink) tocLink.classList.add('active');
  },

  initTocObserver() {
    const tocItems = document.querySelectorAll('.toc-item[data-target]');
    const sectionIds = Array.from(tocItems).map(t => t.dataset.target);
    
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          const id = entry.target.id;
          tocItems.forEach(t => {
            t.classList.toggle('active', t.dataset.target === id);
          });
        }
      });
    }, {
      rootMargin: '-20% 0px -60% 0px',
      threshold: 0.1,
    });

    sectionIds.forEach(id => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
  },

  /* ─── Mode Switching ─── */
  onModeChange() {
    const mode = document.getElementById('sel-mode').value;
    const agentHint = document.getElementById('mode-hint-agent');
    const manualGroup = document.getElementById('manual-solver-group');

    if (mode === 'agent') {
      agentHint.style.display = '';
      manualGroup.style.display = 'none';
    } else {
      agentHint.style.display = 'none';
      manualGroup.style.display = '';
    }
  },

  /* ─── Scale Switching ─── */
  onScaleChange() {
    const scale = document.getElementById('sel-scale').value;
    const customGroup = document.getElementById('custom-scale-group');
    if (scale === 'custom') {
      customGroup.style.display = '';
      customGroup.classList.add('animate-fadeIn');
    } else {
      customGroup.style.display = 'none';
    }
  },

  /* ─── Custom Data Generation ─── */
  async generateCustomData() {
    const btn = document.getElementById('btn-gen-custom');
    const status = document.getElementById('custom-status');
    const nTasks = parseInt(document.getElementById('inp-tasks').value) || 50;
    const nRiders = parseInt(document.getElementById('inp-riders').value) || 10;
    const sparsity = parseInt(document.getElementById('inp-sparsity').value) / 100;

    btn.disabled = true;
    btn.classList.add('btn-loading');
    status.className = 'custom-status';
    status.textContent = '⏳ 生成中 Generating...';

    try {
      const res = await fetch('/api/custom', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ n_tasks: nTasks, n_riders: nRiders, sparsity }),
      });
      const data = await res.json();

      if (data.success) {
        this.state.customReady = true;
        status.className = 'custom-status success';
        status.innerHTML = `✅ 已生成 ${data.n_tasks} × ${data.n_riders} 矩阵 · 稀疏度 ${data.sparsity}%`;
        Utils.toast(`自定义数据就绪 ${data.n_tasks}×${data.n_riders}`, 'success');
      } else {
        status.className = 'custom-status error';
        status.textContent = '❌ 生成失败';
      }
    } catch (err) {
      status.className = 'custom-status error';
      status.textContent = '❌ 网络错误 ' + err.message;
    } finally {
      btn.disabled = false;
      btn.classList.remove('btn-loading');
    }
  },

  getActiveSolver() {
    const mode = document.getElementById('sel-mode').value;
    if (mode === 'agent') return 'agent';
    return document.getElementById('sel-solver').value;
  },

  async checkHealth() {
    try {
      const h = await API.health();
      document.getElementById('health-status').textContent =
        `${h.solvers} 引擎就绪 Engines Ready`;
    } catch {
      document.getElementById('health-status').textContent = '连接失败 Offline';
      document.querySelector('.status-dot').style.background = '#EF4444';
    }
  },

  /* ─── NLP — DeepSeek Natural Language Parse ─── */
  quickNLP(el) {
    const prompt = el.getAttribute('data-prompt');
    const ta = document.getElementById('nlp-input');
    ta.value = prompt;
    ta.style.height = 'auto';
    ta.style.height = ta.scrollHeight + 'px';
    const cc = document.getElementById('nlp-charcount');
    if (cc) cc.textContent = prompt.length;
    this.parseNLP();
  },

  async parseNLP() {
    const btn = document.getElementById('btn-nlp-parse');
    const input = document.getElementById('nlp-input');
    const resultEl = document.getElementById('nlp-result');
    const errorEl = document.getElementById('nlp-error');
    const text = input.value.trim();

    if (!text) { Utils.toast('请输入自然语言描述', 'error'); return; }

    btn.disabled = true;
    const statusPill = document.getElementById('nlp-status-pill');
    if (statusPill) statusPill.innerHTML = '<span class="nlp-status-dot" style="background:#f59e0b;"></span>解析中...';
    resultEl.style.display = 'none';
    errorEl.style.display = 'none';

    try {
      const res = await fetch('/api/nlp', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, auto_solve: false }),
      });
      const data = await res.json();

      if (data.error) {
        errorEl.textContent = `❌ ${data.error}`;
        errorEl.style.display = '';
        if (statusPill) statusPill.innerHTML = '<span class="nlp-status-dot" style="background:#ef4444;"></span>错误';
        return;
      }

      this.state.nlpResult = data.parsed_params;
      this._renderNLPResult(data.parsed_params);
      if (statusPill) statusPill.innerHTML = '<span class="nlp-status-dot"></span>就绪 Ready';
      Utils.toast('解析成功 Parsed', 'success');

    } catch (err) {
      errorEl.textContent = `❌ 网络错误: ${err.message}`;
      errorEl.style.display = '';
      if (statusPill) statusPill.innerHTML = '<span class="nlp-status-dot" style="background:#ef4444;"></span>离线';
    } finally {
      btn.disabled = false;
    }
  },

  _renderNLPResult(p) {
    const resultEl = document.getElementById('nlp-result');
    const grid = document.getElementById('nlp-params-grid');
    const confEl = document.getElementById('nlp-confidence');

    // Param label map
    const labels = {
      n_tasks: '任务数', n_riders: '骑手数', capacity: '容量',
      sparsity: '稀疏度', time_limit: '时限(s)', solver: '求解器',
      mode: '模式', scale: '规模', objective_hint: '优化目标'
    };
    const solverNames = {
      agent: 'Agent 自主', greedy: '贪心', adaptive_greedy: '自适应贪心',
      hungarian: '匈牙利', ilp: 'ILP 整数规划', heuristic: '模拟退火',
      local_search: '局部搜索', genetic: 'GA 遗传算法'
    };

    let html = '';
    for (const [key, label] of Object.entries(labels)) {
      let val = p[key];
      if (val === null || val === undefined) continue;
      if (key === 'solver') val = solverNames[val] || val;
      if (key === 'sparsity') val = Math.round(val * 100) + '%';
      if (key === 'mode') val = val === 'compare' ? '全引擎对比' : '单次求解';
      html += `<div class="nlp-param-chip"><span class="nlp-param-label">${label}</span><span class="nlp-param-value">${val}</span></div>`;
    }
    grid.innerHTML = html;

    // Confidence badge
    const conf = Math.round((p.confidence || 0) * 100);
    confEl.textContent = `${conf}% 置信度`;

    resultEl.style.display = '';
  },

  fillFromNLP() {
    const p = this.state.nlpResult;
    if (!p) { Utils.toast('请先解析', 'error'); return; }

    // Fill scale
    if (p.scale && p.scale !== 'custom') {
      document.getElementById('sel-scale').value = p.scale;
      this.onScaleChange();
    } else if (p.n_tasks) {
      document.getElementById('sel-scale').value = 'custom';
      this.onScaleChange();
      document.getElementById('inp-tasks').value = p.n_tasks;
      document.getElementById('inp-riders').value = p.n_riders || 10;
      if (p.sparsity != null) {
        document.getElementById('inp-sparsity').value = Math.round(p.sparsity * 100);
        document.getElementById('sparsity-val').textContent = Math.round(p.sparsity * 100) + '%';
      }
    }

    // Fill solver
    if (p.solver && p.solver !== 'agent') {
      document.getElementById('sel-mode').value = 'manual';
      this.onModeChange();
      document.getElementById('sel-solver').value = p.solver;
    } else {
      document.getElementById('sel-mode').value = 'agent';
      this.onModeChange();
    }

    // Fill time limit
    if (p.time_limit) {
      document.getElementById('inp-time').value = p.time_limit;
    }

    // If custom scale with data already generated, mark ready
    if (p.data_generated) {
      this.state.customReady = true;
      const status = document.getElementById('custom-status');
      status.className = 'custom-status success';
      status.innerHTML = `✅ AI 已生成 ${p.n_tasks} × ${p.n_riders} 矩阵`;
    }

    Utils.toast('参数已填入 Parameters Filled', 'success');
  },

  async solveFromNLP() {
    this.fillFromNLP();
    // Wait a tick for UI to update
    await new Promise(r => setTimeout(r, 100));

    const p = this.state.nlpResult;
    if (p && p.mode === 'compare') {
      this.runCompare();
    } else {
      this.runSolver();
    }
  },

  /* ─── Main Solve ─── */
  async runSolver() {
    if (this.state.solving) return;

    const scale = document.getElementById('sel-scale').value;
    const solver = this.getActiveSolver();
    const timeLimit = parseFloat(document.getElementById('inp-time').value) || 10;

    // 自定义规模需要先生成数据
    if (scale === 'custom' && !this.state.customReady) {
      Utils.toast('请先点击「生成数据」按钮 Please generate custom data first', 'error');
      return;
    }

    this.state.solving = true;
    this.showLoading(timeLimit);

    try {
      const result = await API.solve({ scale, solver, time_limit: timeLimit });
      this.state.result = result;
      this.hideLoading();
      this.renderResults(result);
      Utils.toast('求解完成 Solve completed!', 'success');
    } catch (err) {
      this.hideLoading();
      Utils.toast('求解失败 Solve failed: ' + err.message, 'error');
    } finally {
      this.state.solving = false;
    }
  },

  /* ─── Compare All ─── */
  async runCompare() {
    if (this.state.solving) return;

    const scale = document.getElementById('sel-scale').value;
    const timeLimit = parseFloat(document.getElementById('inp-time').value) || 10;

    this.state.solving = true;
    const btn = document.getElementById('btn-compare');
    btn.classList.add('btn-loading');
    btn.disabled = true;

    try {
      const data = await API.compare({ scale, time_limit: timeLimit });
      this.renderCompareTable(data.results);
      Utils.toast(`全策略对比完成 ${data.results.length} strategies compared`, 'success');
    } catch (err) {
      Utils.toast('对比失败: ' + err.message, 'error');
    } finally {
      btn.classList.remove('btn-loading');
      btn.disabled = false;
      this.state.solving = false;
    }
  },

  /* ─── Loading State ─── */
  showLoading(seconds) {
    const btn = document.getElementById('btn-solve');
    btn.classList.add('btn-loading');
    btn.disabled = true;

    const overlay = document.getElementById('progress-overlay');
    const results = document.getElementById('results-area');
    results.classList.remove('active');
    overlay.classList.add('active');

    // Countdown ring
    this.state.countdown = seconds;
    const circumference = 2 * Math.PI * 44;
    const ring = document.getElementById('progress-ring-fill');
    ring.style.strokeDasharray = circumference;
    ring.style.strokeDashoffset = 0;

    const textEl = document.getElementById('progress-countdown');
    const stageEl = document.getElementById('progress-stage-text');

    const stages = ['分析问题 Analyzing...', 'THINK 决策中...', 'ACT 执行策略...',
                    'OBSERVE 评估结果...', 'REFLECT 调整方向...', '汇总分析 Finalizing...'];

    let elapsed = 0;
    this.state.timer = setInterval(() => {
      elapsed += 0.1;
      const remaining = Math.max(0, seconds - elapsed);
      textEl.textContent = remaining.toFixed(1) + 's';

      const progress = elapsed / seconds;
      ring.style.strokeDashoffset = circumference * (1 - Math.min(progress, 1));

      const stageIdx = Math.min(Math.floor(progress * stages.length), stages.length - 1);
      stageEl.textContent = stages[stageIdx];

      if (remaining <= 0) clearInterval(this.state.timer);
    }, 100);
  },

  hideLoading() {
    clearInterval(this.state.timer);
    const btn = document.getElementById('btn-solve');
    btn.classList.remove('btn-loading');
    btn.disabled = false;

    document.getElementById('progress-overlay').classList.remove('active');
  },

  /* ─── Render Results ─── */
  renderResults(r) {
    const area = document.getElementById('results-area');
    area.classList.add('active');

    // Show Report button
    document.getElementById('btn-report').style.display = 'inline-flex';

    // Quality Badge
    if (r.quality) {
      const qBadge = document.getElementById('quality-badge');
      const q = r.quality;
      qBadge.style.display = 'inline-flex';
      qBadge.className = `quality-badge-inline grade-${q.grade} animate-fadeIn`;
      qBadge.innerHTML = `
        <span style="font-size:2rem;font-weight:800;">${q.grade}</span>
        <span>
          ${q.total_score}/100
          <span class="quality-detail">Gap ${q.gap_pct}% · Gini ${q.gini}</span>
        </span>
      `;
    }

    // Constraint Badge
    const badge = document.getElementById('constraint-badge');
    if (r.valid) {
      badge.className = 'badge badge-success animate-fadeIn';
      badge.innerHTML = '<span class="badge-dot"></span> 所有约束通过 All constraints passed';
    } else {
      badge.className = 'badge badge-danger animate-fadeIn';
      badge.innerHTML = '<span class="badge-dot"></span> 约束违反 Constraint violations: ' + r.violations.length;
    }

    // Metric cards
    this.setMetric('metric-assigned', `${r.assigned}/${r.total}`,
      `${Utils.pct(r.rate)} 接单率`);
    this.setMetric('metric-score', Utils.num(r.score),
      `${Utils.num(r.avg, 4)} 平均分 avg`);
    this.setMetric('metric-time', Utils.num(r.wall, 4) + 's',
      `${Utils.num(r.wall, 4)}s 总耗时 wall`);

    // Quality as 4th card
    if (r.quality) {
      const winnerEl = document.getElementById('metric-winner');
      const q = r.quality;
      winnerEl.querySelector('.metric-value').textContent = q.grade;
      winnerEl.querySelector('.metric-value').className = 'metric-value accent';
      winnerEl.querySelector('.metric-sub').textContent =
        `${q.total_score}/100 · ${r.solver}`;
    }

    // Animate cards
    document.querySelectorAll('.metric-card').forEach((el, i) => {
      el.className = 'metric-card animate-fadeInUp stagger-' + (i + 1);
    });

    // Pipeline
    if (r.history && r.history.length > 0) {
      document.getElementById('pipeline-section').style.display = 'block';
      Pipeline.render(r.history, document.getElementById('pipeline-track'));
    } else {
      document.getElementById('pipeline-section').style.display = 'none';
    }

    // Charts
    if (r.history && r.history.length > 0) {
      document.getElementById('charts-section').style.display = 'block';
      Charts.strategyComparison('chart-strategy', r.history);
      Charts.radarChart('chart-radar', r.history);
      Charts.scoreEvolution('chart-evolution', r.history);
    }

    if (r.loads && Object.keys(r.loads).length > 0) {
      Charts.riderLoad('chart-rider', r.loads);
    }

    // Convergence charts
    if (r.convergence && Object.keys(r.convergence).length > 0) {
      document.getElementById('convergence-section').style.display = 'block';
      this.renderConvergence(r.convergence);
    } else {
      document.getElementById('convergence-section').style.display = 'none';
    }

    // Heatmap
    this.loadHeatmap();

    // Strategy table
    if (r.history && r.history.length > 0) {
      this.renderStrategyTable(r.history);
    }

    // TAOR Decision Timeline
    if (r.decision_log && r.decision_log.length > 0) {
      document.getElementById('decision-section').style.display = 'block';
      this.renderDecisionTimeline(r.decision_log);
    } else {
      document.getElementById('decision-section').style.display = 'none';
    }

    // Experiment Log Table
    if (r.experiment_log && r.experiment_log.length > 0) {
      document.getElementById('experiment-section').style.display = 'block';
      this.renderExperimentLog(r.experiment_log);
    } else {
      document.getElementById('experiment-section').style.display = 'none';
    }

    // Narrative Summary (人类可读总结)
    if (r.narrative && r.narrative.length > 0) {
      document.getElementById('narrative-section').style.display = 'block';
      this.renderNarrative(r.narrative);
    } else {
      document.getElementById('narrative-section').style.display = 'none';
    }

    // Show AI Report section (ready to generate)
    document.getElementById('ai-report-section').style.display = 'block';
    // Reset report panel state
    document.getElementById('ai-report-content').style.display = 'none';
    document.getElementById('ai-report-loading').style.display = 'none';
    document.getElementById('ai-report-footer').style.display = 'none';
    document.getElementById('ai-report-tabs').style.display = 'none';
    const genBtn = document.getElementById('btn-gen-report');
    genBtn.disabled = false;
    genBtn.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1.27a7 7 0 0 1-12.46 0H6a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2z"/></svg> 生成报告';

    // Log
    document.getElementById('log-content').textContent = r.explanation || '无日志 No log';

    // Scroll to results
    area.scrollIntoView({ behavior: 'smooth', block: 'start' });
  },

  /* ─── AI Deep Analysis Report ─── */
  async generateReport() {
    if (!this.state.result) {
      Utils.toast('请先运行求解 Please solve first', 'error');
      return;
    }

    const btn = document.getElementById('btn-gen-report');
    const loadingEl = document.getElementById('ai-report-loading');
    const contentEl = document.getElementById('ai-report-content');
    const footerEl = document.getElementById('ai-report-footer');
    const tabsEl = document.getElementById('ai-report-tabs');

    // Show loading
    btn.disabled = true;
    btn.innerHTML = '<svg width="15" height="15" class="spin" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M21 12a9 9 0 1 1-6.219-8.56"/></svg> 生成中...';
    loadingEl.style.display = '';
    contentEl.style.display = 'none';
    footerEl.style.display = 'none';
    tabsEl.style.display = 'none';

    try {
      const res = await fetch('/api/ai-report', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      });
      const data = await res.json();

      if (data.error) {
        loadingEl.style.display = 'none';
        Utils.toast('报告生成失败: ' + data.error, 'error');
        return;
      }

      // Store report text
      this.state.reportText = data.report;

      // Render
      loadingEl.style.display = 'none';
      this.renderReportContent(data.report);
      contentEl.style.display = '';
      footerEl.style.display = '';
      tabsEl.style.display = '';

      // Meta info
      document.getElementById('ai-report-time').textContent = `⏱ ${data.time}s`;
      if (data.tokens && data.tokens.total_tokens) {
        document.getElementById('ai-report-tokens').textContent = `🔤 ${data.tokens.total_tokens} tokens`;
      }

      // Setup tab click handlers
      document.querySelectorAll('.ai-tab').forEach(tab => {
        tab.onclick = () => {
          document.querySelectorAll('.ai-tab').forEach(t => t.classList.remove('active'));
          tab.classList.add('active');
          this.filterReportSection(tab.dataset.section);
        };
      });

      Utils.toast('报告生成完成 Report ready', 'success');

    } catch (err) {
      loadingEl.style.display = 'none';
      Utils.toast('网络错误: ' + err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 2a2 2 0 0 1 2 2c0 .74-.4 1.39-1 1.73V7h1a7 7 0 0 1 7 7h1a1 1 0 0 1 1 1v3a1 1 0 0 1-1 1h-1.27a7 7 0 0 1-12.46 0H6a1 1 0 0 1-1-1v-3a1 1 0 0 1 1-1h1a7 7 0 0 1 7-7h1V5.73c-.6-.34-1-.99-1-1.73a2 2 0 0 1 2-2z"/></svg> 生成报告';
    }
  },

  renderReportContent(markdown) {
    const container = document.getElementById('ai-report-content');
    // Simple Markdown → HTML conversion
    let html = markdown
      .replace(/### (.*)/g, '<h3>$1</h3>')
      .replace(/## (.*)/g, '<h3>$1</h3>')
      .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
      .replace(/`(.*?)`/g, '<code>$1</code>')
      .replace(/^\- (.*)/gm, '<li>$1</li>')
      .replace(/^\d+\. (.*)/gm, '<li>$1</li>')
      .replace(/(<li>.*<\/li>\n?)+/g, (match) => `<ul>${match}</ul>`)
      .replace(/\n\n/g, '</p><p>')
      .replace(/\n/g, '<br>');
    
    // Wrap in paragraph tags
    if (!html.startsWith('<')) html = '<p>' + html + '</p>';
    
    // Add section data attributes for tab filtering
    html = html.replace(/<h3>(.*?问题概述.*?)<\/h3>/g, '<h3 data-section="overview">$1</h3>');
    html = html.replace(/<h3>(.*?求解过程.*?)<\/h3>/g, '<h3 data-section="process">$1</h3>');
    html = html.replace(/<h3>(.*?质量评价.*?)<\/h3>/g, '<h3 data-section="quality">$1</h3>');
    html = html.replace(/<h3>(.*?性能.*?效率.*?)<\/h3>/g, '<h3 data-section="performance">$1</h3>');
    html = html.replace(/<h3>(.*?优化建议.*?)<\/h3>/g, '<h3 data-section="suggestions">$1</h3>');
    html = html.replace(/<h3>(.*?总结.*?)<\/h3>/g, '<h3 data-section="summary">$1</h3>');

    container.innerHTML = html;
  },

  filterReportSection(section) {
    const container = document.getElementById('ai-report-content');
    const allH3 = container.querySelectorAll('h3[data-section]');
    
    if (section === 'all') {
      // Show everything
      container.querySelectorAll('*').forEach(el => el.style.display = '');
      return;
    }
    
    // Hide all, then show matching section
    let show = false;
    for (const child of container.children) {
      if (child.tagName === 'H3' && child.dataset.section) {
        show = (child.dataset.section === section);
      }
      child.style.display = show ? '' : 'none';
    }
  },

  copyReport() {
    const text = this.state.reportText;
    if (!text) { Utils.toast('暂无报告内容', 'error'); return; }
    navigator.clipboard.writeText(text).then(() => {
      Utils.toast('报告已复制到剪贴板 Copied!', 'success');
    }).catch(() => {
      Utils.toast('复制失败', 'error');
    });
  },

  /* ─── Narrative Renderer ─── */
  renderNarrative(text) {
    const container = document.getElementById('narrative-content');

    // Section title mapping for CSS classes
    const sectionMap = {
      '问题分析': 'nt-problem',
      '探索过程': 'nt-explore',
      '关键决策': 'nt-decision',
      '淘汰策略': 'nt-dropped',
      '最终结论': 'nt-conclusion',
      '自主能力证明': 'nt-proof',
    };

    // Parse lines into rich HTML
    const lines = text.split('\n');
    let html = '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) {
        html += '<div style="height:0.3em;"></div>';
        continue;
      }

      // Header line
      if (trimmed.startsWith('═══')) {
        html += `<div class="narrative-header">${trimmed.replace(/═/g, '').trim()}</div>`;
        continue;
      }

      // Section titles 【xxx】
      const sectionMatch = trimmed.match(/^【(.+?)】$/);
      if (sectionMatch) {
        const title = sectionMatch[1];
        const cls = sectionMap[title] || 'nt-problem';
        html += `<div class="narrative-section-title ${cls}">【${title}】</div>`;
        continue;
      }

      // Bullet points with •
      if (trimmed.startsWith('•')) {
        html += `<div class="narrative-bullet">${this.escapeHtml(trimmed)}</div>`;
        continue;
      }

      // Check marks ✓
      if (trimmed.startsWith('✓')) {
        html += `<div class="narrative-check">  ${this.escapeHtml(trimmed)}</div>`;
        continue;
      }

      // Regular paragraph
      html += `<div>${this.escapeHtml(trimmed)}</div>`;
    }

    container.innerHTML = html;
  },

  escapeHtml(str) {
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/「(.+?)」/g, '<strong style="color:#4338CA;background:rgba(99,102,241,0.08);padding:1px 6px;border-radius:4px;">「$1」</strong>')
      .replace(/(\d+\.?\d*)\s*分/g, '<strong style="color:var(--honey-700);">$1 分</strong>')
      .replace(/(✓)/g, '<span style="color:var(--emerald-600);font-size:1.1em;">✓</span>');
  },

  /* ─── Convergence Charts ─── */
  renderConvergence(convergence) {
    const container = document.getElementById('convergence-charts');
    container.innerHTML = '';

    for (const [name, data] of Object.entries(convergence)) {
      if (!data || data.length === 0) continue;

      const cardId = `conv-${name.replace(/\s+/g, '_')}`;
      const card = document.createElement('div');
      card.className = 'chart-card';
      card.innerHTML = `
        <div class="chart-title">${name} 收敛曲线 Convergence</div>
        <div style="height:260px;"><canvas id="${cardId}"></canvas></div>
      `;
      container.appendChild(card);

      // Render after DOM update
      requestAnimationFrame(() => {
        const M = 1e6;
        // Objective is -M*assigned + score, we want to show the actual score component
        const bestLine = data.map(d => {
          // If the value has the -M*N component, extract just the score portion
          const raw = d.best;
          if (raw < -1e5) return raw + M * Math.round(-raw / M);
          return raw;
        });
        const currentLine = data.map(d => {
          const raw = d.current;
          if (raw < -1e5) return raw + M * Math.round(-raw / M);
          return raw;
        });

        Charts.convergenceChart(cardId, data.map(d => d.iter), bestLine, currentLine, name);
      });
    }
  },

  /* ─── Heatmap ─── */
  async loadHeatmap() {
    try {
      const scale = document.getElementById('sel-scale').value;
      const res = await fetch(`/api/heatmap?scale=${scale}`);
      const data = await res.json();

      document.getElementById('heatmap-section').style.display = 'block';
      Charts.heatmap('chart-heatmap', data);
    } catch (e) {
      // Heatmap is optional; silently fail
    }
  },

  setMetric(id, value, sub) {
    const el = document.getElementById(id);
    el.querySelector('.metric-value').textContent = value;
    el.querySelector('.metric-sub').textContent = sub;
  },

  renderStrategyTable(history) {
    const tbody = document.getElementById('strategy-tbody');
    tbody.innerHTML = '';
    history.forEach(h => {
      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td class="cell-name">${h.name}</td>
        <td>${h.assigned}</td>
        <td>${Utils.num(h.score)}</td>
        <td class="font-mono">${Utils.num(h.time, 4)}s</td>
        <td class="${h.warm_started ? 'cell-warm' : ''}">${h.warm_started ? '✓ Yes' : '—'}</td>
        <td class="${h.is_best ? 'cell-best' : ''}">${h.is_best ? '★ Best' : '—'}</td>
      `;
      tbody.appendChild(tr);
    });
  },

  /* ─── TAOR Decision Timeline ─── */
  renderDecisionTimeline(decisions) {
    const container = document.getElementById('decision-timeline');
    container.innerHTML = '';

    decisions.forEach((d, i) => {
      const item = document.createElement('div');
      item.className = `timeline-item phase-${d.phase}`;
      item.style.opacity = '0';
      item.style.transform = 'translateX(-12px)';

      item.innerHTML = `
        <div class="timeline-header">
          <span class="timeline-round">R${d.round}</span>
          <span class="timeline-phase phase-${d.phase}">${d.phase}</span>
          <span class="timeline-action">${d.action}</span>
        </div>
        <div class="timeline-detail">${d.detail || ''}</div>
      `;
      container.appendChild(item);

      // Staggered entrance animation
      setTimeout(() => {
        item.style.transition = 'all 0.35s ease';
        item.style.opacity = '1';
        item.style.transform = 'translateX(0)';
      }, 60 * i);
    });
  },

  /* ─── Experiment Log Table ─── */
  renderExperimentLog(experiments) {
    const tbody = document.getElementById('experiment-tbody');
    tbody.innerHTML = '';

    experiments.forEach(e => {
      const tr = document.createElement('tr');
      const impClass = e.kept ? 'cell-best' : '';
      const impStr = typeof e.improvement === 'number'
        ? (e.improvement > 0 ? `+${e.improvement.toFixed(1)}` : e.improvement.toFixed(1))
        : '—';
      tr.innerHTML = `
        <td class="cell-name">R${e.round}</td>
        <td>${e.strategy}</td>
        <td style="font-size:0.75rem;color:var(--zinc-400)">${e.category}</td>
        <td>${e.assigned}</td>
        <td>${typeof e.score_after === 'number' ? e.score_after.toFixed(1) : e.score_after}</td>
        <td class="${impClass}" style="font-weight:700">${impStr}</td>
        <td class="font-mono">${typeof e.time === 'number' ? e.time.toFixed(4) : e.time}s</td>
        <td>${e.kept ? '✓ 保留 Kept' : '✗ 丢弃 Drop'}</td>
      `;
      tbody.appendChild(tr);
    });
  },

  renderCompareTable(results) {
    const area = document.getElementById('results-area');
    area.classList.add('active');

    // Show comparison in strategy table
    const tbody = document.getElementById('strategy-tbody');
    tbody.innerHTML = '';
    const bestScore = Math.min(...results.filter(r => !r.error).map(r => r.score));

    results.forEach(r => {
      if (r.error) return;
      const tr = document.createElement('tr');
      const isBest = r.score === bestScore;
      tr.innerHTML = `
        <td class="cell-name">${Utils.solverLabel(r.solver)}</td>
        <td>${r.assigned}</td>
        <td>${Utils.num(r.score)}</td>
        <td class="font-mono">${Utils.num(r.time, 4)}s</td>
        <td>${r.valid ? '✓' : '✗'}</td>
        <td class="${isBest ? 'cell-best' : ''}">${isBest ? '★ Best' : '—'}</td>
      `;
      tbody.appendChild(tr);
    });

    // Charts for compare mode
    const compareHistory = results.filter(r => !r.error).map(r => ({
      name: r.solver,
      score: r.score,
      assigned: r.assigned,
      time: r.time,
      is_best: r.score === bestScore,
      warm_started: false,
    }));

    document.getElementById('charts-section').style.display = 'block';
    Charts.strategyComparison('chart-strategy', compareHistory);
    Charts.radarChart('chart-radar', compareHistory);

    document.getElementById('strategy-section').scrollIntoView({
      behavior: 'smooth', block: 'start'
    });
  },
};

/* ─── Upload Handlers (Global) ─── */
function handleDrop(e) {
  e.preventDefault();
  e.currentTarget.classList.remove('drag-over');
  const files = e.dataTransfer.files;
  uploadFiles(files);
}

function handleFileSelect(e) {
  uploadFiles(e.target.files);
}

async function uploadFiles(files) {
  const status = document.getElementById('upload-status');
  if (!files || files.length === 0) return;

  const formData = new FormData();
  let hasScores = false;

  for (const f of files) {
    if (f.name.toLowerCase().includes('rider')) {
      formData.append('riders', f);
    } else {
      formData.append('scores', f);
      hasScores = true;
    }
  }

  if (!hasScores) {
    status.className = 'upload-status error';
    status.textContent = '❌ 需要分数矩阵 CSV 文件';
    return;
  }

  status.className = 'upload-status';
  status.textContent = '⏳ 上传中 Uploading...';

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.success) {
      status.className = 'upload-status success';
      status.textContent =
        `✅ 上传成功 ${data.filename} — ${data.n_tasks}×${data.n_riders} 稀疏度${data.sparsity}%`;

      // Add uploaded option to scale selector
      const sel = document.getElementById('sel-scale');
      let opt = sel.querySelector('option[value="uploaded"]');
      if (!opt) {
        opt = document.createElement('option');
        opt.value = 'uploaded';
        sel.appendChild(opt);
      }
      opt.textContent = `📤 Uploaded — ${data.n_tasks} × ${data.n_riders}`;
      sel.value = 'uploaded';

      Utils.toast('数据上传成功 Data uploaded!', 'success');
    } else {
      status.className = 'upload-status error';
      status.textContent = '❌ ' + (data.error || '上传失败');
    }
  } catch (err) {
    status.className = 'upload-status error';
    status.textContent = '❌ 网络错误 Network error';
  }
}

// ─── Boot ───
document.addEventListener('DOMContentLoaded', () => App.init());
