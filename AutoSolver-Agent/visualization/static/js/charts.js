/* ═══════════════════════════════════════════════════
   Charts — Chart.js rendering
   ═══════════════════════════════════════════════════ */

// Chart.js global defaults
Chart.defaults.color = '#78716C';
Chart.defaults.borderColor = 'rgba(212,167,63,0.12)';
Chart.defaults.font.family = "'DM Sans', sans-serif";
Chart.defaults.animation.duration = 1000;
Chart.defaults.animation.easing = 'easeOutQuart';

const Charts = {
  instances: {},

  destroy(id) {
    if (this.instances[id]) {
      this.instances[id].destroy();
      delete this.instances[id];
    }
  },

  /** Strategy score comparison bar chart */
  strategyComparison(canvasId, history) {
    this.destroy(canvasId);
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const bestScore = Math.min(...history.map(h => h.score));
    const labels = history.map(h => Utils.shortName(h.name));
    const data = history.map(h => h.score);
    const colors = history.map(h =>
      h.score === bestScore ? '#059669' : '#F5B731'
    );

    this.instances[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: '总分 Total Score',
          data,
          backgroundColor: colors,
          borderRadius: 6,
          borderSkipped: false,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#27272A',
            borderColor: '#3F3F46',
            borderWidth: 1,
            titleFont: { weight: 600 },
            padding: 12,
          }
        },
        scales: {
          y: { grid: { color: 'rgba(212,167,63,0.08)' } },
          x: { grid: { display: false } },
        }
      }
    });
  },

  /** Rider load distribution bar chart */
  riderLoad(canvasId, loads) {
    this.destroy(canvasId);
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const keys = Object.keys(loads).sort();
    const values = keys.map(k => loads[k]);

    this.instances[canvasId] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels: keys,
        datasets: [{
          label: '任务数 Tasks',
          data: values,
          backgroundColor: '#F5B731',
          borderRadius: 4,
          borderSkipped: false,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#FFFCF4',
            borderColor: 'rgba(212,167,63,0.15)',
            borderWidth: 1,
            padding: 12,
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            grid: { color: 'rgba(212,167,63,0.08)' },
            ticks: { stepSize: 1 },
          },
          x: { grid: { display: false } },
        }
      }
    });
  },

  /** Radar chart for multi-dimensional evaluation */
  radarChart(canvasId, history) {
    this.destroy(canvasId);
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    const bestScore = Math.min(...history.map(h => h.score));
    const maxScore = Math.max(...history.map(h => h.score));
    const maxTime = Math.max(...history.map(h => h.time));

    // Normalize: higher is better (0~100 scale)
    const datasets = history.map((h, i) => {
      const scoreQuality = maxScore > bestScore
        ? ((maxScore - h.score) / (maxScore - bestScore)) * 100 : 100;
      const speed = maxTime > 0 ? ((maxTime - h.time) / maxTime) * 100 : 100;
      const assignRate = (h.assigned / (history[0]?.assigned || 1)) * 100;
      const warmBonus = h.warm_started ? 80 : 40;
      const isBestVal = h.is_best ? 100 : 30;

      const hue = (i * 60) % 360;
      const color = `hsla(${hue}, 70%, 65%, 0.7)`;
      const bgColor = `hsla(${hue}, 70%, 65%, 0.15)`;

      return {
        label: Utils.shortName(h.name),
        data: [scoreQuality, speed, assignRate, warmBonus, isBestVal],
        borderColor: h.is_best ? '#059669' : color,
        backgroundColor: h.is_best ? 'rgba(5,150,105,0.12)' : bgColor,
        borderWidth: h.is_best ? 2.5 : 1.5,
        pointRadius: 3,
        pointHoverRadius: 5,
      };
    });

    this.instances[canvasId] = new Chart(ctx, {
      type: 'radar',
      data: {
        labels: ['分数质量 Score', '求解速度 Speed', '接单率 Rate', '协同增强 Warm', '最优性 Best'],
        datasets,
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'bottom',
            labels: { padding: 16, usePointStyle: true, pointStyle: 'circle' }
          },
          tooltip: {
            backgroundColor: '#27272A',
            borderColor: '#3F3F46',
            borderWidth: 1,
            padding: 12,
          }
        },
        scales: {
          r: {
            beginAtZero: true, max: 100,
            grid: { color: 'rgba(212,167,63,0.08)' },
            angleLines: { color: 'rgba(212,167,63,0.08)' },
            pointLabels: { font: { size: 11, weight: 500 } },
            ticks: { display: false },
          }
        }
      }
    });
  },

  /** Score evolution line chart */
  scoreEvolution(canvasId, history) {
    this.destroy(canvasId);
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    this.instances[canvasId] = new Chart(ctx, {
      type: 'line',
      data: {
        labels: history.map(h => Utils.shortName(h.name)),
        datasets: [{
          label: '分数变化 Score Evolution',
          data: history.map(h => h.score),
          borderColor: '#D99A15',
          backgroundColor: 'rgba(245,183,49,0.08)',
          fill: true,
          tension: 0.35,
          pointRadius: 5,
          pointHoverRadius: 8,
          pointBackgroundColor: history.map(h =>
            h.is_best ? '#059669' : '#D99A15'
          ),
          pointBorderColor: history.map(h =>
            h.is_best ? '#059669' : '#D99A15'
          ),
          borderWidth: 2.5,
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#27272A',
            borderColor: '#3F3F46',
            borderWidth: 1,
            padding: 12,
          }
        },
        scales: {
          y: { grid: { color: 'rgba(63,63,70,0.3)' } },
          x: { grid: { display: false } },
        }
      }
    });
  },

  /** Convergence line chart for SA/LS */
  convergenceChart(canvasId, labels, bestLine, currentLine, name) {
    this.destroy(canvasId);
    const ctx = document.getElementById(canvasId);
    if (!ctx) return;

    this.instances[canvasId] = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: '最优分 Best Score',
            data: bestLine,
            borderColor: '#10B981',
            backgroundColor: 'rgba(16,185,129,0.08)',
            borderWidth: 2,
            pointRadius: 0,
            fill: true,
            tension: 0.3,
          },
          {
            label: '当前分 Current Score',
            data: currentLine,
            borderColor: '#F5B731',
            borderWidth: 1,
            pointRadius: 0,
            fill: false,
            tension: 0.3,
            borderDash: [4, 4],
          },
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'bottom',
            labels: { padding: 12, usePointStyle: true },
          },
          tooltip: {
            backgroundColor: '#27272A',
            borderColor: '#3F3F46',
            borderWidth: 1,
            padding: 12,
          },
        },
        scales: {
          y: { grid: { color: 'rgba(63,63,70,0.3)' } },
          x: {
            display: true,
            grid: { display: false },
            ticks: { maxTicksLimit: 8, font: { size: 10 } },
            title: { display: true, text: '迭代 Iteration', font: { size: 11 } },
          },
        },
      },
    });
  },

  /** Score matrix heatmap using canvas 2D */
  heatmap(canvasId, data) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !data.matrix) return;

    const matrix = data.matrix;
    const rows = matrix.length;
    const cols = matrix[0].length;

    const cellW = Math.max(20, Math.min(44, 900 / cols));
    const cellH = Math.max(20, Math.min(32, 600 / rows));
    const labelW = 65;
    const labelH = 44;
    const legendH = 50;

    // High-DPI support
    const dpr = window.devicePixelRatio || 1;
    const logicalW = labelW + cols * cellW;
    const logicalH = labelH + rows * cellH + legendH;

    canvas.width = logicalW * dpr;
    canvas.height = logicalH * dpr;
    canvas.style.width = logicalW + 'px';
    canvas.style.height = logicalH + 'px';

    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    // Background
    ctx.fillStyle = '#0c0c14';
    ctx.fillRect(0, 0, logicalW, logicalH);

    // Find min/max for color scale (exclude -1 = invalid)
    let vmin = Infinity, vmax = -Infinity;
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = matrix[i][j];
        if (v >= 0) {
          vmin = Math.min(vmin, v);
          vmax = Math.max(vmax, v);
        }
      }
    }

    /** Vibrant multi-stop color scale: low → high
     *  0.00 → deep indigo  (low score = good)
     *  0.25 → teal/cyan
     *  0.50 → emerald green
     *  0.75 → amber/yellow
     *  1.00 → hot red       (high score = bad)
     */
    function scoreColor(t) {
      const stops = [
        { t: 0.00, r:  67, g:  56, b: 202 },  // indigo-600
        { t: 0.25, r:  20, g: 184, b: 166 },  // teal-500
        { t: 0.50, r:  16, g: 185, b: 129 },  // emerald-500
        { t: 0.75, r: 245, g: 158, b:  11 },  // amber-500
        { t: 1.00, r: 239, g:  68, b:  68 },  // red-500
      ];
      // Clamp
      t = Math.max(0, Math.min(1, t));
      // Find segment
      let a = stops[0], b = stops[stops.length - 1];
      for (let k = 0; k < stops.length - 1; k++) {
        if (t >= stops[k].t && t <= stops[k + 1].t) {
          a = stops[k]; b = stops[k + 1]; break;
        }
      }
      const f = (b.t - a.t) > 0 ? (t - a.t) / (b.t - a.t) : 0;
      const r = Math.round(a.r + (b.r - a.r) * f);
      const g = Math.round(a.g + (b.g - a.g) * f);
      const bl = Math.round(a.b + (b.b - a.b) * f);
      return `rgb(${r},${g},${bl})`;
    }

    // Draw cells
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        const v = matrix[i][j];
        const x = labelW + j * cellW;
        const y = labelH + i * cellH;

        if (v < 0) {
          // Invalid assignment — dark with subtle pattern
          ctx.fillStyle = '#1e1e28';
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
          // Cross mark for invalid
          ctx.strokeStyle = 'rgba(255,255,255,0.06)';
          ctx.lineWidth = 0.5;
          ctx.beginPath();
          ctx.moveTo(x + 1, y + 1);
          ctx.lineTo(x + cellW - 1, y + cellH - 1);
          ctx.moveTo(x + cellW - 1, y + 1);
          ctx.lineTo(x + 1, y + cellH - 1);
          ctx.stroke();
        } else {
          const t = vmax > vmin ? (v - vmin) / (vmax - vmin) : 0;
          ctx.fillStyle = scoreColor(t);
          ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        }

        // Value text for small matrices
        if (cols <= 15 && rows <= 20 && v >= 0) {
          ctx.fillStyle = '#FAFAFA';
          ctx.font = '10px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(v.toFixed(1), x + cellW / 2, y + cellH / 2);
        }
      }
    }

    // Column labels (rider IDs)
    ctx.fillStyle = '#A1A1AA';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    for (let j = 0; j < cols; j++) {
      ctx.fillText(data.rider_ids[j] || `R${j}`, labelW + j * cellW + cellW / 2, labelH - 6);
    }

    // Row labels (task IDs)
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < rows; i++) {
      ctx.fillText(data.task_ids[i] || `T${i}`, labelW - 6, labelH + i * cellH + cellH / 2);
    }

    // ─── Gradient Legend Bar ───
    const legendY = labelH + rows * cellH + 14;
    const barX = labelW;
    const barW = Math.min(cols * cellW, 300);
    const barH = 12;

    // Draw gradient bar
    for (let px = 0; px < barW; px++) {
      const t = px / barW;
      ctx.fillStyle = scoreColor(t);
      ctx.fillRect(barX + px, legendY, 1, barH);
    }
    // Border
    ctx.strokeStyle = 'rgba(255,255,255,0.15)';
    ctx.lineWidth = 1;
    ctx.strokeRect(barX, legendY, barW, barH);

    // Labels
    ctx.font = '10px Inter, sans-serif';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'top';
    ctx.fillStyle = '#818CF8';
    ctx.fillText(`${data.stats.min.toFixed(1)} 低分(好)`, barX, legendY + barH + 5);
    ctx.textAlign = 'right';
    ctx.fillStyle = '#EF4444';
    ctx.fillText(`${data.stats.max.toFixed(1)} 高分`, barX + barW, legendY + barH + 5);

    // Invalid cell indicator
    ctx.textAlign = 'left';
    ctx.fillStyle = '#1e1e28';
    ctx.fillRect(barX + barW + 20, legendY + 1, 12, 12);
    ctx.fillStyle = '#71717A';
    ctx.font = '10px Inter, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillText('不可分配', barX + barW + 36, legendY + barH / 2 + 1);

    // Dimensions info
    ctx.fillStyle = '#52525B';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'top';
    ctx.font = '9px JetBrains Mono, monospace';
    ctx.fillText(`${data.full_shape[0]}×${data.full_shape[1]}`, logicalW - 10, legendY + barH + 5);
  },
};
