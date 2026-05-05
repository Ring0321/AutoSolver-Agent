/* ═══════════════════════════════════════════════════
   Pipeline — Node animation rendering
   ═══════════════════════════════════════════════════ */

const Pipeline = {
  render(history, container) {
    container.innerHTML = '';
    if (!history || history.length === 0) return;

    history.forEach((h, i) => {
      // Arrow (except before first)
      if (i > 0) {
        const arrow = document.createElement('div');
        arrow.className = 'pipeline-arrow';
        arrow.innerHTML = '→';
        container.appendChild(arrow);
      }

      // Node
      const node = document.createElement('div');
      node.className = 'pipeline-node' + (h.is_best ? ' best' : '');

      const warmHtml = h.warm_started
        ? `<span class="pipeline-node-badge warm-badge">warm-start</span> `
        : '';
      const bestHtml = h.is_best
        ? `<span class="pipeline-node-badge best-badge">★ BEST</span>`
        : '';

      node.innerHTML = `
        <div class="pipeline-node-name">${h.name.toUpperCase()}</div>
        <div class="pipeline-node-score">${Utils.num(h.score)}</div>
        <div class="pipeline-node-meta">${Utils.num(h.time, 4)}s</div>
        <div>${warmHtml}${bestHtml}</div>
      `;
      container.appendChild(node);
    });

    // Stagger animate
    this.animate(container);
  },

  async animate(container) {
    const nodes = container.querySelectorAll('.pipeline-node');
    const arrows = container.querySelectorAll('.pipeline-arrow');

    for (let i = 0; i < nodes.length; i++) {
      await Utils.sleep(120);
      nodes[i].classList.add('visible');
      if (arrows[i]) {
        await Utils.sleep(60);
        arrows[i].classList.add('visible');
      }
    }
  }
};
