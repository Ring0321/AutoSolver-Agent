/* ═══════════════════════════════════════════════════
   API — Backend communication
   ═══════════════════════════════════════════════════ */

const API = {
  async solve(params) {
    const res = await fetch('/api/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error(`Solve failed: ${res.status}`);
    return res.json();
  },

  async compare(params) {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    if (!res.ok) throw new Error(`Compare failed: ${res.status}`);
    return res.json();
  },

  async config() {
    const res = await fetch('/api/config');
    if (!res.ok) throw new Error(`Config failed: ${res.status}`);
    return res.json();
  },

  async health() {
    const res = await fetch('/api/health');
    if (!res.ok) throw new Error(`Health failed: ${res.status}`);
    return res.json();
  },
};
