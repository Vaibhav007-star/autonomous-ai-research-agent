import { TemporalKnowledgeGraph3D } from '/static/js/temporal3d.js';

const els = {
  corpusPill: document.getElementById('corpusPill'),
  kpiPapers: document.getElementById('kpiPapers'),
  kpiYears: document.getElementById('kpiYears'),
  kpiFaith: document.getElementById('kpiFaith'),
  kpiCov: document.getElementById('kpiCov'),
  kpiSpan: document.getElementById('kpiSpan'),
  missionForm: document.getElementById('missionForm'),
  goalInput: document.getElementById('goalInput'),
  planSteps: document.getElementById('planSteps'),
  reportBox: document.getElementById('reportBox'),
  hover3d: document.getElementById('hover3d'),
  themeBtn: document.getElementById('themeBtn'),
};

let graph3d = null;
let branchChart = null;

function esc(s) {
  return String(s ?? '').replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
}

async function init() {
  graph3d = new TemporalKnowledgeGraph3D(
    document.getElementById('temporal3d'),
    (msg) => { els.hover3d.textContent = msg; }
  );

  const [metrics, sample] = await Promise.all([
    fetch('/api/metrics').then((r) => r.json()),
    fetch('/api/manifold').then((r) => r.json()),
  ]);

  els.corpusPill.textContent = `${metrics.total_papers.toLocaleString()} NeurIPS papers (${metrics.year_min}–${metrics.year_max})`;
  els.kpiPapers.textContent = metrics.total_papers.toLocaleString();
  els.kpiYears.textContent = `Years ${metrics.year_min}–${metrics.year_max} · ${metrics.vocab_size.toLocaleString()} terms`;
  graph3d.setBackground(sample);

  new Chart(document.getElementById('yearChart'), {
    type: 'line',
    data: {
      labels: (metrics.by_year || []).map((x) => x.year),
      datasets: [{
        label: 'Papers',
        data: (metrics.by_year || []).map((x) => x.count),
        borderColor: '#f59e0b',
        backgroundColor: 'rgba(245, 158, 11, 0.16)',
        fill: true,
        tension: 0.3,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      },
    },
  });

  bindEvents();
  await launchMission();
}

async function launchMission() {
  const goal = els.goalInput.value.trim();
  if (!goal) return;
  els.reportBox.textContent = 'Planning sub-questions and executing multi-step RAG…';

  const res = await fetch('/api/research/run', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ goal }),
  }).then((r) => r.json());

  const ev = res.evaluation || {};
  els.kpiFaith.textContent = `${((ev.faithfulness || 0) * 100).toFixed(0)}%`;
  els.kpiCov.textContent = `${((ev.subquery_coverage || 0) * 100).toFixed(0)}%`;
  els.kpiSpan.textContent = ev.temporal_span || '—';

  els.planSteps.innerHTML = (res.plan || []).map((s) => `
    <div class="plan-step">
      <div class="plan-step-head">
        <span>STEP ${s.step} · ${esc(s.branch)}</span>
        <span>${s.papers_retrieved} papers · top ${s.top_score.toFixed(3)}</span>
      </div>
      <div style="color:var(--text-muted)">${esc(s.query)}</div>
    </div>
  `).join('');

  els.reportBox.textContent = res.report;
  graph3d.highlightEvidence(res.evidence);

  if (branchChart) branchChart.destroy();
  branchChart = new Chart(document.getElementById('branchChart'), {
    type: 'bar',
    data: {
      labels: (res.plan || []).map((s) => s.branch),
      datasets: [{
        label: 'Top Relevance Score',
        data: (res.plan || []).map((s) => s.top_score),
        backgroundColor: '#22d3ee',
        borderRadius: 6,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        y: { beginAtZero: true, max: 1, ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.1)' } },
        x: { ticks: { color: '#94a3b8' }, grid: { display: false } },
      },
    },
  });
}

function bindEvents() {
  els.missionForm.addEventListener('submit', (e) => {
    e.preventDefault();
    launchMission();
  });
  document.querySelectorAll('.chip').forEach((c) => {
    c.addEventListener('click', () => {
      els.goalInput.value = c.dataset.g;
      launchMission();
    });
  });
  els.themeBtn.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', cur === 'dark' ? 'light' : 'dark');
  });
}

init();
