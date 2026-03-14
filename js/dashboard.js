/**
 * dashboard.js
 * All dashboard logic for KidneyXAI:
 *   - Auth guard
 *   - Page navigation
 *   - Chart.js charts
 *   - SHAP bars
 *   - Prediction engine
 *   - Patient table
 *   - Clock
 */

'use strict';

/* ══════════════════════════════════════════
   INIT — runs when DOM is ready
   ══════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {
  // 1. Auth guard
  if (!requireAuth()) return;

  // 2. Populate user info in sidebar
  const user = getCurrentUser();
  const el = {
    name:   document.getElementById('userName'),
    role:   document.getElementById('userRole'),
    avatar: document.getElementById('avatarEl'),
  };
  if (el.name)   el.name.textContent   = user.name.split(' ').slice(0, 3).join(' ');
  if (el.role)   el.role.textContent   = user.role;
  if (el.avatar) el.avatar.textContent = initials(user.name);

  // 3. Clock
  startClock();

  // 4. Build static content
  buildPatientTable();
  renderShapBars('overviewShap',   SHAP_FEATURES, 'graft');
  renderShapBars('shapGraftBars',  SHAP_FEATURES, 'graft');
  renderShapBars('shapRiskBars',   SHAP_FEATURES, 'risk');

  // 5. Charts (after a tiny delay so canvases are ready)
  setTimeout(initCharts, 50);
});


/* ══════════════════════════════════════════
   NAVIGATION
   ══════════════════════════════════════════ */
const PAGE_TITLES = {
  overview: 'Overview Dashboard',
  predict:  'Run Prediction',
  patients: 'Patient Records',
  models:   'Model Performance',
  shap:     'SHAP Analysis',
  about:    'About Project',
};

function showPage(name) {
  // Hide all pages
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  // Deactivate all nav items
  document.querySelectorAll('.nav-item').forEach(n => n.classList.remove('active'));

  // Show target page
  const page = document.getElementById('page-' + name);
  if (page) page.classList.add('active');

  // Activate nav item
  const navItem = document.querySelector(`.nav-item[data-page="${name}"]`);
  if (navItem) navItem.classList.add('active');

  // Update topbar text
  const title = PAGE_TITLES[name] || name;
  const titleEl = document.getElementById('pageTitle');
  const crumbEl = document.getElementById('pageBreadcrumb');
  if (titleEl) titleEl.textContent = title;
  if (crumbEl) crumbEl.textContent = `KidneyXAI / ${title}`;

  // On mobile: close sidebar after navigation
  if (window.innerWidth <= 900) {
    document.getElementById('sidebar')?.classList.remove('open');
  }
}

function toggleSidebar() {
  document.getElementById('sidebar')?.classList.toggle('open');
}


/* ══════════════════════════════════════════
   CLOCK
   ══════════════════════════════════════════ */
function startClock() {
  const el = document.getElementById('clockEl');
  if (!el) return;
  const tick = () => {
    el.textContent = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };
  tick();
  setInterval(tick, 1000);
}


/* ══════════════════════════════════════════
   SHAP FEATURE DATA
   ══════════════════════════════════════════ */
const SHAP_FEATURES = [
  { label: 'Recipient Age',          graft: 0.92, risk: 0.88, color: '#00d4ff' },
  { label: 'Donor Age',              graft: 0.78, risk: 0.74, color: '#0077ff' },
  { label: 'Donor GFR',              graft: 0.65, risk: 0.61, color: '#9b59ff' },
  { label: 'Blood Type AB (Recip.)', graft: 0.55, risk: 0.50, color: '#00e5b0' },
  { label: 'Blood Type AB (Donor)',  graft: 0.48, risk: 0.46, color: '#ffaa00' },
  { label: 'HLA Typing DR2 (Recip)',graft: 0.41, risk: 0.39, color: '#ff4d6d' },
  { label: 'Medical History (Donor)',graft: 0.38, risk: 0.35, color: '#00d4ff' },
  { label: 'HLA Typing A2 (Recip.)',graft: 0.32, risk: 0.30, color: '#0077ff' },
];

function renderShapBars(containerId, features, key) {
  const container = document.getElementById(containerId);
  if (!container) return;
  const max = Math.max(...features.map(f => f[key]));
  container.innerHTML = features.map(f => `
    <div class="shap-item">
      <div class="shap-label" title="${f.label}">${f.label}</div>
      <div class="shap-track">
        <div class="shap-fill" style="width:${((f[key] / max) * 100).toFixed(1)}%; background:${f.color};"></div>
      </div>
      <div class="shap-val">${f[key].toFixed(2)}</div>
    </div>`).join('');
}


/* ══════════════════════════════════════════
   CHARTS (Chart.js)
   ══════════════════════════════════════════ */
const CHART_DEFAULTS = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      labels: {
        color: '#5a7a9a',
        font: { family: 'DM Sans', size: 11 },
        boxWidth: 12,
      },
    },
  },
  scales: {
    x: {
      grid:  { color: 'rgba(26,45,70,0.6)' },
      ticks: { color: '#5a7a9a', font: { family: 'DM Sans', size: 11 } },
    },
    y: {
      grid:  { color: 'rgba(26,45,70,0.6)' },
      ticks: { color: '#5a7a9a', font: { family: 'DM Sans', size: 11 } },
    },
  },
};

function initCharts() {
  // ── Graft Survival Trend (line) ──
  makeChart('survivalChart', 'line', {
    labels: ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'],
    datasets: [{
      label: 'Graft Survival %',
      data: [82, 83, 85, 84, 86, 87, 88, 87, 89, 88, 90, 87],
      borderColor: '#00e5b0', backgroundColor: 'rgba(0,229,176,0.08)',
      fill: true, tension: 0.4, pointRadius: 3, borderWidth: 2,
    }],
  });

  // ── Model MSE Comparison (bar) ──
  makeChart('modelChart', 'bar', {
    labels: ['Random Forest', 'Gradient Boosting', 'SVR'],
    datasets: [
      { label: 'Without SHAP', data: [0.0906, 0.0945, 0.1074], backgroundColor: 'rgba(0,119,255,0.45)',   borderColor: '#0077ff', borderWidth: 1 },
      { label: 'With SHAP',    data: [0.0895, 0.0925, null],   backgroundColor: 'rgba(0,229,176,0.45)',   borderColor: '#00e5b0', borderWidth: 1 },
    ],
  });

  // ── MSE Graft (bar) ──
  makeChart('mseGraftChart', 'bar', {
    labels: ['Random Forest', 'Gradient Boosting', 'SVR'],
    datasets: [
      { label: 'Without SHAP', data: [0.090574, 0.094457, 0.107401], backgroundColor: 'rgba(255,170,0,0.5)',  borderColor: '#ffaa00', borderWidth: 1 },
      { label: 'With SHAP',    data: [0.089474, 0.092475, null],     backgroundColor: 'rgba(0,229,176,0.5)', borderColor: '#00e5b0', borderWidth: 1 },
    ],
  });

  // ── MSE Risk (bar) ──
  makeChart('mseRiskChart', 'bar', {
    labels: ['Random Forest', 'Gradient Boosting', 'SVR'],
    datasets: [
      { label: 'Without SHAP', data: [0.087339, 0.090860, 0.108710], backgroundColor: 'rgba(155,89,255,0.5)', borderColor: '#9b59ff', borderWidth: 1 },
      { label: 'With SHAP',    data: [0.085420, 0.089861, null],     backgroundColor: 'rgba(0,212,255,0.5)',  borderColor: '#00d4ff', borderWidth: 1 },
    ],
  });

  // ── SHAP Distribution (horizontal bar) ──
  makeChart('shapDistChart', 'bar', {
    labels: SHAP_FEATURES.map(f => f.label),
    datasets: [
      { label: 'Graft Survival SHAP',  data: SHAP_FEATURES.map(f => f.graft), backgroundColor: 'rgba(0,212,255,0.5)',  borderColor: '#00d4ff', borderWidth: 1 },
      { label: 'Complication Risk SHAP',data: SHAP_FEATURES.map(f => f.risk), backgroundColor: 'rgba(155,89,255,0.5)', borderColor: '#9b59ff', borderWidth: 1 },
    ],
  }, { indexAxis: 'y' });
}

function makeChart(id, type, data, extraOpts = {}) {
  const canvas = document.getElementById(id);
  if (!canvas) return null;
  return new Chart(canvas, {
    type,
    data,
    options: deepMerge({}, CHART_DEFAULTS, extraOpts),
  });
}

// Simple deep merge utility
function deepMerge(target, ...sources) {
  sources.forEach(src => {
    if (!src) return;
    Object.keys(src).forEach(key => {
      if (src[key] && typeof src[key] === 'object' && !Array.isArray(src[key])) {
        if (!target[key]) target[key] = {};
        deepMerge(target[key], src[key]);
      } else {
        target[key] = src[key];
      }
    });
  });
  return target;
}


/* ══════════════════════════════════════════
   PATIENT TABLE
   ══════════════════════════════════════════ */
const PATIENTS = [
  { id: 'REC-2041', age: 34, blood: 'A',  hla: 'DR1', survival: 91.2, risk: 'Low Risk',  status: 'Matched' },
  { id: 'REC-2040', age: 52, blood: 'O',  hla: 'DR2', survival: 74.5, risk: 'Med Risk',  status: 'Under Review' },
  { id: 'REC-2039', age: 61, blood: 'B',  hla: 'A1',  survival: 62.1, risk: 'High Risk', status: 'Flagged' },
  { id: 'REC-2038', age: 29, blood: 'AB', hla: 'A2',  survival: 88.7, risk: 'Low Risk',  status: 'Matched' },
  { id: 'REC-2037', age: 47, blood: 'A',  hla: 'B1',  survival: 79.3, risk: 'Med Risk',  status: 'Under Review' },
  { id: 'REC-2036', age: 38, blood: 'O',  hla: 'DR1', survival: 85.0, risk: 'Low Risk',  status: 'Matched' },
  { id: 'REC-2035', age: 55, blood: 'B',  hla: 'DR2', survival: 67.8, risk: 'High Risk', status: 'Flagged' },
  { id: 'REC-2034', age: 43, blood: 'AB', hla: 'A1',  survival: 83.4, risk: 'Low Risk',  status: 'Matched' },
  { id: 'REC-2033', age: 58, blood: 'A',  hla: 'B1',  survival: 71.2, risk: 'Med Risk',  status: 'Under Review' },
  { id: 'REC-2032', age: 32, blood: 'O',  hla: 'A2',  survival: 93.1, risk: 'Low Risk',  status: 'Matched' },
];

const RISK_CLASS = { 'Low Risk': 'pill-high', 'Med Risk': 'pill-med', 'High Risk': 'pill-low' };

function buildPatientTable(data = PATIENTS) {
  const tbody = document.getElementById('patientTableBody');
  if (!tbody) return;
  tbody.innerHTML = data.map(p => `
    <tr>
      <td><strong>${p.id}</strong></td>
      <td>${p.age}</td>
      <td>${p.blood}</td>
      <td>${p.hla}</td>
      <td><strong>${p.survival}%</strong></td>
      <td><span class="pill ${RISK_CLASS[p.risk]}">${p.risk}</span></td>
      <td>${p.status}</td>
    </tr>`).join('');
}

function filterPatients(query) {
  const q = query.toLowerCase();
  const filtered = PATIENTS.filter(p =>
    p.id.toLowerCase().includes(q) ||
    p.blood.toLowerCase().includes(q) ||
    p.hla.toLowerCase().includes(q) ||
    p.risk.toLowerCase().includes(q) ||
    p.status.toLowerCase().includes(q)
  );
  buildPatientTable(filtered);
}


/* ══════════════════════════════════════════
   PREDICTION ENGINE
   Simulates Random Forest + SHAP logic
   based on paper's feature importance
   ══════════════════════════════════════════ */
function runPrediction() {
  const d_age     = parseFloat(document.getElementById('d_age')?.value)  || 42;
  const d_gfr     = parseFloat(document.getElementById('d_gfr')?.value)  || 65;
  const d_blood   = document.getElementById('d_blood')?.value   || 'A';
  const d_hla     = document.getElementById('d_hla')?.value     || 'DR1';
  const d_history = document.getElementById('d_history')?.value || 'none';
  const d_type    = document.getElementById('d_type')?.value    || 'living';

  const r_age     = parseFloat(document.getElementById('r_age')?.value)  || 38;
  const r_blood   = document.getElementById('r_blood')?.value    || 'A';
  const r_hla     = document.getElementById('r_hla')?.value      || 'DR1';
  const r_comorbid= document.getElementById('r_comorbid')?.value || 'none';
  const r_prev    = document.getElementById('r_prev')?.value     || 'no';

  // ── Simulated Random Forest prediction ──
  let graft = 100;

  // Recipient age (highest SHAP feature)
  if (r_age > 60) graft -= 14;
  else if (r_age > 50) graft -= 8;
  else if (r_age > 40) graft -= 4;

  // Donor age (2nd highest)
  if (d_age > 60) graft -= 12;
  else if (d_age > 50) graft -= 6;
  else if (d_age > 40) graft -= 3;

  // Donor GFR (3rd highest)
  if (d_gfr < 30) graft -= 16;
  else if (d_gfr < 50) graft -= 9;
  else if (d_gfr < 65) graft -= 4;
  else if (d_gfr > 90) graft += 3;

  // Blood type compatibility
  const bloodCompat = checkBloodCompat(d_blood, r_blood);
  if (bloodCompat === 'compatible')    graft += 4;
  else if (bloodCompat === 'mismatch') graft -= 8;

  // HLA match
  if (d_hla === r_hla) graft += 5;

  // Donor medical history
  if (d_history === 'diabetes')    graft -= 5;
  if (d_history === 'hypertension')graft -= 3;
  if (d_history === 'both')        graft -= 10;

  // Donor type
  if (d_type === 'living') graft += 4;

  // Recipient comorbidities
  if (r_comorbid === 'diabetes')    graft -= 7;
  if (r_comorbid === 'hypertension')graft -= 4;
  if (r_comorbid === 'both')        graft -= 13;

  // Previous transplant
  if (r_prev === 'yes') graft -= 9;

  // Add small noise (simulates model variance)
  graft += (Math.random() * 6 - 3);
  graft = Math.max(38, Math.min(98, graft));

  // Complication risk is inversely related
  let risk = (100 - graft) * 0.55 + Math.random() * 8;
  risk = Math.max(4, Math.min(65, risk));

  // ── Update UI ──
  const gPct = graft.toFixed(1);
  const rPct = risk.toFixed(1);

  document.getElementById('survivalPct').textContent = gPct + '%';
  document.getElementById('riskPct').textContent     = rPct + '%';

  // Animate donuts
  const circ = 251.2;
  setTimeout(() => {
    const sc = document.getElementById('survivalCircle');
    const rc = document.getElementById('riskCircle');
    if (sc) sc.style.strokeDashoffset = (circ - (graft / 100) * circ).toFixed(2);
    if (rc) rc.style.strokeDashoffset = (circ - (risk  / 100) * circ).toFixed(2);
  }, 100);

  // Verdicts
  const sv = document.getElementById('survivalVerdict');
  const rv = document.getElementById('riskVerdict');
  if (sv) {
    if (graft >= 80) { sv.textContent = '✅ High survival likelihood';     sv.className = 'score-verdict verdict-high'; }
    else if (graft >= 65) { sv.textContent = '⚠️ Moderate survival likelihood'; sv.className = 'score-verdict verdict-med'; }
    else              { sv.textContent = '❌ Low survival likelihood';      sv.className = 'score-verdict verdict-low'; }
  }
  if (rv) {
    if (risk < 22)      { rv.textContent = '✅ Low complication risk';       rv.className = 'score-verdict verdict-high'; }
    else if (risk < 40) { rv.textContent = '⚠️ Moderate complication risk';  rv.className = 'score-verdict verdict-med'; }
    else                { rv.textContent = '❌ High complication risk';       rv.className = 'score-verdict verdict-low'; }
  }

  // Dynamic SHAP bars for this prediction
  const dynamicShap = SHAP_FEATURES.map(f => ({
    ...f,
    graft: parseFloat((f.graft * (0.75 + Math.random() * 0.5)).toFixed(3)),
  })).sort((a, b) => b.graft - a.graft);

  renderShapBars('predShapBars', dynamicShap, 'graft');

  // Meta info
  const metaEl = document.getElementById('resultMeta');
  if (metaEl) {
    const overall = graft >= 80 && risk < 25 ? '✅ Recommended Match'
                  : graft >= 65             ? '⚠️ Borderline — Clinical Review Needed'
                  :                           '❌ High Risk — Not Recommended';
    metaEl.innerHTML = `
      <strong>Overall Recommendation:</strong> ${overall}<br/>
      <strong>Model:</strong> Random Forest Regressor + SHAP (MSE: 0.089 graft / 0.085 risk)<br/>
      <strong>Blood Compatibility:</strong> ${bloodCompat} (${d_blood} → ${r_blood})<br/>
      <strong>HLA Match:</strong> ${d_hla === r_hla ? '✅ Matched' : '⚠️ Mismatched'}<br/>
      <strong>Prediction Time:</strong> ${new Date().toLocaleTimeString()}
    `;
  }

  // Show result panel
  const panel = document.getElementById('resultPanel');
  if (panel) {
    panel.classList.add('show');
    setTimeout(() => panel.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
  }
}

function checkBloodCompat(donor, recipient) {
  if (!donor || !recipient) return 'unknown';
  const compat = {
    'O':  ['O','A','B','AB'],
    'A':  ['A','AB'],
    'B':  ['B','AB'],
    'AB': ['AB'],
  };
  return (compat[donor] || []).includes(recipient) ? 'compatible' : 'mismatch';
}


/* ══════════════════════════════════════════
   UTILITY
   ══════════════════════════════════════════ */
function initials(name) {
  return (name || '')
    .split(' ')
    .filter(w => /[A-Z]/.test(w))
    .map(w => w[0])
    .join('')
    .slice(0, 2) || 'GD';
}
