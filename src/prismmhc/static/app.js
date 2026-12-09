const state = {
  health: null,
  alleles: [],
  filteredAlleles: [],
  allelePage: 1,
  alleleLocus: '',
  bindingRows: [],
  pdbText: '',
  pdbSummary: null,
  viewer: null,
  structMode: 'cartoon',
  showLabels: true,
  contactsData: null,
  contactsPage: 1,
  immData: null,
};

const CHANNEL_LABELS = {
  hydrogen_bond: 'H-bond (hydrogen_bond)',
  ionic: 'Ionic (ionic)',
  pi_stacking: 'Pi-stack (pi_stacking)',
  hydrophobic: 'Hydrophobic (hydrophobic)',
  fingerprint: 'Union FP (fingerprint)',
  heavy_atom: 'Heavy-atom (heavy_atom)',
};

const LOCUS_LABELS = {
  'HLA-A': 'HLA-A',
  'HLA-B': 'HLA-B',
  'HLA-C': 'HLA-C',
  'HLA-E': 'HLA-E',
  Other: 'Other MHC-I',
};

function esc(text) {
  return String(text)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

async function apiJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

function downloadText(filename, content, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}

function setActiveTab(tabName) {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabName);
  });
  document.querySelectorAll('.panel-view').forEach((pane) => {
    pane.classList.toggle('active', pane.id === `view-${tabName}`);
  });
  if (tabName === 'structure') {
    requestAnimationFrame(() => {
      renderMolViewer();
    });
  }
}

function affinityBandInfo(ic50) {
  if (ic50 <= 50) return { label: 'Strong binder (<= 50 nM)', pos: Math.max(4, Math.min(23, (ic50 / 50) * 25)) };
  if (ic50 <= 500) return { label: 'Moderate binder (50–500 nM)', pos: 25 + ((Math.log10(ic50) - Math.log10(50)) / 1.0) * 25 };
  if (ic50 <= 5000) return { label: 'Weak binder (500–5000 nM)', pos: 50 + ((Math.log10(ic50) - Math.log10(500)) / 1.0) * 25 };
  return { label: 'Very weak (> 5000 nM)', pos: Math.min(96, 75 + (Math.log10(ic50 / 5000) / 1.0) * 21) };
}

function selectBindingRow(idx) {
  const row = state.bindingRows[idx];
  if (!row) return;
  document.querySelectorAll('#binding-tbody tr').forEach((tr, i) => {
    tr.classList.toggle('selected-row', i === idx);
  });
  document.getElementById('metric-el').textContent = row.el_probability.toFixed(6);
  document.getElementById('metric-ba').textContent = row.ba_score.toFixed(6);
  document.getElementById('metric-ic50').textContent = `${row.ic50_nm.toFixed(2)} nM`;
  document.getElementById('metric-el-desc').textContent =
    row.el_probability >= 0.7 ? 'High presentation probability (5-member mean)' : '5-member EL ensemble mean (0–1)';
  const band = affinityBandInfo(row.ic50_nm);
  document.getElementById('affinity-band-label').textContent = `${row.peptide} / ${row.allele} · ${band.label}`;
  document.getElementById('affinity-marker').style.left = `${band.pos.toFixed(1)}%`;
}

function renderBindingTable(rows, sourceLabel) {
  state.bindingRows = rows;
  document.getElementById('binding-source-tag').textContent = `Source: ${sourceLabel}`;
  document.getElementById('binding-count-label').textContent = `${rows.length} records`;
  const tbody = document.getElementById('binding-tbody');
  tbody.innerHTML = '';
  rows.forEach((row, idx) => {
    const tr = document.createElement('tr');
    tr.addEventListener('click', () => selectBindingRow(idx));
    const pct = Math.max(0, Math.min(100, row.el_probability * 100));
    tr.innerHTML = `
      <td class="mono-cell">${idx + 1}</td>
      <td class="mono-cell"><strong>${esc(row.peptide)}</strong></td>
      <td class="mono-cell">${esc(row.allele)}</td>
      <td class="mono-cell">${row.peptide.length} aa</td>
      <td class="mono-cell">${row.el_probability.toFixed(6)}</td>
      <td class="mono-cell">${row.ba_score.toFixed(6)}</td>
      <td class="mono-cell">${row.ic50_nm.toFixed(2)}</td>
      <td>
        <div class="bar-cell">
          <div class="mini-bar-bg"><div class="mini-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
          <span class="mono-cell">${pct.toFixed(1)}%</span>
        </div>
      </td>`;
    tbody.appendChild(tr);
  });
  if (rows.length > 0) selectBindingRow(0);
}

async function loadBindingFromResults(silent = false) {
  try {
    const data = await apiJson('/api/results/binding');
    renderBindingTable(data.rows, data.filename);
    document.getElementById('binding-status-text').textContent = `Loaded ${data.filename} (${data.rows.length} records).`;
  } catch (err) {
    if (!silent) document.getElementById('binding-status-text').textContent = err.message;
  }
}

async function runBindingPredict() {
  const allele = document.getElementById('binding-allele').value.trim();
  const lines = document
    .getElementById('binding-peptides')
    .value.split(/\r?\n/)
    .map((s) => s.trim())
    .filter(Boolean);
  const statusEl = document.getElementById('binding-status-text');
  if (!lines.length) {
    statusEl.textContent = 'Enter at least one peptide sequence.';
    return;
  }
  statusEl.textContent = 'Running EL/BA ensemble inference...';
  try {
    const data = await apiJson('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ pairs: lines.map((peptide) => ({ peptide, allele })) }),
    });
    renderBindingTable(data.results, 'live inference');
    statusEl.textContent = `Completed inference for ${data.results.length} peptide-HLA pairs.`;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
}

function renderStructureSummary(pdbText, summary) {
  state.pdbText = pdbText;
  state.pdbSummary = summary;
  const pepChain = summary.peptide_chain || 'C';
  document.getElementById('struct-view-title').textContent =
    `3D Complex Viewer (Chain A: HLA Groove / Chain ${pepChain}: Peptide)`;
  document.getElementById('legend-pep').innerHTML =
    `<i class="swatch swatch-pep"></i>Chain ${esc(pepChain)}: Predicted Peptide (magenta all-atom)`;
  document.getElementById('struct-meta-pair').textContent = `${summary.peptide} / ${summary.allele}`;
  document.getElementById('struct-meta-mhc').textContent = `${summary.mhc_atoms} atoms (${summary.mhc_residues} res)`;
  document.getElementById('struct-meta-pep').textContent = `${summary.peptide_atoms} atoms (${summary.peptide_length} res)`;
  document.getElementById('struct-pdb-preview').textContent = summary.preview;

  const tbody = document.getElementById('struct-res-tbody');
  tbody.innerHTML = '';
  summary.peptide_residues.forEach((res) => {
    const ca = res.ca || [0, 0, 0];
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono-cell">P${res.position}</td>
      <td class="mono-cell"><strong>${esc(res.resname3)} (${esc(res.aa)})</strong></td>
      <td class="mono-cell">${ca[0].toFixed(3)}</td>
      <td class="mono-cell">${ca[1].toFixed(3)}</td>
      <td class="mono-cell">${ca[2].toFixed(3)}</td>
      <td class="mono-cell">${res.atom_count}</td>`;
    tbody.appendChild(tr);
  });
  renderMolViewer();
}

function renderMolViewer() {
  if (!state.pdbText || typeof $3Dmol === 'undefined') return;
  const host = document.getElementById('mol-viewer');
  if (host.clientWidth === 0 || host.clientHeight === 0) return;
  if (!state.viewer) {
    state.viewer = $3Dmol.createViewer(host, { backgroundColor: '#f8fafc' });
  }
  const pepChain = (state.pdbSummary && state.pdbSummary.peptide_chain) || 'C';
  const viewer = state.viewer;
  viewer.clear();
  viewer.removeAllSurfaces();
  viewer.removeAllLabels();
  viewer.addModel(state.pdbText, 'pdb');

  if (state.structMode === 'trace') {
    viewer.setStyle({ chain: 'A' }, { cartoon: { color: '#7a95ad', thickness: 0.25, style: 'trace' } });
    viewer.setStyle({ chain: pepChain }, { stick: { radius: 0.18, color: '#c92a42' }, sphere: { scale: 0.25, color: '#c92a42' } });
  } else {
    viewer.setStyle({ chain: 'A' }, { cartoon: { color: '#6182a0', opacity: state.structMode === 'surface' ? 0.55 : 0.90 } });
    viewer.setStyle(
      { chain: pepChain },
      {
        cartoon: { color: '#c92a42', thickness: 0.36 },
        stick: { radius: 0.22, colorscheme: 'magentaCarbon' },
      }
    );
    if (state.structMode === 'surface') {
      viewer.addSurface($3Dmol.SurfaceType.SES, { opacity: 0.30, color: '#cbd5e1' }, { chain: 'A' });
    }
  }

  if (state.showLabels && state.pdbSummary) {
    state.pdbSummary.peptide_residues.forEach((res) => {
      if (!res.ca) return;
      viewer.addLabel(`${res.aa}${res.position}`, {
        position: { x: res.ca[0], y: res.ca[1], z: res.ca[2] },
        font: 'sans-serif',
        fontSize: 11,
        fontColor: '#7f1d1d',
        backgroundColor: 'rgba(255,255,255,0.86)',
        backgroundOpacity: 0.88,
        borderThickness: 0.8,
        borderColor: '#e2a3ad',
        inFront: true,
      });
    });
  }

  viewer.resize();
  viewer.zoomTo({ chain: pepChain });
  viewer.zoom(0.72);
  viewer.rotate(-25, 'y');
  viewer.rotate(12, 'x');
  viewer.render();
}

async function loadStructureFromResults(silent = false) {
  try {
    const data = await apiJson('/api/results/structure');
    renderStructureSummary(data.pdb, data.summary);
  } catch (err) {
    if (!silent) alert(err.message);
  }
}

async function runStructurePredict() {
  const peptide = document.getElementById('struct-peptide').value.trim();
  const allele = document.getElementById('struct-allele').value.trim();
  try {
    const data = await apiJson('/api/structure', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ peptide, allele }),
    });
    renderStructureSummary(data.pdb, data.summary);
  } catch (err) {
    alert(err.message);
  }
}

function drawContactsHeatmap(data) {
  const canvas = document.getElementById('contacts-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  const channels = ['hydrogen_bond', 'ionic', 'pi_stacking', 'hydrophobic', 'fingerprint', 'heavy_atom'];
  const left = 210;
  const right = 82;
  const top = 28;
  const bottom = 52;
  const plotW = W - left - right;
  const plotH = H - top - bottom;
  const nRows = data.rows.length;
  const cellW = plotW / Math.max(1, nRows);
  const cellH = plotH / channels.length;

  channels.forEach((ch, cIdx) => {
    const y = top + cIdx * cellH;
    data.rows.forEach((row, rIdx) => {
      const val = Math.max(0, Math.min(1, row[ch]));
      const shade = Math.pow(val, 0.55);
      const r = Math.round(244 - shade * 218);
      const g = Math.round(247 - shade * 172);
      const b = Math.round(252 - shade * 82);
      ctx.fillStyle = `rgb(${r},${g},${b})`;
      ctx.fillRect(left + rIdx * cellW, y, Math.ceil(cellW), Math.ceil(cellH) - 1);
    });
    ctx.fillStyle = '#182230';
    ctx.font = 'bold 12.5px sans-serif';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(CHANNEL_LABELS[ch], left - 12, y + cellH / 2);
  });

  ctx.strokeStyle = '#94a3b8';
  ctx.strokeRect(left, top, plotW, plotH);

  ctx.fillStyle = '#526275';
  ctx.font = '12px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const step = Math.max(1, Math.floor(nRows / 10));
  for (let i = 0; i < nRows; i += step) {
    const x = left + (i + 0.5) * cellW;
    ctx.fillText(String(i), x, top + plotH + 8);
  }
  ctx.font = 'bold 13px sans-serif';
  ctx.fillText('Residue pair index (pair_index)', left + plotW / 2, top + plotH + 28);

  const cbX = left + plotW + 18;
  const cbW = 16;
  for (let py = 0; py < plotH; py += 1) {
    const t = 1 - py / plotH;
    const shade = Math.pow(t, 0.55);
    const r = Math.round(244 - shade * 218);
    const g = Math.round(247 - shade * 172);
    const b = Math.round(252 - shade * 82);
    ctx.fillStyle = `rgb(${r},${g},${b})`;
    ctx.fillRect(cbX, top + py, cbW, 1);
  }
  ctx.strokeRect(cbX, top, cbW, plotH);
  ctx.textAlign = 'left';
  ctx.font = '12px monospace';
  ctx.fillStyle = '#182230';
  ctx.fillText('1.00', cbX + 22, top - 6);
  ctx.fillText('0.50', cbX + 22, top + plotH / 2 - 6);
  ctx.fillText('0.00', cbX + 22, top + plotH - 8);
}

function renderContactsTable() {
  const data = state.contactsData;
  if (!data) return;
  const sortMode = document.getElementById('contacts-sort').value;
  const filterMode = document.getElementById('contacts-filter').value;
  let rows = data.rows.slice();
  if (filterMode === 'gt01') rows = rows.filter((r) => r.heavy_atom >= 0.1);
  if (filterMode === 'gt05') rows = rows.filter((r) => r.heavy_atom >= 0.5);
  if (sortMode === 'heavy_desc') rows.sort((a, b) => b.heavy_atom - a.heavy_atom);
  else rows.sort((a, b) => a.pair_index - b.pair_index);

  const perPage = 13;
  const maxPage = Math.max(1, Math.ceil(rows.length / perPage));
  state.contactsPage = Math.min(state.contactsPage, maxPage);
  const start = (state.contactsPage - 1) * perPage;
  const slice = rows.slice(start, start + perPage);

  const tbody = document.getElementById('contacts-tbody');
  tbody.innerHTML = '';
  slice.forEach((r) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono-cell"><strong>${r.pair_index}</strong></td>
      <td class="mono-cell">${r.hydrogen_bond.toFixed(6)}</td>
      <td class="mono-cell">${r.ionic.toFixed(6)}</td>
      <td class="mono-cell">${r.pi_stacking.toFixed(6)}</td>
      <td class="mono-cell">${r.hydrophobic.toFixed(6)}</td>
      <td class="mono-cell">${r.fingerprint.toFixed(6)}</td>
      <td class="mono-cell"><strong>${r.heavy_atom.toFixed(6)}</strong></td>`;
    tbody.appendChild(tr);
  });
  document.getElementById('contacts-page-info').textContent =
    `Page ${state.contactsPage} / ${maxPage} (${rows.length} matching pairs)`;
}

function applyContactsData(data) {
  state.contactsData = data;
  state.contactsPage = 1;
  document.getElementById('c-meta-file').textContent = data.filename;
  document.getElementById('c-meta-rows').textContent = `${data.row_count} pairs`;
  document.getElementById('c-meta-shared').textContent = data.shared_shape.join(' x ');
  document.getElementById('c-meta-backbones').textContent = `${data.backbones.length} groups`;
  document.getElementById('c-meta-peak').textContent = data.channel_stats.heavy_atom.max.toFixed(4);

  const cards = document.getElementById('contacts-channel-cards');
  cards.innerHTML = '';
  Object.entries(data.channel_stats).forEach(([k, stat]) => {
    const div = document.createElement('div');
    div.className = 'ch-card';
    div.innerHTML = `<div class="ch-name">${CHANNEL_LABELS[k].split(' ')[0]}</div><div class="ch-val">Max ${stat.max.toFixed(4)}</div>`;
    cards.appendChild(div);
  });
  drawContactsHeatmap(data);
  renderContactsTable();
}

async function runContactsExample() {
  const data = await apiJson('/api/contacts?source=example', { method: 'POST' });
  applyContactsData(data);
}

function drawImmChart(data) {
  const canvas = document.getElementById('imm-canvas');
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  const sorted = data.rows.slice().sort((a, b) => b.imm_score - a.imm_score);
  const left = 96;
  const right = 68;
  const top = 20;
  const bottom = 36;
  const plotW = W - left - right;
  const plotH = H - top - bottom;
  const step = plotH / Math.max(1, sorted.length);

  ctx.strokeStyle = '#e2e8f0';
  [0, 0.25, 0.5, 0.75, 1.0].forEach((tick) => {
    const x = left + tick * plotW;
    ctx.beginPath();
    ctx.moveTo(x, top);
    ctx.lineTo(x, top + plotH);
    ctx.stroke();
    ctx.fillStyle = '#64748b';
    ctx.font = '11.5px monospace';
    ctx.textAlign = 'center';
    ctx.fillText(tick.toFixed(2), x, top + plotH + 16);
  });

  sorted.forEach((row, idx) => {
    const y = top + idx * step + step * 0.22;
    const h = step * 0.56;
    const w = Math.max(2, row.imm_score * plotW);
    ctx.fillStyle = row.imm_score >= 0.7 ? '#1d4ed8' : '#64748b';
    ctx.fillRect(left, y, w, h);

    ctx.fillStyle = '#182230';
    ctx.font = 'bold 12px monospace';
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    ctx.fillText(`pair #${row.pair_index}`, left - 10, y + h / 2);

    ctx.textAlign = 'left';
    ctx.fillText(row.imm_score.toFixed(4), left + w + 8, y + h / 2);
  });
}

function applyImmData(data) {
  state.immData = data;
  const sorted = data.rows.slice().sort((a, b) => a.rank - b.rank);
  document.getElementById('imm-meta-file').textContent = data.filename;
  document.getElementById('imm-meta-rows').textContent = `${data.row_count} pairs`;
  document.getElementById('imm-meta-members').textContent = `${data.member_ids.length} members`;
  document.getElementById('imm-meta-max').textContent = sorted[0] ? sorted[0].imm_score.toFixed(6) : '--';
  document.getElementById('imm-count-label').textContent = `${sorted.length} records`;

  const tbody = document.getElementById('imm-tbody');
  tbody.innerHTML = '';
  sorted.forEach((row) => {
    const tr = document.createElement('tr');
    const cells = row.members.map((m) => `<td class="mono-cell">${m.toFixed(3)}</td>`).join('');
    tr.innerHTML = `
      <td class="mono-cell">${row.rank}</td>
      <td class="mono-cell"><strong>${row.pair_index}</strong></td>
      <td class="mono-cell text-blue"><strong>${row.imm_score.toFixed(6)}</strong></td>
      ${cells}`;
    tbody.appendChild(tr);
  });
  drawImmChart(data);
}

async function runImmExample() {
  const data = await apiJson('/api/imm?source=example', { method: 'POST' });
  applyImmData(data);
}

function renderAllelesTable() {
  const query = document.getElementById('allele-search').value.trim().toLowerCase();
  const rows = state.alleles.filter(
    (item) =>
      (!state.alleleLocus || item.locus === state.alleleLocus) &&
      (!query || item.allele.toLowerCase().includes(query))
  );
  state.filteredAlleles = rows;
  const perPage = 10;
  const maxPage = Math.max(1, Math.ceil(rows.length / perPage));
  state.allelePage = Math.min(state.allelePage, maxPage);
  const start = (state.allelePage - 1) * perPage;
  const slice = rows.slice(start, start + perPage);

  const tbody = document.getElementById('alleles-tbody');
  tbody.innerHTML = '';
  slice.forEach((item, idx) => {
    const badge = item.has_scaffold
      ? '<span class="tag tag-green">Sequence + Scaffold</span>'
      : '<span class="tag tag-slate">Sequence Only</span>';
    const tr = document.createElement('tr');
    tr.innerHTML = `
      <td class="mono-cell">${start + idx + 1}</td>
      <td class="mono-cell"><strong>${esc(item.allele)}</strong></td>
      <td>${esc(LOCUS_LABELS[item.locus] || item.locus)}</td>
      <td class="mono-cell">${item.length} aa</td>
      <td>${badge}</td>
      <td class="mono-cell">${esc(item.sequence_preview)}</td>`;
    tbody.appendChild(tr);
  });
  document.getElementById('alleles-page-info').textContent =
    `Page ${state.allelePage} / ${maxPage} (${rows.length} shown of ${state.alleles.length})`;
}

function renderHealthAndAssets(health) {
  state.health = health;
  const cudaLabel = health.cuda_available ? `CUDA (${health.gpu_name})` : 'CPU';
  document.getElementById('env-badge').textContent =
    `Runtime: ${health.os_label} · Python ${health.python_version} · ${cudaLabel}`;
  document.getElementById('allele-badge').textContent = `HLA alleles: ${health.allele_count}`;
  document.getElementById('sidebar-device').textContent = health.device;
  document.getElementById('sidebar-scaffolds').textContent = `${health.scaffold_count}`;

  const sysList = document.getElementById('sys-kv-list');
  const kvs = [
    ['Version', `PrismMHC v${health.version}`],
    ['OS', health.os_label],
    ['Python / PyTorch', `${health.python_version} / ${health.torch_version}`],
    ['Device', `${health.device} (${health.gpu_name})`],
    ['Supported Alleles', `${health.allele_count}`],
    ['Canonical Scaffolds', `${health.scaffold_count}`],
  ];
  sysList.innerHTML = kvs
    .map(([k, v]) => `<div class="kv-item"><span>${k}</span><strong>${v}</strong></div>`)
    .join('');

  const modGrid = document.getElementById('asset-modules-grid');
  const configs = [
    ['Sequence Ensembles', '10 backbones (EL 5 + BA 6)'],
    ['All-Atom Structure', `Joint flow + refinement (${health.scaffold_count} scaffolds)`],
    ['Contact Decoder', '10 backbone groups (30 decoder heads)'],
    ['Immunogenicity', '6-member bounded-residual ensemble'],
    ['Allele Catalog', `${health.allele_count} normalized HLA sequences`],
    ['Asset Manifest', `manifest.json (${(health.assets && health.assets.total_files) || 0} files)`],
  ];
  modGrid.innerHTML = configs
    .map(([title, desc]) => `<div class="asset-box"><div class="asset-box-title">${title}</div><div class="asset-box-count">${desc}</div></div>`)
    .join('');
}

function bindEvents() {
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => setActiveTab(btn.dataset.tab));
  });

  document.getElementById('btn-binding-example').addEventListener('click', () => {
    document.getElementById('binding-allele').value = 'HLA-A*02:01';
    document.getElementById('binding-peptides').value = 'ELAGIGILTV';
  });
  document.getElementById('btn-binding-load-res').addEventListener('click', () => loadBindingFromResults(false));
  document.getElementById('btn-binding-run').addEventListener('click', runBindingPredict);
  document.getElementById('btn-binding-export').addEventListener('click', () => {
    if (!state.bindingRows.length) return;
    const header = 'peptide,allele,el_probability,ba_score\n';
    const body = state.bindingRows
      .map((r) => `${r.peptide},${r.allele},${r.el_probability},${r.ba_score}`)
      .join('\n');
    downloadText('binding.csv', header + body + '\n', 'text/csv;charset=utf-8');
  });
  document.getElementById('input-binding-file').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const text = await file.text();
    const lines = text.trim().split(/\r?\n/).slice(1).filter(Boolean);
    const peps = lines.map((l) => l.split(',')[0].trim()).filter(Boolean);
    if (peps.length) document.getElementById('binding-peptides').value = peps.join('\n');
    const firstAllele = lines[0] && lines[0].split(',')[1];
    if (firstAllele) document.getElementById('binding-allele').value = firstAllele.trim();
  });

  document.getElementById('btn-struct-load-res').addEventListener('click', () => loadStructureFromResults(false));
  document.getElementById('btn-struct-run').addEventListener('click', runStructurePredict);
  document.getElementById('btn-struct-export').addEventListener('click', () => {
    if (state.pdbText) downloadText('structure.pdb', state.pdbText);
  });
  document.getElementById('input-struct-file').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const data = await apiJson('/api/results/structure', { method: 'POST', body: await file.arrayBuffer() });
    renderStructureSummary(data.pdb, data.summary);
  });

  document.querySelectorAll('.tool-btn[data-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tool-btn[data-mode]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.structMode = btn.dataset.mode;
      renderMolViewer();
    });
  });
  document.getElementById('toggle-labels').addEventListener('click', (e) => {
    state.showLabels = !state.showLabels;
    e.currentTarget.classList.toggle('active', state.showLabels);
    renderMolViewer();
  });
  document.getElementById('btn-reset-cam').addEventListener('click', renderMolViewer);

  document.querySelectorAll('.subtab[data-subtab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.subtab[data-subtab]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('pane-residues').classList.toggle('active', btn.dataset.subtab === 'residues');
      document.getElementById('pane-pdb').classList.toggle('active', btn.dataset.subtab === 'pdb');
    });
  });

  document.querySelectorAll('.subtab[data-ctab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.subtab[data-ctab]').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('cpane-heatmap').classList.toggle('active', btn.dataset.ctab === 'heatmap');
      document.getElementById('cpane-table').classList.toggle('active', btn.dataset.ctab === 'table');
    });
  });

  document.getElementById('btn-contacts-example').addEventListener('click', runContactsExample);
  document.getElementById('input-contacts-file').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const data = await apiJson('/api/contacts', { method: 'POST', body: await file.arrayBuffer() });
    applyContactsData(data);
  });
  document.getElementById('contacts-sort').addEventListener('change', () => { state.contactsPage = 1; renderContactsTable(); });
  document.getElementById('contacts-filter').addEventListener('change', () => { state.contactsPage = 1; renderContactsTable(); });
  document.getElementById('c-prev-page').addEventListener('click', () => {
    if (state.contactsPage > 1) { state.contactsPage -= 1; renderContactsTable(); }
  });
  document.getElementById('c-next-page').addEventListener('click', () => {
    state.contactsPage += 1;
    renderContactsTable();
  });
  document.getElementById('btn-contacts-export').addEventListener('click', () => {
    if (!state.contactsData) return;
    const fields = state.contactsData.fields;
    const lines = [fields.join(',')].concat(
      state.contactsData.rows.map((r) => fields.map((f) => r[f]).join(','))
    );
    downloadText('contacts.csv', lines.join('\n') + '\n', 'text/csv;charset=utf-8');
  });

  document.getElementById('btn-imm-example').addEventListener('click', runImmExample);
  document.getElementById('input-imm-file').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const data = await apiJson('/api/imm', { method: 'POST', body: await file.arrayBuffer() });
    applyImmData(data);
  });
  document.getElementById('btn-imm-export').addEventListener('click', () => {
    if (!state.immData) return;
    const lines = ['pair_index,imm_score'].concat(
      state.immData.rows.map((r) => `${r.pair_index},${r.imm_score}`)
    );
    downloadText('imm.csv', lines.join('\n') + '\n', 'text/csv;charset=utf-8');
  });

  document.querySelectorAll('#locus-pills .pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#locus-pills .pill').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.alleleLocus = btn.dataset.locus;
      state.allelePage = 1;
      renderAllelesTable();
    });
  });
  document.getElementById('allele-search').addEventListener('input', () => {
    state.allelePage = 1;
    renderAllelesTable();
  });
  document.getElementById('a-prev-page').addEventListener('click', () => {
    if (state.allelePage > 1) { state.allelePage -= 1; renderAllelesTable(); }
  });
  document.getElementById('a-next-page').addEventListener('click', () => {
    state.allelePage += 1;
    renderAllelesTable();
  });

  document.getElementById('btn-check-assets').addEventListener('click', async () => {
    const res = await apiJson('/api/check', { method: 'POST' });
    const tag = document.getElementById('asset-check-tag');
    if (res.ok) {
      tag.className = 'tag tag-green';
      tag.textContent = `Verified (${res.verified_files} files)`;
    } else {
      tag.className = 'tag tag-amber';
      tag.textContent = `Present: ${res.summary.present_files}/${res.summary.total_files} files`;
    }
  });
}

async function init() {
  bindEvents();
  try {
    const health = await apiJson('/api/health');
    renderHealthAndAssets(health);
    if (health.device === 'cpu') {
      document.getElementById('binding-device').value = 'cpu';
    }
  } catch (err) {
    document.getElementById('service-badge').textContent = 'Service unreachable';
  }
  try {
    const alleleResp = await apiJson('/api/alleles');
    state.alleles = alleleResp.items || [];
    const dl = document.getElementById('allele-datalist');
    dl.innerHTML = '';
    state.alleles.forEach((item) => {
      const opt = document.createElement('option');
      opt.value = item.allele;
      dl.appendChild(opt);
    });
    renderAllelesTable();
  } catch (err) {
    /* keep empty table until assets are configured */
  }
  loadBindingFromResults(true);
  loadStructureFromResults(true);
}

window.addEventListener('DOMContentLoaded', init);
