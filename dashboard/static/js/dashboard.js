// State management
let qualityChart = null;
let latencyChart = null;
let searchDebounceTimeout = null;
let traceOffset = 0, traceRequest = 0, refreshing = false;
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pages = {
 overview: ['System overview', 'Monitor retrieval quality, operational performance and production telemetry.'],
 sandbox: ['Query lab', 'Execute a controlled query and inspect its response, citations and pipeline stages.'],
 traces: ['Trace explorer', 'Search, filter and inspect individual requests.'],
 degradation: ['Root-cause diagnostics', 'Compare observed prompt versions and investigate quality regressions.'],
 evaluations: ['Quality gates', 'Run benchmark evaluations and review historical outcomes.']
};

document.addEventListener('DOMContentLoaded', () => {
  if (typeof Chart !== "undefined") initCharts();
  else document.querySelectorAll(".chart-container").forEach(el => el.textContent = "Chart library unavailable; metrics and traces remain accessible.");
  refreshAllData();
  setInterval(() => { if (document.getElementById("auto-refresh").checked && !document.hidden) refreshAllData(); }, 15000);
  document.addEventListener("keydown", e => { if (e.key === "Escape") closeModal(); }); // Auto-refresh metrics and target status every 15s
});

function switchTab(tabId) {
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.nav-links .nav-btn').forEach(el => el.classList.remove('active'));

  const targetPane = document.getElementById(`tab-${tabId}`);
  if (targetPane) targetPane.classList.add('active');

  const btn = Array.from(document.querySelectorAll('.nav-links .nav-btn')).find(b => b.getAttribute('onclick')?.includes(tabId));
  if (btn) btn.classList.add('active');

  if (pages[tabId]) {
    const heading = document.getElementById('page-heading');
    const words = pages[tabId][0].split(' ');
    const accent = document.createElement('em');
    accent.textContent = words.pop() + '.';
    heading.replaceChildren(document.createTextNode(words.join(' ') + ' '), accent);
    document.getElementById('page-description').textContent = pages[tabId][1];
  }
  document.querySelectorAll('.nav-btn').forEach(el => el.setAttribute('aria-pressed', String(el === btn)));
  if (tabId === 'traces') loadTracesTable();
  if (tabId === 'evaluations') loadEvaluationsTable();
  if (tabId === 'degradation') runDegradationAnalysis();
}

async function refreshAllData() {
  if (refreshing) return;
  refreshing = true;
  const state = document.getElementById('refresh-state');
  state.textContent = 'Refreshing…';
  const results = await Promise.allSettled([
    loadMnemoraHealth(),
    loadKPIMetrics(),
    loadHistoricalCharts(),
    loadRecentTraces(),
  ]);
  state.textContent = results.some(r => r.status === 'rejected' || r.value === false) ? 'Some telemetry unavailable' : 'Updated ' + new Date().toLocaleTimeString();
  refreshing = false;
}

async function loadMnemoraHealth() {
  try {
    const res = await fetch('/api/mnemora/health');
    const indicator = document.getElementById('target-live-indicator');
    const statusText = document.getElementById('target-status-text');
    const envBadge = document.getElementById('mnemora-env-badge');
    const uptimeVal = document.getElementById('mnemora-uptime-val');
    const subtitle = document.getElementById('mnemora-endpoint-subtitle');

    if (!res.ok) {
      if (statusText) statusText.textContent = "MNEMORA: UNAVAILABLE";
      indicator.dataset.state = "offline";
      return false;
    }

    const data = await res.json();
    const isOnline = data.status === "operational" || data.status === "healthy";

    if (statusText) {
      statusText.textContent = isOnline ? `MNEMORA PROD: CONNECTED (${data.ping_ms ?? "—"}ms)` : `MNEMORA: ${String(data.status ?? "unknown").toUpperCase()}`;
    }
    if (indicator) {
      indicator.dataset.state = isOnline ? "online" : "offline";
    }
    if (envBadge) {
      envBadge.textContent = data.environment || "Production";
      envBadge.className = isOnline ? "badge badge-success" : "badge badge-error";
    }
    if (uptimeVal) {
      uptimeVal.textContent = data.uptime ?? "—";
    }
    if (subtitle && data.target_url) {
      subtitle.textContent = `Backend API: ${data.target_url} | Vercel Frontend: https://mnemora-rag.vercel.app`;
    }

    // Populate topology cards if returned
    if (data.stats) {
      const topoStats = document.getElementById('topo-stats');
      const topoTokens = document.getElementById('topo-tokens');
      if (topoStats) {
        topoStats.textContent = `${data.stats.documents_indexed ?? "—"} docs / ${data.stats.chunks_stored ?? "—"} chunks`;
      }
      if (topoTokens) {
        topoTokens.textContent = `${(data.stats.tokens_total ?? "—").toLocaleString()} total tokens`;
      }
    }

    if (data.configuration) {
      const qdrantEl = document.getElementById('topo-qdrant');
      const rerankEl = document.getElementById('topo-reranker');
      const llmEl = document.getElementById('topo-llm');
      if (qdrantEl && data.configuration.vector_db) qdrantEl.textContent = data.configuration.vector_db;
      if (rerankEl && data.configuration.cross_encoder_model) rerankEl.textContent = data.configuration.cross_encoder_model.split('/').pop();
      if (llmEl && data.configuration.llm_model) llmEl.textContent = `${data.configuration.llm_provider || 'Groq'} (${data.configuration.llm_model})`;
    }
  } catch (err) {
    document.getElementById("target-status-text").textContent = "MNEMORA: UNAVAILABLE";
    document.getElementById("target-live-indicator").dataset.state = "offline";
    return false;
  }
}

async function loadKPIMetrics() {
  try {
    const res = await fetch('/api/metrics');
    if (!res.ok) return false;
    const data = await res.json();

    document.getElementById('kpi-requests').textContent = (data.total_requests || 0).toLocaleString();
    document.getElementById('kpi-p50').textContent = `${data.p50_latency_ms || 0} ms`;
    document.getElementById('kpi-p95').textContent = `${data.p95_latency_ms || 0} ms`;
    document.getElementById('kpi-faithfulness').textContent = `${((data.avg_faithfulness || 0) * 100).toFixed(1)}%`;
    document.getElementById('kpi-citations').textContent = `${((data.avg_citation_coverage || 0) * 100).toFixed(1)}%`;
    document.getElementById('kpi-failure-rate').textContent = `${((data.failure_rate || 0) * 100).toFixed(1)}%`;
    document.getElementById('kpi-cost').textContent = `$${(data.cost_per_1k_requests || 0).toFixed(4)}`;
    document.getElementById('kpi-total-cost').textContent = `Total: $${(data.total_cost_usd || 0).toFixed(4)}`;
  } catch (err) {
    console.error("Error loading KPI metrics:", err); return false;
  }
}

function initCharts() {
  const qualityCtx = document.getElementById('chart-quality')?.getContext('2d');
  if (qualityCtx) {
    qualityChart = new Chart(qualityCtx, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Faithfulness (%)',
            data: [],
            borderColor: '#34d399',
            backgroundColor: 'rgba(16, 185, 129, 0.1)',
            tension: 0.3,
            fill: true,
          },
          {
            label: 'Citation Coverage (%)',
            data: [],
            borderColor: '#a7f3d0',
            borderDash: [5, 4],
            backgroundColor: 'rgba(167,243,208, 0.1)',
            tension: 0.3,
            fill: true,
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#9aaba8' } } },
        scales: {
          x: { ticks: { color: '#9aaba8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
          y: { min: 0, max: 100, ticks: { color: '#9aaba8' }, grid: { color: 'rgba(255,255,255,0.05)' } }
        }
      }
    });
  }

  const latencyCtx = document.getElementById('chart-latency')?.getContext('2d');
  if (latencyCtx) {
    latencyChart = new Chart(latencyCtx, {
      type: 'line',
      data: {
        labels: [],
        datasets: [
          {
            label: 'Avg Latency (ms)',
            data: [],
            borderColor: '#a7f3d0',
            tension: 0.3,
            yAxisID: 'y'
          },
          {
            label: 'Cost / Req ($)',
            data: [],
            borderColor: '#9aaba8',
            borderDash: [5, 4],
            tension: 0.3,
            yAxisID: 'y1'
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#9aaba8' } } },
        scales: {
          x: { ticks: { color: '#9aaba8' }, grid: { color: 'rgba(255,255,255,0.05)' } },
          y: {
            type: 'linear',
            position: 'left',
            ticks: { color: '#9aaba8' },
            grid: { color: 'rgba(255,255,255,0.05)' }
          },
          y1: {
            type: 'linear',
            position: 'right',
            ticks: { color: '#9aaba8' },
            grid: { drawOnChartArea: false }
          }
        }
      }
    });
  }
}

async function loadHistoricalCharts() {
  try {
    const res = await fetch('/api/metrics/historical?limit=25');
    if (!res.ok) return false;
    const history = await res.json();
    if (!Array.isArray(history)) return false;

    const labels = history.map(h => {
      const d = new Date(h.timestamp);
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    });

    if (qualityChart) {
      qualityChart.data.labels = labels;
      qualityChart.data.datasets[0].data = history.map(h => (h.faithfulness * 100).toFixed(1));
      qualityChart.data.datasets[1].data = history.map(h => (h.citation_coverage * 100).toFixed(1));
      qualityChart.update();
    }

    if (latencyChart) {
      latencyChart.data.labels = labels;
      latencyChart.data.datasets[0].data = history.map(h => h.avg_latency_ms.toFixed(1));
      latencyChart.data.datasets[1].data = history.map(h => h.avg_cost_usd.toFixed(6));
      latencyChart.update();
    }
  } catch (err) {
    console.error("Error loading historical charts:", err); return false;
  }
}

async function loadRecentTraces() {
  try {
    const res = await fetch('/api/traces?limit=10');
    if (!res.ok) return false;
    const data = await res.json();
    const tbody = document.getElementById('recent-traces-tbody');
    if (!tbody) return;

    if (!data.traces || data.traces.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">No traces recorded yet. Execute queries in the Sandbox or via Mnemora frontend.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.traces.map(t => {
      const statusBadge = t.status === 'SUCCESS' && (!t.failure_category || t.failure_category === "NONE") 
        ? `<span class="badge badge-success">SUCCESS</span>` 
        : `<span class="badge badge-error">ERROR</span>`;
      
      const faithBadge = t.faithfulness_score >= 0.8
        ? `<span class="badge badge-success">${(t.faithfulness_score * 100).toFixed(0)}%</span>`
        : `<span class="badge badge-error">${(t.faithfulness_score * 100).toFixed(0)}%</span>`;

      const citBadge = t.citation_coverage >= 0.7
        ? `<span class="badge badge-purple">${(t.citation_coverage * 100).toFixed(0)}%</span>`
        : `<span class="badge badge-error">${(t.citation_coverage * 100).toFixed(0)}%</span>`;

      const shortId = t.trace_id.substring(0, 8);
      const queryPreview = t.user_query.length > 38 ? t.user_query.substring(0, 38) + '...' : t.user_query;

      return `
        <tr>
          <td><code>${escapeHTML(shortId)}</code></td>
          <td title="${escapeHTML(t.user_query)}">${escapeHTML(queryPreview)}</td>
          <td><span class="badge badge-cyan">${escapeHTML(t.model || t.prompt_version)}</span></td>
          <td><strong>${t.duration_ms} ms</strong></td>
          <td>${faithBadge}</td>
          <td>${citBadge}</td>
          <td>$${t.cost_usd.toFixed(5)}</td>
          <td>${statusBadge}</td>
          <td><button class="btn btn-secondary" style="padding: 0.25rem 0.5rem; font-size: 0.75rem;" onclick="viewTraceDetail('${escapeHTML(encodeURIComponent(t.trace_id).replace(/'/g, '%27'))}')">Waterfall</button></td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    console.error("Error loading recent traces:", err); return false;
  }
}

function handleTargetChange() {
  const target = document.getElementById('sb-target')?.value;
  const promptSelect = document.getElementById('sb-prompt-version');
  const modelSelect = document.getElementById('sb-model');

  if (target === 'mnemora') {
    if (promptSelect) promptSelect.value = 'mnemora_prod_v1';
    if (modelSelect) modelSelect.value = 'groq-llama-3.3-70b';
  } else {
    if (promptSelect) promptSelect.value = 'answer_v2';
    if (modelSelect) modelSelect.value = 'gpt-4o-mini';
  }
}

async function handleSandboxSubmit(event) {
  event.preventDefault();
  const query = document.getElementById('sb-query').value.trim();
  const target = document.getElementById('sb-target').value;
  const prompt_version = document.getElementById('sb-prompt-version').value;
  const model = document.getElementById('sb-model').value;
  const btn = document.getElementById('sb-submit-btn');

  if (!query) return;

  btn.disabled = true;
  btn.innerHTML = `<span>⏳ Running Hybrid Pipeline & Evaluating...</span>`;

  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        query: query,
        target: target,
        prompt_version: prompt_version,
        model: model,
        temperature: 0.1
      })
    });

    const data = await res.json();
    if (!res.ok) {
      alert(`Pipeline execution error: ${data.detail || 'Unknown error'}`);
      return;
    }

    renderSandboxResult(data);
    await refreshAllData();
  } catch (err) {
    alert(`Failed to execute query: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<span>🚀 Execute & Trace Query</span>`;
  }
}

function renderSandboxResult(result) {
  const container = document.getElementById('sandbox-result-container');
  container.style.display = 'block';

  document.getElementById('sb-answer-text').textContent = result.answer || "No text generated.";

  // Render citations pills
  const citContainer = document.getElementById('sb-citations-container');
  if (citContainer) {
    if (result.citations && result.citations.length > 0) {
      citContainer.innerHTML = result.citations.map(c => `
        <span class="badge badge-purple" style="font-size: 0.8rem; padding: 4px 8px;">📑 ${escapeHTML(c)}</span>
      `).join('');
    } else {
      citContainer.innerHTML = `<span style="color: var(--accent-rose); font-size: 0.8rem;">⚠️ No citations returned in response</span>`;
    }
  }

  const badgeEl = document.getElementById('sb-status-badge');
  if (result.status === 'SUCCESS' && result.faithfulness_score >= 0.8) {
    badgeEl.innerHTML = `<span class="badge badge-success">✓ FAITHFUL & GROUNDED</span>`;
  } else if (result.status === 'SUCCESS' && result.is_grounded) {
    badgeEl.innerHTML = `<span class="badge badge-cyan">✓ SAFE REFUSAL / GROUNDED</span>`;
  } else {
    badgeEl.innerHTML = `<span class="badge badge-error">⚠️ UNFAITHFUL / DEGRADED (${escapeHTML(result.failure_category)})</span>`;
  }

  document.getElementById('sb-duration').textContent = `${result.latency_ms} ms`;
  document.getElementById('sb-faith').textContent = `${(result.faithfulness_score * 100).toFixed(0)}%`;
  document.getElementById('sb-citations').textContent = `${(result.citation_coverage * 100).toFixed(0)}%`;
  document.getElementById('sb-tokens').textContent = result.tokens?.total_tokens || 0;
  document.getElementById('sb-cost').textContent = `$${(result.cost_usd || 0).toFixed(5)}`;

  // Automatically load waterfall trace view
  if (result.trace_id) {
    loadSandboxWaterfall(result.trace_id);
  }
}

async function loadSandboxWaterfall(traceId) {
  try {
    const res = await fetch(`/api/traces/${encodeURIComponent(decodeURIComponent(traceId))}`);
    if (!res.ok) return false;
    const trace = await res.json();
    const targetEl = document.getElementById('sb-waterfall-view');
    targetEl.innerHTML = generateWaterfallHTML(trace);
  } catch (err) {
    console.error("Error loading sandbox waterfall:", err);
  }
}

function generateWaterfallHTML(trace) {
  const totalMs = trace.duration_ms || 1.0;

  const spansHTML = (trace.spans || []).map((s, idx) => {
    const widthPct = Math.max(0, Math.min(100, ((s.duration_ms || 0) / totalMs) * 100));
    const statusColor = s.status === 'SUCCESS' ? 'var(--accent-cyan)' : 'var(--accent-rose)';

    let extraDetails = "";
    if (s.outputs) {
      extraDetails = `<pre style="margin-top: 0.5rem; background: rgba(0,0,0,0.3); padding: 0.5rem; border-radius: 4px; font-size: 0.75rem; color: #d6dedc; overflow-x: auto;">${escapeHTML(JSON.stringify(s.outputs, null, 2))}</pre>`;
    }

    return `
      <div style="margin-bottom: 1rem; background: rgba(0,0,0,0.2); padding: 0.75rem; border-radius: 6px; border: 1px solid var(--border-color);">
        <div style="display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 0.35rem;">
          <div>
            <strong style="color: #f1f5f4;">${idx + 1}. ${escapeHTML(s.name)}</strong>
            <span class="badge badge-cyan" style="font-size: 0.7rem; margin-left: 6px;">${escapeHTML(s.span_type)}</span>
          </div>
          <div>
            <span style="color: #9aaba8; font-size: 0.8rem;">${s.duration_ms} ms</span>
            <span class="badge ${s.status === 'SUCCESS' ? 'badge-success' : 'badge-error'}" style="margin-left: 6px;">${escapeHTML(s.status)}</span>
          </div>
        </div>
        <div style="background: rgba(255,255,255,0.05); height: 6px; border-radius: 3px; overflow: hidden; margin-bottom: 0.5rem;">
          <div style="background: ${statusColor}; width: ${widthPct}%; height: 100%;"></div>
        </div>
        ${extraDetails}
      </div>
    `;
  }).join('');

  return `
    <div style="margin-top: 1rem;">
      <div style="display: flex; justify-content: space-between; margin-bottom: 1rem; color: var(--text-muted); font-size: 0.8rem;">
        <span>Total Execution: <strong>${trace.duration_ms} ms</strong></span>
        <span>Prompt Version: <strong>${escapeHTML(trace.prompt_version)}</strong></span>
        <span>Model: <strong>${escapeHTML(trace.model)}</strong></span>
      </div>
      ${spansHTML}
    </div>
  `;
}

function debounceLoadTraces() {
  clearTimeout(searchDebounceTimeout);
  searchDebounceTimeout = setTimeout(resetTracePage, 300);
}

function resetTracePage() { traceOffset = 0; loadTracesTable(); }
function changeTracePage(delta) { traceOffset = Math.max(0, traceOffset + delta * 50); loadTracesTable(); }
async function loadTracesTable() {
  const request = ++traceRequest;
  try {
    const search = document.getElementById('trace-search')?.value || '';
    const version = document.getElementById('trace-filter-version')?.value || '';
    const status = document.getElementById('trace-filter-status')?.value || '';
    const failure = document.getElementById('trace-filter-failure')?.value || '';

    const params = new URLSearchParams({ limit: 50, offset: traceOffset });
    if (search) params.append('search', search);
    if (version) params.append('prompt_version', version);
    if (status) params.append('status', status);
    if (failure) params.append('failure_category', failure);

    const res = await fetch(`/api/traces?${params.toString()}`);
    if (!res.ok) return false;
    const data = await res.json();
    if (request !== traceRequest) return;
    const total = data.total ?? 0;
    document.getElementById('trace-count').textContent = total ? `${traceOffset + 1}–${Math.min(traceOffset + 50, total)} of ${total} traces` : 'No matching traces';
    document.getElementById('trace-prev').disabled = traceOffset === 0;
    document.getElementById('trace-next').disabled = traceOffset + 50 >= total;
    const tbody = document.getElementById('all-traces-tbody');
    if (!tbody) return;

    if (!data.traces || data.traces.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">No traces match the search filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = data.traces.map(t => {
      const d = new Date(t.timestamp);
      const timeStr = d.toLocaleString();
      const shortId = t.trace_id.substring(0, 8);
      const queryPreview = t.user_query.length > 40 ? t.user_query.substring(0, 40) + '...' : t.user_query;

      const faithBadge = t.faithfulness_score >= 0.8
        ? `<span class="badge badge-success">${(t.faithfulness_score * 100).toFixed(0)}%</span>`
        : `<span class="badge badge-error">${(t.faithfulness_score * 100).toFixed(0)}%</span>`;

      const citBadge = t.citation_coverage >= 0.7
        ? `<span class="badge badge-purple">${(t.citation_coverage * 100).toFixed(0)}%</span>`
        : `<span class="badge badge-error">${(t.citation_coverage * 100).toFixed(0)}%</span>`;

      const failCategory = t.failure_category && t.failure_category !== 'NONE'
        ? `<span class="badge badge-error">${escapeHTML(t.failure_category)}</span>`
        : `<span class="badge badge-success">CLEAN</span>`;

      return `
        <tr>
          <td><span style="color: var(--text-muted); font-size: 0.8rem;">${timeStr}</span></td>
          <td><code>${escapeHTML(shortId)}</code></td>
          <td title="${escapeHTML(t.user_query)}">${escapeHTML(queryPreview)}</td>
          <td><span class="badge badge-cyan">${escapeHTML(t.prompt_version)}</span></td>
          <td><strong>${t.duration_ms} ms</strong></td>
          <td>${faithBadge}</td>
          <td>${citBadge}</td>
          <td>${failCategory}</td>
          <td><button class="btn btn-secondary" style="padding: 0.25rem 0.5rem; font-size: 0.75rem;" onclick="viewTraceDetail('${escapeHTML(encodeURIComponent(t.trace_id).replace(/'/g, '%27'))}')">Inspect</button></td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    console.error("Error loading traces table:", err);
  }
}

async function viewTraceDetail(traceId) {
  try {
    const res = await fetch(`/api/traces/${encodeURIComponent(decodeURIComponent(traceId))}`);
    if (!res.ok) return false;
    const trace = await res.json();

    document.getElementById('modal-trace-id').textContent = `Trace Waterfall: ${trace.trace_id}`;
    document.getElementById('modal-trace-query').textContent = `Query: "${trace.user_query}"`;

    const body = document.getElementById('modal-trace-body');
    body.innerHTML = `
      <div style="margin-bottom: 1rem; background: rgba(0,0,0,0.3); padding: 1rem; border-radius: 8px;">
        <div style="font-size: 0.85rem; color: var(--text-muted); margin-bottom: 0.25rem;">Answer</div>
        <div style="color: #f1f5f4; font-size: 0.95rem; line-height: 1.6;">${escapeHTML(trace.generated_answer || 'No answer text.')}</div>
      </div>
      ${generateWaterfallHTML(trace)}
    `;

    document.getElementById('trace-modal').style.display = 'flex';
    document.querySelector('.modal-close').focus();
  } catch (err) {
    console.error("Error viewing trace detail:", err);
  }
}

function closeModal() {
  document.getElementById('trace-modal').style.display = 'none';
}

function closeModalOnBackdrop(e) {
  if (e.target.id === 'trace-modal') closeModal();
}

async function runDegradationAnalysis() {
  const baseline = document.getElementById('deg-baseline')?.value || 'mnemora_prod_v1';
  const candidate = document.getElementById('deg-candidate')?.value || 'answer_v3';

  try {
    const res = await fetch(`/api/degradation-analysis?baseline_version=${baseline}&candidate_version=${candidate}`);
    if (!res.ok) return false;
    const data = await res.json();

    document.getElementById('degradation-results-view').style.display = 'block';

    const alertEl = document.getElementById('deg-alert-container');
    if (data.is_regressed) {
      alertEl.innerHTML = `
        <div class="alert alert-error" style="margin-bottom: 1rem;">
          <strong>⚠️ SEVERE QUALITY DEGRADATION DETECTED:</strong> Candidate version <code>${candidate}</code> significantly degraded faithfulness or latency compared to <code>${baseline}</code>.
        </div>
      `;
    } else {
      alertEl.innerHTML = `
        <div class="alert alert-success" style="margin-bottom: 1rem;">
          <strong>✓ NO REGRESSION DETECTED:</strong> Candidate version meets quality expectations relative to baseline.
        </div>
      `;
    }

    const diffs = data.comparison || {};
    document.getElementById('deg-faith-diff').textContent = `${(diffs.faithfulness_diff * 100).toFixed(1)}%`;
    document.getElementById('deg-faith-desc').textContent = `${(data.candidate_metrics.avg_faithfulness * 100).toFixed(0)}% vs ${(data.baseline_metrics.avg_faithfulness * 100).toFixed(0)}% baseline`;

    document.getElementById('deg-cit-diff').textContent = `${(diffs.citation_coverage_diff * 100).toFixed(1)}%`;
    document.getElementById('deg-cit-desc').textContent = `${(data.candidate_metrics.avg_citation_coverage * 100).toFixed(0)}% vs ${(data.baseline_metrics.avg_citation_coverage * 100).toFixed(0)}% baseline`;

    document.getElementById('deg-p95-diff').textContent = `${diffs.p95_latency_diff_ms.toFixed(0)} ms`;
    document.getElementById('deg-p95-desc').textContent = `${data.candidate_metrics.p95_latency_ms.toFixed(0)}ms vs ${data.baseline_metrics.p95_latency_ms.toFixed(0)}ms`;

    document.getElementById('deg-fail-diff').textContent = `${(diffs.failure_rate_diff * 100).toFixed(1)}%`;
    document.getElementById('deg-fail-desc').textContent = `${(data.candidate_metrics.failure_rate * 100).toFixed(0)}% failure rate`;

    const findingsList = document.getElementById('deg-findings-list');
    findingsList.innerHTML = (data.findings || []).map(f => `
      <div style="background: rgba(239,68,68,0.1); border-left: 3px solid var(--accent-rose); padding: 0.75rem; border-radius: 4px; margin-bottom: 0.5rem; color: #fca5a5; font-size: 0.85rem;">
        ${escapeHTML(f)}
      </div>
    `).join('') || `<div style="color: var(--accent-green);">No regression findings.</div>`;
  } catch (err) {
    console.error("Error running degradation analysis:", err);
  }
}

async function triggerEvaluationRun() {
  const target = document.getElementById('eval-target-select')?.value || 'simulator';
  const prompt_version = target === 'mnemora' ? 'mnemora_prod_v1' : 'answer_v2';
  const model = target === 'mnemora' ? 'groq-llama-3.3-70b' : 'gpt-4o-mini';

  const confirmMsg = `Run automated CI regression gate evaluation against ${target.toUpperCase()} using dataset (10 golden benchmark queries)?`;
  if (!confirm(confirmMsg)) return;

  try {
    const res = await fetch('/api/evaluate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        target: target,
        prompt_version: prompt_version,
        model: model
      })
    });

    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Evaluation failed");
    if (data.is_passed) {
      alert(`✓ CI GATING PASSED! Faithfulness: ${(data.faithfulness_avg * 100).toFixed(1)}%, Citation Coverage: ${(data.citation_coverage_avg * 100).toFixed(1)}%`);
    } else {
      alert(`❌ CI GATING BLOCKED! Quality degradation detected:\n${data.failure_reasons.join('\n')}`);
    }

    loadEvaluationsTable();
  } catch (err) {
    alert(`Failed to run evaluation: ${err.message}`);
  }
}

async function loadEvaluationsTable() {
  try {
    const res = await fetch('/api/evaluations');
    if (!res.ok) return false;
    const runs = await res.json();
    const tbody = document.getElementById('eval-runs-tbody');
    if (!tbody) return;

    if (!runs || runs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="9" style="text-align: center; color: var(--text-muted);">No evaluation runs logged yet. Click "+ Run Evaluation Gate" above.</td></tr>`;
      return;
    }

    tbody.innerHTML = runs.map(r => {
      const d = new Date(r.timestamp);
      const timeStr = d.toLocaleString();
      const shortId = r.run_id.substring(0, 8);
      const gateBadge = r.is_passed
        ? `<span class="badge badge-success">✓ PASS (MERGE OK)</span>`
        : `<span class="badge badge-error">❌ BLOCKED</span>`;

      return `
        <tr>
          <td><code>${escapeHTML(shortId)}</code></td>
          <td><span style="color: var(--text-muted); font-size: 0.8rem;">${timeStr}</span></td>
          <td><span class="badge badge-cyan">${escapeHTML(r.prompt_version)}</span></td>
          <td><strong>${r.passed_samples} / ${r.total_samples}</strong></td>
          <td><strong>${(r.faithfulness_avg * 100).toFixed(1)}%</strong></td>
          <td><strong>${(r.citation_coverage_avg * 100).toFixed(1)}%</strong></td>
          <td>${r.p95_latency_ms} ms</td>
          <td>${(r.failure_rate * 100).toFixed(1)}%</td>
          <td>${gateBadge}</td>
        </tr>
      `;
    }).join('');
  } catch (err) {
    console.error("Error loading evaluations table:", err);
  }
}
