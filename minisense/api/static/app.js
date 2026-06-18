// app.js - Client-side interactive dashboard script

document.addEventListener('DOMContentLoaded', () => {
  // Initialize Lucide Icons
  lucide.createIcons();
  
  // App state
  let csatChart = null;
  let themesChart = null;
  let evalReport = null;
  
  // DOM Elements
  const tabLinks = document.querySelectorAll('.tab-link');
  const tabPanels = document.querySelectorAll('.tab-panel');
  const questionInput = document.getElementById('questionInput');
  const submitBtn = document.getElementById('submitBtn');
  const presetBtns = document.querySelectorAll('.preset-btn');
  
  const narrativeOutput = document.getElementById('narrativeOutput');
  const insightsContainer = document.getElementById('insightsContainer');
  const insightsList = document.getElementById('insightsList');
  
  const kpiCsat = document.getElementById('kpi-csat');
  const kpiRating = document.getElementById('kpi-rating');
  const kpiTotal = document.getElementById('kpi-total');
  
  const comparisonCard = document.getElementById('comparisonCard');
  const comparisonList = document.getElementById('comparisonList');
  const sourcesList = document.getElementById('sourcesList');
  
  const codeTabBtns = document.querySelectorAll('.code-tab-btn');
  const codeViewer = document.getElementById('codeViewer');
  
  const evalDetails = document.getElementById('evalDetails');
  const evalCards = document.querySelectorAll('.eval-q-card');
  
  // -------------------------------------------------------------------------
  // Tab Navigation
  // -------------------------------------------------------------------------
  tabLinks.forEach(link => {
    link.addEventListener('click', () => {
      const targetTab = link.dataset.tab;
      
      tabLinks.forEach(l => l.classList.remove('active'));
      tabPanels.forEach(p => p.classList.remove('active'));
      
      link.classList.add('active');
      document.getElementById(`tab-${targetTab}`).classList.add('active');
      
      // Load tab specific data
      if (targetTab === 'finetuning') {
        loadCodeFile('curate_dataset.py');
      } else if (targetTab === 'evaluation' && !evalReport) {
        loadEvaluationData();
      }
    });
  });

  // -------------------------------------------------------------------------
  // Presets & Form Submissions
  // -------------------------------------------------------------------------
  presetBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      questionInput.value = btn.dataset.question;
      submitQuery();
    });
  });
  
  submitBtn.addEventListener('click', submitQuery);
  
  // -------------------------------------------------------------------------
  // Fetch Fine-Tuning Scripts
  // -------------------------------------------------------------------------
  codeTabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      codeTabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      loadCodeFile(btn.dataset.file);
    });
  });
  
  async function loadCodeFile(filename) {
    codeViewer.textContent = 'Loading script...';
    try {
      // Fetch scripts directly from mounted /training route
      const response = await fetch(`/training/${filename}`);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const text = await response.text();
      codeViewer.textContent = text;
    } catch (e) {
      codeViewer.textContent = `Error loading code script: ${e.message}\nEnsure server is running and /training directory is mounted correctly.`;
    }
  }

  // -------------------------------------------------------------------------
  // Fine-Tuning Interactive Model Tester
  // -------------------------------------------------------------------------
  const btnTestClassifier = document.getElementById('btnTestClassifier');
  if (btnTestClassifier) {
    btnTestClassifier.addEventListener('click', async () => {
      const inputEl = document.getElementById('testFeedbackInput');
      const boxEl = document.getElementById('testResultBox');
      const valEl = document.getElementById('testResultVal');
      const confEl = document.getElementById('testResultConf');
      const srcEl = document.getElementById('testResultSource');
      
      const feedback = inputEl.value.trim();
      if (!feedback) return;
      
      btnTestClassifier.disabled = true;
      btnTestClassifier.innerHTML = '<div class="spinner" style="width:14px;height:14px"></div> Classifying...';
      boxEl.style.display = 'none';
      
      try {
        const response = await fetch('/api/classify', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({text: feedback})
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        
        valEl.textContent = data.category;
        confEl.textContent = `${Math.round(data.confidence * 100)}%`;
        
        if (data.fallback) {
          srcEl.textContent = 'Mock Fallback (Offline)';
          srcEl.style.background = 'rgba(239, 68, 68, 0.15)';
          srcEl.style.color = '#ef4444';
        } else {
          srcEl.textContent = 'Fine-tuned Adapter (Active)';
          srcEl.style.background = 'rgba(20, 184, 166, 0.15)';
          srcEl.style.color = '#14b8a6';
        }
        boxEl.style.display = 'block';
      } catch (e) {
        console.error(e);
        alert(`Error calling classifier: ${e.message}`);
      } finally {
        btnTestClassifier.disabled = false;
        btnTestClassifier.innerHTML = '<i data-lucide="play" style="width: 14px; height: 14px;"></i> Classify';
        lucide.createIcons();
      }
    });
  }

  // -------------------------------------------------------------------------
  // RAG Evaluation Checkpoint Viewer
  // -------------------------------------------------------------------------
  async function loadEvaluationData() {
    evalDetails.innerHTML = '<div class="narrative-placeholder"><div class="spinner"></div><p style="margin-top:12px">Loading RAG evaluation report...</p></div>';
    try {
      const response = await fetch('/api/evaluation');
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      evalReport = await response.json();
      renderEvaluationDetails(1); // Default to Q1
    } catch (e) {
      evalDetails.innerHTML = `<p class="narrative-placeholder">Failed to load evaluation details: ${e.message}</p>`;
    }
  }
  
  evalCards.forEach(card => {
    card.addEventListener('click', () => {
      evalCards.forEach(c => c.classList.remove('active'));
      card.classList.add('active');
      if (evalReport) {
        renderEvaluationDetails(parseInt(card.dataset.qid));
      }
    });
  });
  
  function renderEvaluationDetails(qid) {
    if (!evalReport || !evalReport.evaluations) return;
    
    const evaluation = evalReport.evaluations.find(e => e.question_id === qid);
    if (!evaluation) {
      evalDetails.innerHTML = '<p class="narrative-placeholder">Evaluation data not found.</p>';
      return;
    }
    
    // Build topics HTML
    const topicsHtml = evaluation.expected_topics.map(topic => {
      const isFound = evaluation.topics_found.includes(topic);
      const pillClass = isFound ? 'found' : 'missed';
      const icon = isFound ? 'check-circle' : 'x-circle';
      return `<span class="topic-pill ${pillClass}"><i data-lucide="${icon}" style="width:12px;height:12px"></i> ${topic}</span>`;
    }).join('');
    
    // Build retrieved chunks HTML
    const chunksHtml = evaluation.retrieved_chunks.map((chunk, idx) => `
      <div class="source-item">
        <span class="source-badge">Chunk ${chunk.chunk_id} (Relevance Score: ${chunk.score})</span>
        <p style="color:var(--text-main)">"${chunk.text}"</p>
      </div>
    `).join('');
    
    evalDetails.innerHTML = `
      <div class="eval-summary-header">
        <div>
          <h2 style="font-family:'Space Grotesk',sans-serif;color:var(--text-bright);font-size:1.2rem">${evaluation.question}</h2>
          <p style="font-size:0.75rem;color:var(--text-muted);margin-top:4px">Category: ${evaluation.category} | Retrieval Time: ${evaluation.retrieval_time_sec}s</p>
        </div>
        <div class="eval-score-badge">${evaluation.topic_coverage}% Coverage</div>
      </div>
      
      <div class="eval-section">
        <span class="eval-section-title">Topic Coverage Verification</span>
        <div class="topics-grid">${topicsHtml}</div>
      </div>
      
      <div class="eval-section">
        <span class="eval-section-title">Evaluator Commentary</span>
        <p style="font-size:0.9rem;line-height:1.5;color:var(--text-main);background:rgba(255,255,255,0.01);padding:12px;border:1px solid var(--border-color);border-radius:6px;border-left:3px solid var(--primary)">
          ${evaluation.commentary}
        </p>
      </div>
      
      <div class="eval-section">
        <span class="eval-section-title">Retrieved Knowledge Chunks (Top-K)</span>
        <div class="sources-list">${chunksHtml}</div>
      </div>
    `;
    
    lucide.createIcons();
  }

  // -------------------------------------------------------------------------
  // Query processing & pipeline animation
  // -------------------------------------------------------------------------
  async function submitQuery() {
    const question = questionInput.value.trim();
    if (!question) return;
    
    // Reset state & UI
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<div class="spinner" style="width:16px;height:16px"></div> Analyzing...';
    
    resetAgentNodes();
    
    // Update narrative output to "thinking" state
    narrativeOutput.innerHTML = '<div class="narrative-placeholder"><div class="spinner"></div><p style="margin-top:12px">Orchestrator Agent planning tasks...</p></div>';
    insightsContainer.style.display = 'none';
    comparisonCard.style.display = 'none';
    
    try {
      // Step 1: Orchestrator Active
      updateAgentNode('orchestrator', 'running', 'Decomposing query...');
      
      // Perform HTTP request
      const startTime = Date.now();
      const response = await fetch('/query/detailed', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question})
      });
      
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      const latency = ((Date.now() - startTime) / 1000).toFixed(2);
      
      // Step 2: Simulate step-by-step pipeline execution for premium visual feel
      // Orchestrator complete
      await sleep(600);
      updateAgentNode('orchestrator', 'complete', 'Execution plan ready');
      
      // DataAgent execution
      updateAgentNode('data', 'running', 'Loading survey records & computing KPIs...');
      await sleep(800);
      if (data.agent_results && data.agent_results.DataAgent) {
        updateAgentNode('data', 'complete', 'Exact metrics computed via tools');
      } else {
        updateAgentNode('data', 'failed', 'Skipped (no tasks)');
      }
      
      // RAGAgent execution
      updateAgentNode('rag', 'running', 'Searching ChromaDB Vector Store...');
      await sleep(700);
      if (data.agent_results && data.agent_results.RAGAgent) {
        const count = data.agent_results.RAGAgent.num_chunks_retrieved;
        updateAgentNode('rag', 'complete', `Retrieved top-${count} relevant FAQ chunks`);
      } else {
        updateAgentNode('rag', 'failed', 'Skipped');
      }
      
      // ComparisonAgent execution
      const hasComparison = data.agent_results && data.agent_results.ComparisonAgent;
      if (hasComparison) {
        updateAgentNode('comparison', 'running', 'Comparing May vs June data periods...');
        await sleep(700);
        updateAgentNode('comparison', 'complete', 'Significant shifts calculated');
      } else {
        updateAgentNode('comparison', 'pending', 'Idle (Not required)');
      }
      
      // SummaryAgent execution
      updateAgentNode('summary', 'running', 'Synthesizing narrative executive insights...');
      await sleep(600);
      updateAgentNode('summary', 'complete', 'Insights synthesized successfully');
      
      // Display Results
      displayResults(data);
      
    } catch (e) {
      console.error(e);
      updateAgentNode('orchestrator', 'failed', 'Error executing pipeline');
      narrativeOutput.innerHTML = `<div class="narrative-content" style="color:var(--danger)"><strong>Error processing query:</strong> ${e.message}</div>`;
    } finally {
      submitBtn.disabled = false;
      submitBtn.innerHTML = '<i data-lucide="sparkles"></i> Analyze Survey Data';
      lucide.createIcons();
    }
  }
  
  // Visual Node Helpers
  function resetAgentNodes() {
    const nodes = ['orchestrator', 'data', 'rag', 'comparison', 'summary'];
    nodes.forEach(n => {
      const el = document.getElementById(`node-${n}`);
      const txt = document.getElementById(`status-${n}`);
      el.className = 'agent-node pending';
      txt.textContent = n === 'comparison' ? 'Idle (Conditional)' : 'Idle';
    });
  }
  
  function updateAgentNode(nodeId, state, statusText) {
    const el = document.getElementById(`node-${nodeId}`);
    const txt = document.getElementById(`status-${nodeId}`);
    if (el && txt) {
      el.className = `agent-node ${state}`;
      txt.textContent = statusText;
    }
  }
  
  function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
  }
  
  // -------------------------------------------------------------------------
  // Display Results Content
  // -------------------------------------------------------------------------
  function displayResults(data) {
    // 1. Executive Narrative with typewriter-like immediate insertion
    narrativeOutput.innerHTML = '';
    const p = document.createElement('p');
    p.textContent = data.answer;
    narrativeOutput.appendChild(p);
    
    // 2. Insights Bullet Points
    const summaryRes = data.agent_results?.SummaryAgent;
    if (summaryRes && summaryRes.key_insights && summaryRes.key_insights.length > 0) {
      insightsContainer.style.display = 'block';
      insightsList.innerHTML = summaryRes.key_insights.map(ins => `
        <div class="insight-item">
          <i data-lucide="trending-up" class="insight-icon" style="width:16px;height:16px"></i>
          <p style="font-size:0.88rem;color:var(--text-main)">${ins}</p>
        </div>
      `).join('');
    } else {
      insightsContainer.style.display = 'none';
    }
    
    // 3. KPI values
    const metrics = data.supporting_data?.metrics;
    if (metrics) {
      kpiCsat.textContent = metrics.average_csat ? metrics.average_csat.toFixed(2) : 'N/A';
      kpiRating.textContent = metrics.average_rating ? metrics.average_rating.toFixed(2) : 'N/A';
      kpiTotal.textContent = metrics.total_responses ? metrics.total_responses.toLocaleString() : 'N/A';
    } else {
      kpiCsat.textContent = 'N/A';
      kpiRating.textContent = 'N/A';
      kpiTotal.textContent = 'N/A';
    }
    
    // 4. Period Comparison
    const comparison = data.supporting_data?.comparison;
    if (comparison && comparison.significant_shifts && comparison.significant_shifts.length > 0) {
      comparisonCard.style.display = 'flex';
      comparisonList.innerHTML = comparison.significant_shifts.map(shift => {
        let isUp = shift.includes('improved') || shift.includes('increased');
        let badgeClass = isUp ? 'up' : 'down';
        let icon = isUp ? 'arrow-up-right' : 'arrow-down-right';
        return `
          <div class="comp-item">
            <div class="comp-details">
              <span class="comp-metric">${shift}</span>
            </div>
            <span class="comp-change ${badgeClass}"><i data-lucide="${icon}" style="width:14px;height:14px"></i></span>
          </div>
        `;
      }).join('');
    } else {
      comparisonCard.style.display = 'none';
    }
    
    // 5. Retrieved Sources Chunks
    if (data.sources && data.sources.length > 0) {
      sourcesList.innerHTML = data.sources.map((src, idx) => `
        <div class="source-item">
          <span class="source-badge">FAQ Segment ${idx + 1}</span>
          <p style="color:var(--text-main);font-style:italic">"${src}"</p>
        </div>
      `).join('');
    } else {
      sourcesList.innerHTML = '<p class="narrative-placeholder" style="padding: 10px 0;">No active query context retrieved.</p>';
    }
    
    // 6. Draw Charts
    renderCharts(data);
    lucide.createIcons();
  }
  
  // -------------------------------------------------------------------------
  // Render Charts using Chart.js
  // -------------------------------------------------------------------------
  function renderCharts(data) {
    const dataAgentResult = data.agent_results?.DataAgent;
    if (!dataAgentResult) return;
    
    // Destroy existing charts to reload clean state
    if (csatChart) csatChart.destroy();
    if (themesChart) themesChart.destroy();
    
    const ctxCsat = document.getElementById('csatChart').getContext('2d');
    const ctxThemes = document.getElementById('themesChart').getContext('2d');
    
    // CSAT Score Distribution
    const dist = dataAgentResult.rating_distribution || {};
    const labels = Object.keys(dist).map(k => `${k}★`);
    const values = Object.values(dist);
    
    csatChart = new Chart(ctxCsat, {
      type: 'doughnut',
      data: {
        labels: labels.length ? labels : ['1★', '2★', '3★', '4★', '5★'],
        datasets: [{
          data: values.length ? values : [0, 0, 0, 0, 0],
          backgroundColor: [
            'rgba(239, 68, 68, 0.7)',
            'rgba(245, 158, 11, 0.7)',
            'rgba(156, 163, 175, 0.7)',
            'rgba(99, 102, 241, 0.7)',
            'rgba(20, 184, 166, 0.7)'
          ],
          borderColor: 'rgba(255, 255, 255, 0.08)',
          borderWidth: 1
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: 'right',
            labels: { color: '#9ca3af', font: { family: 'Outfit', size: 10 } }
          },
          title: {
            display: true,
            text: 'Rating Distribution',
            color: '#f3f4f6',
            font: { family: 'Space Grotesk', size: 12, weight: '600' }
          }
        }
      }
    });
    
    // Top Complaint Themes
    const topThemes = dataAgentResult.top_themes || [];
    const themeLabels = topThemes.map(t => t.theme);
    const themeCounts = topThemes.map(t => t.count);
    
    themesChart = new Chart(ctxThemes, {
      type: 'bar',
      data: {
        labels: themeLabels.length ? themeLabels : ['Theme A', 'Theme B', 'Theme C'],
        datasets: [{
          label: 'Mentions',
          data: themeCounts.length ? themeCounts : [0, 0, 0],
          backgroundColor: 'rgba(99, 102, 241, 0.7)',
          borderColor: '#6366f1',
          borderWidth: 1,
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          title: {
            display: true,
            text: 'Top Complaint Themes',
            color: '#f3f4f6',
            font: { family: 'Space Grotesk', size: 12, weight: '600' }
          }
        },
        scales: {
          x: {
            grid: { color: 'rgba(255, 255, 255, 0.05)' },
            ticks: { color: '#9ca3af', font: { family: 'Outfit', size: 9 } }
          },
          y: {
            grid: { display: false },
            ticks: { color: '#9ca3af', font: { family: 'Outfit', size: 9 } }
          }
        }
      }
    });
  }
});
