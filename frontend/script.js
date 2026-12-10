(() => {
  const navItems = document.querySelectorAll(".nav-item");
  const sections = document.querySelectorAll(".dashboard-section");
  const sidebar = document.getElementById("sidebar");
  const menuToggle = document.getElementById("menu-toggle");

  let charts = {};

  function switchSection(sectionId) {
    navItems.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.section === sectionId);
    });
    sections.forEach((sec) => {
      sec.classList.toggle("active", sec.id === `section-${sectionId}`);
    });
    if (sidebar.classList.contains("open")) {
      sidebar.classList.remove("open");
      menuToggle.setAttribute("aria-expanded", "false");
    }
  }

  navItems.forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  if (menuToggle) {
    menuToggle.addEventListener("click", () => {
      const open = sidebar.classList.toggle("open");
      menuToggle.setAttribute("aria-expanded", String(open));
    });
  }

  async function fetchJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  }

  function renderChart(canvasId, config) {
    const ctx = document.getElementById(canvasId);
    if (!ctx || typeof Chart === "undefined") return;
    if (charts[canvasId]) {
      charts[canvasId].destroy();
    }
    charts[canvasId] = new Chart(ctx, config);
  }

  const baseChartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: { labels: { color: "#cbd5e1" } },
    },
    scales: {
      x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
      y: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
    },
  };

  async function loadOverview() {
    const stats = await fetchJson("/api/stats");
    document.getElementById("stat-train-records").textContent = stats.training_records;
    document.getElementById("stat-test-records").textContent = stats.testing_records;
    document.getElementById("stat-models-count").textContent = stats.models_evaluated;
    document.getElementById("stat-best-model").textContent = stats.best_model;
    document.getElementById("stat-best-acc").textContent = `${(stats.best_mean_accuracy * 100).toFixed(2)}%`;
    document.getElementById("stat-best-auc").textContent = stats.best_mean_roc_auc.toFixed(4);
    document.getElementById("stat-pred-survived").textContent = stats.predicted_survivors;
    document.getElementById("stat-pred-not-survived").textContent = stats.predicted_non_survivors;

    renderChart("overviewSplitChart", {
      type: "bar",
      data: {
        labels: ["Predicted Survivors (1)", "Predicted Non-Survivors (0)"],
        datasets: [
          {
            label: "Passengers (test.csv)",
            data: [stats.predicted_survivors, stats.predicted_non_survivors],
            backgroundColor: ["rgba(16, 185, 129, 0.7)", "rgba(244, 63, 94, 0.7)"],
            borderColor: ["#10b981", "#f43f5e"],
            borderWidth: 1.5,
            borderRadius: 8,
          },
        ],
      },
      options: {
        ...baseChartOptions,
        indexAxis: "y",
        plugins: { legend: { display: false } },
      },
    });
  }

  async function loadModels() {
    const data = await fetchJson("/api/models");
    document.getElementById("best-model-pill").textContent = `Best: ${data.best_model}`;

    const labels = data.models.map((m) => m.model);
    const accuracies = data.models.map((m) => Number((m.mean_accuracy * 100).toFixed(2)));
    const aucs = data.models.map((m) => Number(m.mean_roc_auc.toFixed(4)));
    const stds = data.models.map((m) => Number(m.accuracy_std.toFixed(6)));
    const colors = data.models.map((m) =>
      m.is_best ? "rgba(6, 182, 212, 0.8)" : "rgba(59, 130, 246, 0.55)"
    );

    renderChart("accuracyChart", {
      type: "bar",
      data: {
        labels,
        datasets: [{ label: "Mean Accuracy (%)", data: accuracies, backgroundColor: colors, borderRadius: 8 }],
      },
      options: {
        ...baseChartOptions,
        plugins: { legend: { display: false } },
        scales: {
          ...baseChartOptions.scales,
          y: { ...baseChartOptions.scales.y, min: 75, max: 90 },
        },
      },
    });

    renderChart("rocAucChart", {
      type: "bar",
      data: {
        labels,
        datasets: [{ label: "Mean ROC-AUC", data: aucs, backgroundColor: "rgba(139, 92, 246, 0.7)", borderRadius: 8 }],
      },
      options: {
        ...baseChartOptions,
        plugins: { legend: { display: false } },
        scales: {
          ...baseChartOptions.scales,
          y: { ...baseChartOptions.scales.y, min: 0.8, max: 0.92 },
        },
      },
    });

    renderChart("stdChart", {
      type: "bar",
      data: {
        labels,
        datasets: [{ label: "Accuracy Std Dev", data: stds, backgroundColor: "rgba(59, 130, 246, 0.7)", borderRadius: 8 }],
      },
      options: {
        ...baseChartOptions,
        plugins: { legend: { display: false } },
      },
    });

    const tbody = document.querySelector("#models-table tbody");
    tbody.innerHTML = "";
    data.models.forEach((m) => {
      const tr = document.createElement("tr");
      if (m.is_best) tr.classList.add("best-row");
      tr.innerHTML = `
        <td><strong>${m.model}</strong></td>
        <td>${(m.mean_accuracy * 100).toFixed(2)}%</td>
        <td>${m.accuracy_std.toFixed(6)}</td>
        <td>${m.mean_roc_auc.toFixed(6)}</td>
        <td>${m.is_best ? '<span class="badge badge-cyan">Selected Best</span>' : '<span class="badge badge-blue">Evaluated</span>'}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  async function loadWorkflow() {
    const data = await fetchJson("/api/workflow");
    const container = document.getElementById("workflow-steps");
    container.innerHTML = "";

    function showStage(stage, btnEl) {
      document.querySelectorAll(".wf-step-btn").forEach((b) => b.classList.remove("active"));
      btnEl.classList.add("active");
      document.getElementById("wf-step-badge").textContent = `Stage ${stage.step} of ${data.stages.length}`;
      document.getElementById("wf-title").textContent = stage.title;
      document.getElementById("wf-summary").textContent = stage.summary;
      document.getElementById("wf-detail").textContent = stage.detail;
    }

    data.stages.forEach((stage, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "wf-step-btn";
      btn.innerHTML = `<span class="wf-num">STAGE ${stage.step}</span><span class="wf-step-title">${stage.title}</span>`;
      btn.addEventListener("click", () => showStage(stage, btn));
      container.appendChild(btn);
      if (idx === 0) showStage(stage, btn);
    });
  }

  async function loadSubmission() {
    const data = await fetchJson("/api/submission");
    document.getElementById("sub-total").textContent = data.total_predictions;
    document.getElementById("sub-survived").textContent = data.predicted_survivors;
    document.getElementById("sub-not-survived").textContent = data.predicted_non_survivors;
    document.getElementById("sub-valid").textContent = data.is_valid_binary ? "Valid (0/1)" : "Invalid";

    const tbody = document.querySelector("#submission-table tbody");
    tbody.innerHTML = "";
    data.preview.forEach((row) => {
      const tr = document.createElement("tr");
      const label = row.Survived === 1
        ? '<span class="badge badge-green">Survived (1)</span>'
        : '<span class="badge badge-blue">Did Not Survive (0)</span>';
      tr.innerHTML = `
        <td>${row.PassengerId}</td>
        <td><strong>${row.Survived}</strong></td>
        <td>${label}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  // Prediction Form & Presets
  const presets = {
    first_female: { pclass: 1, sex: "female", age: 29, sibsp: 0, parch: 0, fare: 120.0, embarked: "C", title: "Miss", deck: "B" },
    third_male: { pclass: 3, sex: "male", age: 26, sibsp: 0, parch: 0, fare: 7.9, embarked: "S", title: "Mr", deck: "Unknown" },
    young_boy: { pclass: 2, sex: "male", age: 5, sibsp: 1, parch: 1, fare: 26.0, embarked: "S", title: "Master", deck: "Unknown" },
  };

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = presets[btn.dataset.preset];
      if (!p) return;
      document.getElementById("input-pclass").value = p.pclass;
      document.getElementById("input-sex").value = p.sex;
      document.getElementById("input-age").value = p.age;
      document.getElementById("input-sibsp").value = p.sibsp;
      document.getElementById("input-parch").value = p.parch;
      document.getElementById("input-fare").value = p.fare;
      document.getElementById("input-embarked").value = p.embarked;
      document.getElementById("input-title").value = p.title;
      document.getElementById("input-deck").value = p.deck;
    });
  });

  const predictForm = document.getElementById("predict-form");
  predictForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const errorBox = document.getElementById("predict-error");
    errorBox.hidden = true;

    const payload = {
      pclass: document.getElementById("input-pclass").value,
      sex: document.getElementById("input-sex").value,
      age: document.getElementById("input-age").value,
      sibsp: document.getElementById("input-sibsp").value,
      parch: document.getElementById("input-parch").value,
      fare: document.getElementById("input-fare").value,
      embarked: document.getElementById("input-embarked").value,
      title: document.getElementById("input-title").value,
      deck: document.getElementById("input-deck").value,
    };

    try {
      const res = await fetchJson("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      document.getElementById("result-placeholder").hidden = true;
      document.getElementById("result-content").hidden = false;

      const badge = document.getElementById("result-badge");
      badge.textContent = res.prediction_label;
      badge.className = `result-status ${res.survived === 1 ? "survived" : "not-survived"}`;

      const probPct = res.survival_probability !== null ? (res.survival_probability * 100).toFixed(1) : null;
      document.getElementById("result-prob").textContent = probPct !== null ? `${probPct}%` : "N/A";
      document.getElementById("result-prob-bar").style.width = probPct !== null ? `${probPct}%` : "0%";

      const engDiv = document.getElementById("result-engineered");
      engDiv.innerHTML = Object.entries(res.engineered_features)
        .map(([k, v]) => `<span class="badge badge-blue">${k}: ${v}</span>`)
        .join("");

      document.getElementById("result-disclaimer").textContent = res.disclaimer;
    } catch (err) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    }
  });

  // Initial data load
  Promise.all([loadOverview(), loadModels(), loadWorkflow(), loadSubmission()]).catch((err) => {
    console.error("Dashboard initialization error:", err);
  });
})();

