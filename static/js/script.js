function initPredictForm() {
  const form = document.getElementById("predict-form");
  if (!form) return;

  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const fileInfo = document.getElementById("file-info");
  const fileNameEl = document.getElementById("file-name");
  const fileRemove = document.getElementById("file-remove");
  const errorBanner = document.getElementById("error-banner");
  const submitBtn = document.getElementById("predict-btn");
  const ALLOWED = ["pdf"];
  const MAX_SIZE = 10 * 1024 * 1024;

  let selectedFile = null;

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.style.display = "block";
  }

  function hideError() {
    errorBanner.style.display = "none";
  }

  function setFile(file) {
    const ext = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED.includes(ext)) {
      showError("Unsupported file type. Please upload a .pdf file.");
      return;
    }
    if (file.size > MAX_SIZE) {
      showError("File is too large. Maximum size is 1 MB.");
      return;
    }
    hideError();
    selectedFile = file;
    fileNameEl.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    fileInfo.classList.add("show");
    submitBtn.disabled = false;
  }

  dropzone.addEventListener("click", () => fileInput.click());

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dropzone--active");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dropzone--active");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dropzone--active");
    if (e.dataTransfer.files.length) setFile(e.dataTransfer.files[0]);
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length) setFile(fileInput.files[0]);
  });

  fileRemove.addEventListener("click", (e) => {
    e.stopPropagation();
    selectedFile = null;
    fileInput.value = "";
    fileInfo.classList.remove("show");
    submitBtn.disabled = true;
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!selectedFile) return;

    submitBtn.disabled = true;
    submitBtn.textContent = "Predicting...";
    hideError();

    const formData = new FormData();
    formData.append("patient_file", selectedFile);

    try {
      const res = await fetch("/predict", { method: "POST", body: formData });
      const data = await res.json();

      if (!res.ok) {
        showError(data.error || "Something went wrong.");
        submitBtn.disabled = false;
        submitBtn.textContent = "Predict Survival";
        return;
      }

      window.location.href = data.redirect;
    } catch (err) {
      showError("Network error. Please try again.");
      submitBtn.disabled = false;
      submitBtn.textContent = "Predict Survival";
    }
  });
}

function initResultsCharts() {
  const dataEl = document.getElementById("chart-data");
  if (!dataEl) return;

  const { curve, shap, risk_level } = JSON.parse(dataEl.textContent);

  const RISK_COLORS = {
    "Low Risk":      "#15803D",
    "Moderate Risk": "#B45309",
    "High Risk":     "#B91C1C",
  };
  const survivalBorderColor = RISK_COLORS[risk_level] || "#0E7490";

  const survivalCtx = document.getElementById("survival-chart").getContext("2d");
  new Chart(survivalCtx, {
    type: "line",
    data: {
      labels: curve.years.map((y) => y.toFixed(1)),
      datasets: [{
        label: "Survival probability",
        data: curve.survival,
        borderColor: survivalBorderColor,
        fill: false,
        stepped: "before",
        pointRadius: 0,
      }],
    },
    options: {
      responsive: true,
      scales: {
        x: { title: { display: true, text: "Years post-transplant" } },
        y: { title: { display: true, text: "Survival probability" }, min: 0, max: 1 },
      },
    },
  });

  const shapCtx = document.getElementById("shap-chart").getContext("2d");
  const colors = shap.contribution.map((c) => (c > 0 ? "#B91C1C" : "#15803D"));
  new Chart(shapCtx, {
    type: "bar",
    data: {
      labels: shap.feature,
      datasets: [{
        label: "SHAP contribution",
        data: shap.contribution,
        backgroundColor: colors,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { display: false } },
      scales: {
        x: { title: { display: true, text: "Contribution toward higher (+) / lower (-) risk" } },
      },
    },
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initPredictForm();
  initResultsCharts();
});
