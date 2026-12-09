const form = document.querySelector("#application-form");
const submitButton = form.querySelector('button[type="submit"]');
const errorMessage = document.querySelector("#form-error");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorMessage.hidden = true;
  submitButton.disabled = true;
  submitButton.querySelector("span:first-child").textContent = "Assessing…";

  const formData = new FormData(form);
  const payload = Object.fromEntries(formData.entries());
  for (const [key, value] of Object.entries(payload)) {
    if (form.elements.namedItem(key).type === "number") {
      payload[key] = Number(value);
    }
  }
  if (!payload.application_date) payload.application_date = null;

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) {
      const detail = Array.isArray(result.detail)
        ? result.detail.map((item) => item.msg).join(" ")
        : result.detail;
      throw new Error(detail || "The assessment could not be completed.");
    }
    showResult(result);
  } catch (error) {
    errorMessage.textContent =
      error instanceof TypeError
        ? "Could not reach the local application. Check that the server is running and try again."
        : error.message;
    errorMessage.hidden = false;
  } finally {
    submitButton.disabled = false;
    submitButton.querySelector("span:first-child").textContent = "Assess application";
  }
});

function showResult(result) {
  const isHighRisk = result.prediction === 1;
  const probability = Math.round(result.default_probability * 1000) / 10;

  document.querySelector("#result-empty").hidden = true;
  document.querySelector("#result-content").hidden = false;
  document.querySelector("#risk-label").textContent = result.risk_label;
  document.querySelector("#probability-value").textContent =
    `${probability.toFixed(1)}%`;
  document.querySelector("#result-explanation").textContent = isHighRisk
    ? "The model classified this application as more likely to default at its 0.5 prediction threshold."
    : "The model classified this application as less likely to default at its 0.5 prediction threshold.";
  document.querySelector("#risk-indicator").classList.toggle("low", !isHighRisk);

  const meter = document.querySelector("#probability-meter");
  meter.style.width = `${Math.max(0, Math.min(100, probability))}%`;
  meter.classList.toggle("low", !isHighRisk);
}
