const form = document.getElementById("generate-form");
const modelSelect = document.getElementById("model-select");
const loraSelect = document.getElementById("lora-select");
const schedulerSelect = document.getElementById("scheduler-select");
const attachmentInput = document.getElementById("attachment-input");
const strengthInput = document.getElementById("strength-input");
const generateBtn = document.getElementById("generate-btn");
const reloadBtn = document.getElementById("reload-btn");
const refreshHistoryBtn = document.getElementById("refresh-history-btn");
const deleteAllHistoryBtn = document.getElementById("delete-all-history-btn");
const statusBox = document.getElementById("status");
const latestGallery = document.getElementById("latest-gallery");
const historyGallery = document.getElementById("history-gallery");
const historyList = document.getElementById("history-list");
const systemNote = document.getElementById("system-note");
const progressWrapper = document.getElementById("progress-wrapper");
const progressBar = document.getElementById("progress-bar");
const progressPercent = document.getElementById("progress-percent");
const progressMessage = document.getElementById("progress-message");

const SCHEDULER_DEFAULT = "DPM++ 2M Karras";

const state = {
  models: [],
  loras: [],
  history: [],
  selectedHistoryId: null,
  latestGenerationId: null,
  progressPollToken: 0,
};

function setStatus(message, type = "info") {
  statusBox.textContent = message;
  statusBox.className = `status ${type}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fetchJson(url, options = undefined) {
  const response = await fetch(url, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (_err) {
    // Ignore non-JSON responses.
  }

  if (!response.ok) {
    const message = payload?.error || payload?.message || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return payload;
}

function createOption(label, value, disabled = false, selected = false) {
  const option = document.createElement("option");
  option.textContent = label;
  option.value = value;
  option.disabled = disabled;
  option.selected = selected;
  return option;
}

function parseOutputPath(outputUrl) {
  if (typeof outputUrl !== "string") {
    return null;
  }
  const cleanUrl = outputUrl.split("?")[0];
  const match = cleanUrl.match(/^\/outputs\/([^/]+)\/([^/]+)$/);
  if (!match) {
    return null;
  }
  return {
    generationId: match[1],
    filename: match[2],
    imageUrl: cleanUrl,
  };
}

function buildDownloadUrl(outputUrl) {
  const parsed = parseOutputPath(outputUrl);
  if (!parsed) {
    return null;
  }
  return `/api/download/${encodeURIComponent(parsed.generationId)}/${encodeURIComponent(parsed.filename)}`;
}

function iconSvg(iconName) {
  if (iconName === "download") {
    return `
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M12 3v10" />
        <path d="M8 9l4 4 4-4" />
        <path d="M4 19h16" />
      </svg>
    `;
  }
  if (iconName === "delete") {
    return `
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M3 6h18" />
        <path d="M8 6V4h8v2" />
        <path d="M10 11v6" />
        <path d="M14 11v6" />
        <path d="M6 6l1 14h10l1-14" />
      </svg>
    `;
  }
  if (iconName === "deleteAll") {
    return `
      <svg viewBox="0 0 24 24" aria-hidden="true">
        <path d="M3 6h18" />
        <path d="M8 6V4h8v2" />
        <path d="M10 11v6" />
        <path d="M14 11v6" />
        <path d="M6 6l1 14h10l1-14" />
      </svg>
    `;
  }
  return "";
}

function createIconButton({
  icon,
  title,
  ariaLabel,
  href = null,
  download = null,
  danger = false,
  onClick = null,
}) {
  const element = href ? document.createElement("a") : document.createElement("button");
  if (!href) {
    element.type = "button";
  }
  element.className = `icon-button${danger ? " danger" : ""}`;
  element.title = title;
  element.setAttribute("aria-label", ariaLabel);
  element.innerHTML = iconSvg(icon);

  if (href) {
    element.href = href;
    if (download) {
      element.download = download;
    }
  }

  if (onClick) {
    element.addEventListener("click", onClick);
  }

  return element;
}

function populateModels(models) {
  modelSelect.innerHTML = "";
  if (!models.length) {
    modelSelect.appendChild(
      createOption("No models found (add at least one model to models/)", "", true, true)
    );
    generateBtn.disabled = true;
    return;
  }

  models.forEach((model, index) => {
    const label = `${model.name} (${model.format || "unknown"})`;
    modelSelect.appendChild(createOption(label, model.id, false, index === 0));
  });
  generateBtn.disabled = false;
}

function populateLoras(loras) {
  loraSelect.innerHTML = "";
  loraSelect.appendChild(createOption("No LoRA", "", false, true));

  if (!loras.length) {
    return;
  }

  loras.forEach((lora) => {
    const label = `${lora.name} (${lora.format || "unknown"})`;
    loraSelect.appendChild(createOption(label, lora.id));
  });
}

function renderGallery(container, outputUrls) {
  container.innerHTML = "";
  if (!outputUrls || outputUrls.length === 0) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No images to display.";
    container.appendChild(empty);
    return;
  }

  outputUrls.forEach((url, index) => {
    const parsed = parseOutputPath(url);
    const figure = document.createElement("figure");
    figure.className = "image-card";

    const image = document.createElement("img");
    image.src = `${url}?ts=${Date.now()}_${index}`;
    image.alt = `Output ${index + 1}`;
    image.loading = "lazy";

    const caption = document.createElement("figcaption");
    const captionText = document.createElement("span");
    captionText.textContent = parsed?.filename || `Output ${String(index + 1).padStart(3, "0")}`;
    caption.appendChild(captionText);

    const downloadUrl = buildDownloadUrl(url);
    if (downloadUrl && parsed) {
      const downloadButton = createIconButton({
        icon: "download",
        title: "Download",
        ariaLabel: "Download",
        href: downloadUrl,
        download: parsed.filename,
      });
      caption.appendChild(downloadButton);
    }

    figure.appendChild(image);
    figure.appendChild(caption);
    container.appendChild(figure);
  });
}

function renderHistory(items) {
  historyList.innerHTML = "";

  if (!items.length) {
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "History is empty.";
    historyList.appendChild(empty);
    renderGallery(historyGallery, []);
    state.selectedHistoryId = null;
    return;
  }

  if (!state.selectedHistoryId || !items.some((item) => item.generation_id === state.selectedHistoryId)) {
    state.selectedHistoryId = items[0].generation_id;
  }

  items.forEach((item) => {
    const row = document.createElement("div");
    row.className = "history-item";
    if (item.generation_id === state.selectedHistoryId) {
      row.classList.add("active");
    }

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className = "history-select";

    const createdAt = item.created_at ? new Date(item.created_at).toLocaleString() : "-";
    const modelName = item.model?.name || "-";
    const outputCount = item.outputs?.length || 0;

    const title = document.createElement("strong");
    title.textContent = createdAt;
    const meta = document.createElement("span");
    meta.textContent = `${modelName} • ${outputCount} output • ${item.generation_id}`;

    selectButton.appendChild(title);
    selectButton.appendChild(meta);
    selectButton.addEventListener("click", () => {
      state.selectedHistoryId = item.generation_id;
      renderHistory(state.history);
    });

    const deleteButton = createIconButton({
      icon: "delete",
      title: "Delete",
      ariaLabel: "Delete",
      danger: true,
      onClick: async (event) => {
        event.preventDefault();
        event.stopPropagation();
        await deleteHistoryItem(item.generation_id);
      },
    });

    row.appendChild(selectButton);
    row.appendChild(deleteButton);
    historyList.appendChild(row);
  });

  const selected = items.find((item) => item.generation_id === state.selectedHistoryId) || items[0];
  renderGallery(historyGallery, selected.outputs || []);
}

function updateStrengthAvailability() {
  const hasAttachment = attachmentInput.files && attachmentInput.files.length > 0;
  strengthInput.disabled = !hasAttachment;
}

function setProgressVisibility(visible) {
  progressWrapper.hidden = !visible;
}

function setProgressState(progress, message) {
  const numericProgress = Number(progress);
  const bounded = Number.isFinite(numericProgress) ? Math.max(0, Math.min(100, numericProgress)) : 0;
  progressBar.value = bounded;
  progressPercent.textContent = `${Math.round(bounded)}%`;
  progressMessage.textContent = message || "";
}

function stopProgressPolling() {
  state.progressPollToken += 1;
}

async function pollProgressUntilFinished(generationId) {
  const token = ++state.progressPollToken;

  while (token === state.progressPollToken) {
    const payload = await fetchJson(`/api/progress/${encodeURIComponent(generationId)}`);
    const status = payload?.status || "unknown";
    const message = payload?.message || "";
    const progress = payload?.progress ?? 0;

    setProgressState(progress, message);

    if (status === "done") {
      return payload;
    }
    if (status === "error") {
      throw new Error(message || "Generation failed.");
    }

    await sleep(700);
  }

  throw new Error("Progress polling was interrupted.");
}

async function loadSystem() {
  try {
    const data = await fetchJson("/api/system");
    const generationText = data.generation_available
      ? "Generation stack ready."
      : `Generation unavailable: ${data.detail}`;
    const deviceText = data.device === "cuda"
      ? "CUDA is available. GPU will be used."
      : "CUDA is not available. Running on CPU (this may be slower).";
    const loraBackendText = data.peft_available
      ? "LoRA backend ready."
      : "LoRA backend missing (`peft`). Install dependencies and restart.";

    systemNote.textContent = `${deviceText} ${generationText} ${loraBackendText}`;
  } catch (error) {
    systemNote.textContent = `Could not load system info: ${error.message}`;
  }
}

async function loadModels() {
  const data = await fetchJson("/api/models");
  state.models = data.models || [];
  populateModels(state.models);
}

async function loadLoras() {
  const data = await fetchJson("/api/loras");
  state.loras = data.loras || [];
  populateLoras(state.loras);
}

async function loadHistory() {
  const data = await fetchJson("/api/history");
  state.history = data.items || [];
  renderHistory(state.history);
}

async function reloadResources() {
  await Promise.all([loadModels(), loadLoras()]);
}

async function deleteHistoryItem(generationId) {
  try {
    setStatus("Deleting history item...", "loading");
    await fetchJson(`/api/history/${encodeURIComponent(generationId)}`, { method: "DELETE" });

    if (state.selectedHistoryId === generationId) {
      state.selectedHistoryId = null;
    }
    if (state.latestGenerationId === generationId) {
      state.latestGenerationId = null;
      renderGallery(latestGallery, []);
    }

    await loadHistory();
    setStatus(`Deleted: ${generationId}`, "success");
  } catch (error) {
    setStatus(`Could not delete item: ${error.message}`, "error");
  }
}

async function deleteAllHistory() {
  const confirmed = confirm("Delete all history records and generated files? This cannot be undone.");
  if (!confirmed) {
    return;
  }

  try {
    setStatus("Deleting all history and outputs...", "loading");
    await fetchJson("/api/history", { method: "DELETE" });

    state.selectedHistoryId = null;
    state.latestGenerationId = null;
    renderGallery(latestGallery, []);
    renderGallery(historyGallery, []);
    await loadHistory();

    setStatus("All history records were deleted.", "success");
  } catch (error) {
    setStatus(`Could not delete all history: ${error.message}`, "error");
  }
}

async function onGenerateSubmit(event) {
  event.preventDefault();

  if (!state.models.length) {
    setStatus("Add at least one model to models/ before generating.", "error");
    return;
  }

  stopProgressPolling();

  const formData = new FormData(form);
  const seedValue = formData.get("seed");
  if (typeof seedValue === "string" && seedValue.trim() === "") {
    formData.delete("seed");
  }

  if (!attachmentInput.files || attachmentInput.files.length === 0) {
    formData.delete("attachment");
  }

  const schedulerValue = formData.get("scheduler");
  if (typeof schedulerValue !== "string" || !schedulerValue.trim()) {
    formData.set("scheduler", SCHEDULER_DEFAULT);
  }

  generateBtn.disabled = true;
  setProgressVisibility(true);
  setProgressState(0, "Submitting request...");
  setStatus("Submitting generation request...", "loading");

  let generationId = null;

  try {
    const payload = await fetchJson("/api/generate", {
      method: "POST",
      body: formData,
    });

    generationId = payload?.generation_id || null;
    if (!generationId) {
      throw new Error("Generation ID is missing in backend response.");
    }

    setStatus(`Generation queued. ID: ${generationId}`, "loading");
    setProgressState(0, "Queued...");
    await pollProgressUntilFinished(generationId);

    state.latestGenerationId = generationId;
    state.selectedHistoryId = generationId;
    await loadHistory();

    const generatedItem = state.history.find((item) => item.generation_id === generationId);
    renderGallery(latestGallery, generatedItem?.outputs || []);
    setStatus(`Completed. Generation ID: ${generationId}`, "success");
  } catch (error) {
    stopProgressPolling();
    if (!generationId) {
      setProgressVisibility(false);
    } else {
      setProgressState(progressBar.value, error.message || "Generation failed.");
    }
    setStatus(error.message, "error");
  } finally {
    generateBtn.disabled = state.models.length === 0;
  }
}

async function init() {
  setStatus("Loading data...", "loading");
  updateStrengthAvailability();
  setProgressVisibility(false);
  if (schedulerSelect && !schedulerSelect.value) {
    schedulerSelect.value = SCHEDULER_DEFAULT;
  }

  try {
    await loadSystem();
    await Promise.all([loadModels(), loadLoras(), loadHistory()]);
    setStatus("Ready.", "info");
  } catch (error) {
    setStatus(`Failed to load initial data: ${error.message}`, "error");
  }
}

attachmentInput.addEventListener("change", updateStrengthAvailability);
form.addEventListener("submit", onGenerateSubmit);

reloadBtn.addEventListener("click", async () => {
  try {
    setStatus("Refreshing model and LoRA lists...", "loading");
    await reloadResources();
    setStatus("Model and LoRA lists updated.", "success");
  } catch (error) {
    setStatus(`Could not refresh lists: ${error.message}`, "error");
  }
});

refreshHistoryBtn.addEventListener("click", async () => {
  try {
    setStatus("Refreshing history...", "loading");
    await loadHistory();
    setStatus("History updated.", "success");
  } catch (error) {
    setStatus(`Could not load history: ${error.message}`, "error");
  }
});

deleteAllHistoryBtn.addEventListener("click", deleteAllHistory);

init();
