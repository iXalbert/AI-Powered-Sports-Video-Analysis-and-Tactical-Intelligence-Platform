export function getApiUrl() {
  return localStorage.getItem("TACTICAL_API_URL") || "http://127.0.0.1:8000";
}

export function setApiUrl(url) {
  const clean = url.trim().replace(/\/+$/, "");
  localStorage.setItem("TACTICAL_API_URL", clean || "http://127.0.0.1:8000");
}

export async function checkBackendHealth() {
  try {
    const res = await fetch(`${getApiUrl()}/api/sessions`, { signal: AbortSignal.timeout(3000) });
    if (!res.ok) return { online: false, sessions: [] };
    const sessions = await res.json();
    return { online: true, sessions };
  } catch {
    return { online: false, sessions: [] };
  }
}

export async function uploadVideoChunked(file, onProgress) {
  const chunkSize = 5 * 1024 * 1024;
  const totalChunks = Math.max(1, Math.ceil(file.size / chunkSize));
  const uploadId = crypto.randomUUID().slice(0, 12);
  let fileId = null;

  for (let idx = 0; idx < totalChunks; idx++) {
    const start = idx * chunkSize;
    const end = Math.min(file.size, start + chunkSize);
    const blob = file.slice(start, end);

    const formData = new FormData();
    formData.append("upload_id", uploadId);
    formData.append("chunk_index", String(idx));
    formData.append("total_chunks", String(totalChunks));
    formData.append("filename", file.name);
    formData.append("chunk", blob, "chunk.bin");

    const res = await fetch(`${getApiUrl()}/api/upload_chunk`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(`Upload chunk ${idx + 1}/${totalChunks} failed (HTTP ${res.status})`);
    }
    const data = await res.json();
    onProgress(Math.round(((idx + 1) / totalChunks) * 100));
    if (data.status === "completed") {
      fileId = data.file_id;
    }
  }
  return fileId;
}

export async function startAnalysisApi(payloadObj) {
  const formData = new FormData();
  Object.entries(payloadObj).forEach(([k, v]) => {
    if (v !== null && v !== undefined && v !== "") {
      formData.append(k, String(v));
    }
  });
  const res = await fetch(`${getApiUrl()}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function getJobStatusApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/status/${sessionId}`);
  return res.json();
}

export async function getSessionResultsApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/results/${sessionId}`);
  if (!res.ok) throw new Error("Results not found");
  return res.json();
}

export async function previewFrameApi({ sec = 0, fileId = "", youtubeUrl = "" }) {
  const formData = new FormData();
  formData.append("sec", String(sec));
  if (fileId) formData.append("file_id", fileId);
  if (youtubeUrl) formData.append("youtube_url", youtubeUrl);

  const res = await fetch(`${getApiUrl()}/api/preview_frame`, {
    method: "POST",
    body: formData,
  });
  return res.json();
}

export async function swapTeamsApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/swap_teams/${sessionId}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("Nu s-au putut inversa echipele.");
  return res.json();
}

export async function extractPhaseClipApi(sessionId, timestampSec) {
  const formData = new FormData();
  formData.append("timestamp_sec", String(timestampSec));
  const res = await fetch(`${getApiUrl()}/api/extract_phase/${sessionId}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error("Nu s-a putut extrage secvența video de 10s.");
  return res.json();
}

export async function runBenchmarkApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/benchmark/${sessionId}`, {
    method: "POST",
  });
  if (!res.ok) throw new Error("Benchmark failed");
  return res.json();
}

export async function runGroundTruthEvalApi(sessionId, gtJsonStr) {
  const formData = new FormData();
  formData.append("ground_truth_json", gtJsonStr);
  const res = await fetch(`${getApiUrl()}/api/evaluate_ground_truth/${sessionId}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error("Ground-truth evaluation failed");
  return res.json();
}