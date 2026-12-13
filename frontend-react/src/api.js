const DEFAULT_API_URL = "http://127.0.0.1:8000";

// Bypass automat pentru pagina de reminder LocalTunnel (previne eroarea HTTP 511)
const _origFetch = window.fetch.bind(window);
window.fetch = (input, init = {}) => {
  const url = typeof input === "string" ? input : input?.url || "";
  if (url.includes(".loca.lt")) {
    const headers = new Headers(init.headers || {});
    headers.set("bypass-tunnel-reminder", "true");
    init = { ...init, headers };
  }
  return _origFetch(input, init);
};

export function getApiUrl() {
  return (localStorage.getItem("tacticai_api_url") || DEFAULT_API_URL).replace(/\/+$/, "");
}

export function setApiUrl(url) {
  const clean = (url || DEFAULT_API_URL).trim().replace(/\/+$/, "");
  localStorage.setItem("tacticai_api_url", clean);
  return clean;
}

export async function checkBackendHealth(retries = 2) {
  const url = getApiUrl();
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 5000);
      const res = await fetch(`${url}/api/sessions`, {
        signal: controller.signal,
        headers: { Accept: "application/json" },
      });
      clearTimeout(timer);
      if (res.ok) {
        const sessions = await res.json();
        return { online: true, sessions: Array.isArray(sessions) ? sessions : [] };
      }
    } catch {
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 1200));
      }
    }
  }
  return { online: false, sessions: [] };
}

export async function uploadVideoChunked(file, onProgress) {
  const CHUNK_SIZE = 5 * 1024 * 1024; // 5 MB
  const totalChunks = Math.max(1, Math.ceil(file.size / CHUNK_SIZE));
  const uploadId = `up_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  let finalFileId = null;

  for (let idx = 0; idx < totalChunks; idx++) {
    const start = idx * CHUNK_SIZE;
    const end = Math.min(file.size, start + CHUNK_SIZE);
    const chunkBlob = file.slice(start, end);

    const formData = new FormData();
    formData.append("upload_id", uploadId);
    formData.append("chunk_index", String(idx));
    formData.append("total_chunks", String(totalChunks));
    formData.append("filename", file.name);
    formData.append("chunk", chunkBlob, "chunk.bin");

    const res = await fetch(`${getApiUrl()}/api/upload_chunk`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) {
      throw new Error(`Eroare la încărcarea pachetului ${idx + 1}/${totalChunks}`);
    }
    const resp = await res.json();
    if (resp.file_id) {
      finalFileId = resp.file_id;
    }
    if (onProgress) {
      onProgress(Math.round(((idx + 1) / totalChunks) * 100));
    }
  }
  return finalFileId;
}

export async function startAnalysisApi(payload) {
  const formData = new FormData();
  Object.entries(payload).forEach(([key, val]) => {
    if (val !== null && val !== undefined) {
      formData.append(key, String(val));
    }
  });

  const res = await fetch(`${getApiUrl()}/api/analyze`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`Eroare backend (${res.status}): ${errText}`);
  }
  return res.json();
}

export async function pollJobStatusApi(jobId) {
  const res = await fetch(`${getApiUrl()}/api/status/${jobId}`);
  if (!res.ok) {
    throw new Error("Nu s-a putut citi statusul analizei.");
  }
  return res.json();
}

export async function getSessionResultsApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/results/${sessionId}`);
  if (!res.ok) {
    throw new Error("Nu s-au putut încărca rezultatele sesiunii.");
  }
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

export async function startBenchmarkJobApi({
  sessionId = "",
  models = "yolov8n.pt,yolov8s.pt,yolo11n.pt,rtdetr-l.pt",
  trackers = "bytetrack.yaml,botsort.yaml",
  devices = "cuda",
  maxFrames = 90,
}) {
  const formData = new FormData();
  if (sessionId) formData.append("session_id", sessionId);
  formData.append("models", models);
  formData.append("trackers", trackers);
  formData.append("devices", devices);
  formData.append("max_frames", String(maxFrames));

  const res = await fetch(`${getApiUrl()}/api/benchmark`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(`Benchmark error: ${txt}`);
  }
  return res.json();
}

export async function pollBenchmarkStatusApi(benchId) {
  const res = await fetch(`${getApiUrl()}/api/benchmark/status/${benchId}`);
  if (!res.ok) throw new Error("Nu s-a putut citi statusul benchmark-ului.");
  return res.json();
}

export async function runGroundTruthEvalApi(sessionId, gtJsonStr, toleranceSec = 3.0) {
  const formData = new FormData();
  formData.append("ground_truth_json", gtJsonStr);
  formData.append("tolerance_sec", String(toleranceSec));
  const res = await fetch(`${getApiUrl()}/api/evaluate_ground_truth/${sessionId}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error("Ground-truth evaluation failed");
  return res.json();
}

export async function askTacticalChatApi(sessionId, question) {
  const formData = new FormData();
  formData.append("question", question);
  const res = await fetch(`${getApiUrl()}/api/chat/${sessionId}`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) throw new Error("Nu s-a putut obține răspunsul de la Gemini.");
  return res.json();
}

export async function getTrackingFramesApi(sessionId) {
  const res = await fetch(`${getApiUrl()}/api/tracking/${sessionId}`);
  if (!res.ok) throw new Error("Nu s-au putut încărca cadrele 2D.");
  return res.json();
}