import React, { useState, useRef } from "react";
import {
  UploadCloud,
  PlaySquare,
  Layers,
  Clock,
  Cpu,
  HardDrive,
  CheckCircle2,
  Loader2,
  FileVideo,
  Sparkles,
} from "lucide-react";
import {
  uploadVideoChunked,
  startAnalysisApi,
  pollJobStatusApi,
  getSessionResultsApi,
} from "../api";

const SPORTS_LIST = [
  "Fotbal (Football)",
  "Baschet (Basketball)",
  "Handbal (Handball)",
  "Volei (Volleyball)",
  "Tenis (Tennis)",
  "Rugby (Rugby)",
  "Hochei pe gheață (Ice Hockey)",
  "Tenis de masă / Badminton",
];

const MODELS_LIST = [
  { value: "models/football_yolov8.pt", label: "Custom Football YOLOv8 (Specializat)" },
  { value: "models/basketball_yolov8.pt", label: "Custom Basketball YOLOv8 (Specializat)" },
  { value: "yolo11n.pt", label: "YOLO11 Nano (Ultra Fast)" },
  { value: "yolo11s.pt", label: "YOLO11 Small (Balanced)" },
  { value: "yolov8n.pt", label: "YOLOv8 Nano" },
  { value: "yolov8s.pt", label: "YOLOv8 Small" },
  { value: "yolov8m.pt", label: "YOLOv8 Medium" },
  { value: "yolov5su.pt", label: "YOLOv5s-u" },
  { value: "rtdetr-l.pt", label: "RT-DETR Large (Transformer)" },
];

const COLOR_OPTIONS = [
  "Auto-detect",
  "Alb",
  "Negru",
  "Roșu",
  "Albastru",
  "Galben",
  "Verde",
  "Portocaliu",
  "Mov",
];

export default function DashboardIngest({
  sessions,
  onSelectSession,
  onAnalysisComplete,
  onNavigate,
  backendOnline,
  calibrationConfig,
  sharedFile,
  setSharedFile,
  sharedFileId,
  setSharedFileId,
}) {
  const [sourceTab, setSourceTab] = useState("upload");
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [sport, setSport] = useState(SPORTS_LIST[0]);
  const [modelName, setModelName] = useState("models/football_yolov8.pt");
  const [trackerName, setTrackerName] = useState("bytetrack.yaml");
  const [teamA, setTeamA] = useState("Auto (Tabela Scor)");
  const [colorA, setColorA] = useState("Auto-detect");
  const [teamB, setTeamB] = useState("Auto (Tabela Scor)");
  const [colorB, setColorB] = useState("Auto-detect");
  const [startSec, setStartSec] = useState(0);
  const [durationSec, setDurationSec] = useState(30);

  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [statusLabel, setStatusLabel] = useState("Așteptare fișier sau link...");
  const [errorMsg, setErrorMsg] = useState("");

  const fileInputRef = useRef(null);

  const selectedFile = sharedFile;
  const setSelectedFile = (file) => {
    setSharedFile(file);
    setSharedFileId("");
  };

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (file) {
      setSelectedFile(file);
      setErrorMsg("");
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0];
    if (file) {
      setSelectedFile(file);
      setErrorMsg("");
    }
  };

  const handleStartPipeline = async () => {
    setErrorMsg("");
    if (sourceTab === "upload" && !selectedFile && !sharedFileId) {
      setErrorMsg("Selectează mai întâi un fișier video (.mp4 / .mov / .avi).");
      return;
    }
    if (sourceTab === "youtube" && !youtubeUrl.trim()) {
      setErrorMsg("Introdu un link YouTube valid.");
      return;
    }

    setIsProcessing(true);
    setProgress(2);

    try {
      let fileId = sharedFileId || null;

      if (sourceTab === "upload" && selectedFile && !fileId) {
        setStatusLabel("Se încarcă videoclipul pe server (pachete 5 MB)...");
        fileId = await uploadVideoChunked(selectedFile, (pct) => {
          setProgress(pct);
        });
        setSharedFileId(fileId);
      }

      setStatusLabel("Se inițializează pipeline-ul AI...");
      setProgress(5);

      const startRes = await startAnalysisApi({
        file_id: fileId,
        original_filename: selectedFile?.name || "YouTube Clip",
        youtube_url: sourceTab === "youtube" ? youtubeUrl.trim() : "",
        team_a: teamA,
        team_b: teamB,
        color_a: colorA,
        color_b: colorB,
        sport,
        start_sec: startSec,
        duration_sec: durationSec,
        model_name: modelName,
        tracker_name: trackerName,
        homography_json: JSON.stringify(
          calibrationConfig || { auto_homography: true }
        ),
      });

      const sessionId = startRes.session_id;

      const pollInterval = setInterval(async () => {
        try {
          const status = await pollJobStatusApi(sessionId);
          setProgress(status.progress || 0);
          setStatusLabel(`Status procesare: ${(status.status || "processing").toUpperCase()}`);

          if (status.status === "completed") {
            clearInterval(pollInterval);
            setStatusLabel("Se încarcă rezultatele analizei...");
            const fullData = await getSessionResultsApi(sessionId);
            setIsProcessing(false);
            onAnalysisComplete(fullData);
          } else if (status.status === "failed") {
            clearInterval(pollInterval);
            setIsProcessing(false);
            setErrorMsg(status.error || "Eroare la procesarea videoclipului.");
          }
        } catch {
          clearInterval(pollInterval);
          setIsProcessing(false);
          setErrorMsg("Conexiunea cu serverul s-a întrerupt în timpul procesării.");
        }
      }, 1500);
    } catch (err) {
      setIsProcessing(false);
      setErrorMsg(err.message || "A apărut o eroare la pornirea analizei.");
    }
  };

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-xl font-bold text-white tracking-tight">
          Video Ingestion &amp; Multi-Sport Pipeline
        </h1>
        <p className="text-xs text-gray-400">
          Suportă 8 sporturi, auto-detecție tabelă scor + culori tricouri CIELAB și homografie 2D.
        </p>
      </div>

      {/* 4 Carduri KPI */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-3.5 flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs text-gray-400">Total Analyzed Matches</div>
            <div className="text-xl font-bold text-white">{sessions.length}</div>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-3.5 flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400">
            <Clock className="w-5 h-5" />
          </div>
          <div className="min-w-0">
            <div className="text-xs text-gray-400">Active Detection Model</div>
            <div className="text-sm font-bold text-white truncate">
              {modelName.split("/").pop().replace(".pt", "").toUpperCase()}
            </div>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-3.5 flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-lg bg-purple-500/10 border border-purple-500/20 flex items-center justify-center text-purple-400">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs text-gray-400">Multi-Object Tracker</div>
            <div className="text-sm font-bold text-white">
              {trackerName.replace(".yaml", "").toUpperCase()}
            </div>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-3.5 flex items-center gap-3.5">
          <div className="w-10 h-10 rounded-lg bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-400">
            <HardDrive className="w-5 h-5" />
          </div>
          <div>
            <div className="text-xs text-gray-400">Backend &amp; Cloud Sync</div>
            <div className="text-sm font-bold text-emerald-400">
              {backendOnline ? "Connected" : "Offline"}
            </div>
          </div>
        </div>
      </div>

      {/* Secțiunea Principală: Stânga & Dreapta */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Coloana Stângă (6 coloane) */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex flex-col justify-between space-y-3.5">
          <div className="space-y-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">New Video Ingestion</h2>

              <div className="flex bg-[#0B111E] p-1 rounded-lg border border-gray-800">
                <button
                  type="button"
                  onClick={() => setSourceTab("upload")}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                    sourceTab === "upload"
                      ? "bg-[#1F2937] text-white"
                      : "text-gray-400 hover:text-gray-200"
                  }`}
                >
                  <UploadCloud className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Local File Upload</span>
                </button>
                <button
                  type="button"
                  onClick={() => setSourceTab("youtube")}
                  className={`flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                    sourceTab === "youtube"
                      ? "bg-[#1F2937] text-white"
                      : "text-gray-400 hover:text-gray-200"
                  }`}
                >
                  <PlaySquare className="w-3.5 h-3.5 text-red-400" />
                  <span>YouTube Link</span>
                </button>
              </div>
            </div>

            {sourceTab === "upload" ? (
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className="border-2 border-dashed border-gray-700 hover:border-emerald-500/60 bg-[#0B111E]/70 rounded-xl p-4 text-center cursor-pointer transition"
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <div className="w-9 h-9 rounded-full bg-emerald-500/10 text-emerald-400 flex items-center justify-center mx-auto mb-1.5">
                  {selectedFile ? <FileVideo className="w-5 h-5" /> : <UploadCloud className="w-5 h-5" />}
                </div>
                {selectedFile ? (
                  <div>
                    <p className="text-xs font-semibold text-emerald-400">{selectedFile.name}</p>
                    <p className="text-[11px] text-gray-400">
                      {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB • Click pentru a schimba
                    </p>
                  </div>
                ) : (
                  <div>
                    <p className="text-xs font-medium text-gray-200">
                      Drag &amp; drop match footage here, or <span className="text-emerald-400 underline">browse</span>
                    </p>
                    <p className="text-[11px] text-gray-500">
                      MP4, MOV, AVI (Chunked upload — până la 500+ MB)
                    </p>
                  </div>
                )}
              </div>
            ) : (
              <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-3 space-y-1.5">
                <label className="text-xs font-medium text-gray-300">YouTube Broadcast URL</label>
                <input
                  type="text"
                  value={youtubeUrl}
                  onChange={(e) => setYoutubeUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                  className="w-full bg-[#111827] border border-gray-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-500"
                />
              </div>
            )}

            {/* Echipe + Culori Auto-detect */}
            <div className="grid grid-cols-12 gap-2.5">
              <div className="col-span-7">
                <label className="text-[11px] text-gray-400 block mb-1">Nume Echipa 1</label>
                <input
                  type="text"
                  value={teamA}
                  onChange={(e) => setTeamA(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                />
              </div>
              <div className="col-span-5">
                <label className="text-[11px] text-gray-400 block mb-1">Culoare 1</label>
                <select
                  value={colorA}
                  onChange={(e) => setColorA(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                >
                  {COLOR_OPTIONS.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>

              <div className="col-span-7">
                <label className="text-[11px] text-gray-400 block mb-1">Nume Echipa 2</label>
                <input
                  type="text"
                  value={teamB}
                  onChange={(e) => setTeamB(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                />
              </div>
              <div className="col-span-5">
                <label className="text-[11px] text-gray-400 block mb-1">Culoare 2</label>
                <select
                  value={colorB}
                  onChange={(e) => setColorB(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                >
                  {COLOR_OPTIONS.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            </div>
          </div>

          <div className="space-y-2.5 pt-1">
            {errorMsg && (
              <div className="p-2.5 rounded-lg bg-red-500/10 border border-red-500/30 text-xs text-red-400">
                {errorMsg}
              </div>
            )}

            {isProcessing ? (
              <div className="bg-[#0B111E] border border-emerald-500/30 rounded-xl p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="flex items-center gap-2 text-emerald-400 font-medium">
                    <Loader2 className="w-4 h-4 animate-spin" />
                    {statusLabel}
                  </span>
                  <span className="font-bold text-white">{progress}%</span>
                </div>
                <div className="w-full bg-gray-800 rounded-full h-2 overflow-hidden">
                  <div
                    className="bg-emerald-500 h-2 rounded-full transition-all duration-300"
                    style={{ width: `${progress}%` }}
                  />
                </div>
              </div>
            ) : (
              <button
                type="button"
                onClick={handleStartPipeline}
                className="w-full bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-bold py-2.5 rounded-xl text-sm flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/15 transition cursor-pointer"
              >
                <Sparkles className="w-4 h-4" />
                <span>Pornește Analiza Tactică AI</span>
              </button>
            )}
          </div>
        </div>

        {/* Coloana Dreaptă (6 coloane): Sporturi, Modele AI, Interval Timp & Calibrare */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex flex-col justify-between space-y-3.5">
          <div className="space-y-3">
            <h2 className="text-sm font-semibold text-white">
              Sport, AI Model &amp; Calibration Settings
            </h2>

            {/* Diagrama 5 Etape */}
            <div className="grid grid-cols-5 gap-1.5 text-center">
              {[
                { step: "1. Input", sub: "FFmpeg Stream" },
                { step: "2. Vision", sub: modelName.split("/").pop().replace(".pt", "") },
                { step: "3. Cluster", sub: "CIELAB K-Means" },
                { step: "4. Radar", sub: "Homography 2D" },
                { step: "5. Gemini", sub: "Tactical AI" },
              ].map((s, idx) => (
                <div
                  key={idx}
                  className="bg-[#0B111E] border border-gray-800 rounded-lg p-2 flex flex-col justify-center"
                >
                  <div className="text-[10px] font-bold text-emerald-400">{s.step}</div>
                  <div className="text-[9px] text-gray-400 mt-0.5 leading-tight truncate">{s.sub}</div>
                </div>
              ))}
            </div>

            {/* Sport & Model Detecție */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div>
                <label className="text-[11px] text-gray-400 block mb-1">🏅 Sport Discipline (8 Sporturi)</label>
                <select
                  value={sport}
                  onChange={(e) => setSport(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                >
                  {SPORTS_LIST.map((sp) => (
                    <option key={sp} value={sp}>{sp}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-[11px] text-gray-400 block mb-1">🤖 Model Detecție (8 Modele)</label>
                <select
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                >
                  {MODELS_LIST.map((m) => (
                    <option key={m.value} value={m.value}>{m.label}</option>
                  ))}
                </select>
              </div>
            </div>

            {/* Tracker + Start + Durata */}
            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="text-[11px] text-gray-400 block mb-1">Algoritm Tracking</label>
                <select
                  value={trackerName}
                  onChange={(e) => setTrackerName(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                >
                  <option value="bytetrack.yaml">ByteTrack</option>
                  <option value="botsort.yaml">BoT-SORT</option>
                </select>
              </div>

              <div>
                <label className="text-[11px] text-gray-400 block mb-1">Start (sec)</label>
                <input
                  type="number"
                  min={0}
                  step={5}
                  value={startSec}
                  onChange={(e) => setStartSec(Number(e.target.value))}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                />
              </div>

              <div>
                <label className="text-[11px] text-gray-400 block mb-1">Durată (0 = tot)</label>
                <input
                  type="number"
                  min={0}
                  max={900}
                  step={10}
                  value={durationSec}
                  onChange={(e) => setDurationSec(Number(e.target.value))}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-2.5 py-1.5 text-xs text-white focus:outline-none focus:border-emerald-500"
                />
              </div>
            </div>
          </div>

          {/* Mod Calibrare Auto vs 4 Puncte */}
          <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="text-gray-400">
                📐 Calibrare Radar 2D:{" "}
                <strong className="text-emerald-400">
                  {calibrationConfig?.auto_homography === false
                    ? "🎯 4 Puncte + Optical Flow"
                    : "🤖 Automată (AI Pitch Keypoints)"}
                </strong>
              </span>
              <button
                type="button"
                onClick={() => onNavigate("calibration")}
                className="text-emerald-400 hover:underline font-medium cursor-pointer"
              >
                Schimbă / Calibrează →
              </button>
            </div>
            <div className="grid grid-cols-2 gap-2 pt-0.5">
              {[
                "Auto Scoreboard OCR",
                "Auto Close-up & Replay Filter",
              ].map((feat) => (
                <div key={feat} className="flex items-center gap-1.5 text-[11px] text-gray-300">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  <span>{feat}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Tabelul de Jos: Recent Analysis Sessions */}
      <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4">
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-sm font-semibold text-white">Recent Analysis Sessions</h2>
          <span className="text-xs text-gray-400">{sessions.length} saved sessions</span>
        </div>

        {sessions.length === 0 ? (
          <div className="text-center py-4 text-xs text-gray-500">
            Nu există încă nicio sesiune analizată. Încarcă un videoclip mai sus pentru a începe.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-gray-800 text-[11px] uppercase tracking-wider text-gray-400">
                  <th className="py-2 px-3">Session ID</th>
                  <th className="py-2 px-3">Match / Video Title</th>
                  <th className="py-2 px-3">Sport</th>
                  <th className="py-2 px-3">Status</th>
                  <th className="py-2 px-3 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60 text-xs">
                {sessions.map((s) => (
                  <tr key={s.session_id} className="hover:bg-gray-800/30 transition">
                    <td className="py-2 px-3 font-mono text-emerald-400">
                      {s.session_id}
                    </td>
                    <td className="py-2 px-3 font-medium text-gray-200">{s.label}</td>
                    <td className="py-2 px-3 uppercase text-gray-400">{s.sport || "Sport"}</td>
                    <td className="py-2 px-3">
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                        Completed
                      </span>
                    </td>
                    <td className="py-2 px-3 text-right">
                      <button
                        type="button"
                        onClick={async () => {
                          await onSelectSession(s.session_id);
                          onNavigate("radar");
                        }}
                        className="font-semibold text-emerald-400 hover:text-emerald-300 underline cursor-pointer"
                      >
                        View Analysis →
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}