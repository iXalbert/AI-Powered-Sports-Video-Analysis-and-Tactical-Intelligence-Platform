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
  getJobStatusApi,
  getSessionResultsApi,
} from "../api";

const SPORTS = [
  "Fotbal (Football)",
  "Baschet (Basketball)",
  "Handbal (Handball)",
  "Volei (Volleyball)",
  "Tenis (Tennis)",
  "Rugby (Rugby)",
  "Hochei pe gheață (Ice Hockey)",
];

const MODELS = [
  { value: "models/football_yolov8.pt", label: "Football Fine-Tuned (YOLOv8)" },
  { value: "yolo11n.pt", label: "YOLO11n (Fast Real-Time)" },
  { value: "yolov8n.pt", label: "YOLOv8n (Baseline)" },
  { value: "yolov8s.pt", label: "YOLOv8s (Balanced)" },
  { value: "rtdetr-l.pt", label: "RT-DETR-L (Transformer)" },
];

export default function DashboardIngest({
  sessions,
  onSelectSession,
  onAnalysisComplete,
  onNavigate,
  backendOnline,
}) {
  const [sourceTab, setSourceTab] = useState("upload");
  const [selectedFile, setSelectedFile] = useState(null);
  const [youtubeUrl, setYoutubeUrl] = useState("");
  const [sport, setSport] = useState(SPORTS[0]);
  const [modelName, setModelName] = useState(MODELS[0].value);
  const [trackerName, setTrackerName] = useState("bytetrack.yaml");
  const [teamA, setTeamA] = useState("Auto (Tabela Scor)");
  const [teamB, setTeamB] = useState("Auto (Tabela Scor)");
  const [startSec, setStartSec] = useState(0);
  const [durationSec, setDurationSec] = useState(0);

  // Parametri UI din mockup (Slidere vizuale - conectare backend în etapa următoare)
  const [confThresh, setConfThresh] = useState(0.35);
  const [iouThresh, setIouThresh] = useState(0.45);
  const [frameSkip, setFrameSkip] = useState(0);

  const [isRunning, setIsRunning] = useState(false);
  const [statusLabel, setStatusLabel] = useState("");
  const [progress, setProgress] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");

  const fileInputRef = useRef(null);

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files?.[0]) {
      setSelectedFile(e.dataTransfer.files[0]);
      setSourceTab("upload");
    }
  };

  const handleStartPipeline = async () => {
    if (!backendOnline) {
      setErrorMsg("Backend-ul FastAPI nu este conectat. Verifică URL-ul din colțul din stânga jos.");
      return;
    }
    if (sourceTab === "upload" && !selectedFile) {
      setErrorMsg("Selectează un fișier video MP4/AVI/MOV.");
      return;
    }
    if (sourceTab === "youtube" && !youtubeUrl.trim()) {
      setErrorMsg("Introdu un link YouTube valid.");
      return;
    }

    setErrorMsg("");
    setIsRunning(true);
    setProgress(0);

    try {
      let fileId = null;
      if (sourceTab === "upload" && selectedFile) {
        setStatusLabel("Se încarcă videoclipul pe server (pachete 5 MB)...");
        fileId = await uploadVideoChunked(selectedFile, (pct) => setProgress(pct));
      }

      setStatusLabel("Se inițializează pipeline-ul AI...");
      setProgress(5);

      const startRes = await startAnalysisApi({
        file_id: fileId,
        original_filename: selectedFile?.name || "YouTube Clip",
        youtube_url: sourceTab === "youtube" ? youtubeUrl.trim() : "",
        team_a: teamA,
        team_b: teamB,
        sport,
        start_sec: startSec,
        duration_sec: durationSec,
        model_name: modelName,
        tracker_name: trackerName,
        homography_json: JSON.stringify({ auto_homography: true }),
      });

      const sid = startRes.session_id;

      const poll = setInterval(async () => {
        try {
          const st = await getJobStatusApi(sid);
          setProgress(st.progress || 10);
          setStatusLabel(`Procesare AI: ${st.status.toUpperCase()} (${st.progress || 0}%)`);

          if (st.status === "completed") {
            clearInterval(poll);
            const fullResult = await getSessionResultsApi(sid);
            setIsRunning(false);
            onAnalysisComplete(fullResult);
          } else if (st.status === "failed") {
            clearInterval(poll);
            setIsRunning(false);
            setErrorMsg(`Eroare pipeline: ${st.error || "Eroare necunoscută"}`);
          }
        } catch (err) {
          clearInterval(poll);
          setIsRunning(false);
          setErrorMsg(`Conexiune pierdută în timpul procesării: ${err.message}`);
        }
      }, 2000);
    } catch (err) {
      setIsRunning(false);
      setErrorMsg(err.message);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Video Ingest & Project Setup
          </h1>
          <p className="text-sm text-gray-400 mt-0.5">
            Upload match footage or import YouTube video to initiate computer vision player tracking & tactical analytics pipeline
          </p>
        </div>
        <button
          onClick={() => {
            setSelectedFile(null);
            setYoutubeUrl("");
            setErrorMsg("");
          }}
          className="flex items-center gap-2 bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-semibold px-4 py-2.5 rounded-lg text-sm transition cursor-pointer"
        >
          <span>+ New Analysis Session</span>
        </button>
      </div>

      {/* 4 KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex items-center gap-4">
          <div className="w-11 h-11 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
            <Layers className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs text-gray-400">Total Processed Matches</p>
            <p className="text-2xl font-bold text-white">{sessions.length}</p>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex items-center gap-4">
          <div className="w-11 h-11 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
            <Clock className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs text-gray-400">Avg. Processing Speed</p>
            <p className="text-2xl font-bold text-white">1.2x Realtime</p>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex items-center gap-4">
          <div className="w-11 h-11 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400">
            <Cpu className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs text-gray-400">Models Deployed</p>
            <p className="text-lg font-bold text-white">YOLOv8/11 + ByteTrack</p>
          </div>
        </div>

        <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex items-center gap-4">
          <div className="w-11 h-11 rounded-lg bg-purple-500/10 border border-purple-500/20 flex items-center justify-center text-purple-400">
            <HardDrive className="w-5 h-5" />
          </div>
          <div>
            <p className="text-xs text-gray-400">Cloud Sync</p>
            <p className="text-lg font-bold text-white">Firebase Firestore</p>
          </div>
        </div>
      </div>

      {/* Main 2 Columns */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Ingest Match Video */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-4">
            <h2 className="text-base font-semibold text-white">Ingest Match Video</h2>

            <div className="grid grid-cols-2 bg-[#0B111E] p-1 rounded-lg border border-gray-800">
              <button
                onClick={() => setSourceTab("upload")}
                className={`flex items-center justify-center gap-2 py-2 rounded-md text-xs font-medium transition cursor-pointer ${
                  sourceTab === "upload"
                    ? "bg-[#1F2937] text-white shadow"
                    : "text-gray-400 hover:text-gray-200"
                }`}
              >
                <UploadCloud className="w-4 h-4 text-emerald-400" />
                Upload Video File
              </button>
              <button
                onClick={() => setSourceTab("youtube")}
                className={`flex items-center justify-center gap-2 py-2 rounded-md text-xs font-medium transition cursor-pointer ${
                  sourceTab === "youtube"
                    ? "bg-[#1F2937] text-white shadow"
                    : "text-gray-400 hover:text-gray-200"
                }`}
              >
                 <PlaySquare className="w-4 h-4 text-red-400" />
                YouTube Link
              </button>
            </div>

            {sourceTab === "upload" ? (
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className="border-2 border-dashed border-emerald-500/40 hover:border-emerald-400 bg-emerald-500/5 rounded-xl p-8 text-center cursor-pointer transition flex flex-col items-center justify-center min-h-[190px]"
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="video/mp4,video/avi,video/mov"
                  className="hidden"
                  onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
                />
                {selectedFile ? (
                  <div className="space-y-1">
                    <FileVideo className="w-10 h-10 text-emerald-400 mx-auto mb-2" />
                    <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
                    <p className="text-xs text-emerald-400">
                      {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB — pregătit pentru upload chunked (5 MB/pachet)
                    </p>
                  </div>
                ) : (
                  <>
                    <UploadCloud className="w-10 h-10 text-gray-400 mb-3" />
                    <p className="text-sm font-medium text-gray-200">
                      Drag & drop match video file here or click to browse
                    </p>
                    <p className="text-xs text-gray-500 mt-1">
                      MP4, AVI, MOV up to 1GB (Chunked Streaming Upload)
                    </p>
                  </>
                )}
              </div>
            ) : (
              <div className="space-y-2 py-6">
                <label className="text-xs text-gray-400">Paste YouTube Match / Highlight URL</label>
                <input
                  type="text"
                  value={youtubeUrl}
                  onChange={(e) => setYoutubeUrl(e.target.value)}
                  placeholder="https://www.youtube.com/watch?v=..."
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3.5 py-2.5 text-sm text-white focus:outline-none focus:border-emerald-500"
                />
              </div>
            )}
          </div>

          <div className="grid grid-cols-2 gap-3 pt-2">
            <div>
              <label className="text-xs text-gray-400 block mb-1">Start Second</label>
              <input
                type="number"
                min={0}
                value={startSec}
                onChange={(e) => setStartSec(Number(e.target.value))}
                className="w-full bg-[#0B111E] border border-gray-800 rounded-lg px-3 py-2 text-sm text-white"
              />
            </div>
            <div>
              <label className="text-xs text-gray-400 block mb-1">Duration (0 = full clip)</label>
              <input
                type="number"
                min={0}
                value={durationSec}
                onChange={(e) => setDurationSec(Number(e.target.value))}
                className="w-full bg-[#0B111E] border border-gray-800 rounded-lg px-3 py-2 text-sm text-white"
              />
            </div>
          </div>
        </div>

        {/* Right: Pipeline Processing Parameters */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 flex flex-col justify-between space-y-4">
          <div className="space-y-4">
            <h2 className="text-base font-semibold text-white">Pipeline Processing Parameters</h2>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="text-xs text-gray-400 block mb-1">Sport</label>
                <select
                  value={sport}
                  onChange={(e) => setSport(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:border-emerald-500 focus:outline-none"
                >
                  {SPORTS.map((s) => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </select>
              </div>

              <div>
                <label className="text-xs text-gray-400 block mb-1">Model Selection</label>
                <select
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white focus:border-emerald-500 focus:outline-none"
                >
                  {MODELS.map((m) => (
                    <option key={m.value} value={m.value}>{m.label}</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
              <div>
                <label className="text-xs text-gray-400 block mb-1">Tracker</label>
                <select
                  value={trackerName}
                  onChange={(e) => setTrackerName(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white"
                >
                  <option value="bytetrack.yaml">ByteTrack</option>
                  <option value="botsort.yaml">BoT-SORT</option>
                </select>
              </div>
              <div>
                <label className="text-xs text-gray-400 block mb-1">Team 1</label>
                <input
                  type="text"
                  value={teamA}
                  onChange={(e) => setTeamA(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white"
                />
              </div>
              <div>
                <label className="text-xs text-gray-400 block mb-1">Team 2</label>
                <input
                  type="text"
                  value={teamB}
                  onChange={(e) => setTeamB(e.target.value)}
                  className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 pt-1 text-xs text-gray-300">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>Multi-Player Box & ID Tracking</span>
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>Scoreboard OCR & Team Clustering</span>
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>2D Pitch Homography Radar</span>
              </div>
              <div className="flex items-center gap-2">
                <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                <span>Multimodal Gemini AI Report</span>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-3 pt-1">
              <div>
                <div className="flex justify-between text-[11px] text-gray-400 mb-1">
                  <span>Confidence</span>
                  <span className="text-emerald-400 font-medium">{confThresh}</span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={confThresh}
                  onChange={(e) => setConfThresh(e.target.value)}
                  className="w-full accent-emerald-500"
                />
              </div>
              <div>
                <div className="flex justify-between text-[11px] text-gray-400 mb-1">
                  <span>IoU Threshold</span>
                  <span className="text-emerald-400 font-medium">{iouThresh}</span>
                </div>
                <input
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={iouThresh}
                  onChange={(e) => setIouThresh(e.target.value)}
                  className="w-full accent-emerald-500"
                />
              </div>
              <div>
                <div className="flex justify-between text-[11px] text-gray-400 mb-1">
                  <span>Frame Skip</span>
                  <span className="text-emerald-400 font-medium">{frameSkip === 0 ? "None" : frameSkip}</span>
                </div>
                <input
                  type="range"
                  min="0"
                  max="5"
                  step="1"
                  value={frameSkip}
                  onChange={(e) => setFrameSkip(Number(e.target.value))}
                  className="w-full accent-emerald-500"
                />
              </div>
            </div>
          </div>

          {errorMsg && (
            <div className="bg-red-500/10 border border-red-500/30 text-red-300 text-xs px-3 py-2 rounded-lg">
              {errorMsg}
            </div>
          )}

          {isRunning ? (
            <div className="space-y-2 bg-[#0B111E] border border-emerald-500/30 p-3.5 rounded-xl">
              <div className="flex items-center justify-between text-xs">
                <span className="text-emerald-400 font-medium flex items-center gap-2">
                  <Loader2 className="w-4 h-4 animate-spin" />
                  {statusLabel}
                </span>
                <span className="text-white font-bold">{progress}%</span>
              </div>
              <div className="w-full bg-gray-800 rounded-full h-2 overflow-hidden">
                <div
                  className="bg-emerald-500 h-2 transition-all duration-300"
                  style={{ width: `${progress}%` }}
                />
              </div>
            </div>
          ) : (
            <button
              onClick={handleStartPipeline}
              className="w-full bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-bold py-3 rounded-xl flex items-center justify-center gap-2 shadow-lg shadow-emerald-500/20 transition cursor-pointer"
            >
              <Sparkles className="w-4 h-4" />
              <span>Start AI Analysis Pipeline</span>
            </button>
          )}
        </div>
      </div>

      {/* Bottom Table: Recent Analysis Sessions */}
      <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-5">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-base font-semibold text-white">Recent Analysis Sessions</h2>
          <span className="text-xs text-gray-400">
            Sincronizat cu Backend & Firebase Firestore
          </span>
        </div>

        {sessions.length === 0 ? (
          <p className="text-sm text-gray-500 py-6 text-center">
            Nicio sesiune analizată încă. Încarcă un videoclip mai sus sau conectează backend-ul.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-gray-800 text-xs text-gray-400">
                  <th className="py-3 px-3 font-medium">Match / Session Name</th>
                  <th className="py-3 px-3 font-medium">Session ID</th>
                  <th className="py-3 px-3 font-medium">Sport</th>
                  <th className="py-3 px-3 font-medium">Status</th>
                  <th className="py-3 px-3 font-medium text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60 text-sm">
                {sessions.map((s) => (
                  <tr key={s.session_id} className="hover:bg-gray-800/30 transition">
                    <td className="py-3 px-3 font-medium text-white">
                      {s.label || s.video_title}
                    </td>
                    <td className="py-3 px-3 text-xs font-mono text-gray-400">
                      {s.session_id}
                    </td>
                    <td className="py-3 px-3 text-gray-300">
                      {s.sport || "Football"}
                    </td>
                    <td className="py-3 px-3">
                      <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-400 border border-emerald-500/20">
                        Completed
                      </span>
                    </td>
                    <td className="py-3 px-3 text-right space-x-3 text-xs font-medium">
                      <button
                        onClick={() => {
                          onSelectSession(s.session_id);
                          onNavigate("radar");
                        }}
                        className="text-emerald-400 hover:text-emerald-300 cursor-pointer"
                      >
                        View Analysis
                      </button>
                      <button
                        onClick={() => {
                          onSelectSession(s.session_id);
                          onNavigate("report");
                        }}
                        className="text-gray-300 hover:text-white cursor-pointer"
                      >
                        Report
                      </button>
                      <button
                        onClick={() => {
                          onSelectSession(s.session_id);
                          onNavigate("benchmark");
                        }}
                        className="text-gray-400 hover:text-white cursor-pointer"
                      >
                        Benchmark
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