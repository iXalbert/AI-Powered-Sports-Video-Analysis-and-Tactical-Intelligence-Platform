import React, { useState } from "react";
import { Gauge, Play, Download, Loader2 } from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
} from "recharts";
import {
  startBenchmarkJobApi,
  pollBenchmarkStatusApi,
  runGroundTruthEvalApi,
} from "../api";

const ALL_BENCH_MODELS = [
  "models/football_yolov8.pt",
  "models/basketball_yolov8.pt",
  "yolov8n.pt",
  "yolov8s.pt",
  "yolov8m.pt",
  "yolo11n.pt",
  "yolo11s.pt",
  "yolov5su.pt",
  "rtdetr-l.pt",
];

const SAMPLE_GT = JSON.stringify(
  [
    { timestamp_sec: 5, attacking_team: "Home Team", flank: "Dreapta" },
    { timestamp_sec: 14, attacking_team: "Away Team", flank: "Stânga" },
    { timestamp_sec: 22, attacking_team: "Home Team", flank: "Centru" },
  ],
  null,
  2
);

export default function ModelBenchmarking({ activeSessionData, onNavigate }) {
  const [selectedModels, setSelectedModels] = useState([
    "yolov8n.pt",
    "yolov8s.pt",
    "yolo11n.pt",
    "rtdetr-l.pt",
  ]);
  const [selectedTrackers, setSelectedTrackers] = useState([
    "bytetrack.yaml",
    "botsort.yaml",
  ]);

  const [selectedTeamMethods, setSelectedTeamMethods] = useState([
    "cielab",
    "siglip",
  ]);

  const [device, setDevice] = useState("cuda");
  const [maxFrames, setMaxFrames] = useState(90);

  const [benchResults, setBenchResults] = useState([]);
  const [benchProgress, setBenchProgress] = useState(0);
  const [benchMsg, setBenchMsg] = useState("");
  const [runningBench, setRunningBench] = useState(false);

  const [gtJson, setGtJson] = useState(SAMPLE_GT);
  const [gtResults, setGtResults] = useState(null);
  const [runningGt, setRunningGt] = useState(false);

  const toggleTeamMethod = (tm) => {
    setSelectedTeamMethods((prev) =>
      prev.includes(tm) ? prev.filter((x) => x !== tm) : [...prev, tm]
    );
  };


  if (!activeSessionData) {
    return (
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-10 space-y-3">
        <Gauge className="w-10 h-10 text-emerald-400 mx-auto" />
        <h2 className="text-lg font-bold text-white">Nicio sesiune selectată</h2>
        <p className="text-sm text-gray-400">
          Selectează o sesiune analizată pentru a rula benchmark-ul comparativ între modele și trackere.
        </p>
        <button
          onClick={() => onNavigate("dashboard")}
          className="mt-2 bg-emerald-500 text-gray-950 font-semibold text-xs px-4 py-2 rounded-lg cursor-pointer"
        >
          Mergi la Dashboard &amp; Ingest
        </button>
      </div>
    );
  }

  const sid = activeSessionData.session_id;

  const toggleModel = (m) => {
    setSelectedModels((prev) =>
      prev.includes(m) ? prev.filter((x) => x !== m) : [...prev, m]
    );
  };

  const toggleTracker = (t) => {
    setSelectedTrackers((prev) =>
      prev.includes(t) ? prev.filter((x) => x !== t) : [...prev, t]
    );
  };

  const handleRunBenchmark = async () => {
    if (!selectedModels.length || !selectedTrackers.length) {
      alert("Selectează cel puțin un model și un tracker.");
      return;
    }
    setRunningBench(true);
    setBenchProgress(5);
    setBenchMsg("Inițializare benchmark...");

    try {
      const { bench_id } = await startBenchmarkJobApi({
        sessionId: sid,
        models: selectedModels.join(","),
        trackers: selectedTrackers.join(","),
        teamMethods: selectedTeamMethods.join(","),
        devices: device,
        maxFrames,
      });

      const interval = setInterval(async () => {
        try {
          const st = await pollBenchmarkStatusApi(bench_id);
          setBenchProgress(st.progress || 0);
          setBenchMsg(st.message || "");

          if (st.status === "completed") {
            clearInterval(interval);
            setBenchResults(st.results || []);
            setRunningBench(false);
          } else if (st.status === "failed") {
            clearInterval(interval);
            setRunningBench(false);
            alert(st.error || "Eroare benchmark.");
          }
        } catch {
          clearInterval(interval);
          setRunningBench(false);
        }
      }, 1500);
    } catch (e) {
      setRunningBench(false);
      alert(e.message);
    }
  };

  const handleRunGtEval = async () => {
    setRunningGt(true);
    try {
      const res = await runGroundTruthEvalApi(sid, gtJson);
      setGtResults(res);
    } catch (e) {
      alert(e.message);
    } finally {
      setRunningGt(false);
    }
  };

  const handleExportCsv = () => {
    if (!benchResults.length) return;
    const keys = Object.keys(benchResults[0]);
    const csv = [
      keys.join(","),
      ...benchResults.map((r) => keys.map((k) => r[k]).join(",")),
    ].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `benchmark_${sid}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const perfChartData = benchResults.map((r) => ({
    name: `${r.model.split("/").pop().replace(".pt", "")} (${r.tracker})`,
    FPS: r.fps,
    Latency_ms: r.avg_latency_ms,
  }));

  const accuracyChartData = benchResults.map((r) => ({
    name: `${r.model.split("/").pop().replace(".pt", "")} (${r.tracker}/${r.team_method || "cielab"})`,
    Team_Consistency: r.team_consistency_pct,
    Ball_Recall: r.ball_recall_frames_pct,
    Players_Frame: r.avg_players_per_frame,
    Unique_IDs: r.unique_track_ids,
  }));


  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white tracking-tight">
            Evaluare Cantitativă &amp; Studiu de Ablație (Benchmarking)
          </h1>
          <p className="text-xs text-gray-400">
            Compară viteza (FPS), latența (ms), Silhouette Score CIELAB și stabilitatea tracking-ului.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={handleRunBenchmark}
            disabled={runningBench}
            className="flex items-center gap-2 bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-semibold text-xs px-4 py-2 rounded-lg transition cursor-pointer"
          >
            {runningBench ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            <span>{runningBench ? `${benchProgress}% — ${benchMsg}` : "🚀 Rulează Benchmark Comparativ"}</span>
          </button>

          <button
            onClick={handleExportCsv}
            disabled={!benchResults.length}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2 rounded-lg cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5 text-emerald-400" />
            <span>Export CSV</span>
          </button>
        </div>
      </div>

      {/* Selector Modele, Trackere, Hardware & Cadre */}
      <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
        <div className="lg:col-span-7">
          <div className="text-[11px] text-gray-400 mb-1.5">Modele de Detecție selectate:</div>
          <div className="flex flex-wrap gap-1.5">
            {ALL_BENCH_MODELS.map((m) => {
              const active = selectedModels.includes(m);
              return (
                <button
                  key={m}
                  type="button"
                  onClick={() => toggleModel(m)}
                  className={`px-2.5 py-1 rounded-md text-xs border cursor-pointer ${
                    active
                      ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300 font-semibold"
                      : "bg-[#0B111E] border-gray-800 text-gray-400"
                  }`}
                >
                  {m.split("/").pop()}
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-5 grid grid-cols-3 gap-2.5">
          <div>
            <label className="text-[11px] text-gray-400 block mb-1">Trackere</label>
            <div className="flex gap-1">
              {["bytetrack.yaml", "botsort.yaml"].map((t) => (
                <button
                  key={t}
                  type="button"
                  onClick={() => toggleTracker(t)}
                  className={`px-2 py-1 rounded text-[11px] border cursor-pointer ${
                    selectedTrackers.includes(t)
                      ? "bg-blue-500/20 border-blue-500/40 text-blue-300 font-semibold"
                      : "bg-[#0B111E] border-gray-800 text-gray-400"
                  }`}
                >
                  {t.replace(".yaml", "")}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="text-[11px] text-gray-400 block mb-1">Hardware</label>
            <select
              value={device}
              onChange={(e) => setDevice(e.target.value)}
              className="w-full bg-[#0B111E] border border-gray-700 rounded-md px-2 py-1 text-xs text-white"
            >
              <option value="cuda">CUDA (Colab GPU)</option>
              <option value="mps">MPS (Mac Silicon)</option>
              <option value="cpu">CPU</option>
            </select>
          </div>

          <div>
            <label className="text-[11px] text-gray-400 block mb-1">Cadre evaluate</label>
            <select
              value={maxFrames}
              onChange={(e) => setMaxFrames(Number(e.target.value))}
              className="w-full bg-[#0B111E] border border-gray-700 rounded-md px-2 py-1 text-xs text-white"
            >
              <option value={60}>60 cadre</option>
              <option value={90}>90 cadre</option>
              <option value={120}>120 cadre</option>
              <option value={180}>180 cadre</option>
            </select>
          </div>
        </div>
      </div>

      {/* 2 Grafice Dinamice Comparative (Recharts) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Grafic 1: FPS vs Latență */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">
            1. Viteză Inferență (FPS) vs Latență Medie (ms)
          </h2>

          {perfChartData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-gray-500 bg-[#0B111E] rounded-xl border border-gray-800">
              Apasă „Rulează Benchmark Comparativ” pentru graficul interactiv FPS / Latență.
            </div>
          ) : (
            <div className="h-56 w-full bg-[#0B111E] rounded-xl p-3 border border-gray-800">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={perfChartData} layout="vertical" margin={{ left: 10, right: 15 }}>
                  <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                  <XAxis type="number" tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={115}
                    tick={{ fontSize: 10, fill: "#E5E7EB" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#111827",
                      borderColor: "#374151",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="FPS" name="FPS (mai mare = mai bun)" fill="#10B981" radius={[0, 4, 4, 0]} />
                  <Bar dataKey="Latency_ms" name="Latență (ms)" fill="#F59E0B" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Grafic 2: Stabilitate Tracking, Team Consistency % & Ball Recall % */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
          <h2 className="text-sm font-semibold text-white">
            2. Consistență Echipe (%), Ball Recall (%) &amp; Stabilitate ID
          </h2>

          {accuracyChartData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-gray-500 bg-[#0B111E] rounded-xl border border-gray-800">
              Rezultatele de acuratețe și stabilitate a ID-urilor vor apărea dinamic aici.
            </div>
          ) : (
            <div className="h-56 w-full bg-[#0B111E] rounded-xl p-3 border border-gray-800">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={accuracyChartData} layout="vertical" margin={{ left: 10, right: 15 }}>
                  <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                  <XAxis type="number" tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={115}
                    tick={{ fontSize: 10, fill: "#E5E7EB" }}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#111827",
                      borderColor: "#374151",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="Team_Consistency" name="Team Consistency %" fill="#3B82F6" radius={[0, 4, 4, 0]} />
                  <Bar dataKey="Ball_Recall" name="Ball Recall %" fill="#8B5CF6" radius={[0, 4, 4, 0]} />
                  <Bar dataKey="Unique_IDs" name="ID-uri Unice" fill="#EC4899" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
      </div>

      {/* Evaluare Ground-Truth Evenimente + Tabel Detaliat */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-white">
              Evaluare Ground-Truth Evenimente (F1-Score)
            </h2>
            <button
              onClick={handleRunGtEval}
              disabled={runningGt}
              className="bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-400 text-xs font-semibold px-3 py-1 rounded-lg cursor-pointer"
            >
              {runningGt ? "Evaluating..." : "Evaluate JSON"}
            </button>
          </div>

          <textarea
            rows={4}
            value={gtJson}
            onChange={(e) => setGtJson(e.target.value)}
            className="w-full bg-[#0B111E] border border-gray-800 rounded-lg p-2.5 text-xs font-mono text-gray-300 focus:outline-none focus:border-emerald-500"
          />

          {gtResults && (
            <div className="grid grid-cols-4 gap-2 bg-[#0B111E] border border-emerald-500/30 rounded-xl p-2.5 text-center">
              <div>
                <div className="text-[10px] text-gray-400">Precision</div>
                <div className="text-sm font-bold text-emerald-400">{gtResults.precision_pct}%</div>
              </div>
              <div>
                <div className="text-[10px] text-gray-400">Recall</div>
                <div className="text-sm font-bold text-blue-400">{gtResults.recall_pct}%</div>
              </div>
              <div>
                <div className="text-[10px] text-gray-400">F1-Score</div>
                <div className="text-sm font-bold text-white">{gtResults.f1_score_pct}%</div>
              </div>
              <div>
                <div className="text-[10px] text-gray-400">Eroare Timp</div>
                <div className="text-sm font-bold text-amber-400">{gtResults.mean_timestamp_error_sec}s</div>
              </div>
            </div>
          )}
        </div>

        <div className="lg:col-span-7 bg-[#111827] border border-gray-800/80 rounded-xl p-4 overflow-x-auto">
          <h2 className="text-sm font-semibold text-white mb-2">
            Tabel Comparativ Metrici (Studiu de Ablație)
          </h2>
          {benchResults.length === 0 ? (
            <p className="text-xs text-gray-500 py-8 text-center">
              Niciun rezultat încă. Rulează benchmark-ul pentru a popula tabelul.
            </p>
          ) : (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-gray-800 text-[11px] text-gray-400 uppercase">
                  <th className="py-2 px-2">Model</th>
                  <th className="py-2 px-2">Tracker</th>
                  <th className="py-2 px-2">Team Clf</th>
                  <th className="py-2 px-2">FPS</th>
                  <th className="py-2 px-2">Latency</th>
                  <th className="py-2 px-2">Players/Fr</th>
                  <th className="py-2 px-2">Ball Recall</th>
                  <th className="py-2 px-2">Silhouette</th>
                  <th className="py-2 px-2">Consistency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/60">
                {benchResults.map((r, i) => (
                  <tr key={i} className="hover:bg-gray-800/30">
                    <td className="py-2 px-2 font-mono text-emerald-400">{r.model.split("/").pop()}</td>
                    <td className="py-2 px-2">{r.tracker}</td>
                    <td className="py-2 px-2 font-mono text-blue-300">{r.team_method || "cielab"}</td>
                    <td className="py-2 px-2 font-bold text-white">{r.fps}</td>
                    <td className="py-2 px-2">{r.avg_latency_ms} ms</td>
                    <td className="py-2 px-2">{r.avg_players_per_frame}</td>
                    <td className="py-2 px-2">{r.ball_recall_frames_pct}%</td>
                    <td className="py-2 px-2">{r.team_silhouette_score}</td>
                    <td className="py-2 px-2 font-semibold text-emerald-400">{r.team_consistency_pct}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}