import React, { useState } from "react";
import {
  Gauge,
  Play,
  Download,
  Loader2,
  CheckCircle2,
  Activity,
} from "lucide-react";
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
  Legend,
  LineChart,
  Line,
} from "recharts";
import { runBenchmarkApi, runGroundTruthEvalApi } from "../api";

const SAMPLE_GT = JSON.stringify(
  {
    events: [
      { timestamp_sec: 5, type: "shot" },
      { timestamp_sec: 14, type: "possession_change" },
      { timestamp_sec: 22, type: "shot" },
    ],
  },
  null,
  2
);

const PR_CURVE_DEMO = [
  { recall: 0.0, yolo11: 1.0, yolov8: 1.0, rtdetr: 1.0 },
  { recall: 0.2, yolo11: 0.98, yolov8: 0.95, rtdetr: 0.91 },
  { recall: 0.4, yolo11: 0.95, yolov8: 0.91, rtdetr: 0.84 },
  { recall: 0.6, yolo11: 0.91, yolov8: 0.85, rtdetr: 0.75 },
  { recall: 0.8, yolo11: 0.82, yolov8: 0.72, rtdetr: 0.56 },
  { recall: 1.0, yolo11: 0.45, yolov8: 0.35, rtdetr: 0.22 },
];

export default function ModelBenchmarking({ activeSessionData, onNavigate }) {
  const [benchData, setBenchData] = useState(activeSessionData?.benchmark || null);
  const [gtJson, setGtJson] = useState(SAMPLE_GT);
  const [gtResults, setGtResults] = useState(null);
  const [runningBench, setRunningBench] = useState(false);
  const [runningGt, setRunningGt] = useState(false);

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
  const rows = benchData?.comparison_rows || [];

  const chartData = rows.map((r) => ({
    name: `${r.model_name.replace(".pt", "")} (${r.tracker_name.replace(".yaml", "")})`,
    FPS: r.fps,
    Latency_ms: r.latency_ms,
    Stability: r.tracking_stability_pct,
  }));

  const handleRunBenchmark = async () => {
    setRunningBench(true);
    try {
      const res = await runBenchmarkApi(sid);
      setBenchData(res);
    } catch (e) {
      alert(e.message);
    } finally {
      setRunningBench(false);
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
    if (!rows.length) return;
    const header = "Model,Tracker,Device,FPS,Latency_ms,Total_Detections,Unique_IDs,Stability_pct\n";
    const body = rows
      .map(
        (r) =>
          `${r.model_name},${r.tracker_name},${r.device},${r.fps},${r.latency_ms},${r.total_detections},${r.unique_track_ids},${r.tracking_stability_pct}`
      )
      .join("\n");
    const blob = new Blob([header + body], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `benchmark_${sid}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Model Benchmarking &amp; Ground-Truth Evaluation
          </h1>
          <p className="text-xs text-gray-400 mt-0.5">
            Hardware &amp; Model FPS • Detection Accuracy • Tracking Stability • Event Matching
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={handleRunBenchmark}
            disabled={runningBench}
            className="flex items-center gap-2 bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-semibold text-xs px-4 py-2.5 rounded-lg transition cursor-pointer"
          >
            {runningBench ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
            <span>{runningBench ? "Running Benchmark..." : "Run New Benchmark Job"}</span>
          </button>

          <button
            onClick={handleExportCsv}
            disabled={!rows.length}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2.5 rounded-lg cursor-pointer disabled:opacity-40"
          >
            <Download className="w-3.5 h-3.5 text-emerald-400" />
            <span>Export Benchmark CSV</span>
          </button>
        </div>
      </div>

      {/* Top Row: Throughput & Latency (Left) + Tracker Stability (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 6 Cols: Model Throughput & Latency Comparison */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Model Throughput &amp; Latency Comparison (FPS vs ms/frame)
            </h2>
            <span className="text-[11px] text-emerald-400 font-mono">
              {benchData?.hardware_device || "CPU / MPS / CUDA"}
            </span>
          </div>

          {chartData.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-gray-500 bg-[#0B111E] rounded-xl border border-gray-800">
              Apasă „Run New Benchmark Job” pentru a compara YOLOv8n, YOLO11n și ByteTrack/BoT-SORT pe acest clip.
            </div>
          ) : (
            <div className="h-60 w-full bg-[#0B111E] rounded-xl p-3 border border-gray-800">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                  <XAxis dataKey="name" tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                  <YAxis tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", fontSize: "12px" }}
                  />
                  <Legend wrapperStyle={{ fontSize: "11px" }} />
                  <Bar dataKey="FPS" fill="#10B981" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Latency_ms" name="Latency (ms)" fill="#F59E0B" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        {/* Right 6 Cols: Tracker ID Stability & Ball Recall */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <h2 className="text-base font-semibold text-white">
            Tracker ID Consistency &amp; Ball Detection Recall
          </h2>

          {rows.length === 0 ? (
            <div className="h-56 flex items-center justify-center text-xs text-gray-500 bg-[#0B111E] rounded-xl border border-gray-800">
              Metricile de stabilitate a ID-urilor și detecție minge apar după rularea benchmark-ului.
            </div>
          ) : (
            <div className="space-y-3">
              {rows.map((r, i) => (
                <div
                  key={i}
                  className="bg-[#0B111E] border border-gray-800 rounded-xl p-3.5 space-y-2"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-semibold text-white">
                      {r.model_name} + {r.tracker_name}
                    </span>
                    <span className="text-emerald-400 font-bold">
                      Stability: {r.tracking_stability_pct}%
                    </span>
                  </div>
                  <div className="w-full h-2 bg-gray-800 rounded-full overflow-hidden">
                    <div
                      className="bg-emerald-500 h-2 rounded-full"
                      style={{ width: `${Math.min(100, r.tracking_stability_pct)}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-gray-400">
                    <span>Unique IDs: {r.unique_track_ids}</span>
                    <span>Ball Detections: {r.ball_detections}</span>
                    <span>Speed: {r.fps} FPS</span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Bottom Row: Ground-Truth Evaluation Matrix (Left) + Precision-Recall Curve (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 6 Cols: Ground-Truth Event Evaluation Matrix */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Ground-Truth Event Evaluation Matrix
            </h2>
            <button
              onClick={handleRunGtEval}
              disabled={runningGt}
              className="bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-400 text-xs font-semibold px-3 py-1.5 rounded-lg cursor-pointer"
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
            <div className="grid grid-cols-3 gap-3 bg-[#0B111E] border border-emerald-500/30 rounded-xl p-3 text-center">
              <div>
                <div className="text-[11px] text-gray-400">Precision</div>
                <div className="text-lg font-bold text-emerald-400">{gtResults.precision_pct}%</div>
              </div>
              <div>
                <div className="text-[11px] text-gray-400">Recall</div>
                <div className="text-lg font-bold text-blue-400">{gtResults.recall_pct}%</div>
              </div>
              <div>
                <div className="text-[11px] text-gray-400">F1-Score</div>
                <div className="text-lg font-bold text-white">{gtResults.f1_score_pct}%</div>
              </div>
            </div>
          )}
        </div>

        {/* Right 6 Cols: Precision-Recall Curve & Error Analysis (Placeholder Faza 2) */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Precision-Recall Curve &amp; Error Analysis
            </h2>
            <span className="text-[10px] px-2 py-0.5 rounded bg-gray-800 text-gray-400">
              Preview Faza 2
            </span>
          </div>

          <div className="h-52 w-full bg-[#0B111E] rounded-xl p-3 border border-gray-800">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={PR_CURVE_DEMO}>
                <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                <XAxis dataKey="recall" tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                <YAxis tick={{ fontSize: 10, fill: "#9CA3AF" }} />
                <Tooltip
                  contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", fontSize: "12px" }}
                />
                <Legend wrapperStyle={{ fontSize: "11px" }} />
                <Line type="monotone" dataKey="yolo11" name="YOLO11" stroke="#10B981" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="yolov8" name="YOLOv8" stroke="#3B82F6" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="rtdetr" name="RT-DETR" stroke="#F59E0B" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}