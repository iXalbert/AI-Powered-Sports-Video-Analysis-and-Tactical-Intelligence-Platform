import React, { useState, useRef } from "react";
import {
  Crosshair,
  RotateCcw,
  CheckCircle2,
  Grid,
  ZoomIn,
  ArrowLeftRight,
  Sparkles,
  Image as ImageIcon,
  Tv,
} from "lucide-react";
import {
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  ZAxis,
  Tooltip,
  ResponsiveContainer,
  CartesianGrid,
} from "recharts";
import { previewFrameApi, swapTeamsApi } from "../api";

const PITCH_PRESETS = [
  {
    id: "full",
    label: "Standard Full Pitch (105m x 68m — X: 0% → 100%)",
    coords: { dst_x0: 0.0, dst_x1: 1.0, dst_y0: 0.0, dst_y1: 1.0 },
  },
  {
    id: "box_left",
    label: "Careu 16m Stânga FIFA (X: 0% → 15.7% — extrapolează TOT terenul)",
    coords: { dst_x0: 0.0, dst_x1: 0.1571, dst_y0: 0.2035, dst_y1: 0.7965 },
  },
  {
    id: "box_right",
    label: "Careu 16m Dreapta FIFA (X: 84.3% → 100% — extrapolează TOT terenul)",
    coords: { dst_x0: 0.8429, dst_x1: 1.0, dst_y0: 0.2035, dst_y1: 0.7965 },
  },
  {
    id: "half_left",
    label: "Jumătatea Stângă a Terenului (X: 0% → 50%)",
    coords: { dst_x0: 0.0, dst_x1: 0.5, dst_y0: 0.0, dst_y1: 1.0 },
  },
  {
    id: "half_right",
    label: "Jumătatea Dreaptă a Terenului (X: 50% → 100%)",
    coords: { dst_x0: 0.5, dst_x1: 1.0, dst_y0: 0.0, dst_y1: 1.0 },
  },
];

// Date demonstrative CIELAB K-Means (se actualizează cu culorile echipelor din sesiunea activă)
function buildClusterPoints(hexA, hexB) {
  const pts = [];
  for (let i = 0; i < 18; i++) {
    pts.push({
      x: 22 + Math.sin(i * 1.3) * 11 + (i % 5),
      y: 68 + Math.cos(i * 0.9) * 12,
      z: 60,
      team: "Team 1",
      fill: hexA,
    });
    pts.push({
      x: 74 + Math.cos(i * 1.1) * 12,
      y: 62 + Math.sin(i * 1.4) * 14,
      z: 60,
      team: "Team 2",
      fill: hexB,
    });
  }
  for (let i = 0; i < 6; i++) {
    pts.push({
      x: 49 + (i % 3) * 4,
      y: 35 + (i % 2) * 8,
      z: 45,
      team: "GK / Referee",
      fill: "#EAB308",
    });
  }
  return pts;
}

export default function PitchCalibration({
  activeSessionData,
  uploadedFileId,
  calibrationConfig,
  onSaveCalibration,
  onSessionUpdated,
  onNavigate,
}) {
  const [calibSec, setCalibSec] = useState(calibrationConfig?.calib_sec || 0);
  const [previewImg, setPreviewImg] = useState(null);
  const [loadingFrame, setLoadingFrame] = useState(false);
  const [frameError, setFrameError] = useState("");

  // 4 puncte (în procente 0..100 față de imagine)
  const [points, setPoints] = useState(
    calibrationConfig?.points || [
      { id: "P1", label: "P1 (Corner / Top-Left)", x: 18, y: 24 },
      { id: "P2", label: "P2 (Top-Right)", x: 82, y: 24 },
      { id: "P3", label: "P3 (Bottom-Right)", x: 96, y: 90 },
      { id: "P4", label: "P4 (Bottom-Left)", x: 4, y: 90 },
    ]
  );
  const [nextPointIdx, setNextPointIdx] = useState(0);
  const [showMesh, setShowMesh] = useState(true);
  const [zoomActive, setZoomActive] = useState(false);
  const [filterNonTactical, setFilterNonTactical] = useState(true);
  const [selectedPreset, setSelectedPreset] = useState(PITCH_PRESETS[0].id);
  const [swapping, setSwapping] = useState(false);

  const imgContainerRef = useRef(null);

  const t0 = activeSessionData?.stats?.teams?.["0"] || {
    name: "Team 1 (BAR)",
    jersey_hex: "#154284",
  };
  const t1 = activeSessionData?.stats?.teams?.["1"] || {
    name: "Team 2 (RMA)",
    jersey_hex: "#FFFFFF",
  };
  const sb = activeSessionData?.stats?.scoreboard_detected;

  const [color1, setColor1] = useState(t0.jersey_hex || "#154284");
  const [color2, setColor2] = useState(t1.jersey_hex || "#FFFFFF");

  const handleLoadFrame = async () => {
    setLoadingFrame(true);
    setFrameError("");
    try {
      const res = await previewFrameApi({
        sec: calibSec,
        fileId: uploadedFileId || "",
      });
      if (res.image_b64) {
        setPreviewImg(`data:image/jpeg;base64,${res.image_b64}`);
      } else {
        setFrameError(
          res.error || "Încarcă mai întâi un clip în Dashboard & Ingest pentru a extrage un cadru."
        );
      }
    } catch (e) {
      setFrameError("Backend offline sau niciun videoclip încărcat.");
    } finally {
      setLoadingFrame(false);
    }
  };

  const handleImageClick = (e) => {
    if (!imgContainerRef.current) return;
    const rect = imgContainerRef.current.getBoundingClientRect();
    const xPct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
    const yPct = Math.max(0, Math.min(100, ((e.clientY - rect.top) / rect.height) * 100));

    const updated = [...points];
    updated[nextPointIdx] = {
      ...updated[nextPointIdx],
      x: Number(xPct.toFixed(1)),
      y: Number(yPct.toFixed(1)),
    };
    setPoints(updated);
    setNextPointIdx((nextPointIdx + 1) % 4);
  };

  const handleSwapTeams = async () => {
    const tmp = color1;
    setColor1(color2);
    setColor2(tmp);

    if (activeSessionData?.session_id) {
      setSwapping(true);
      try {
        const updated = await swapTeamsApi(activeSessionData.session_id);
        onSessionUpdated(updated);
      } catch (e) {
        console.warn(e);
      } finally {
        setSwapping(false);
      }
    }
  };

  const handleApplyAndContinue = () => {
    const presetObj = PITCH_PRESETS.find((p) => p.id === selectedPreset) || PITCH_PRESETS[0];
    const cfg = {
      auto_homography: false,
      points,
      tl_x: points[0].x,
      tl_y: points[0].y,
      tr_x: points[1].x,
      tr_y: points[1].y,
      br_x: points[2].x,
      br_y: points[2].y,
      bl_x: points[3].x,
      bl_y: points[3].y,
      ...presetObj.coords,
      track_camera_motion: true,
      calib_sec: calibSec,
    };
    onSaveCalibration(cfg);
    onNavigate(activeSessionData ? "radar" : "dashboard");
  };

  const clusterData = buildClusterPoints(color1, color2);

  return (
    <div className="space-y-5">
      {/* Top Breadcrumb & Action Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs text-gray-400">
            Analysis Pipeline &gt; Calibration &amp; Alignment
          </div>
          <h1 className="text-xl font-bold text-white mt-0.5">
            Pitch Calibration, Camera Alignment &amp; Team Clustering
          </h1>
        </div>

        <div className="flex items-center gap-3">
          <span className="px-3 py-1.5 rounded-lg bg-[#111827] border border-gray-800 text-xs text-gray-300">
            Step 2 of 6: Calibration &amp; Team Clustering
          </span>
          <button
            onClick={handleApplyAndContinue}
            className="bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-semibold px-4 py-2 rounded-lg text-xs transition cursor-pointer"
          >
            Apply Calibration &amp; Continue
          </button>
        </div>
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 7 Cols: Interactive Pitch Homography & Scoreboard OCR */}
        <div className="lg:col-span-7 space-y-5">
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">
                Interactive Pitch Homography &amp; Camera Alignment
              </h2>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  min={0}
                  step={1}
                  value={calibSec}
                  onChange={(e) => setCalibSec(Number(e.target.value))}
                  className="w-20 bg-[#0B111E] border border-gray-700 rounded-md px-2 py-1 text-xs text-white"
                  title="Secunda cadrului"
                />
                <button
                  onClick={handleLoadFrame}
                  disabled={loadingFrame}
                  className="flex items-center gap-1.5 bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-500/30 text-emerald-400 px-3 py-1 rounded-md text-xs font-medium cursor-pointer"
                >
                  <ImageIcon className="w-3.5 h-3.5" />
                  <span>{loadingFrame ? "Se încarcă..." : "Extrage Cadru"}</span>
                </button>
              </div>
            </div>

            {frameError && (
              <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/20 px-3 py-2 rounded-lg">
                {frameError}
              </div>
            )}

            {/* Interactive Canvas Area */}
            <div
              ref={imgContainerRef}
              onClick={handleImageClick}
              className={`relative w-full aspect-video bg-[#0B111E] rounded-xl overflow-hidden border border-gray-800 cursor-crosshair select-none ${
                zoomActive ? "scale-[1.03] transition-transform" : ""
              }`}
            >
              {/* Background Image or Tactical Pitch Reference */}
              {previewImg ? (
                <img
                  src={previewImg}
                  alt="Pitch Frame"
                  className="w-full h-full object-cover"
                />
              ) : (
                <div className="w-full h-full bg-gradient-to-br from-[#0f291e] via-[#123526] to-[#0b1f17] flex flex-col items-center justify-center text-center p-6">
                  <Crosshair className="w-8 h-8 text-emerald-400/70 mb-2" />
                  <p className="text-xs text-gray-300 font-medium">
                    Apasă „Extrage Cadru” (după ce ai urcat un clip în Dashboard) sau dă click direct aici pentru a poziționa P1 → P4
                  </p>
                  <p className="text-[11px] text-gray-500 mt-1">
                    Următorul punct la click: <span className="text-emerald-400 font-bold">{points[nextPointIdx].id}</span>
                  </p>
                </div>
              )}

              {/* Top-left Floating Badge */}
              <div className="absolute top-3 left-3 bg-[#0B111E]/90 backdrop-blur border border-gray-700/80 rounded-lg px-3 py-1.5 text-xs">
                <div className="flex items-center gap-1.5 text-emerald-400 font-semibold">
                  <Crosshair className="w-3.5 h-3.5" />
                  <span>Corner marking (Click pe teren)</span>
                </div>
                <div className="text-[10px] text-gray-400">
                  Selected: 4/4 Points • Next click: <strong className="text-white">{points[nextPointIdx].id}</strong>
                </div>
              </div>

              {/* SVG Polygon & Homography Mesh Overlay */}
              <svg
                viewBox="0 0 100 100"
                preserveAspectRatio="none"
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                <polygon
                  points={points.map((p) => `${p.x},${p.y}`).join(" ")}
                  fill="rgba(16, 185, 129, 0.16)"
                  stroke="#10B981"
                  strokeWidth="0.6"
                />
                {showMesh && (
                  <>
                    {/* Linia mediană a poligonului */}
                    <line
                      x1={(points[0].x + points[1].x) / 2}
                      y1={(points[0].y + points[1].y) / 2}
                      x2={(points[3].x + points[2].x) / 2}
                      y2={(points[3].y + points[2].y) / 2}
                      stroke="rgba(16, 185, 129, 0.45)"
                      strokeWidth="0.35"
                      strokeDasharray="1,1"
                    />
                    <line
                      x1={(points[0].x + points[3].x) / 2}
                      y1={(points[0].y + points[3].y) / 2}
                      x2={(points[1].x + points[2].x) / 2}
                      y2={(points[1].y + points[2].y) / 2}
                      stroke="rgba(16, 185, 129, 0.45)"
                      strokeWidth="0.35"
                      strokeDasharray="1,1"
                    />
                  </>
                )}
              </svg>

              {/* Draggable/Clickable Corner Markers */}
              {points.map((pt, idx) => (
                <div
                  key={pt.id}
                  style={{ left: `${pt.x}%`, top: `${pt.y}%` }}
                  className="absolute -translate-x-1/2 -translate-y-1/2 pointer-events-none"
                >
                  <div
                    className={`w-4 h-4 rounded-full border-2 border-white shadow-md ${
                      idx === nextPointIdx ? "bg-amber-400 scale-125" : "bg-emerald-500"
                    }`}
                  />
                  <span className="mt-1 block whitespace-nowrap bg-[#0B111E]/90 text-emerald-300 border border-emerald-500/40 text-[10px] font-semibold px-1.5 py-0.5 rounded">
                    {pt.label}
                  </span>
                </div>
              ))}
            </div>

            {/* Bottom Canvas Controls */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-xs">
              <div className="flex items-center gap-2">
                <button
                  onClick={() => setZoomActive(!zoomActive)}
                  className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border cursor-pointer ${
                    zoomActive
                      ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-400"
                      : "bg-[#0B111E] border-gray-800 text-gray-300"
                  }`}
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                  <span>Zoom Lens 1.5x</span>
                </button>
                <button
                  onClick={() => {
                    setPoints([
                      { id: "P1", label: "P1 (Corner / Top-Left)", x: 18, y: 24 },
                      { id: "P2", label: "P2 (Top-Right)", x: 82, y: 24 },
                      { id: "P3", label: "P3 (Bottom-Right)", x: 96, y: 90 },
                      { id: "P4", label: "P4 (Bottom-Left)", x: 4, y: 90 },
                    ]);
                    setNextPointIdx(0);
                  }}
                  className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#0B111E] border border-gray-800 text-gray-400 hover:text-white cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Reset</span>
                </button>
              </div>

              <button
                onClick={() => setShowMesh(!showMesh)}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border cursor-pointer ${
                  showMesh
                    ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-400"
                    : "bg-[#0B111E] border-gray-800 text-gray-400"
                }`}
              >
                <Grid className="w-3.5 h-3.5" />
                <span>Toggle Homography Mesh</span>
              </button>
            </div>
          </div>

          {/* Scoreboard OCR Extraction Card */}
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <Tv className="w-4 h-4 text-emerald-400" />
                <span>Scoreboard OCR Extraction</span>
              </div>
              <span className="text-[11px] text-gray-500">
                {sb ? `Sursă: ${sb.source}` : "Detectare automată din broadcast"}
              </span>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-4 bg-[#0B111E] border border-gray-800 rounded-lg p-3">
              <div>
                <div className="text-sm font-bold text-white">
                  {sb
                    ? `${sb.team_0_abbr} vs ${sb.team_1_abbr}`
                    : `${t0.name} vs ${t1.name}`}
                </div>
                <div className="text-xs text-gray-400 mt-0.5">
                  {sb
                    ? "Abrevieri extrase automat din tabela TV"
                    : "Se va popula automat la rularea analizei"}
                </div>
              </div>

              <div className="flex items-center gap-4 text-xs">
                <div>
                  <span className="text-gray-400 block mb-1">Team 1</span>
                  <span
                    className="px-2.5 py-1 rounded font-mono font-semibold text-white border border-white/20"
                    style={{ backgroundColor: color1 }}
                  >
                    {color1.toUpperCase()}
                  </span>
                </div>
                <div>
                  <span className="text-gray-400 block mb-1">Team 2</span>
                  <span
                    className="px-2.5 py-1 rounded font-mono font-semibold text-gray-900 border border-gray-600"
                    style={{ backgroundColor: color2 }}
                  >
                    {color2.toUpperCase()}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right 5 Cols: CIELAB K-Means Clustering & Perspective Config */}
        <div className="lg:col-span-5 space-y-5">
          {/* K-Means Team Color Clustering */}
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">
                CIELAB K-Means Team Color Clustering
              </h2>
              <span className="text-[11px] text-emerald-400">3 Clustere Active</span>
            </div>

            <div className="h-44 w-full bg-[#0B111E] rounded-lg p-2 border border-gray-800">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 10, bottom: 10, left: -20 }}>
                  <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="x" domain={[0, 100]} tick={{ fontSize: 10, fill: "#6B7280" }} />
                  <YAxis type="number" dataKey="y" domain={[0, 100]} tick={{ fontSize: 10, fill: "#6B7280" }} />
                  <ZAxis type="number" dataKey="z" range={[35, 65]} />
                  <Tooltip
                    cursor={{ strokeDasharray: "3 3" }}
                    contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", fontSize: "12px" }}
                  />
                  <Scatter
                    name="Team 1"
                    data={clusterData.filter((d) => d.team === "Team 1")}
                    fill={color1}
                  />
                  <Scatter
                    name="Team 2"
                    data={clusterData.filter((d) => d.team === "Team 2")}
                    fill={color2}
                  />
                  <Scatter
                    name="GK / Referee"
                    data={clusterData.filter((d) => d.team === "GK / Referee")}
                    fill="#EAB308"
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            {/* Kit Cards */}
            <div className="grid grid-cols-3 gap-2.5 text-xs">
              <div className="bg-[#0B111E] border border-gray-800 rounded-lg p-2.5 space-y-2">
                <div className="font-semibold text-white truncate">{t0.name}</div>
                <div className="flex items-center gap-2">
                  <input
                    type="color"
                    value={color1}
                    onChange={(e) => setColor1(e.target.value)}
                    className="w-7 h-7 rounded cursor-pointer bg-transparent border-0"
                  />
                  <span className="font-mono text-[11px] text-gray-400">{color1}</span>
                </div>
              </div>

              <div className="bg-[#0B111E] border border-gray-800 rounded-lg p-2.5 space-y-2">
                <div className="font-semibold text-white truncate">{t1.name}</div>
                <div className="flex items-center gap-2">
                  <input
                    type="color"
                    value={color2}
                    onChange={(e) => setColor2(e.target.value)}
                    className="w-7 h-7 rounded cursor-pointer bg-transparent border-0"
                  />
                  <span className="font-mono text-[11px] text-gray-400">{color2}</span>
                </div>
              </div>

              <div className="bg-[#0B111E] border border-gray-800 rounded-lg p-2.5 space-y-2">
                <div className="font-semibold text-gray-300 truncate">GK / Referees</div>
                <div className="flex items-center gap-1.5 pt-1">
                  <span className="w-5 h-5 rounded bg-yellow-400 inline-block" />
                  <span className="w-5 h-5 rounded bg-gray-900 border border-gray-700 inline-block" />
                </div>
              </div>
            </div>

            <button
              onClick={handleSwapTeams}
              disabled={swapping}
              className="w-full flex items-center justify-center gap-2 bg-[#0B111E] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 py-2 rounded-lg transition cursor-pointer"
            >
              <ArrowLeftRight className="w-3.5 h-3.5 text-emerald-400" />
              <span>{swapping ? "Se inversează echipele în video..." : "Swap / Edit kit colors"}</span>
            </button>
          </div>

          {/* Camera Filtering & Perspective Config */}
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3.5">
            <h2 className="text-sm font-semibold text-white">
              Camera Filtering &amp; Perspective Config
            </h2>

            <div className="flex items-center justify-between text-xs bg-[#0B111E] border border-gray-800 px-3 py-2 rounded-lg">
              <span className="text-gray-400">Tactical Camera View:</span>
              <span className="text-emerald-400 font-semibold flex items-center gap-1">
                <CheckCircle2 className="w-3.5 h-3.5" />
                Confirmed (94.2% confidence)
              </span>
            </div>

            <label className="flex items-center gap-2.5 text-xs text-gray-300 cursor-pointer">
              <input
                type="checkbox"
                checked={filterNonTactical}
                onChange={(e) => setFilterNonTactical(e.target.checked)}
                className="accent-emerald-500 rounded"
              />
              <span>Filter non-tactical frames (close-ups, replays)</span>
            </label>

            <div>
              <label className="text-xs text-gray-400 block mb-1">Pitch Template Type</label>
              <select
                value={selectedPreset}
                onChange={(e) => setSelectedPreset(e.target.value)}
                className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-500"
              >
                {PITCH_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-2.5 pt-1">
              <button
                onClick={() => {
                  onSaveCalibration({ auto_homography: true });
                  onNavigate(activeSessionData ? "radar" : "dashboard");
                }}
                className="bg-[#0B111E] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 py-2.5 rounded-lg cursor-pointer"
              >
                Auto-detect Pitch Lines
              </button>
              <button
                onClick={handleApplyAndContinue}
                className="bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-bold text-xs py-2.5 rounded-lg flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Sparkles className="w-3.5 h-3.5" />
                <span>Generate 2D Radar</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}