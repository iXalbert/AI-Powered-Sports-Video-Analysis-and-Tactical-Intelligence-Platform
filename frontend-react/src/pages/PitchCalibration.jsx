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
import { previewFrameApi, swapTeamsApi, uploadVideoChunked } from "../api";

const PITCH_REGION_PRESETS = [
  {
    id: "full",
    label: "Tot terenul (X: 0% → 100%, Y: 0% → 100%) — Baschet / Handbal / Tenis / Volei / Hochei",
    coords: { dst_x0: 0.0, dst_x1: 1.0, dst_y0: 0.0, dst_y1: 1.0 },
  },
  {
    id: "box_left",
    label: "Careul de 16m Stânga FIFA (X: 0% → 15.7%, Y: 20.3% → 79.6%) — extrapolează TOT terenul!",
    coords: { dst_x0: 0.0, dst_x1: 0.1571, dst_y0: 0.2035, dst_y1: 0.7965 },
  },
  {
    id: "box_right",
    label: "Careul de 16m Dreapta FIFA (X: 84.3% → 100%, Y: 20.3% → 79.6%) — extrapolează TOT terenul!",
    coords: { dst_x0: 0.8429, dst_x1: 1.0, dst_y0: 0.2035, dst_y1: 0.7965 },
  },
  {
    id: "half_left",
    label: "Jumătatea Stângă a Terenului (X: 0% → 50%, Y: 0% → 100%) — Fotbal / Rugby",
    coords: { dst_x0: 0.0, dst_x1: 0.5, dst_y0: 0.0, dst_y1: 1.0 },
  },
  {
    id: "half_right",
    label: "Jumătatea Dreaptă a Terenului (X: 50% → 100%, Y: 0% → 100%) — Fotbal / Rugby",
    coords: { dst_x0: 0.5, dst_x1: 1.0, dst_y0: 0.0, dst_y1: 1.0 },
  },
  {
    id: "paint_left",
    label: "Căciula / Paint Stânga FIBA (X: 0% → 20.7%, Y: 33.7% → 66.3%) — Baschet",
    coords: { dst_x0: 0.0, dst_x1: 0.207, dst_y0: 0.337, dst_y1: 0.663 },
  },
  {
    id: "paint_right",
    label: "Căciula / Paint Dreapta FIBA (X: 79.3% → 100%, Y: 33.7% → 66.3%) — Baschet",
    coords: { dst_x0: 0.793, dst_x1: 1.0, dst_y0: 0.337, dst_y1: 0.663 },
  },
];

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
  sharedFile,
  uploadedFileId,
  setUploadedFileId,
  calibrationConfig,
  onSaveCalibration,
  onSessionUpdated,
  onNavigate,
}) {
  const [autoMode, setAutoMode] = useState(
    calibrationConfig?.auto_homography !== false
  );
  const [calibSec, setCalibSec] = useState(calibrationConfig?.calib_sec || 0);
  const [previewImg, setPreviewImg] = useState(null);
  const [loadingFrame, setLoadingFrame] = useState(false);
  const [frameError, setFrameError] = useState("");

  const [points, setPoints] = useState(
    calibrationConfig?.points || [
      { id: "P1", label: "1: Stânga-Sus", x: 18, y: 22 },
      { id: "P2", label: "2: Dreapta-Sus", x: 82, y: 22 },
      { id: "P3", label: "3: Dreapta-Jos", x: 98, y: 94 },
      { id: "P4", label: "4: Stânga-Jos", x: 2, y: 94 },
    ]
  );
  const [nextPointIdx, setNextPointIdx] = useState(0);
  const [showMesh, setShowMesh] = useState(true);
  const [zoomActive, setZoomActive] = useState(false);
  const [trackCameraMotion, setTrackCameraMotion] = useState(
    calibrationConfig?.track_camera_motion ?? true
  );
  const [selectedPreset, setSelectedPreset] = useState(PITCH_REGION_PRESETS[0].id);
  const [swapping, setSwapping] = useState(false);

  const imgContainerRef = useRef(null);

  const t0 = activeSessionData?.stats?.teams?.["0"] || {
    name: "Team 1",
    jersey_hex: "#154284",
  };
  const t1 = activeSessionData?.stats?.teams?.["1"] || {
    name: "Team 2",
    jersey_hex: "#FFFFFF",
  };
  const sb = activeSessionData?.stats?.scoreboard_detected;

  const [color1, setColor1] = useState(t0.jersey_hex || "#154284");
  const [color2, setColor2] = useState(t1.jersey_hex || "#FFFFFF");

  const handleLoadFrame = async () => {
    setLoadingFrame(true);
    setFrameError("");
    try {
      let currentFileId = uploadedFileId;
      if (!currentFileId && sharedFile) {
        currentFileId = await uploadVideoChunked(sharedFile, () => {});
        if (setUploadedFileId) {
          setUploadedFileId(currentFileId);
        }
      }
      const res = await previewFrameApi({
        sec: calibSec,
        fileId: currentFileId || "",
      });
      if (res.image_b64) {
        setPreviewImg(`data:image/jpeg;base64,${res.image_b64}`);
      } else {
        setFrameError(
          res.error ||
            "Încarcă mai întâi un clip în Dashboard & Ingest pentru a extrage un cadru."
        );
      }
    } catch {
      setFrameError("Backend offline sau niciun videoclip încărcat.");
    } finally {
      setLoadingFrame(false);
    }
  };

  const handleImageClick = (e) => {
    if (!imgContainerRef.current) return;
    setAutoMode(false);
    const rect = imgContainerRef.current.getBoundingClientRect();
    const xPct = Math.max(
      0,
      Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)
    );
    const yPct = Math.max(
      0,
      Math.min(100, ((e.clientY - rect.top) / rect.height) * 100)
    );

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
    if (autoMode) {
      onSaveCalibration({ auto_homography: true });
    } else {
      const presetObj =
        PITCH_REGION_PRESETS.find((p) => p.id === selectedPreset) ||
        PITCH_REGION_PRESETS[0];
      onSaveCalibration({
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
        track_camera_motion: trackCameraMotion,
        calib_sec: calibSec,
      });
    }
    onNavigate(activeSessionData ? "radar" : "dashboard");
  };

  const clusterData = buildClusterPoints(color1, color2);

  return (
    <div className="space-y-4">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-xl font-bold text-white">
            Pitch Calibration, Camera Alignment &amp; Team Clustering
          </h1>
          <p className="text-xs text-gray-400">
            Alege modul Automat AI sau Calibrare Exactă în 4 Puncte + Bidirectional Optical Flow.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex bg-[#111827] p-1 rounded-lg border border-gray-800 text-xs">
            <button
              type="button"
              onClick={() => setAutoMode(true)}
              className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                autoMode ? "bg-emerald-500 text-gray-950 font-semibold" : "text-gray-400"
              }`}
            >
              🤖 Automată (AI Keypoints)
            </button>
            <button
              type="button"
              onClick={() => setAutoMode(false)}
              className={`px-3 py-1.5 rounded-md font-medium cursor-pointer ${
                !autoMode ? "bg-emerald-500 text-gray-950 font-semibold" : "text-gray-400"
              }`}
            >
              🎯 4 Puncte + Optical Flow
            </button>
          </div>

          <button
            type="button"
            onClick={handleApplyAndContinue}
            className="bg-emerald-500 hover:bg-emerald-400 text-gray-950 font-semibold px-4 py-2 rounded-lg text-xs transition cursor-pointer"
          >
            Salvează Calibrarea &amp; Continuă
          </button>
        </div>
      </div>

      {/* Main Split Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left 7 Cols */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-white">
                Interactive Pitch Homography (Click pe colțurile reperului)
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
                  type="button"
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

            <div
              ref={imgContainerRef}
              onClick={handleImageClick}
              className={`relative w-full aspect-video bg-[#0B111E] rounded-xl overflow-hidden border border-gray-800 cursor-crosshair select-none ${
                zoomActive ? "scale-[1.03] transition-transform" : ""
              }`}
            >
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
                    Apasă „Extrage Cadru” (după ce ai urcat un clip în Dashboard) sau dă click direct aici pentru a poziționa punctele 1 → 4
                  </p>
                  <p className="text-[11px] text-gray-500 mt-1">
                    Următorul punct la click:{" "}
                    <span className="text-emerald-400 font-bold">
                      {points[nextPointIdx].label}
                    </span>
                  </p>
                </div>
              )}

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

            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setZoomActive(!zoomActive)}
                  className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#0B111E] border border-gray-800 text-gray-300 cursor-pointer"
                >
                  <ZoomIn className="w-3.5 h-3.5" />
                  <span>Zoom 1.5x</span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setPoints([
                      { id: "P1", label: "1: Stânga-Sus", x: 18, y: 22 },
                      { id: "P2", label: "2: Dreapta-Sus", x: 82, y: 22 },
                      { id: "P3", label: "3: Dreapta-Jos", x: 98, y: 94 },
                      { id: "P4", label: "4: Stânga-Jos", x: 2, y: 94 },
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
                type="button"
                onClick={() => setShowMesh(!showMesh)}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0B111E] border border-gray-800 text-emerald-400 cursor-pointer"
              >
                <Grid className="w-3.5 h-3.5" />
                <span>Toggle Mesh</span>
              </button>
            </div>
          </div>

          {/* Scoreboard OCR Card */}
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-3.5 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <Tv className="w-4 h-4 text-emerald-400" />
              <div>
                <div className="text-xs font-bold text-white">
                  {sb
                    ? `Tabelă Scor OCR (${sb.source}): ${sb.team_0_abbr} vs ${sb.team_1_abbr}`
                    : `${t0.name} vs ${t1.name}`}
                </div>
                <div className="text-[11px] text-gray-400">
                  Abrevierile și culorile se extrag automat din tabela TV
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Right 5 Cols */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <h2 className="text-sm font-semibold text-white">
              🗺️ Reper Teren (FIFA / FIBA / Multi-Sport) &amp; Optical Flow
            </h2>

            <div>
              <label className="text-xs text-gray-400 block mb-1">
                Ce reper exact reprezintă cele 4 puncte selectate?
              </label>
              <select
                value={selectedPreset}
                onChange={(e) => {
                  setSelectedPreset(e.target.value);
                  setAutoMode(false);
                }}
                className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-500"
              >
                {PITCH_REGION_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            <label className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer bg-[#0B111E] border border-gray-800 p-2.5 rounded-lg">
              <input
                type="checkbox"
                checked={trackCameraMotion}
                onChange={(e) => setTrackCameraMotion(e.target.checked)}
                className="accent-emerald-500 rounded"
              />
              <span>
                🎥 Urmărește automat mișcarea camerei TV înainte și înapoi (Bidirectional Optical Flow)
              </span>
            </label>
          </div>

          {/* CIELAB K-Means */}
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-white">
                CIELAB K-Means Team Color Clustering
              </h2>
              <span className="text-[11px] text-emerald-400">Auto-masking teren</span>
            </div>

            <div className="h-36 w-full bg-[#0B111E] rounded-lg p-2 border border-gray-800">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 5, right: 10, bottom: 5, left: -25 }}>
                  <CartesianGrid stroke="#1F2937" strokeDasharray="3 3" />
                  <XAxis type="number" dataKey="x" domain={[0, 100]} tick={{ fontSize: 10, fill: "#6B7280" }} />
                  <YAxis type="number" dataKey="y" domain={[0, 100]} tick={{ fontSize: 10, fill: "#6B7280" }} />
                  <ZAxis type="number" dataKey="z" range={[30, 55]} />
                  <Scatter name="Team 1" data={clusterData.filter((d) => d.team === "Team 1")} fill={color1} />
                  <Scatter name="Team 2" data={clusterData.filter((d) => d.team === "Team 2")} fill={color2} />
                  <Scatter name="GK / Referee" data={clusterData.filter((d) => d.team === "GK / Referee")} fill="#EAB308" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>

            <button
              type="button"
              onClick={handleSwapTeams}
              disabled={swapping}
              className="w-full flex items-center justify-center gap-2 bg-[#0B111E] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 py-2 rounded-lg transition cursor-pointer"
            >
              <ArrowLeftRight className="w-3.5 h-3.5 text-emerald-400" />
              <span>
                {swapping
                  ? "Se inversează echipele în video..."
                  : "🔄 Inversează Echipele (inclusiv în Video)"}
              </span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}