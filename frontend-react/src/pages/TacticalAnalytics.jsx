import React, { useState } from "react";
import {
  BarChart3,
  Download,
  FileText,
  Play,
  ArrowRight,
  ArrowLeft,
  Loader2,
  X,
} from "lucide-react";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from "recharts";
import { getApiUrl, extractPhaseClipApi } from "../api";

export default function TacticalAnalytics({ activeSessionData, onNavigate }) {
  const [activeClip, setActiveClip] = useState(null);
  const [loadingClipIdx, setLoadingClipIdx] = useState(null);

  if (!activeSessionData) {
    return (
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-10 space-y-3">
        <BarChart3 className="w-10 h-10 text-emerald-400 mx-auto" />
        <h2 className="text-lg font-bold text-white">Nicio sesiune selectată</h2>
        <p className="text-sm text-gray-400">
          Selectează un meci analizat din selectorul de sus sau rulează o analiză nouă în Dashboard &amp; Ingest.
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

  const stats = activeSessionData.stats || {};
  const visuals = activeSessionData.visuals || {};
  const sid = activeSessionData.session_id;
  const t0 = stats.teams?.["0"] || {
    name: "Team A",
    jersey_hex: "#10B981",
    attacking_share_pct: 56.4,
    avg_line_height_pct: 52,
    estimated_passes: 42,
    estimated_shots: 6,
    total_distance_km: 0,
    sprint_count: 0,
    ppda_index: 0,
    attacking_distribution_pct: { left: 38, center: 24, right: 38 },
  };
  const t1 = stats.teams?.["1"] || {
    name: "Team B",
    jersey_hex: "#3B82F6",
    attacking_share_pct: 43.6,
    avg_line_height_pct: 48,
    estimated_passes: 35,
    estimated_shots: 4,
    total_distance_km: 0,
    sprint_count: 0,
    ppda_index: 0,
    attacking_distribution_pct: { left: 45, center: 22, right: 33 },
  };

  const events = stats.timeline_events || [];
  const analyzedSec =
    stats.video_info?.analyzed_seconds ?? stats.video_info?.analyzed_duration_sec ?? 0;
  const totalFrames = stats.video_info?.tactical_frames || 0;

  const totalPasses = Math.max(1, (t0.estimated_passes || 0) + (t1.estimated_passes || 0));
  const t0PassPct = Math.round(((t0.estimated_passes || 0) / totalPasses) * 100);
  const t1PassPct = Math.round(((t1.estimated_passes || 0) / totalPasses) * 100);

  const pieData = [
    { name: t0.name, value: Number(t0.attacking_share_pct) || 50, color: "#10B981" },
    { name: t1.name, value: Number(t1.attacking_share_pct) || 50, color: "#3B82F6" },
  ];

  const handleExportJson = () => {
    const blob = new Blob([JSON.stringify(activeSessionData, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `tacticai_${sid}_analytics.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePlay10sClip = async (ev, idx) => {
    setLoadingClipIdx(idx);
    try {
      const res = await extractPhaseClipApi(sid, ev.timestamp_sec);
      setActiveClip({
        label: ev.label,
        url: `${getApiUrl()}${res.clip_url}`,
        window: `${res.window_start}s — ${res.window_end}s`,
      });
    } catch (e) {
      alert(e.message);
    } finally {
      setLoadingClipIdx(null);
    }
  };

  const formatSec = (sec) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white tracking-tight">
            Tactical Analytics &amp; Event Breakdown
          </h1>
          <p className="text-xs text-gray-400 mt-0.5">
            {activeSessionData.video_title} • {analyzedSec}s analyzed | {totalFrames} tactical frames
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs text-gray-400 hidden sm:inline">Page 4 of 6</span>
          <button
            onClick={handleExportJson}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2 rounded-lg transition cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 text-emerald-400" />
            <span>Export Data (JSON)</span>
          </button>
          <button
            onClick={() => window.print()}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2 rounded-lg transition cursor-pointer"
          >
            <FileText className="w-3.5 h-3.5 text-blue-400" />
            <span>Export Analytics PDF</span>
          </button>
        </div>
      </div>

      {/* Top Row: Possession & Flanks (Left) + Comparative Heatmaps (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 6 Cols: Team Possession & Attacking Flanks */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <h2 className="text-base font-semibold text-white">
            Team Possession &amp; Attacking Flanks
          </h2>

          <div className="grid grid-cols-1 sm:grid-cols-12 gap-4 items-center">
            {/* Donut Chart */}
            <div className="sm:col-span-5 relative h-48 flex items-center justify-center">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    innerRadius={52}
                    outerRadius={74}
                    paddingAngle={3}
                    dataKey="value"
                    stroke="none"
                  >
                    {pieData.map((entry, index) => (
                      <Cell key={`cell-${index}`} fill={entry.color} />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0B111E",
                      borderColor: "#374151",
                      fontSize: "12px",
                    }}
                  />
                </PieChart>
              </ResponsiveContainer>
              <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none text-center">
                <span className="text-[10px] text-gray-400">Possession</span>
                <span className="text-xs font-semibold text-gray-200 truncate max-w-[75px]">
                  {t0.name}
                </span>
                <span className="text-lg font-extrabold text-white">
                  {t0.attacking_share_pct}%
                </span>
              </div>
            </div>

            {/* Attacking Flank Distribution Pitch Diagram */}
            <div className="sm:col-span-7 bg-[#0B111E] border border-gray-800 rounded-xl p-3.5 space-y-2.5">
              <div className="flex items-center justify-between text-[11px] font-semibold">
                <span className="text-emerald-400 truncate max-w-[110px]">{t0.name}</span>
                <span className="text-gray-500">Attacking Flanks</span>
                <span className="text-blue-400 truncate max-w-[110px] text-right">{t1.name}</span>
              </div>

              {/* Left Flank */}
              <div className="flex items-center justify-between bg-[#111827] px-3 py-2 rounded-lg text-xs">
                <span className="flex items-center gap-1.5 text-emerald-400 font-bold">
                  <ArrowRight className="w-3.5 h-3.5" />
                  {t0.attacking_distribution_pct?.left ?? 0}%
                </span>
                <span className="text-gray-400 text-[11px]">Left Flank</span>
                <span className="flex items-center gap-1.5 text-blue-400 font-bold">
                  {t1.attacking_distribution_pct?.left ?? 0}%
                  <ArrowLeft className="w-3.5 h-3.5" />
                </span>
              </div>

              {/* Center */}
              <div className="flex items-center justify-between bg-[#111827] px-3 py-2 rounded-lg text-xs">
                <span className="flex items-center gap-1.5 text-emerald-400 font-bold">
                  <ArrowRight className="w-3.5 h-3.5" />
                  {t0.attacking_distribution_pct?.center ?? 0}%
                </span>
                <span className="text-gray-400 text-[11px]">Center Zone</span>
                <span className="flex items-center gap-1.5 text-blue-400 font-bold">
                  {t1.attacking_distribution_pct?.center ?? 0}%
                  <ArrowLeft className="w-3.5 h-3.5" />
                </span>
              </div>

              {/* Right Flank */}
              <div className="flex items-center justify-between bg-[#111827] px-3 py-2 rounded-lg text-xs">
                <span className="flex items-center gap-1.5 text-emerald-400 font-bold">
                  <ArrowRight className="w-3.5 h-3.5" />
                  {t0.attacking_distribution_pct?.right ?? 0}%
                </span>
                <span className="text-gray-400 text-[11px]">Right Flank</span>
                <span className="flex items-center gap-1.5 text-blue-400 font-bold">
                  {t1.attacking_distribution_pct?.right ?? 0}%
                  <ArrowLeft className="w-3.5 h-3.5" />
                </span>
              </div>
            </div>
          </div>
        </div>

        {/* Right 6 Cols: Comparative Spatial Heatmaps */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <h2 className="text-base font-semibold text-white">
            Comparative Spatial Heatmaps
          </h2>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div className="space-y-1.5">
              <div className="text-xs font-medium text-emerald-400 truncate">
                Team 1 ({t0.name}) Positional Density
              </div>
              <div className="aspect-[16/10] bg-[#0B111E] border border-gray-800 rounded-lg overflow-hidden flex items-center justify-center">
                {visuals.heatmap_team_0_url ? (
                  <img
                    src={`${getApiUrl()}${visuals.heatmap_team_0_url}`}
                    alt="Heatmap Team 1"
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <span className="text-xs text-gray-500">Heatmap indisponibil</span>
                )}
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-xs font-medium text-blue-400 truncate">
                Team 2 ({t1.name}) Positional Density
              </div>
              <div className="aspect-[16/10] bg-[#0B111E] border border-gray-800 rounded-lg overflow-hidden flex items-center justify-center">
                {visuals.heatmap_team_1_url ? (
                  <img
                    src={`${getApiUrl()}${visuals.heatmap_team_1_url}`}
                    alt="Heatmap Team 2"
                    className="w-full h-full object-cover"
                  />
                ) : (
                  <span className="text-xs text-gray-500">Heatmap indisponibil</span>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Row: Key Match Events (Left) + Physical & Tactical Metrics Summary (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 6 Cols: Key Match Event Timeline & Automatic Video Clips */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Key Match Event Timeline &amp; Automatic Video Clips
            </h2>
            <span className="text-xs text-gray-400">{events.length} events</span>
          </div>

          {activeClip && (
            <div className="bg-[#0B111E] border border-emerald-500/40 rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="text-emerald-400 font-semibold">
                  🎬 {activeClip.label} ({activeClip.window})
                </span>
                <button
                  onClick={() => setActiveClip(null)}
                  className="text-gray-400 hover:text-white cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <video src={activeClip.url} controls autoPlay className="w-full rounded-lg max-h-52 bg-black" />
            </div>
          )}

          {events.length === 0 ? (
            <p className="text-xs text-gray-500 py-8 text-center">
              Niciun eveniment detectat automat în acest clip.
            </p>
          ) : (
            <div className="max-h-72 overflow-y-auto divide-y divide-gray-800/70 pr-1">
              {events.slice(0, 15).map((ev, idx) => (
                <div
                  key={idx}
                  className="py-2.5 flex items-center justify-between gap-3 hover:bg-gray-800/25 px-2 rounded-lg transition"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <span className="text-xs font-mono text-gray-400 shrink-0">
                      {formatSec(ev.timestamp_sec || 0)}
                    </span>
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-white truncate">{ev.label}</p>
                      <p className="text-[11px] text-gray-400">
                        Flank: {ev.flank || "Center"}
                      </p>
                    </div>
                  </div>

                  <button
                    onClick={() => handlePlay10sClip(ev, idx)}
                    disabled={loadingClipIdx === idx}
                    className="shrink-0 flex items-center gap-1.5 bg-[#0B111E] hover:bg-emerald-500/15 border border-gray-700 hover:border-emerald-500/40 text-xs text-gray-200 hover:text-emerald-300 px-3 py-1.5 rounded-lg transition cursor-pointer"
                  >
                    {loadingClipIdx === idx ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" />
                    ) : (
                      <Play className="w-3.5 h-3.5 text-emerald-400" />
                    )}
                    <span>Play 10s Clip</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Right 6 Cols: Physical & Tactical Metrics Summary */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Physical &amp; Tactical Metrics Summary
            </h2>
            <span className="text-[11px] text-gray-500">Team Comparison</span>
          </div>

          {/* 2 Core Metrics from Backend */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-3.5 space-y-2">
              <div className="text-xs text-gray-400">Estimated Passes</div>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-gray-300 truncate max-w-[130px]">{t0.name}</span>
                  <span className="font-bold text-white">{t0.estimated_passes ?? 0}</span>
                </div>
                <div className="w-full h-1.5 bg-gray-800 rounded-full overflow-hidden">
                  <div
                    className="bg-emerald-500 h-1.5 rounded-full"
                    style={{ width: `${Math.max(8, t0PassPct)}%` }}
                  />
                </div>
                <div className="flex justify-between pt-1">
                  <span className="text-gray-300 truncate max-w-[130px]">{t1.name}</span>
                  <span className="font-bold text-white">{t1.estimated_passes ?? 0}</span>
                </div>
                <div className="w-full h-1.5 bg-gray-800 rounded-full overflow-hidden">
                  <div
                    className="bg-blue-500 h-1.5 rounded-full"
                    style={{ width: `${Math.max(8, t1PassPct)}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-3.5 space-y-2">
              <div className="text-xs text-gray-400">Estimated Shots &amp; Line Height</div>
              <div className="space-y-1.5 text-xs">
                <div className="flex justify-between">
                  <span className="text-gray-300 truncate max-w-[115px]">{t0.name}</span>
                  <span className="font-bold text-white">
                    {t0.estimated_shots ?? 0} shots ({t0.avg_line_height_pct ?? 50}%)
                  </span>
                </div>
                <div className="w-full h-1.5 bg-gray-800 rounded-full overflow-hidden">
                  <div
                    className="bg-emerald-500 h-1.5 rounded-full"
                    style={{ width: `${Math.min(100, t0.avg_line_height_pct || 50)}%` }}
                  />
                </div>
                <div className="flex justify-between pt-1">
                  <span className="text-gray-300 truncate max-w-[115px]">{t1.name}</span>
                  <span className="font-bold text-white">
                    {t1.estimated_shots ?? 0} shots ({t1.avg_line_height_pct ?? 50}%)
                  </span>
                </div>
                <div className="w-full h-1.5 bg-gray-800 rounded-full overflow-hidden">
                  <div
                    className="bg-blue-500 h-1.5 rounded-full"
                    style={{ width: `${Math.min(100, t1.avg_line_height_pct || 50)}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          {/* 3 Advanced Physical Metrics (Connected to 2D Homography Telemetry) */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="bg-[#0B111E] border border-gray-800/80 rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-gray-400">Distance Covered</span>
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  2D Live
                </span>
              </div>
              <div className="text-xs space-y-1">
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t0.name}</span>
                  <span className="font-bold text-emerald-400">
                    {t0.total_distance_km ?? "—"} km
                  </span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t1.name}</span>
                  <span className="font-bold text-blue-400">
                    {t1.total_distance_km ?? "—"} km
                  </span>
                </div>
              </div>
            </div>

            <div className="bg-[#0B111E] border border-gray-800/80 rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-gray-400">PPDA Index</span>
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  Pressing
                </span>
              </div>
              <div className="text-xs space-y-1">
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t0.name}</span>
                  <span className="font-bold text-emerald-400">
                    {t0.ppda_index ?? "—"}
                  </span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t1.name}</span>
                  <span className="font-bold text-blue-400">
                    {t1.ppda_index ?? "—"}
                  </span>
                </div>
              </div>
            </div>

            <div className="bg-[#0B111E] border border-gray-800/80 rounded-xl p-3 space-y-2">
              <div className="flex items-center justify-between">
                <span className="text-[11px] text-gray-400">Sprints (&gt;24 km/h)</span>
                <span className="text-[9px] px-1.5 py-0.5 rounded bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                  2D Live
                </span>
              </div>
              <div className="text-xs space-y-1">
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t0.name}</span>
                  <span className="font-bold text-emerald-400">
                    {t0.sprint_count ?? 0}
                  </span>
                </div>
                <div className="flex justify-between text-gray-300">
                  <span className="truncate max-w-[75px]">{t1.name}</span>
                  <span className="font-bold text-blue-400">
                    {t1.sprint_count ?? 0}
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}