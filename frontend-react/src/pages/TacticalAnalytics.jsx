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
  ShieldCheck,
  Info,
} from "lucide-react";
import { PieChart, Pie, Cell, ResponsiveContainer, Tooltip } from "recharts";
import { getApiUrl, extractPhaseClipApi } from "../api";

const TIER_STYLES = {
  A: {
    badge: "bg-emerald-500/15 text-emerald-400 border-emerald-500/30",
    short: "Nivel A",
  },
  B: {
    badge: "bg-blue-500/15 text-blue-400 border-blue-500/30",
    short: "Nivel B",
  },
  C: {
    badge: "bg-amber-500/15 text-amber-400 border-amber-500/30",
    short: "Nivel C",
  },
};

export default function TacticalAnalytics({ activeSessionData, onNavigate }) {
  const [activeClip, setActiveClip] = useState(null);
  const [loadingClipIdx, setLoadingClipIdx] = useState(null);
  const [tierFilter, setTierFilter] = useState("ALL");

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
    line_breaking_passes: 5,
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
    line_breaking_passes: 3,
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

  const fallbackFlashscoreStats = [
    {
      key: "possession",
      label: "Posesie / Control Teritorial",
      tier: "A",
      tier_label: "Nivel A • Determinist (CV + Homografie)",
      home_val: Number(t0.attacking_share_pct ?? 50),
      away_val: Number(t1.attacking_share_pct ?? 50),
      unit: "%",
      note: "Calculat determinist din proximitatea mingii și poziția jucătorilor proiectată 2D.",
    },
    {
      key: "distance_km",
      label: "Distanță Totală Parcursă",
      tier: "A",
      tier_label: "Nivel A • Determinist (CV + Homografie)",
      home_val: Number(t0.total_distance_km ?? 0),
      away_val: Number(t1.total_distance_km ?? 0),
      unit: "km",
      note: "Integrare metrică a deplasărilor jucătorilor urmăriți pe terenul 2D.",
    },
    {
      key: "sprints",
      label: "Sprinturi (> 24 km/h)",
      tier: "A",
      tier_label: "Nivel A • Determinist (CV + Homografie)",
      home_val: Number(t0.sprint_count ?? 0),
      away_val: Number(t1.sprint_count ?? 0),
      unit: "",
      note: "Numărul intervalelor în care viteza instantanee 2D depășește pragul de 24 km/h.",
    },
    {
      key: "line_height",
      label: "Înălțime Medie Bloc Echipă",
      tier: "A",
      tier_label: "Nivel A • Determinist (CV + Homografie)",
      home_val: Number(t0.avg_line_height_pct ?? 50),
      away_val: Number(t1.avg_line_height_pct ?? 50),
      unit: "%",
      note: "Poziția medie pe axa longitudinală a terenului a jucătorilor de câmp.",
    },
    {
      key: "passes",
      label: "Pase Estimate",
      tier: "B",
      tier_label: "Nivel B • Estimat Cinematic",
      home_val: Number(t0.estimated_passes ?? 0),
      away_val: Number(t1.estimated_passes ?? 0),
      unit: "",
      note: "Detectat prin transferul posesiei mingii între coechipieri pe traiectoria 2D.",
    },
    {
      key: "line_breaking_passes",
      label: "Pase Care Sparg Liniile",
      tier: "B",
      tier_label: "Nivel B • Estimat Cinematic",
      home_val: Number(t0.line_breaking_passes ?? 0),
      away_val: Number(t1.line_breaking_passes ?? 0),
      unit: "",
      note: "Pase progresive care depășesc cel puțin o linie defensivă adversă.",
    },
    {
      key: "ppda",
      label: "Indice Pressing (PPDA)",
      tier: "B",
      tier_label: "Nivel B • Estimat Cinematic",
      home_val: Number(t0.ppda_index ?? 0),
      away_val: Number(t1.ppda_index ?? 0),
      unit: "",
      note: "Pase adverse permise per acțiune defensivă (valoare mai mică = pressing mai agresiv).",
    },
    {
      key: "shots",
      label: "Șuturi Estimate",
      tier: "C",
      tier_label: "Nivel C • Asistat VLM / Heuristic",
      home_val: Number(t0.estimated_shots ?? 0),
      away_val: Number(t1.estimated_shots ?? 0),
      unit: "",
      note: "Necesită confirmare vizuală VLM/arbitraj pentru diferențierea șut pe poartă vs blocat.",
    },
  ];

  const flashscoreRows =
    Array.isArray(stats.flashscore_stats) && stats.flashscore_stats.length > 0
      ? stats.flashscore_stats
      : fallbackFlashscoreStats;

  const filteredFlashscoreRows =
    tierFilter === "ALL"
      ? flashscoreRows
      : flashscoreRows.filter((r) => r.tier === tierFilter);

  const color0 =
    t0.jersey_hex && t0.jersey_hex.toLowerCase() !== "#ffffff"
      ? t0.jersey_hex
      : "#10B981";
  const color1 =
    t1.jersey_hex && t1.jersey_hex.toLowerCase() !== color0.toLowerCase()
      ? t1.jersey_hex
      : "#3B82F6";

  const pieData = [
    { name: t0.name, value: Number(t0.attacking_share_pct) || 50, color: color0 },
    { name: t1.name, value: Number(t1.attacking_share_pct) || 50, color: color1 },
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
            Tactical Analytics &amp; Match Statistics
          </h1>
          <p className="text-xs text-gray-400 mt-0.5">
            {activeSessionData.video_title} • {analyzedSec}s analyzed | {totalFrames} tactical frames
          </p>
        </div>

        <div className="flex items-center gap-3">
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

            <div className="sm:col-span-7 bg-[#0B111E] border border-gray-800 rounded-xl p-3.5 space-y-2.5">
              <div className="flex items-center justify-between text-[11px] font-semibold">
                <span className="text-emerald-400 truncate max-w-[110px]">{t0.name}</span>
                <span className="text-gray-500">Attacking Flanks</span>
                <span className="text-blue-400 truncate max-w-[110px] text-right">{t1.name}</span>
              </div>

              {[
                { key: "left", label: "Left Flank" },
                { key: "center", label: "Center Zone" },
                { key: "right", label: "Right Flank" },
              ].map((fl) => (
                <div
                  key={fl.key}
                  className="flex items-center justify-between bg-[#111827] px-3 py-2 rounded-lg text-xs"
                >
                  <span className="flex items-center gap-1.5 text-emerald-400 font-bold">
                    <ArrowRight className="w-3.5 h-3.5" />
                    {t0.attacking_distribution_pct?.[fl.key] ?? 0}%
                  </span>
                  <span className="text-gray-400 text-[11px]">{fl.label}</span>
                  <span className="flex items-center gap-1.5 text-blue-400 font-bold">
                    {t1.attacking_distribution_pct?.[fl.key] ?? 0}%
                    <ArrowLeft className="w-3.5 h-3.5" />
                  </span>
                </div>
              ))}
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
                    // linia 351
                    src={
                        visuals.heatmap_team_0_url.startsWith("http")
                        ? visuals.heatmap_team_0_url
                        : `${getApiUrl()}${visuals.heatmap_team_0_url}`
                    }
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
                   // linia 368
                    src={
                        visuals.heatmap_team_1_url.startsWith("http")
                        ? visuals.heatmap_team_1_url
                        : `${getApiUrl()}${visuals.heatmap_team_1_url}`
                    }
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

      {/* Bottom Row: Key Match Events (Left) + Flashscore Tiered Match Stats (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left 5 Cols: Key Match Event Timeline & Automatic Video Clips */}
        <div className="lg:col-span-5 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-white">
              Key Match Event Timeline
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
            <div className="max-h-80 overflow-y-auto divide-y divide-gray-800/70 pr-1">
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
                    <span>10s Clip</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Right 7 Cols: Flashscore-Style Match Statistics (Tier A / B / C) */}
        <div className="lg:col-span-7 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <ShieldCheck className="w-4 h-4 text-emerald-400" />
              <h2 className="text-base font-semibold text-white">
                Statistici Comparate Meci (Stil Flashscore)
              </h2>
            </div>

            {/* Filtru Niveluri Încredere A / B / C */}
            <div className="flex bg-[#0B111E] p-1 rounded-lg border border-gray-800 text-[11px]">
              {[
                { id: "ALL", label: "Toate" },
                { id: "A", label: "Nivel A (Determinist)" },
                { id: "B", label: "Nivel B (Cinematic)" },
                { id: "C", label: "Nivel C (VLM/TV)" },
              ].map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setTierFilter(tab.id)}
                  className={`px-2 py-1 rounded-md font-medium transition cursor-pointer ${
                    tierFilter === tab.id
                      ? "bg-[#1F2937] text-white"
                      : "text-gray-400 hover:text-gray-200"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Header Echipe Stânga vs Dreapta */}
          <div className="flex items-center justify-between bg-[#0B111E] border border-gray-800 rounded-lg px-3.5 py-2 text-xs font-bold">
            <span className="flex items-center gap-2 text-white truncate max-w-[40%]">
              <span
                className="w-3 h-3 rounded-full shrink-0 border border-white/40"
                style={{ backgroundColor: color0 }}
              />
              {t0.name}
            </span>
            <span className="text-[10px] uppercase tracking-wider text-gray-500">
              Regula Onestității • A / B / C
            </span>
            <span className="flex items-center gap-2 text-white truncate max-w-[40%]">
              {t1.name}
              <span
                className="w-3 h-3 rounded-full shrink-0 border border-white/40"
                style={{ backgroundColor: color1 }}
              />
            </span>
          </div>

          {/* Rânduri Comparative Flashscore */}
          <div className="space-y-3 max-h-80 overflow-y-auto pr-1">
            {filteredFlashscoreRows.map((row) => {
              const hNum = Number(row.home_val) || 0;
              const aNum = Number(row.away_val) || 0;
              const sum = hNum + aNum;
              const homePct = sum > 0 ? Math.round((hNum / sum) * 100) : 50;
              const awayPct = sum > 0 ? 100 - homePct : 50;
              const tierCfg = TIER_STYLES[row.tier] || TIER_STYLES.A;

              return (
                <div
                  key={row.key}
                  className="bg-[#0B111E] border border-gray-800/80 rounded-xl p-3 space-y-1.5"
                >
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-bold text-white w-16 text-left">
                      {row.home_val}
                      {row.unit}
                    </span>

                    <div className="flex items-center gap-2 text-center">
                      <span className="font-medium text-gray-200">{row.label}</span>
                      <span
                        title={row.tier_label}
                        className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold ${tierCfg.badge}`}
                      >
                        {tierCfg.short}
                      </span>
                    </div>

                    <span className="font-bold text-white w-16 text-right">
                      {row.away_val}
                      {row.unit}
                    </span>
                  </div>

                  {/* Bară dublă proporțională stânga-dreapta */}
                  <div className="w-full h-2 bg-gray-800 rounded-full overflow-hidden flex gap-0.5">
                    <div
                      className="h-full transition-all duration-300"
                      style={{ width: `${homePct}%`, backgroundColor: color0 }}
                    />
                    <div
                      className="h-full transition-all duration-300"
                      style={{ width: `${awayPct}%`, backgroundColor: color1 }}
                    />
                  </div>

                  {row.note && (
                    <div className="flex items-center gap-1.5 text-[10px] text-gray-500 pt-0.5">
                      <Info className="w-3 h-3 shrink-0 text-gray-500" />
                      <span>{row.note}</span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
