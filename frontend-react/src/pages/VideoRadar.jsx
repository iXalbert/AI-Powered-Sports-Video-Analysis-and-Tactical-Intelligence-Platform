import React, { useState, useRef, useMemo, useEffect } from "react";
import {
  Play,
  Pause,
  RotateCcw,
  RotateCw,
  ChevronLeft,
  ChevronRight,
  CheckSquare,
  Square,
  Activity,
  Video as VideoIcon,
  Crosshair,
} from "lucide-react";

import { getApiUrl, getTrackingFramesApi } from "../api";
import { Delaunay } from "d3-delaunay";

// Calculează Convex Hull (algoritmul Monotone Chain) pentru punctele jucătorilor pe terenul 2D
function computeConvexHull(points) {
  if (points.length < 3) return points;
  const sorted = [...points].sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
  const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }
  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

// Calculează aria poligonului Convex Hull în m² (teren standard 105m x 68m)
function computeHullAreaSqM(hull) {
  if (!hull || hull.length < 3) return "0.0";
  let area = 0;
  for (let i = 0; i < hull.length; i++) {
    const j = (i + 1) % hull.length;
    const x1 = (hull[i].x / 100) * 105;
    const y1 = (hull[i].y / 100) * 68;
    const x2 = (hull[j].x / 100) * 105;
    const y2 = (hull[j].y / 100) * 68;
    area += x1 * y2 - x2 * y1;
  }
  return Math.round(Math.abs(area) / 2);
}

function computePolygonArea(polygon) {
  if (!polygon || polygon.length < 3) return 0;
  let area = 0;
  for (let i = 0; i < polygon.length - 1; i++) {
    area += polygon[i][0] * polygon[i + 1][1] - polygon[i + 1][0] * polygon[i][1];
  }
  return Math.abs(area) / 2;
}


export default function VideoRadar({ activeSessionData, onNavigate }) {
  const videoRef = useRef(null);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(90);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [selectedEvent, setSelectedEvent] = useState(null);
  const [trackingFrames, setTrackingFrames] = useState([]);

  // Toggle-uri din header
  const [toggles, setToggles] = useState({
    boxes: true,
    ids: true,
    vectors: true,
    possession: true,
    voronoi: true,
  });


  const sid = activeSessionData?.session_id;

  useEffect(() => {
    let active = true;
    if (!sid) return;
    getTrackingFramesApi(sid)
      .then((res) => {
        if (active && Array.isArray(res.frames)) {
          setTrackingFrames(res.frames);
        }
      })
      .catch(() => {
        if (active) setTrackingFrames([]);
      });
    return () => {
      active = false;
    };
  }, [sid]);

    useEffect(() => {
        let rafId;
        const syncTime = () => {
        if (videoRef.current && !videoRef.current.paused) {
            setCurrentTime(videoRef.current.currentTime);
        }
        rafId = requestAnimationFrame(syncTime);
        };
        if (isPlaying) {
        rafId = requestAnimationFrame(syncTime);
        }
        return () => {
        if (rafId) cancelAnimationFrame(rafId);
        };
    }, [isPlaying]);


  if (!activeSessionData) {
    return (
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-10 space-y-3">
        <VideoIcon className="w-10 h-10 text-emerald-400 mx-auto" />
        <h2 className="text-lg font-bold text-white">Nicio sesiune selectată</h2>
        <p className="text-sm text-gray-400">
          Selectează un meci analizat din selectorul de sus sau pornește o analiză nouă din Dashboard &amp; Ingest.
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
  const t0 = stats.teams?.["0"] || { name: "Team A", jersey_hex: "#3B82F6", attacking_share_pct: 54 };
  const t1 = stats.teams?.["1"] || { name: "Team B", jersey_hex: "#F3F4F6", attacking_share_pct: 46 };
  const timelineEvents = stats.timeline_events || [];
  const startOffset = stats.video_info?.start_sec || 0;
  const videoUrl = visuals.video_url
    ? visuals.video_url.startsWith("http")
      ? visuals.video_url
      : `${getApiUrl()}${visuals.video_url}`
    : "";

  const {
    teamAPlayers,
    teamBPlayers,
    ballPos,
    prevBallPos,
    ballTrail,
    ballDistToGoal,
    isRealTelemetry,
    activePhaseTeam,
    liveEvent,
  } = useMemo(() => {
    const targetSec = startOffset + currentTime;
    const currentEv =
      timelineEvents.find((ev) => Math.abs((ev.timestamp_sec || 0) - targetSec) <= 1.2) || null;

    if (trackingFrames.length > 0) {
            let i0 = 0;
      for (let i = 0; i < trackingFrames.length - 1; i++) {
        if ((trackingFrames[i].timestamp_sec || 0) <= targetSec) {
          i0 = i;
        } else {
          break;
        }
      }
      const bestIdx = i0;
      const f0 = trackingFrames[i0];
      const f1 = trackingFrames[Math.min(i0 + 1, trackingFrames.length - 1)];
      const t0s = f0?.timestamp_sec || 0;
      const t1s = f1?.timestamp_sec || t0s;
      const alpha = t1s > t0s ? Math.max(0, Math.min(1, (targetSec - t0s) / (t1s - t0s))) : 0;

      const prevFrame = i0 > 0 ? trackingFrames[i0 - 1] : null;
      const prevPlayerMap = new Map();
      if (prevFrame?.players) {
        prevFrame.players.forEach((p) => {
          if (p.track_id != null && p.pitch_norm) {
            prevPlayerMap.set(p.track_id, p.pitch_norm);
          }
        });
      }

      const f1Map = new Map();
      (f1?.players || []).forEach((p) => {
        if (p.track_id != null && p.pitch_norm) f1Map.set(p.track_id, p.pitch_norm);
      });

      const aList = [];
      const bList = [];
      (f0?.players || []).forEach((p) => {
        const [x0, y0] = p.pitch_norm || [0.5, 0.5];
        const nextNorm = f1Map.get(p.track_id);
        const nx = nextNorm ? x0 + (nextNorm[0] - x0) * alpha : x0;
        const ny = nextNorm ? y0 + (nextNorm[1] - y0) * alpha : y0;
        const px = Math.max(3, Math.min(97, nx * 100));
        const py = Math.max(4, Math.min(96, ny * 100));
        const prev = prevPlayerMap.get(p.track_id);
        const vx = prev ? (nx - prev[0]) * 180 : 0;
        const vy = prev ? (ny - prev[1]) * 180 : 0;

        const item = {
          id: p.jersey_number ? `${p.track_id}(${p.jersey_number})` : (p.track_id ?? "?"),
          x: px,
          y: py,
          vx: Math.max(-7, Math.min(7, vx)),
          vy: Math.max(-7, Math.min(7, vy)),
          gk: false,
        };
        if (p.team_id === 0) aList.push(item);
        else if (p.team_id === 1) bList.push(item);
      });

      // Colectăm ultimele poziții valide ale mingii (fără teleportare la 50,50)
      // Colectăm ultimele poziții valide ale mingii, resetând dâra la salturi mari
      const trail = [];
      const lookbackStart = Math.max(0, bestIdx - 12);
      for (let i = lookbackStart; i <= bestIdx; i++) {
        const bn = trackingFrames[i]?.ball_norm;
        if (!bn) continue;
        const pt = {
          x: Math.max(2, Math.min(98, bn[0] * 100)),
          y: Math.max(3, Math.min(97, bn[1] * 100)),
        };
        if (trail.length > 0) {
          const prev = trail[trail.length - 1];
          if (Math.hypot(pt.x - prev.x, pt.y - prev.y) > 22) {
            trail.length = 0;
          }
        }
        trail.push(pt);
      }


      const bPos = trail.length > 0 ? trail[trail.length - 1] : null;
      const pbPos = trail.length > 1 ? trail[trail.length - 2] : bPos;

      const bxMeters = bPos ? (bPos.x / 100) * 105 : 52.5;
      const byMeters = bPos ? (bPos.y / 100) * 68 : 34;
      const dLeft = Math.hypot(bxMeters - 0, byMeters - 34);
      const dRight = Math.hypot(105 - bxMeters, byMeters - 34);
      const distMeters = bPos ? Math.min(dLeft, dRight).toFixed(1) : "—";

      return {
        teamAPlayers: aList,
        teamBPlayers: bList,
        ballPos: bPos,
        prevBallPos: pbPos,
        ballTrail: trail.slice(-12),
        ballDistToGoal: distMeters,
        isRealTelemetry: true,
        activePhaseTeam: f0?.attacking_team || null,
        liveEvent: currentEv,
      };
    }

    return {
      teamAPlayers: [],
      teamBPlayers: [],
      ballPos: null,
      prevBallPos: null,
      ballTrail: [],
      ballDistToGoal: "—",
      isRealTelemetry: false,
      activePhaseTeam: null,
      liveEvent: currentEv,
    };
  }, [trackingFrames, currentTime, startOffset, timelineEvents]);

  const hullA = useMemo(() => computeConvexHull(teamAPlayers.filter((p) => !p.gk)), [teamAPlayers]);
  const hullB = useMemo(() => computeConvexHull(teamBPlayers.filter((p) => !p.gk)), [teamBPlayers]);
  const hullAreaA = useMemo(() => computeHullAreaSqM(hullA), [hullA]);
  const hullAreaB = useMemo(() => computeHullAreaSqM(hullB), [hullB]);

    const { voronoiCells, pitchControlA, pitchControlB } = useMemo(() => {
    const allPlayers = [
      ...teamAPlayers.map((p) => ({
        x: (p.x / 100) * 101 + 2,
        y: (p.y / 100) * 64 + 2,
        team: 0,
      })),
      ...teamBPlayers.map((p) => ({
        x: (p.x / 100) * 101 + 2,
        y: (p.y / 100) * 64 + 2,
        team: 1,
      })),
    ];

    if (allPlayers.length < 2) {
      return { voronoiCells: [], pitchControlA: 50, pitchControlB: 50 };
    }

    const delaunay = Delaunay.from(
      allPlayers,
      (d) => d.x,
      (d) => d.y
    );
    const voronoi = delaunay.voronoi([2, 2, 103, 66]);

    const cells = [];
    let areaA = 0;
    let areaB = 0;

    allPlayers.forEach((p, i) => {
      const poly = voronoi.cellPolygon(i);
      if (!poly) return;
      const area = computePolygonArea(poly);
      if (p.team === 0) areaA += area;
      else areaB += area;

      cells.push({
        team: p.team,
        points: poly.map((pt) => `${pt[0].toFixed(2)},${pt[1].toFixed(2)}`).join(" "),
      });
    });

    const total = areaA + areaB || 1;
    return {
      voronoiCells: cells,
      pitchControlA: Math.round((areaA / total) * 100),
      pitchControlB: Math.round((areaB / total) * 100),
    };
  }, [teamAPlayers, teamBPlayers]);


  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play();
      setIsPlaying(true);
    } else {
      videoRef.current.pause();
      setIsPlaying(false);
    }
  };

  const skipSeconds = (delta) => {
    if (!videoRef.current) return;
    const next = Math.max(0, Math.min(duration, videoRef.current.currentTime + delta));
    videoRef.current.currentTime = next;
    setCurrentTime(next);
  };

  const videoFps = stats.video_info?.fps || 25;

  const stepFrame = (dir) => {
    if (!videoRef.current) return;
    if (!videoRef.current.paused) {
      videoRef.current.pause();
      setIsPlaying(false);
    }
    const frameDur = 1 / videoFps;
    const next = Math.max(0, Math.min(duration, videoRef.current.currentTime + dir * frameDur));
    videoRef.current.currentTime = next;
    setCurrentTime(next);
  };

  const setSpeed = (spd) => {
    setPlaybackRate(spd);
    if (videoRef.current) videoRef.current.playbackRate = spd;
  };


  const changeSpeed = () => {
    const speeds = [1, 1.5, 0.5, 0.25];
    const next = speeds[(speeds.indexOf(playbackRate) + 1) % speeds.length];
    setPlaybackRate(next);
    if (videoRef.current) videoRef.current.playbackRate = next;
  };

  const jumpToEvent = (ev) => {
    setSelectedEvent(ev);
    if (videoRef.current) {
      const rel = Math.max(0, (ev.timestamp_sec || 0) - startOffset);
      videoRef.current.currentTime = rel;
      setCurrentTime(rel);
      videoRef.current.play();
      setIsPlaying(true);
    }
  };

  const formatTime = (sec) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  };

    const getEventColor = (label = "") => {
    const l = label.toLowerCase();
    if (l.includes("anulat")) return "#F59E0B";
    if (l.includes("gol") || l.includes("goal")) return "#10B981";
    if (l.includes("șut") || l.includes("shot")) return "#3B82F6";
    if (l.includes("fault") || l.includes("foul")) return "#EF4444";
    return "#F59E0B";
  };


  return (
    <div className="space-y-5">
      {/* Top Header & Toggles */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <div className="text-xs text-gray-400">
            Session: <span className="text-emerald-400 font-mono">{activeSessionData.session_id}</span> •{" "}
            {activeSessionData.model_used} + {activeSessionData.tracker_used}
          </div>
          <h1 className="text-xl font-bold text-white mt-0.5">
            Match Video Analysis &amp; 2D Tactical Radar
          </h1>
        </div>

        {/* 4 Toggle Checkboxes */}
        <div className="flex flex-wrap items-center gap-2">
          {[
            { key: "boxes", label: "Show Bounding Boxes" },
            { key: "ids", label: "Show ID Tags" },
            { key: "vectors", label: "Show Velocity Vectors" },
            { key: "possession", label: "Show Possession" },
            { key: "voronoi", label: "Show Voronoi" },
          ].map((t) => {
            const active = toggles[t.key];
            return (
              <button
                key={t.key}
                onClick={() => setToggles({ ...toggles, [t.key]: !active })}
                className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border text-xs font-medium transition cursor-pointer ${
                  active
                    ? "bg-emerald-500/15 border-emerald-500/30 text-emerald-300"
                    : "bg-[#111827] border-gray-800 text-gray-400"
                }`}
              >
                {active ? <CheckSquare className="w-3.5 h-3.5 text-emerald-400" /> : <Square className="w-3.5 h-3.5" />}
                <span>{t.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Split View: Video Feed (Left) & 2D Orthographic Radar (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Live Video Tracking Feed */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex flex-col justify-between space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white">
                Live Video Tracking Feed (Broadcasting Cam)
              </h2>
              <p className="text-[11px] text-gray-400">
                H.264 annotated stream • Match Clock: {formatTime(currentTime + startOffset)}
              </p>
            </div>
            <span className="text-[11px] font-mono bg-[#0B111E] border border-gray-800 px-2.5 py-1 rounded text-emerald-400">
              FPS: {stats.video_info?.fps?.toFixed(1) || "25.0"}
            </span>
          </div>

          <div className="relative w-full aspect-video bg-black rounded-xl overflow-hidden border border-gray-800">
            {videoUrl ? (
              <>
                <video
                  ref={videoRef}
                  src={videoUrl}
                  onTimeUpdate={(e) => setCurrentTime(e.target.currentTime)}
                  onLoadedMetadata={(e) => setDuration(e.target.duration || 30)}
                  onPlay={() => setIsPlaying(true)}
                  onPause={() => setIsPlaying(false)}
                  controls
                  className="w-full h-full object-contain"
                />
                {liveEvent && (
                  <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 bg-[#0B111E]/90 border border-emerald-500/40 px-3 py-1.5 rounded-lg text-xs text-white shadow-lg">
                    <span
                      className="w-2 h-2 rounded-full animate-pulse"
                      style={{ backgroundColor: getEventColor(liveEvent.label) }}
                    />
                    <span className="font-medium">{liveEvent.label}</span>
                  </div>
                )}
              </>
            ) : (
              <div className="w-full h-full flex items-center justify-center text-xs text-gray-500">
                Videoclipul adnotat nu este disponibil pentru această sesiune.
              </div>
            )}
          </div>

          {/* Custom Transport Bar */}
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#0B111E] border border-gray-800 rounded-lg px-3 py-2">
            <div className="flex items-center gap-1.5">
              <button
                onClick={togglePlay}
                className="w-8 h-8 rounded-lg bg-emerald-500 hover:bg-emerald-400 text-gray-950 flex items-center justify-center cursor-pointer"
              >
                {isPlaying ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              </button>
              <button
                onClick={() => skipSeconds(-5)}
                className="p-1.5 text-gray-400 hover:text-white rounded hover:bg-gray-800 cursor-pointer"
                title="-5s"
              >
                <RotateCcw className="w-4 h-4" />
              </button>
              <button
                onClick={() => stepFrame(-1)}
                className="flex items-center px-1.5 py-1 text-[11px] font-mono text-gray-300 hover:text-white rounded hover:bg-gray-800 cursor-pointer"
                title="-1 frame"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
                1f
              </button>
              <button
                onClick={() => stepFrame(1)}
                className="flex items-center px-1.5 py-1 text-[11px] font-mono text-gray-300 hover:text-white rounded hover:bg-gray-800 cursor-pointer"
                title="+1 frame"
              >
                1f
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => skipSeconds(5)}
                className="p-1.5 text-gray-400 hover:text-white rounded hover:bg-gray-800 cursor-pointer"
                title="+5s"
              >
                <RotateCw className="w-4 h-4" />
              </button>
              <span className="text-xs font-mono text-gray-300 ml-1.5">
                {formatTime(currentTime)} / {formatTime(duration)}
              </span>
            </div>

            <div className="flex items-center gap-1 bg-[#111827] border border-gray-800 rounded-md p-0.5">
              {[0.25, 0.5, 1, 1.5].map((spd) => (
                <button
                  key={spd}
                  onClick={() => setSpeed(spd)}
                  className={`px-2 py-0.5 rounded text-[11px] font-semibold cursor-pointer transition ${
                    playbackRate === spd
                      ? "bg-emerald-500 text-gray-950"
                      : "text-gray-400 hover:text-white"
                  }`}
                >
                  {spd}x
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Right: 2D Tactical Radar Projection (Orthographic Pitch) */}
        <div className="lg:col-span-6 bg-[#111827] border border-gray-800/80 rounded-xl p-4 flex flex-col justify-between space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white">
                2D Tactical Radar Projection (Orthographic Pitch)
              </h2>
              <p className="text-[11px] text-gray-400">
                Synchronized team compact shape / Convex Hull &amp; ball vector
              </p>
            </div>
            <span
              className={`text-[10px] px-2 py-0.5 rounded border ${
                isRealTelemetry
                  ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                  : "bg-blue-500/10 text-blue-300 border-blue-500/20"
              }`}
            >
              {isRealTelemetry ? `2D Telemetry (${trackingFrames.length} frames)` : "Live Sync Preview"}
            </span>
          </div>

          {/* Interactive Multi-Sport SVG Pitch */}
          <div className="relative w-full aspect-video bg-[#0B1322] rounded-xl border border-gray-800 overflow-hidden p-2">
            <svg viewBox="0 0 105 68" className="w-full h-full">
              {(() => {
                const sp = (activeSessionData?.sport || "Fotbal").toLowerCase();
                if (sp.includes("handbal") || sp.includes("handball")) {
                  return (
                    <>
                      <rect x="2" y="2" width="101" height="64" fill="#132A4A" stroke="#60A5FA" strokeWidth="0.6" />
                      <line x1="52.5" y1="2" x2="52.5" y2="66" stroke="#93C5FD" strokeWidth="0.5" />
                      <circle cx="52.5" cy="34" r="2.2" fill="none" stroke="#93C5FD" strokeWidth="0.5" />
                      {/* Semicercuri 6m (solid) si 9m (punctat) */}
                      <path d="M 2,16 A 18,18 0 0,1 2,52" fill="rgba(59,130,246,0.18)" stroke="#E2E8F0" strokeWidth="0.6" />
                      <path d="M 103,16 A 18,18 0 0,0 103,52" fill="rgba(59,130,246,0.18)" stroke="#E2E8F0" strokeWidth="0.6" />
                      <path d="M 2,9 A 25,25 0 0,1 2,59" fill="none" stroke="#93C5FD" strokeWidth="0.45" strokeDasharray="1.5,1.2" />
                      <path d="M 103,9 A 25,25 0 0,0 103,59" fill="none" stroke="#93C5FD" strokeWidth="0.45" strokeDasharray="1.5,1.2" />
                    </>
                  );
                }
                if (sp.includes("baschet") || sp.includes("basketball")) {
                  return (
                    <>
                      <rect x="2" y="2" width="101" height="64" fill="#3B2314" stroke="#F59E0B" strokeWidth="0.6" />
                      <line x1="52.5" y1="2" x2="52.5" y2="66" stroke="#FBBF24" strokeWidth="0.5" />
                      <circle cx="52.5" cy="34" r="6.5" fill="none" stroke="#FBBF24" strokeWidth="0.5" />
                      <rect x="2" y="22" width="19" height="24" fill="rgba(245,158,11,0.16)" stroke="#FBBF24" strokeWidth="0.5" />
                      <rect x="84" y="22" width="19" height="24" fill="rgba(245,158,11,0.16)" stroke="#FBBF24" strokeWidth="0.5" />
                      <path d="M 2,9 A 26,26 0 0,1 2,59" fill="none" stroke="#FDE68A" strokeWidth="0.55" />
                      <path d="M 103,9 A 26,26 0 0,0 103,59" fill="none" stroke="#FDE68A" strokeWidth="0.55" />
                    </>
                  );
                }
                if (sp.includes("volei") || sp.includes("volleyball") || sp.includes("tenis") || sp.includes("tennis")) {
                  return (
                    <>
                      <rect x="2" y="2" width="101" height="64" fill="#172B4D" stroke="#94A3B8" strokeWidth="0.6" />
                      <line x1="52.5" y1="1" x2="52.5" y2="67" stroke="#38BDF8" strokeWidth="0.9" strokeDasharray="1.5,1" />
                      <line x1="35" y1="2" x2="35" y2="66" stroke="#64748B" strokeWidth="0.45" />
                      <line x1="70" y1="2" x2="70" y2="66" stroke="#64748B" strokeWidth="0.45" />
                    </>
                  );
                }
                if (sp.includes("hochei") || sp.includes("hockey")) {
                  return (
                    <>
                      <rect x="2" y="2" width="101" height="64" rx="8" fill="#E2E8F0" stroke="#38BDF8" strokeWidth="0.7" />
                      <line x1="52.5" y1="2" x2="52.5" y2="66" stroke="#EF4444" strokeWidth="0.7" />
                      <line x1="36" y1="2" x2="36" y2="66" stroke="#2563EB" strokeWidth="0.6" />
                      <line x1="69" y1="2" x2="69" y2="66" stroke="#2563EB" strokeWidth="0.6" />
                      <circle cx="52.5" cy="34" r="7.5" fill="none" stroke="#2563EB" strokeWidth="0.5" />
                    </>
                  );
                }
                return (
                  <>
                    <rect x="2" y="2" width="101" height="64" fill="#0D1729" stroke="#334155" strokeWidth="0.5" />
                    <line x1="52.5" y1="2" x2="52.5" y2="66" stroke="#334155" strokeWidth="0.5" />
                    <circle cx="52.5" cy="34" r="9.15" fill="none" stroke="#334155" strokeWidth="0.5" />
                    <circle cx="52.5" cy="34" r="0.6" fill="#64748B" />
                    <rect x="2" y="13.84" width="16.5" height="40.32" fill="none" stroke="#334155" strokeWidth="0.5" />
                    <rect x="2" y="24.84" width="5.5" height="18.32" fill="none" stroke="#334155" strokeWidth="0.5" />
                    <rect x="86.5" y="13.84" width="16.5" height="40.32" fill="none" stroke="#334155" strokeWidth="0.5" />
                    <rect x="97.5" y="24.84" width="5.5" height="18.32" fill="none" stroke="#334155" strokeWidth="0.5" />
                  </>
                );
              })()}

              {/* Voronoi Pitch Control */}
              {toggles.voronoi &&
                voronoiCells.map((cell, idx) => (
                  <polygon
                    key={`vor-${idx}`}
                    points={cell.points}
                    fill={
                      cell.team === 0
                        ? t0.jersey_hex || "#3B82F6"
                        : t1.jersey_hex || "#F3F4F6"
                    }
                    fillOpacity="0.16"
                    stroke={
                      cell.team === 0
                        ? t0.jersey_hex || "#3B82F6"
                        : t1.jersey_hex || "#E5E7EB"
                    }
                    strokeOpacity="0.45"
                    strokeWidth="0.25"
                  />
                ))}

              {/* Convex Hull Team A */}
              {toggles.boxes && hullA.length >= 3 && (
                <polygon
                  points={hullA.map((p) => `${(p.x / 100) * 101 + 2},${(p.y / 100) * 64 + 2}`).join(" ")}
                  fill="rgba(59, 130, 246, 0.16)"
                  stroke="#3B82F6"
                  strokeWidth="0.45"
                />
              )}

              {/* Convex Hull Team B */}
              {toggles.boxes && hullB.length >= 3 && (
                <polygon
                  points={hullB.map((p) => `${(p.x / 100) * 101 + 2},${(p.y / 100) * 64 + 2}`).join(" ")}
                  fill="rgba(243, 244, 246, 0.12)"
                  stroke="#E5E7EB"
                  strokeWidth="0.45"
                />
              )}

              {/* Player Velocity Vectors */}
              {toggles.vectors &&
                teamAPlayers.map((p, i) => {
                  const cx = (p.x / 100) * 101 + 2;
                  const cy = (p.y / 100) * 64 + 2;
                  return (
                    <line
                      key={`va-${i}`}
                      x1={cx}
                      y1={cy}
                      x2={cx + (p.vx || 0)}
                      y2={cy + (p.vy || 0)}
                      stroke="#3B82F6"
                      strokeWidth="0.4"
                      opacity="0.8"
                    />
                  );
                })}

              {toggles.vectors &&
                teamBPlayers.map((p, i) => {
                  const cx = (p.x / 100) * 101 + 2;
                  const cy = (p.y / 100) * 64 + 2;
                  return (
                    <line
                      key={`vb-${i}`}
                      x1={cx}
                      y1={cy}
                      x2={cx + (p.vx || 0)}
                      y2={cy + (p.vy || 0)}
                      stroke="#E5E7EB"
                      strokeWidth="0.4"
                      opacity="0.8"
                    />
                  );
                })}

              {/* Ball Motion Trail */}
              {toggles.vectors && ballTrail.length > 1 && (
                <polyline
                  points={ballTrail.map((p) => `${(p.x / 100) * 101 + 2},${(p.y / 100) * 64 + 2}`).join(" ")}
                  fill="none"
                  stroke="#FACC15"
                  strokeWidth="0.6"
                  strokeOpacity="0.45"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                />
              )}

              {/* Ball Pass Vector */}
              {toggles.vectors && ballPos && prevBallPos && (
                <line
                  x1={(prevBallPos.x / 100) * 101 + 2}
                  y1={(prevBallPos.y / 100) * 64 + 2}
                  x2={(ballPos.x / 100) * 101 + 2}
                  y2={(ballPos.y / 100) * 64 + 2}
                  stroke="#FACC15"
                  strokeWidth="0.65"
                  strokeDasharray="1,0.8"
                />
              )}

              {/* Players Team A */}
              {teamAPlayers.map((p, idx) => {
                const cx = (p.x / 100) * 101 + 2;
                const cy = (p.y / 100) * 64 + 2;
                return (
                  <g key={`a-${p.id}-${idx}`}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r="2.1"
                      fill={p.gk ? "#F97316" : t0.jersey_hex || "#3B82F6"}
                      stroke="#FFFFFF"
                      strokeWidth="0.35"
                    />
                    {toggles.ids && (
                      <text
                        x={cx}
                        y={cy + 0.75}
                        textAnchor="middle"
                        fontSize="2.0"
                        fontWeight="bold"
                        fill="#FFFFFF"
                      >
                        {p.id}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Players Team B */}
              {teamBPlayers.map((p, idx) => {
                const cx = (p.x / 100) * 101 + 2;
                const cy = (p.y / 100) * 64 + 2;
                return (
                  <g key={`b-${p.id}-${idx}`}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r="2.1"
                      fill={p.gk ? "#F97316" : t1.jersey_hex || "#F3F4F6"}
                      stroke="#111827"
                      strokeWidth="0.35"
                    />
                    {toggles.ids && (
                      <text
                        x={cx}
                        y={cy + 0.75}
                        textAnchor="middle"
                        fontSize="2.0"
                        fontWeight="bold"
                        fill={p.gk ? "#FFFFFF" : "#111827"}
                      >
                        {p.id}
                      </text>
                    )}
                  </g>
                );
              })}

              {/* Ball Possession Halo */}
              {toggles.possession && ballPos && (
                <circle
                  cx={(ballPos.x / 100) * 101 + 2}
                  cy={(ballPos.y / 100) * 64 + 2}
                  r={liveEvent ? "4.6" : "3.4"}
                  fill="rgba(250, 204, 21, 0.2)"
                  stroke={liveEvent ? getEventColor(liveEvent.label) : "#FACC15"}
                  strokeWidth="0.35"
                />
              )}

              {/* Ball */}
              {ballPos && (
                <circle
                  cx={(ballPos.x / 100) * 101 + 2}
                  cy={(ballPos.y / 100) * 64 + 2}
                  r="1.4"
                  fill="#FACC15"
                  stroke="#0B111E"
                  strokeWidth="0.35"
                />
              )}
            </svg>

            {toggles.possession && activePhaseTeam && (
              <div className="absolute top-3 left-3 bg-[#0B111E]/90 border border-gray-700 px-2.5 py-1 rounded text-[11px] text-white">
                Possession: <strong className="text-emerald-400">{activePhaseTeam}</strong>
              </div>
            )}
          </div>

          {/* 3 Live Tactical Metrics Footer */}
          <div className="grid grid-cols-4 gap-2 bg-[#0B111E] border border-gray-800 rounded-lg px-3 py-2 text-xs">
            <div>
              <span className="text-gray-400 block text-[11px]">Live Possession:</span>
              <span className="font-semibold text-white">
                <span className="text-blue-400">{t0.name}: {t0.attacking_share_pct}%</span> |{" "}
                <span className="text-emerald-400">{t1.name}: {t1.attacking_share_pct}%</span>
              </span>
            </div>
            <div>
              <span className="text-gray-400 block text-[11px]">Team Compactness (Hull):</span>
              <span className="font-semibold text-white">
                <span className="text-blue-400">{hullAreaA} m²</span> |{" "}
                <span className="text-emerald-400">{hullAreaB} m²</span>
              </span>
            </div>
            <div>
              <span className="text-gray-400 block text-[11px]">Distance Ball-to-Goal:</span>
              <span className="font-bold text-amber-400">{ballDistToGoal}m</span>
            </div>
            <div>
              <span className="text-gray-400 block text-[11px]">Pitch Control (Voronoi):</span>
              <span className="font-semibold text-white">
                <span className="text-blue-400">{pitchControlA}%</span> |{" "}
                <span className="text-emerald-400">{pitchControlB}%</span>
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Section: Live Event Timeline */}
      <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-white">Live Event Timeline</h2>
          </div>

          {/* Legend */}
          <div className="flex flex-wrap items-center gap-4 text-xs text-gray-300">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Goals
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-500" /> Shots
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-red-500" /> Fouls
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-500" /> Passes / Possession
            </span>
          </div>
        </div>

        {/* Interactive Scrubber Track with Event Markers */}
        <div className="relative pt-8 pb-2 px-2">
          {/* Selected Event Floating Callout */}
          {selectedEvent && (
            <div className="mb-3 inline-flex items-center gap-2 bg-[#0B111E] border border-emerald-500/40 text-xs px-3 py-1.5 rounded-lg text-white">
              <Crosshair className="w-3.5 h-3.5 text-emerald-400" />
              <span>{selectedEvent.label}</span>
            </div>
          )}

          <div className="relative h-2 bg-gray-800 rounded-full">
            {/* Current Playhead Progress */}
            <div
              className="absolute top-0 left-0 h-2 bg-emerald-500/40 rounded-full"
              style={{ width: `${Math.min(100, (currentTime / Math.max(1, duration)) * 100)}%` }}
            />

            {/* Event Pins */}
            {timelineEvents.map((ev, idx) => {
              const relSec = Math.max(0, (ev.timestamp_sec || 0) - startOffset);
              const leftPct = Math.min(98, Math.max(2, (relSec / Math.max(1, duration)) * 100));
              const col = getEventColor(ev.label);
              return (
                <button
                  key={idx}
                  onClick={() => jumpToEvent(ev)}
                  title={ev.label}
                  style={{ left: `${leftPct}%`, backgroundColor: col }}
                  className="absolute -top-1.5 -translate-x-1/2 w-2 h-5 rounded-sm hover:scale-125 transition cursor-pointer"
                />
              );
            })}
          </div>

          <input
            type="range"
            min={0}
            max={Math.max(0.1, duration)}
            step={1 / videoFps}
            value={Math.min(currentTime, duration)}
            onChange={(e) => {
              const val = Number(e.target.value);
              setCurrentTime(val);
              if (videoRef.current) videoRef.current.currentTime = val;
            }}
            className="w-full mt-2 accent-emerald-500 cursor-pointer h-1.5 bg-gray-800 rounded-lg"
          />


          <div className="flex justify-between text-[11px] font-mono text-gray-500 mt-2">
            <span>{formatTime(startOffset)}</span>
            <span>{formatTime(startOffset + duration * 0.25)}</span>
            <span>{formatTime(startOffset + duration * 0.5)}</span>
            <span>{formatTime(startOffset + duration * 0.75)}</span>
            <span>{formatTime(startOffset + duration)}</span>
          </div>
        </div>
      </div>
    </div>
  );
}
