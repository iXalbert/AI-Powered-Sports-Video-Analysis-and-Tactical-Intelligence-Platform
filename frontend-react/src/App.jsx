import React, { useState, useEffect } from "react";
import { onAuthStateChanged } from "firebase/auth";
import {
  LayoutDashboard,
  Crosshair,
  Video,
  BarChart3,
  FileText,
  Gauge,
  Cpu,
  LogIn,
  LogOut,
  Server,
  ChevronDown,
} from "lucide-react";
import {
  auth,
  loginWithGoogle,
  logoutUser,
  saveSessionToFirestore,
  loadUserSessionsFromFirestore,
} from "./firebase";
import {
  getApiUrl,
  setApiUrl,
  checkBackendHealth,
  getSessionResultsApi,
} from "./api";
import DashboardIngest from "./pages/DashboardIngest";
import PitchCalibration from "./pages/PitchCalibration";
import VideoRadar from "./pages/VideoRadar";
import TacticalAnalytics from "./pages/TacticalAnalytics";
import AiTacticalReport from "./pages/AiTacticalReport";
import ModelBenchmarking from "./pages/ModelBenchmarking";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard & Ingest", icon: LayoutDashboard },
  { id: "calibration", label: "Pitch Calibration", icon: Crosshair },
  { id: "radar", label: "Video & 2D Radar", icon: Video },
  { id: "analytics", label: "Tactical Analytics", icon: BarChart3 },
  { id: "report", label: "AI Tactical Report", icon: FileText },
  { id: "benchmark", label: "Model Benchmarking", icon: Gauge },
];

export default function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [user, setUser] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [sessions, setSessions] = useState([]);
  const [activeSessionData, setActiveSessionData] = useState(null);
  const [calibrationConfig, setCalibrationConfig] = useState({ auto_homography: true });
  const [sharedFile, setSharedFile] = useState(null);
  const [sharedFileId, setSharedFileId] = useState("");
  const [apiInput, setApiInput] = useState(getApiUrl());
  const [showApiModal, setShowApiModal] = useState(false);

  const refreshAllSessions = async (currentUser) => {
    const health = await checkBackendHealth();
    setBackendOnline(health.online);

    let merged = [...health.sessions];
    if (currentUser) {
      try {
        const fbSessions = await loadUserSessionsFromFirestore(currentUser.uid);
        fbSessions.forEach((fbs) => {
          if (!merged.some((m) => m.session_id === fbs.session_id)) {
            merged.push({
              session_id: fbs.session_id,
              label: `[Cloud] ${fbs.video_title} — ${fbs.team_a} vs ${fbs.team_b}`,
              sport: fbs.sport,
              full_payload: fbs.full_payload,
            });
          }
        });
      } catch (e) {
        console.warn("Firestore read:", e);
      }
    }
    setSessions(merged);
  };

  useEffect(() => {
    const unsub = onAuthStateChanged(auth, (u) => {
      setUser(u);
      refreshAllSessions(u);
    });
    return () => unsub();
  }, []);

  const handleSelectSession = async (sessionId) => {
    try {
      const data = await getSessionResultsApi(sessionId);
      setActiveSessionData(data);
    } catch {
      const cached = sessions.find((s) => s.session_id === sessionId && s.full_payload);
      if (cached) {
        setActiveSessionData(JSON.parse(cached.full_payload));
      }
    }
  };

  const handleAnalysisComplete = async (resultPayload) => {
    setActiveSessionData(resultPayload);
    if (user) {
      await saveSessionToFirestore(user.uid, resultPayload);
    }
    await refreshAllSessions(user);
    setActivePage("radar");
  };

  return (
    <div className="min-h-screen flex bg-[#0B111E] text-gray-100">
      {/* Sidebar Fix */}
      <aside className="w-64 bg-[#0E1525] border-r border-gray-800/80 flex flex-col justify-between shrink-0">
        <div>
          <div className="h-16 px-5 flex items-center gap-3 border-b border-gray-800/80">
            <div className="w-9 h-9 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400 font-bold">
              ⚽
            </div>
            <div>
              <div className="text-base font-extrabold tracking-wide text-white">
                TACTIC<span className="text-emerald-400">AI</span>
              </div>
              <div className="text-[10px] uppercase tracking-widest text-gray-500">
                Sports Video Intelligence
              </div>
            </div>
          </div>

          <nav className="p-3 space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = activePage === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActivePage(item.id)}
                  className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition cursor-pointer ${
                    isActive
                      ? "bg-emerald-500 text-gray-950 font-semibold shadow-md shadow-emerald-500/20"
                      : "text-gray-400 hover:bg-gray-800/50 hover:text-gray-200"
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {activeSessionData && (
            <div className="mx-3 mt-4 p-3 rounded-xl bg-[#111827] border border-gray-800">
              <div className="text-[10px] uppercase tracking-wider text-gray-500 font-semibold">
                Active Session
              </div>
              <div className="text-xs font-semibold text-white mt-1 truncate">
                {activeSessionData.stats?.teams?.["0"]?.name} vs{" "}
                {activeSessionData.stats?.teams?.["1"]?.name}
              </div>
              <div className="text-[11px] text-emerald-400 font-mono mt-0.5">
                ID: {activeSessionData.session_id}
              </div>
            </div>
          )}
        </div>

        <div className="p-3 border-t border-gray-800/80 space-y-2">
          <button
            onClick={() => setShowApiModal(true)}
            className="w-full bg-[#111827] hover:bg-gray-800/70 border border-gray-800 rounded-lg p-2.5 text-left transition cursor-pointer"
          >
            <div className="flex items-center justify-between text-xs">
              <span className="flex items-center gap-1.5 text-gray-300 font-medium">
                <Cpu className="w-3.5 h-3.5 text-emerald-400" />
                Backend / GPU
              </span>
              <span
                className={`px-2 py-0.5 rounded-full text-[10px] font-semibold ${
                  backendOnline
                    ? "bg-emerald-500/15 text-emerald-400"
                    : "bg-red-500/15 text-red-400"
                }`}
              >
                {backendOnline ? "Active" : "Offline"}
              </span>
            </div>
            <div className="text-[10px] text-gray-500 truncate mt-1">
              {getApiUrl()}
            </div>
          </button>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex-1 flex flex-col min-w-0">
        <header className="h-16 bg-[#0E1525]/90 border-b border-gray-800/80 px-6 flex items-center justify-between gap-4">
          <div className="text-xs text-gray-400">
            AI-Powered Sports Video Analysis &amp; Tactical Intelligence Platform
          </div>

          <div className="flex items-center gap-3">
            {sessions.length > 0 && (
              <div className="relative">
                <select
                  value={activeSessionData?.session_id || ""}
                  onChange={(e) => handleSelectSession(e.target.value)}
                  className="bg-[#111827] border border-gray-700 rounded-lg pl-3 pr-8 py-1.5 text-xs text-gray-200 focus:outline-none focus:border-emerald-500 appearance-none max-w-[260px] truncate"
                >
                  <option value="" disabled>
                    Select active match...
                  </option>
                  {sessions.map((s) => (
                    <option key={s.session_id} value={s.session_id}>
                      {s.label}
                    </option>
                  ))}
                </select>
                <ChevronDown className="w-3.5 h-3.5 text-gray-400 absolute right-2.5 top-2 pointer-events-none" />
              </div>
            )}

            <span
              className={`hidden sm:inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border ${
                backendOnline
                  ? "bg-emerald-500/10 text-emerald-400 border-emerald-500/20"
                  : "bg-amber-500/10 text-amber-400 border-amber-500/20"
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  backendOnline ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              {backendOnline ? "Ready for Ingestion" : "Connect Backend"}
            </span>

            {user ? (
              <div className="flex items-center gap-2.5 pl-2 border-l border-gray-800">
                {user.photoURL ? (
                  <img
                    src={user.photoURL}
                    alt="Profile"
                    className="w-8 h-8 rounded-full border border-emerald-500/40"
                  />
                ) : (
                  <div className="w-8 h-8 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-xs font-bold">
                    {user.email?.[0]?.toUpperCase()}
                  </div>
                )}
                <button
                  onClick={logoutUser}
                  title="Logout"
                  className="text-gray-400 hover:text-white p-1.5 rounded-lg hover:bg-gray-800 cursor-pointer"
                >
                  <LogOut className="w-4 h-4" />
                </button>
              </div>
            ) : (
              <button
                onClick={loginWithGoogle}
                className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium px-3 py-1.5 rounded-lg text-gray-200 transition cursor-pointer"
              >
                <LogIn className="w-3.5 h-3.5 text-emerald-400" />
                <span>Sign In (Firebase)</span>
              </button>
            )}
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">
          {activePage === "dashboard" && (
            <DashboardIngest
              sessions={sessions}
              onSelectSession={handleSelectSession}
              onAnalysisComplete={handleAnalysisComplete}
              onNavigate={setActivePage}
              backendOnline={backendOnline}
              calibrationConfig={calibrationConfig}
              sharedFile={sharedFile}
              setSharedFile={setSharedFile}
              sharedFileId={sharedFileId}
              setSharedFileId={setSharedFileId}
            />
          )}

          {activePage === "calibration" && (
            <PitchCalibration
              activeSessionData={activeSessionData}
              sharedFile={sharedFile}
              uploadedFileId={sharedFileId}
              setUploadedFileId={setSharedFileId}
              calibrationConfig={calibrationConfig}
              onSaveCalibration={setCalibrationConfig}
              onSessionUpdated={setActiveSessionData}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "radar" && (
            <VideoRadar
              activeSessionData={activeSessionData}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "analytics" && (
            <TacticalAnalytics
              activeSessionData={activeSessionData}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "report" && (
            <AiTacticalReport
              activeSessionData={activeSessionData}
              onNavigate={setActivePage}
            />
          )}

          {activePage === "benchmark" && (
            <ModelBenchmarking
              activeSessionData={activeSessionData}
              onNavigate={setActivePage}
            />
          )}
        </main>
      </div>

      {showApiModal && (
        <div className="fixed inset-0 bg-black/70 flex items-center justify-center z-50 p-4">
          <div className="bg-[#111827] border border-gray-700 rounded-xl p-5 max-w-md w-full space-y-4">
            <div className="flex items-center gap-2 text-white font-semibold">
              <Server className="w-4 h-4 text-emerald-400" />
              <span>Configurează URL Backend (Local sau Colab)</span>
            </div>
            <p className="text-xs text-gray-400">
              Folosește <code className="text-emerald-400">http://127.0.0.1:8000</code> pentru rulare locală sau lipește link-ul <code className="text-emerald-400">https://....trycloudflare.com</code> din Google Colab.
            </p>
            <input
              type="text"
              value={apiInput}
              onChange={(e) => setApiInput(e.target.value)}
              className="w-full bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-sm text-white"
            />
            <div className="flex justify-end gap-2">
              <button
                onClick={() => setShowApiModal(false)}
                className="px-3.5 py-1.5 text-xs text-gray-400 hover:text-white cursor-pointer"
              >
                Anulează
              </button>
              <button
                onClick={() => {
                  setApiUrl(apiInput);
                  setShowApiModal(false);
                  refreshAllSessions(user);
                }}
                className="bg-emerald-500 text-gray-950 font-semibold text-xs px-4 py-1.5 rounded-lg cursor-pointer"
              >
                Salvează &amp; Conectează
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}