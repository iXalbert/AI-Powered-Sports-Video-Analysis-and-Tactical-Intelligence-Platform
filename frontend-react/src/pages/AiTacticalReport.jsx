import React, { useState } from "react";
import {
  FileText,
  Download,
  Share2,
  CheckCircle2,
  Send,
  MessageSquare,
} from "lucide-react";

import { getApiUrl, askTacticalChatApi } from "../api";

export default function AiTacticalReport({ activeSessionData, onNavigate }) {
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Salut! Sunt asistentul tău tactic TacticAI. Întreabă-mă despre fazele detectate, posesie, pressing sau distribuția pe flancuri a acestui meci.",
    },
  ]);

  if (!activeSessionData) {
    return (
      <div className="bg-[#111827] border border-gray-800 rounded-xl p-10 text-center max-w-xl mx-auto mt-10 space-y-3">
        <FileText className="w-10 h-10 text-emerald-400 mx-auto" />
        <h2 className="text-lg font-bold text-white">Nicio sesiune selectată</h2>
        <p className="text-sm text-gray-400">
          Selectează o sesiune analizată pentru a vizualiza raportul tactic generat de Gemini.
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
  const t0 = stats.teams?.["0"] || { name: "Team A", attacking_share_pct: 52, avg_line_height_pct: 54 };
  const t1 = stats.teams?.["1"] || { name: "Team B", attacking_share_pct: 48, avg_line_height_pct: 47 };
  const keyFrames = visuals.key_frames || [];
  const reportObj = activeSessionData.tactical_report || {};

  const formattedReportText =
    typeof reportObj === "string"
      ? reportObj
      : [
          reportObj.dominant_strategy ? `Strategie Dominantă:\n${reportObj.dominant_strategy}` : "",
          Array.isArray(reportObj.key_observations) && reportObj.key_observations.length
            ? `Observații Cheie:\n${reportObj.key_observations.map((o) => `• ${o}`).join("\n")}`
            : "",
          reportObj.tactical_recommendation
            ? `Recomandare Antrenor:\n${reportObj.tactical_recommendation}`
            : "",
        ]
          .filter(Boolean)
          .join("\n\n") || "Raportul tactic nu a fost generat încă.";

  const [sendingChat, setSendingChat] = useState(false);

const handleSendChat = async (promptText) => {
  const q = (promptText || chatInput).trim();
  if (!q || sendingChat) return;

  setMessages((prev) => [...prev, { role: "user", text: q }]);
  if (!promptText) setChatInput("");
  setSendingChat(true);

  try {
    const res = await askTacticalChatApi(activeSessionData.session_id, q);
    setMessages((prev) => [...prev, { role: "assistant", text: res.answer }]);
  } catch {
    setMessages((prev) => [
      ...prev,
      { role: "assistant", text: "Eroare la comunicarea cu serverul Gemini." },
    ]);
  } finally {
    setSendingChat(false);
  }
};

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-bold text-white tracking-tight">
            Multimodal AI Tactical Intelligence Report
          </h1>
          <span className="px-3 py-1 rounded-full text-xs font-medium bg-emerald-500/15 text-emerald-400 border border-emerald-500/25">
            Evidence-Grounded AI • Gemini Synthesis
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            onClick={() => window.print()}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2 rounded-lg cursor-pointer"
          >
            <Download className="w-3.5 h-3.5 text-emerald-400" />
            <span>Export Executive PDF</span>
          </button>
          <button
            onClick={() => navigator.clipboard?.writeText(formattedReportText)}
            className="flex items-center gap-1.5 bg-[#111827] hover:bg-gray-800 border border-gray-700 text-xs font-medium text-gray-200 px-3.5 py-2 rounded-lg cursor-pointer"
          >
            <Share2 className="w-3.5 h-3.5 text-blue-400" />
            <span>Copy Report</span>
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-[#111827] border border-gray-800/80 rounded-xl p-5 space-y-4">
          <h2 className="text-sm font-semibold text-white">
            Automated Tactical Synthesis &amp; Match Breakdown
          </h2>

          <div className="bg-emerald-500/10 border border-emerald-500/30 rounded-xl p-4 flex items-center gap-3.5">
            <div className="w-10 h-10 rounded-lg bg-emerald-500/20 flex items-center justify-center text-emerald-400 shrink-0">
              <CheckCircle2 className="w-5 h-5" />
            </div>
            <div>
              <div className="text-sm font-bold text-white uppercase tracking-wide">
                TACTICAL REPORT: {t0.name} vs {t1.name}
              </div>
              <div className="text-xs text-emerald-300 mt-0.5">
                Anchored on {stats.video_info?.tactical_frames || 0} deterministically verified tracking frames &amp; events
              </div>
            </div>
          </div>

          <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-5 text-sm text-gray-200 leading-relaxed whitespace-pre-line">
            {formattedReportText}
          </div>
        </div>

        <div className="lg:col-span-5 space-y-4">
          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <h2 className="text-sm font-semibold text-white">
              Top 3 Momente Cheie Extrase Automat
            </h2>

            {keyFrames.length === 0 ? (
              <p className="text-xs text-gray-500 py-4 text-center">
                Cadrele cheie extrase vizual vor apărea aici după analiza unui meci.
              </p>
            ) : (
              <div className="space-y-2.5">
                {keyFrames.map((kf, idx) => (
                  <div
                    key={idx}
                    className="flex items-center gap-3 bg-[#0B111E] border border-gray-800 rounded-xl p-2.5"
                  >
                    <img
                      src={`${getApiUrl()}${kf.url}`}
                      alt={`Moment ${idx + 1}`}
                      className="w-28 h-16 object-cover rounded-lg border border-gray-700 shrink-0"
                    />
                    <div className="min-w-0">
                      <span className="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded">
                        Sec {kf.timestamp_sec}s • {kf.flank || "Centru"}
                      </span>
                      <p className="text-xs font-semibold text-white mt-1 truncate">
                        Atac: {kf.attacking_team}
                      </p>
                      <p className="text-[11px] text-gray-400">
                        Jucători în zonă: {kf.players_count}
                      </p>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="bg-[#111827] border border-gray-800/80 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2 text-sm font-semibold text-white">
                <MessageSquare className="w-4 h-4 text-emerald-400" />
                <span>Ask AI Tactical Assistant</span>
              </div>
            </div>

            <div className="bg-[#0B111E] border border-gray-800 rounded-xl p-3 h-44 overflow-y-auto space-y-2 text-xs">
              {messages.map((m, i) => (
                <div
                  key={i}
                  className={`p-2.5 rounded-lg ${
                    m.role === "user"
                      ? "bg-emerald-500/15 border border-emerald-500/30 text-emerald-100 ml-6"
                      : "bg-[#111827] border border-gray-800 text-gray-300 mr-4"
                  }`}
                >
                  {m.text}
                </div>
              ))}
            </div>

            <div className="flex gap-2">
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleSendChat()}
                placeholder="Ask TacticAI assistant..."
                className="flex-1 bg-[#0B111E] border border-gray-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-500"
              />
              <button
                onClick={() => handleSendChat()}
                className="bg-emerald-500 hover:bg-emerald-400 text-gray-950 px-3 py-2 rounded-lg cursor-pointer"
              >
                <Send className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}