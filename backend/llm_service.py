import os
import json
from PIL import Image
from dotenv import load_dotenv
from google import genai

load_dotenv()


def _build_deterministic_fallback_report(stats: dict) -> dict:
    """
    Generează un raport tactic structurat direct din datele matematice extrase,
    folosit ca fallback dacă GEMINI_API_KEY lipsește sau API-ul nu este disponibil.
    """
    t0 = stats["teams"]["0"]
    t1 = stats["teams"]["1"]
    sport = stats.get("sport", "Sport")
    rq = stats.get("radar_quality", {})

    dom_team = t0 if t0["attacking_share_pct"] >= t1["attacking_share_pct"] else t1
    def_team = t1 if dom_team is t0 else t0

    dist = dom_team["attacking_distribution_pct"]
    flank_map = {"left": "flancul stâng", "center": "zona centrală", "right": "flancul drept"}
    preferred_flank = max(dist, key=dist.get)

    reproj_txt = ""
    if rq.get("mean_reproj_error_px") is not None:
        reproj_txt = f" (calibrare radar 2D: eroare medie {rq['mean_reproj_error_px']} px, lock {rq.get('dynamic_lock_pct', 0)}%)"

    return {
        "dominant_strategy": (
            f"În această secvență de {sport}{reproj_txt}, {dom_team['name']} a controlat inițiativa ofensivă "
            f"({dom_team['attacking_share_pct']}% timp pe atac vs. {def_team['attacking_share_pct']}%), "
            f"construind preponderent pe {flank_map[preferred_flank]} ({dist[preferred_flank]}%)."
        ),
        "key_observations": [
            f"[Nivel A - Determinist] Distanță parcursă & bloc: {t0['name']} ({t0.get('total_distance_km', 0)} km, linie la {t0['avg_line_height_pct']}%) vs. {t1['name']} ({t1.get('total_distance_km', 0)} km, linie la {t1['avg_line_height_pct']}%).",
            f"[Nivel A - Determinist] Distribuția atacurilor {t0['name']}: Stânga {t0['attacking_distribution_pct']['left']}% | Centru {t0['attacking_distribution_pct']['center']}% | Dreapta {t0['attacking_distribution_pct']['right']}%.",
            f"[Nivel B/C - Cinematic] Acțiuni detectate: {t0['name']} ({t0.get('estimated_passes', 0)} pase, {t0.get('line_breaking_passes', 0)} progresive, PPDA {t0.get('ppda_index', 0)}) vs. {t1['name']} ({t1.get('estimated_passes', 0)} pase, {t1.get('line_breaking_passes', 0)} progresive, PPDA {t1.get('ppda_index', 0)})."
        ],
        "tactical_recommendation": (
            f"Echipa {def_team['name']} trebuie să compacteze blocul defensiv pe {flank_map[preferred_flank]} "
            f"pentru a bloca progresia {dom_team['name']} și să exploateze tranzițiile rapide pe flancul opus."
        )
    }


def generate_tactical_report(
    stats: dict,
    key_frame_paths: list[str] | None = None,
    sport: str | None = None,
    *args,
    **kwargs
) -> dict:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key.startswith("your_"):
        return _build_deterministic_fallback_report(stats)

    try:
        client = genai.Client(api_key=api_key, http_options={"timeout": 15000})

        compact_stats = {
            "sport": sport or stats.get("sport"),
            "radar_quality": stats.get("radar_quality"),
            "video_info": stats.get("video_info"),
            "teams": stats.get("teams"),
            "flashscore_tiered_stats": stats.get("flashscore_stats", []),
            "events_count": len(stats.get("timeline_events", [])),
            "sample_events": stats.get("timeline_events", [])[:12]
        }

        prompt = (
            "Ești un analist tactic sportiv profesionist. Analizează EXCLUSIV datele matematice de mai jos "
            "(extrase prin Computer Vision și homografie 2D, grupate pe Nivel A Determinist, Nivel B Cinematic și Nivel C VLM/OCR) "
            "și cadrele-cheie atașate, apoi returnează un obiect JSON valid cu exact 3 chei:\n"
            '- "dominant_strategy": string (2-3 fraze despre cine domină și cum construiește, citând cifre exacte)\n'
            '- "key_observations": listă de 3 string-uri scurte cu observații tactice concrete bazate pe cifrele din Nivel A și B\n'
            '- "tactical_recommendation": string (recomandare concretă pentru antrenor)\n\n'
            f"Date meci:\n{json.dumps(compact_stats, ensure_ascii=False)}"
        )

        contents = [prompt]
        if isinstance(key_frame_paths, list):
            for p in key_frame_paths[:3]:
                if isinstance(p, str) and os.path.exists(p):
                    try:
                        contents.append(Image.open(p))
                    except Exception:
                        pass

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config={"response_mime_type": "application/json"}
        )

        parsed = json.loads(response.text)
        if all(k in parsed for k in ("dominant_strategy", "key_observations", "tactical_recommendation")):
            return parsed
        return _build_deterministic_fallback_report(stats)

    except Exception as e:
        print(f"⚠️ Gemini API indisponibil ({e}), se folosește raportul tactic determinist.")
        return _build_deterministic_fallback_report(stats)


def answer_tactical_question(question: str, stats: dict, report: dict | None = None) -> str:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    t0 = stats.get("teams", {}).get("0", {})
    t1 = stats.get("teams", {}).get("1", {})

    if not api_key or api_key.startswith("your_"):
        return (
            f"[Mod Determinist] {t0.get('name', 'Echipa 1')} are {t0.get('attacking_share_pct', 0)}% posesie ofensivă, "
            f"{t0.get('total_distance_km', 0)} km alergați și {t0.get('estimated_passes', 0)} pase, "
            f"iar {t1.get('name', 'Echipa 2')} are {t1.get('attacking_share_pct', 0)}% posesie, "
            f"{t1.get('total_distance_km', 0)} km alergați și {t1.get('estimated_passes', 0)} pase."
        )

    try:
        client = genai.Client(api_key=api_key, http_options={"timeout": 15000})
        context = {
            "sport": stats.get("sport"),
            "radar_quality": stats.get("radar_quality"),
            "teams": stats.get("teams"),
            "flashscore_tiered_stats": stats.get("flashscore_stats", []),
            "events": stats.get("timeline_events", [])[:20],
            "report_summary": report or {}
        }
        prompt = (
            "Ești un analist tactic sportiv profesionist (TacticAI Assistant). "
            "Răspunde concis, clar și ancorat strict în cifrele de mai jos (menționând dacă o metrică este Nivel A deterministă sau Nivel B/C estimată) la întrebarea antrenorului.\n\n"
            f"Date meci:\n{json.dumps(context, ensure_ascii=False)}\n\n"
            f"Întrebarea utilizatorului: {question}"
        )
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[prompt]
        )
        return res.text.strip()
    except Exception as e:
        return f"Eroare temporară Gemini ({e}). {t0.get('name')} vs {t1.get('name')}: {t0.get('attacking_share_pct')}% vs {t1.get('attacking_share_pct')}%."
