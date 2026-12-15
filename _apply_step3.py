import py_compile

# 1. Actualizare backend/pitch_radar.py (kp_conf_min = 0.35 + dimensiuni multi-sport)
with open("backend/pitch_radar.py", "r") as f:
    pr_code = f.read()

pr_code = pr_code.replace("kp_conf_min = max(self.conf_threshold, 0.45)", "kp_conf_min = max(self.conf_threshold, 0.35)")

if "self.pitch_length_m, self.pitch_width_m = reg.get" not in pr_code:
    pr_code = pr_code.replace(
        'self.target_keypoints_norm = reg.get("keypoints_norm")',
        'self.target_keypoints_norm = reg.get("keypoints_norm")\n        self.pitch_length_m, self.pitch_width_m = reg.get("pitch_dims_m", (105.0, 68.0))'
    )

with open("backend/pitch_radar.py", "w") as f:
    f.write(pr_code)
py_compile.compile("backend/pitch_radar.py", doraise=True)
print("✅ backend/pitch_radar.py actualizat și verificat.")

# 2. Actualizare backend/pipeline.py (adaugare flashscore_stats pe Nivel A/B/C + suport la swap_teams)
with open("backend/pipeline.py", "r") as f:
    pl_code = f.read()

helper_fn = '''
def build_flashscore_tiered_stats(teams_summary: dict, ev_labels: dict, scoreboard_meta: dict | None = None) -> list[dict]:
    """Construiește comparația stil Flashscore organizată pe niveluri de încredere (A / B / C)."""
    t0 = teams_summary.get("0", {})
    t1 = teams_summary.get("1", {})
    pass_lbl = ev_labels.get("pass", "Pase")
    shot_lbl = ev_labels.get("shot", "Șuturi")

    stats_list = [
        {
            "key": "possession",
            "label": "Posesie / Control Teritorial",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("attacking_share_pct", 50.0)),
            "away_val": float(t1.get("attacking_share_pct", 50.0)),
            "unit": "%",
            "note": "Calculat determinist din proximitatea mingii și poziția jucătorilor proiectată 2D."
        },
        {
            "key": "distance_km",
            "label": "Distanță Totală Parcursă",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("total_distance_km", 0.0)),
            "away_val": float(t1.get("total_distance_km", 0.0)),
            "unit": "km",
            "note": "Integrare metrică a deplasărilor tuturor jucătorilor urmăriți pe terenul 2D."
        },
        {
            "key": "sprints",
            "label": "Sprinturi (> 24 km/h)",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": int(t0.get("sprint_count", 0)),
            "away_val": int(t1.get("sprint_count", 0)),
            "unit": "",
            "note": "Numărul intervalelor în care viteza instantanee 2D depășește pragul de 24 km/h."
        },
        {
            "key": "line_height",
            "label": "Înălțime Medie Bloc Echipă",
            "tier": "A",
            "tier_label": "Nivel A • Determinist (CV + Homografie)",
            "home_val": float(t0.get("avg_line_height_pct", 50.0)),
            "away_val": float(t1.get("avg_line_height_pct", 50.0)),
            "unit": "%",
            "note": "Poziția medie pe axa longitudinală a terenului a jucătorilor de câmp."
        },
        {
            "key": "passes",
            "label": f"{pass_lbl} Estimate",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": int(t0.get("estimated_passes", 0)),
            "away_val": int(t1.get("estimated_passes", 0)),
            "unit": "",
            "note": "Detectat prin transferul posesiei mingii între coechipieri pe traiectoria 2D."
        },
        {
            "key": "line_breaking_passes",
            "label": f"{pass_lbl} Care Sparg Liniile",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": int(t0.get("line_breaking_passes", 0)),
            "away_val": int(t1.get("line_breaking_passes", 0)),
            "unit": "",
            "note": "Pase progresive care depășesc cel puțin o linie defensivă adversă."
        },
        {
            "key": "ppda",
            "label": "Indice Pressing (PPDA)",
            "tier": "B",
            "tier_label": "Nivel B • Estimat Cinematic",
            "home_val": float(t0.get("ppda_index", 0.0)),
            "away_val": float(t1.get("ppda_index", 0.0)),
            "unit": "",
            "note": "Pase adverse permise per acțiune defensivă (valoare mai mică = pressing mai agresiv)."
        },
        {
            "key": "shots",
            "label": f"{shot_lbl} Estimate",
            "tier": "C",
            "tier_label": "Nivel C • Asistat VLM / Heuristic",
            "home_val": int(t0.get("estimated_shots", 0)),
            "away_val": int(t1.get("estimated_shots", 0)),
            "unit": "",
            "note": "Necesită confirmare vizuală VLM/arbitraj pentru diferențierea șut pe poartă vs blocat."
        },
    ]

    if scoreboard_meta and scoreboard_meta.get("score_0") is not None and scoreboard_meta.get("score_1") is not None:
        stats_list.insert(0, {
            "key": "tv_score",
            "label": f"Scor Oficial TV ({scoreboard_meta.get('source', 'OCR')})",
            "tier": "C",
            "tier_label": "Nivel C • Extras OCR Tabelă TV",
            "home_val": scoreboard_meta.get("score_0"),
            "away_val": scoreboard_meta.get("score_1"),
            "unit": "",
            "note": "Citit automat din grafica tabelei de scor a transmisiunii TV."
        })

    return stats_list
'''

if "def build_flashscore_tiered_stats" not in pl_code:
    anchor = "def rerender_swapped_video("
    assert anchor in pl_code, "Nu am gasit rerender_swapped_video in backend/pipeline.py"
    pl_code = pl_code.replace(anchor, helper_fn + "\n\n" + anchor, 1)

target_summary = '            "teams": teams_summary,'
replacement_summary = '            "teams": teams_summary,\n            "flashscore_stats": build_flashscore_tiered_stats(teams_summary, ev_labels, scoreboard_detected_meta),'
if '"flashscore_stats":' not in pl_code:
    assert target_summary in pl_code, "Nu am gasit teams_summary in summary_stats"
    pl_code = pl_code.replace(target_summary, replacement_summary, 1)

swap_target = '    with open(metadata_path, "w") as f:'
swap_replacement = '    stats["flashscore_stats"] = build_flashscore_tiered_stats(stats["teams"], stats.get("event_labels", {}), stats.get("scoreboard_detected"))\n    with open(metadata_path, "w") as f:'
if 'stats["flashscore_stats"] =' not in pl_code:
    assert swap_target in pl_code, "Nu am gasit scrierea metadata_path in rerender_swapped_video"
    pl_code = pl_code.replace(swap_target, swap_replacement, 1)

with open("backend/pipeline.py", "w") as f:
    f.write(pl_code)
py_compile.compile("backend/pipeline.py", doraise=True)
print("✅ backend/pipeline.py actualizat și verificat.")
