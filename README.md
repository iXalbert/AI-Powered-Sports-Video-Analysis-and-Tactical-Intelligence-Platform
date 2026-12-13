# TACTICAI — AI-Powered Sports Video Analysis & Tactical Intelligence Platform

An end-to-end computer vision, 2D spatial telemetry, and multimodal AI platform that transforms recorded sports footage into multi-object player & ball tracking, jersey number recognition, real-time synchronized 2D tactical radar projections, physical & deterministic event analytics, hardware/model ablation benchmarks, and evidence-grounded tactical reports with an interactive AI assistant.

---

## 1. Problema (Problem Statement)

### Ce rezolvă și cu ce ajută
Analiza meciurilor de sport pe baza înregistrărilor video necesită în mod tradițional un efort manual considerabil din partea antrenorilor și analiștilor pentru extragerea statisticilor, urmărirea jucătorilor și identificarea tiparelor tactice.

**TACTICAI** automatizează întregul flux prin procesarea secvențelor video (fișiere locale mari încărcate prin chunking sau link-uri YouTube), filtrarea cadrelor non-tactice (reluări, prim-planuri), detectarea și urmărirea jucătorilor și a mingii, recunoașterea numerelor de pe tricou, proiecția 2D a pozițiilor pe teren (prin homografie automată cu keypoints sau calibrare interactivă cu optical flow), calculul metricilor fizice și tactice în timp real, extragerea de evenimente-cheie și generarea automată de rapoarte tactice în limbaj natural asistate de un chatbot tactic ancorat în datele meciului.

### Obiectivele Proiectului
1. **Pipeline de procesare video multi-sport cap-la-cap:** Construirea unui sistem integrat (*Chunked Upload / YouTube $\rightarrow$ Camera Filtering $\rightarrow$ Detection & Tracking $\rightarrow$ Jersey OCR $\rightarrow$ 2D Homography & Telemetry $\rightarrow$ Physical & Tactical Analytics $\rightarrow$ Multimodal AI Report & Chat*) adaptat pentru sporturi de echipă (Fotbal, Handbal, Baschet, Volei, Hochei, Rugby, Tenis).
2. **Clasificare automată a echipelor, recunoaștere numere și calibrare spațială:** Separarea jucătorilor pe echipe folosind clustering nesupervizat (K-Means în spațiul perceptiv **CIELAB**) asistat de citirea automată a tabelei de scor (OCR), identificarea numerelor de pe tricou (`#ID(Nr)`) și maparea coordonatelor din imagine pe un teren 2D normalizat (radar tactic sincronizat cadru-cu-cadru).
3. **Analitică fizică și deterministă + Asistent Tactic Ancorat în Date (Grounded VLM/LLM):** Calcularea metricilor fizice reale în metri (distanța totală parcursă în `km`, număr de sprinturi `>24 km/h`, indexul de presing `PPDA`, pase care sparg liniile, compactitatea echipei prin aria poligonului *Convex Hull* în `m²`), extragerea evenimentelor cronologice și interogarea interactivă a meciului prin Google Gemini.
4. **Benchmarking comparativ și validare Ground-Truth:** Evaluarea cantitativă (studiu de ablație) a modelelor de detecție (`YOLOv8`, `YOLO11`, `RT-DETR` și ponderi fine-tuned pe sport), a algoritmilor de tracking (`ByteTrack`, `BoT-SORT`), a curbelor Precision-Recall și a acurateței detecției evenimentelor față de adnotări manuale.

---

## 2. Documentație și Stadiul Actual (Related Work & State of the Art)

Sistemele comerciale de analiză sportivă (ex: Tracab, Hawk-Eye, Veo) depind de camere calibrate dedicate sau echipamente multisenzor costisitoare. Proiectele moderne de cercetare și soluțiile open-source urmăresc obținerea unor metrici similare direct din fluxuri video standard (broadcast TV sau camere tactice), combinând detectoare bazate pe rețele neuronale cu algoritmi rapizi de asociere temporală (MOT) și estimare a homografiei terenului.

### Tehnologii și Referințe Cheie
* **[Ultralytics YOLOv8 / YOLO11 & RT-DETR](https://github.com/ultralytics/ultralytics):** Modele de detecție a obiectelor și keypoints în timp real (arhitecturi CNN și Vision Transformer) utilizate pentru detectarea jucătorilor, a mingii și a marcajelor terenului, cu suport pentru accelerare hardware (**CUDA GPU în Google Colab**, **Apple Silicon MPS**, **CPU**).
* **[ByteTrack](https://github.com/ifzhang/ByteTrack) & [BoT-SORT](https://github.com/NirAharon/BoT-SORT):** Algoritmi de urmărire multi-obiect (MOT) care mențin ID-uri persistente pentru jucători în condiții de ocluzie și mișcare a camerei.
* **[Roboflow Supervision](https://github.com/roboflow/supervision):** Librărie pentru gestionarea detecțiilor, tracking și adnotări vizuale broadcast pe cadre video.
* **[EasyOCR](https://github.com/JaidedAI/EasyOCR) & [OpenCV](https://opencv.org/):** Utilizate pentru recunoașterea automată a abrevierilor echipelor din tabela de scor (*scoreboard*), recunoașterea numerelor de pe tricou, extragerea culorilor dominante în spațiul **CIELAB**, transformări projective (homografie), urmărirea mișcării camerei prin *Lucas-Kanade Optical Flow* și procesare video H.264 prin FFmpeg.
* **Modele Multimodale VLM / LLM (`google-genai` — Gemini 3.5 Flash Lite):** Utilizate pentru interpretarea semantică a cadrelor-cheie, redactarea rapoartelor tactice structurate și conversații interactive în timp real cu antrenorul pe baza statisticilor meciului.
* **[React](https://react.dev/), [Tailwind CSS](https://tailwindcss.com/), [Recharts](https://recharts.org/) & [Firebase](https://firebase.google.com/):** Arhitectură modernă SPA cu 6 ecrane dedicate, grafice interactive, sincronizare cloud (Authentication + Firestore) și streaming video/telemetrie 2D în timp real.
* **[FlashScore](https://www.flashscore.ro):** Referință pentru prezentarea structurată a statisticilor de meci și a cronologiei evenimentelor.

### Cu ce este mai bun acest proiect?
Spre deosebire de instrumentele pur vizuale (care afișează doar bounding boxes și hărți de căldură brute) sau de abordările pur generative (susceptibile la halucinații), platforma combină **analitica deterministă și fizică** (calibrare colorimetrică CIELAB, filtrare a cadrelor non-tactice, homografie automată + optical flow, metrici reale în metri și `km/h`) cu **raționamentul multimodal ancorat în dovezi** și un **asistent tactic conversațional**. Totodată, arhitectura hibridă permite rularea interfeței web local sau în cloud, conectată la un server GPU **Google Colab** prin tunel HTTPS securizat, incluzând nativ un modul complet de **benchmarking** și **evaluare Ground-Truth**.

---

## 3. Proiectare (Architecture & Design)

### Arhitectura Sistemului
Aplicația este structurată decuplat într-un frontend web modern (React SPA cu 6 module funcționale + sincronizare Firebase Firestore) și un backend asincron (FastAPI rulat pe GPU în Google Colab sau local) care orchestrează pipeline-ul de Computer Vision, telemetria 2D, vizualizările și modulul de benchmarking:

```text
[ Frontend Web App (React + Tailwind + Recharts — frontend-react/) ]
   ├── 1. Dashboard & Ingest (Chunked Upload 5MB, YouTube, Params, Cloud Sync)
   ├── 2. Pitch Calibration (Auto Keypoints / 4-Point Polygon + Team Swap)
   ├── 3. Video & 2D Radar (H.264 Stream + Live 2D Pitch Sync + Convex Hull)
   ├── 4. Tactical Analytics (Possession, Flanks, km/Sprints/PPDA, 10s Clips)
   ├── 5. AI Tactical Report (Gemini Multimodal Report + Interactive Match Chat)
   └── 6. Model Benchmarking (Dynamic FPS/Latency, PR Curve, Ground-Truth F1)
                       │  (REST API / Chunked Upload / HTTPS Tunnel)
                       ▼
[ Backend Orchestrator (FastAPI — backend/main.py @ Google Colab GPU / Local) ]
       │                                       │
       ▼                                       ▼
[ Video Analysis Pipeline ]             [ Benchmark & Evaluation Engine ]
  ├── Chunked Upload & YouTube (yt-dlp)   ├── Multi-Model / Tracker Runner
  ├── Scoreboard OCR (EasyOCR)            ├── Latency, FPS & Silhouette Profiler
  ├── Camera Angle Filter                 ├── Precision-Recall & Confusion Matrix
  ├── Detection (YOLO / RT-DETR)          └── Ground-Truth Event Evaluator
  ├── Tracking (ByteTrack / BoT-SORT)
  ├── Jersey Number OCR (jersey_recognizer) [ Session Storage (storage/<id>/) ]
  ├── Team Classifier (CIELAB K-Means)    ├── annotated_video.mp4 (H.264 Stream)
  ├── Auto / Optical-Flow 2D Homography   ├── tracking_data.json (Per-frame 2D)
  ├── Physical Metrics (km, sprints, PPDA)├── heatmaps & timeline.png
  └── Multimodal Report & Chat (Gemini)   └── final_result.json
```

### Stack Tehnologic
* **Frontend Principal (React SPA — `frontend-react/`):** React 19, Vite, Tailwind CSS, Recharts (grafice dinamice), Lucide Icons, Firebase Authentication (Google & Email) + Cloud Firestore pentru salvarea și sincronizarea sesiunilor în cloud.
* **Frontend Secundar / Prototip (`frontend/`):** Python, Streamlit (interfață alternativă integrată).
* **Backend API (`backend/`):** Python, FastAPI, Uvicorn, BackgroundTasks pentru procesare asincronă, upload în bucăți de 5 MB (`/api/upload_chunk`) pentru fișiere video mari (150–500+ MB) fără limitări de proxy/tunel.
* **Computer Vision & ML:** PyTorch, Ultralytics (`yolov8n`, `yolov8s`, `yolov8m`, `yolo11n`, `yolo11s`, `yolov5su`, `rtdetr-l` și ponderi fine-tuned `football_yolov8.pt`, `football_pitch_keypoints.pt`, `jersey_number.pt`), `supervision`, OpenCV, NumPy, scikit-learn (K-Means & Silhouette Score), EasyOCR, FFmpeg (`libx264`).
* **Multimodal AI & Media:** Google GenAI SDK (`gemini-3.5-flash-lite`) pentru rapoarte tactice și chat interactiv pe meci, `yt-dlp` pentru ingestie video din YouTube, Matplotlib/Seaborn pentru artefacții analitice.

### Soluții Cheie de Design și Optimizare
1. **Filtrarea Cadrelor Non-Tactice & Calibrare Hibridă a Echipelor:** Un clasificator de cameră (`camera_classifier.py`) detectează cadrele de tip *close-up*, reluări sau unghiuri din spatele porții și îngheață radarul tactic pe ultimele poziții valide. Clasificarea jucătorilor combină eșantionarea culorilor din tabela de scor (`scoreboard_reader.py`) cu clustering K-Means în spațiul perceptiv **CIELAB** și votare temporală per `track_id`.
2. **Homografie Automată & Optical Flow Bidirecțional:** `pitch_radar.py` suportă atât detecția automată a punctelor-cheie ale terenului (`AutoPitchHomographyMapper`), cât și calibrarea interactivă în 4 puncte cu urmărirea mișcării camerei înainte și înapoi în timp (`InteractiveOpticalFlowMapper`), menținând proiecția 2D stabilă chiar și când camera TV panorează.
3. **Cache de Tracking & Inversare Instantanee a Echipelor:** Detecțiile YOLO + ByteTrack sunt salvate în cache (`storage/cache/tracks_*.pkl`), accelerând re-rulările. În plus, inversarea echipelor (`rerender_swapped_video`) re-randează clipul adnotat și recalculează statisticile direct din `tracking_data.json` fără a re-rula rețelele neurale.
4. **Ancorarea Datelor pentru Raportul AI & Chat Tactic (Grounded VLM/LLM):** Modelul multimodal primește exclusiv metricile deterministe/fizice calculate și cadrele-cheie extrase automat, eliminând halucinațiile atât în raportul tactic, cât și în conversațiile din **Ask AI Tactical Assistant**.

---

## 4. Implementare (Implementation Details)

### Structura Proiectului
```text
├── backend/
│   ├── main.py                 # Endpoint-uri FastAPI (upload_chunk, analyze, tracking, chat, swap, benchmark)
│   ├── pipeline.py             # Pipeline-ul CV: detecție, tracking, CIELAB, homografie, metrici fizice, FFmpeg
│   ├── pitch_radar.py          # Homografie automată (keypoints) + Optical Flow bidirecțional + radar 2D
│   ├── jersey_recognizer.py    # Recunoaștere OCR a numerelor de pe tricou cu votare temporală
│   ├── camera_classifier.py    # Filtrarea cadrelor tactice vs. reluări / close-up-uri
│   ├── scoreboard_reader.py    # Detecție OCR a echipelor și culorilor din tabela de scor
│   ├── team_classifier.py      # Clustering K-Means în spațiul CIELAB pentru separarea echipelor
│   ├── analytics.py            # Generare heatmaps, timeline evenimente și decupare clipuri de 10s
│   ├── llm_service.py          # Raport tactic multimodal & asistent conversațional (Gemini 3.5 Flash Lite)
│   ├── benchmark.py            # Evaluare performanță (FPS/latență), curbe PR și acuratețe Ground-Truth
│   └── youtube_service.py      # Descărcare și decupare segmente video din YouTube
├── frontend-react/             # Aplicația Web React (6 Pagini + Firebase Cloud Sync)
│   └── src/
│       ├── App.jsx             # Navigație, stare globală, conectare API & sincronizare Firestore
│       ├── api.js              # Client REST API, upload în bucăți (5MB) & bypass tunel HTTPS
│       ├── firebase.js         # Autentificare Google/Email & persistență sesiuni în Firestore
│       └── pages/
│           ├── DashboardIngest.jsx     # Pagina 1: Upload chunked/YouTube, parametri YOLO & sesiuni recente
│           ├── PitchCalibration.jsx    # Pagina 2: Preview cadru, poligon 4 puncte & inversare echipe
│           ├── VideoRadar.jsx          # Pagina 3: Player H.264 + Radar 2D sincronizat + Convex Hull m²
│           ├── TacticalAnalytics.jsx   # Pagina 4: Posesie, flancuri, km/sprinturi/PPDA, clipuri faze 10s
│           ├── AiTacticalReport.jsx    # Pagina 5: Raport Gemini, cadre cheie & chat tactic interactiv
│           └── ModelBenchmarking.jsx   # Pagina 6: Benchmark dinamic Recharts, PR Curve & Ground-Truth
├── frontend/
│   └── app.py                  # Interfața web alternativă Streamlit
├── storage/                    # Artefacte generate per sesiune (video H.264, tracking_data.json, grafice)
└── requirements.txt            # Dependențele Python ale proiectului
```

### Etapele Pipeline-ului de Analiză
1. **Ingestie & Preprocesare:** Încărcarea unui clip video local prin bucăți de 5 MB (`/api/upload_chunk`) sau descărcarea unui interval specific (`start_sec`, `duration_sec`) de pe YouTube.
2. **Calibrare Inițială (Scoreboard, Echipamente & Teren):** Extragerea numelor/culorilor din tabela de scor, antrenarea clasificatorului **CIELAB K-Means** pe primele cadre tactice valide și configurarea matricei de homografie (automată sau manuală în 4 puncte).
3. **Detecție, Tracking & Jersey OCR:** Rularea modelului selectat (`yolov8n.pt`, `yolov8s.pt`, `yolo11n.pt`, `rtdetr-l.pt` sau modele fine-tuned) cu praguri configurabile (`conf_thresh`, `iou_thresh`, `frame_skip`), asocierea ID-urilor cu ByteTrack / BoT-SORT și identificarea numerelor de pe tricou.
4. **Proiecție 2D, Telemetrie Cadru-cu-Cadru & Metrici Fizice:** Maparea pozițiilor jucătorilor și ale mingii pe terenul 2D (`tracking_data.json`), calcularea distanțelor alergate (`km`), a sprinturilor (`>24 km/h`), a indexului de presing (`PPDA`), a paselor care sparg liniile și randarea video-ului compus H.264 (`annotated_video.mp4`).
5. **Analitică Deterministă & Extragere Faze:** Identificarea fazelor de atac (stânga, centru, dreapta), schimbărilor de posesie, generarea hărților de căldură (`heatmap_team_0.png`, `heatmap_team_1.png`), a cronologiei (`timeline.png`) și decuparea la cerere a clipurilor video de 10 secunde pentru orice eveniment.
6. **Sinteză Tactică Multimodală, Chat & Cloud Sync:** Generarea raportului tactic structurat cu `gemini-3.5-flash-lite`, activarea chat-ului interactiv pe datele meciului și salvarea sesiunii în **Firebase Firestore**.

---

## 5. Testare și Evaluare (Testing & Evaluation)

Platforma include un modul dedicat de evaluare (`backend/benchmark.py` + `ModelBenchmarking.jsx`), accesibil direct din interfața web, care măsoară obiectiv compromisul dintre viteză, stabilitate și acuratețe:

### 1. Benchmark de Performanță și Stabilitate (Studiu de Ablație: Model $\times$ Tracker $\times$ Hardware)
* **Configurații testate:** Compararea arhitecturilor de detecție (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`, `yolo11n.pt`, `yolo11s.pt`, `yolov5su.pt`, `rtdetr-l.pt`, `football_yolov8.pt`) combinate cu trackere (`bytetrack.yaml`, `botsort.yaml`) pe dispozitive hardware diferite (`CUDA` în Google Colab, `MPS` pe Apple Silicon, `CPU`).
* **Metrici colectate:** Latența medie per cadru (`ms`), throughput-ul (`FPS`), media jucătorilor detectați/cadru, stabilitatea ID-urilor unice, `Ball Recall %`, `Team Silhouette Score` (CIELAB), `Team Consistency %`, curba **Precision-Recall** și **Matricea de Confuzie** (`TP`, `FP`, `FN`), afișate în grafice interactive Recharts și exportate în `benchmark_results.csv`.

### 2. Evaluare Ground-Truth a Evenimentelor Tactice
* **Metodologie:** Compararea evenimentelor detectate automat în `timeline_events` cu un fișier JSON de adnotări manuale (Ground-Truth), aplicând o fereastră de toleranță temporală configurabilă (ex: $\pm 3.0$ secunde).
* **Metrici:** *Precision*, *Recall*, *F1-Score*, eroarea medie temporală (MAE în secunde), acuratețea atribuirii echipei și a clasificării flancului de atac.

### 3. Evaluare Calitativă a Rapoartelor Tactice și a Chat-ului AI
* Verificarea consistenței între cifrele raportate de motorul determinist/fizic și afirmațiile generate de modelul multimodal `gemini-3.5-flash-lite` (corectitudine factuală, relevanță tactică și utilitate practică).

---

## 6. Rulare Locală și Arhitectură Hybrid Cloud (Colab GPU + React)

### Varianta A: Arhitectură Hibridă (Backend GPU pe Google Colab + Frontend React Local)
1. **Pornirea Backend-ului pe Google Colab (GPU T4/L4):**
   ```bash
   git clone https://github.com/iXalbert/AI-Powered-Sports-Video-Analysis-and-Tactical-Intelligence-Platform.git
   cd AI-Powered-Sports-Video-Analysis-and-Tactical-Intelligence-Platform
   pip install -r requirements.txt
   export GEMINI_API_KEY="CHEIA_TA_GEMINI"
   python3 -u -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 > uvicorn.log 2>&1 &
   ```
   Expune portul `8000` printr-un tunel HTTPS (ex. `ngrok` sau `localtunnel --port 8000`) și copiază URL-ul public generat.
2. **Pornirea Frontend-ului React (pe mașina locală):**
   ```bash
   cd frontend-react
   npm install
   npm run dev
   ```
   Deschide `http://localhost:5173`, introdu URL-ul public al serverului Colab în bara de conexiune din partea de sus și apasă **Connect**.

### Varianta B: Rulare Completă Locală (macOS Apple Silicon MPS / Linux CUDA / CPU)
1. **Backend FastAPI:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   ```
2. **Frontend React (în al doilea terminal):**
   ```bash
   cd frontend-react
   npm install
   npm run dev
   ```
   *(Opțional, interfața alternativă Streamlit poate fi pornită cu `streamlit run frontend/app.py`.)*

---

## 7. Concluzii și Direcții Viitoare (Conclusions & Future Work)

### Concluzii
**TACTICAI** demonstrează că o arhitectură hibridă — care combină detectoare și trackere moderne de Computer Vision, recunoaștere OCR a tabelei de scor și a numerelor de pe tricou, calibrare colorimetrică CIELAB, homografie 2D automată și cu optical flow, calculul metricilor fizice reale și modele multimodale ancorate în date — poate livra o analiză tactică completă și interactivă din înregistrări video standard, fără hardware specializat.

### Direcții Viitoare (Roadmap)
* **Extinderea Seturilor de Date Fine-Tuned Multi-Sport:** Antrenarea unor ponderi dedicate pentru baschet, handbal și hochei (`basketball_yolov8.pt`, `handball_yolov8.pt`) cu detecție nativă a marcajelor specifice fiecărui teren.
* **Analiză Biomecanică și Pose Estimation:** Integrarea estimării scheletului jucătorilor (`YOLOv8-Pose`) pentru detectarea automată a orientării corpului (body orientation), a momentului lovirii mingii și a oboselii musculare.
* **Procesare Multi-Camera și Streaming Live RTSP/WebRTC:** Suport pentru sincronizarea simultană a mai multor unghiuri de filmare (cameră tactică + cameră din spatele porții) în timp real în timpul meciului.
```

Copiază conținutul de mai sus în **`README.md`** în rădăcina proiectului tău din PyCharm și fă `git add README.md && git commit -m "Update comprehensive README with React, 2D telemetry, physical metrics, and Colab GPU setup" && git push` ca să apară actualizat și pe pagina principală a repository-ului tău GitHub.