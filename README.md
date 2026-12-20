![React 18](https://img.shields.io/badge/React_18-TypeScript-000000?style=flat)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat)
![OpenCV](https://img.shields.io/badge/OpenCV-MediaPipe-0284C7?style=flat)
![AWS](https://img.shields.io/badge/AWS-SAM_%26_Step_Functions-EA7B2A?style=flat)
![Amazon](https://img.shields.io/badge/Amazon-Bedrock_%26_Polly-7C3AED?style=flat)
![Agents](https://img.shields.io/badge/Agents-Strands_SDK-0F766E?style=flat)
![Policy](https://img.shields.io/badge/Policy-Cedar-65A30D?style=flat)

# Andaaz Se
### Save Dadi's winter recipes before they're lost

**Andaaz Se: Winter Recipes from Dadi.** When the fog rolls in and the days get short, Indian kitchens fill with winter's slow-cooked comforts, like Gajar Ka Halwa, Sarson Ka Saag, and the gond ke laddu and panjiri made for Lohri and Sankranti, yet almost none of it is written down because Dadi cooks by *andaaz*, and when she's gone the recipe goes with her. Andaaz Se saves these winter recipes before they're lost: record Dadi cooking, and the app turns her running commentary into a beginner-proof recipe by lining up her timestamped words ("ek mutthi cheeni", "thoda sa ghee") with the video, reading her hand, the utensil and the state of the pan to estimate each quantity. It never invents a single exact number; instead it gives an honest min to max range, shows the video frame it used as evidence, and asks the family to confirm anything it isn't sure about. The result is a winter recipe a first-timer can follow, with "Look for this" cues like how the carrots should look before the milk goes in, plus hands-free Hinglish voice guidance so a hand covered in atta never has to touch the screen, all built on AWS serverless and agentic workflows to help families keep their winter traditions alive and pass them down.

---

## Demo Video

[![Watch Andaaz Se Demo on YouTube](https://img.youtube.com/vi/2FN60E__wUw/hqdefault.jpg)](https://www.youtube.com/watch?v=2FN60E__wUw)

**Watch full walkthrough on YouTube:** https://www.youtube.com/watch?v=2FN60E__wUw

---

## The Problem

- **Audio alone misses the recipe:** Home cooks rarely measure ingredients in grams. When Dadi says *"bas itna sa"*, *"chutki bhar"*, or *"thoda aur"* while pinching or pouring on camera, speech transcripts capture **zero** quantity information.
- **LLMs silently guess when forced to write recipes:** Conventional video-to-recipe tools feed raw transcripts or isolated frames into an LLM, which fabricates single numbers (`"1 tbsp"` or `"50 g"`) without spatial scale, density awareness, or visual proof.
- **Language & kitchen barriers break beginner cooking:** Regional home videos (Kannada, Bengali, Urdu, Tamil, Hindi, etc.) aren't accessible across households, and sensory cues (*"jab tak khushboo na aaye"*, *"ghee alag ho jaye"*) cannot be verified from audio alone.

---

## Who It’s For

- **Families preserving heirloom recipes:** Capture parents' and grandparents' intuitive cooking on a phone video and convert it into repeatable measurements without interrupting them in the kitchen.
- **Beginner cooks & students living away from home:** Follow authentic home dishes with real `"Look for this"` reference frames, 6-second clips, auto-parsed timers, and hands-free Hinglish voice steps.
- **Multilingual households:** Understand cooking videos recorded in 11 regional languages + English through automatic Romanized **Hinglish** and **English** conversion.
- **Hackathon judges & builders (Zero-Friction Demo):** Test immediately with a one-click sample video or drop any custom cooking video straight on the upload-first home screen.

---

## What Andaaz Se Does

- **Upload-First, Recipe-Agnostic Intake:** Accepts any cooking video (`MP4`/`MOV`), with optional Frame-1 click/draw utensil calibration (*steel katori*, ladle, *kadhai*) and pre-cook kitchen-scale anchor weights—no login wall blocking upload.
- **6-Stage Computer Vision Quantification:**
  - **Temporal Speech-Action Alignment:** Aligns word-level timestamps and silent visual pan events to `[t - 3s, t + 3s]` keyframe bursts and 6-second reference clips via FFmpeg.
  - **Spatial Scale Calibration (`px_per_cm`):** Calibrates real-world scale using Frame-1 utensil boxes, zero-shot/ONNX culinary object detection, or MediaPipe Hands palm-width biometrics.
  - **Hand & ROI Segmentation:** Selects peak action frames using optical flow, separates food from skin pixels, segments ingredient masks, and saves visual proof overlays (**Landmarks + Mask / Raw Frame / ROI Telemetry**).
  - **Volumetric & Mass Estimation:** Computes `[min, max]` gram and household equivalents (`tbsp`, `tsp`, `katori`) via cupped-palm geometry, pinch aperture, pour-stream physics, and culinary bulk density.
  - **Pan State & Audio-Visual Physics:** Measures HSV/LAB browning shifts (`ΔE`), oil gloss, sharpness (`best_frame_index`), and FFT acoustic sizzle/simmer/steam cues.
- **Epistemic Honesty & Human-in-the-Loop Gate:** Never invents a point estimate; flags speech-vs-video mismatches, wide ranges (`(max - min) / max > 0.6`), or camera-blind smell/taste cues (`"Ask Dadi"`) and pauses Step Functions via `.waitForTaskToken` when review is needed.
- **Multilingual Auto-Detection → Natural Hinglish:** Detects Urdu, Kannada, Bengali, Tamil, Telugu, Marathi, Gujarati, Punjabi, Malayalam, Hindi, and English automatically, preserving timestamps and calibrated ranges with an instant **Hinglish | English | Original** toggle.
- **Humanized Hinglish Voice & Cook-Along Mode:** Generates natural SSML-paced voice narration (*"0.2 se 1.0 bada chamach"*, *"chota chamach"*, *"gram"*, *"lagbhag"*) via **Amazon Polly** (`Kajal` Neural / `Aditi` fallback) and `gTTS`, with step-by-step Cook-Along controls, `1x/2x/4x` scaling, step timers, **Check My Pan** photo feedback, printable QR cards, and **Delete My Data**.

---

## How to Use the Web App (Example: Dadi’s *Gajar Ka Halwa*)

### How You Use It (4 Simple Steps)

1. **Upload Dadi’s Cooking Video (or Click *Try Sample Video*):**
   - Open the upload-first home screen and drop your video (e.g., Dadi making winter **Gajar Ka Halwa** in Hindi, Hinglish, Kannada, Bengali, or any regional language).
   - Check the family consent box.
   - *(Optional, for tighter accuracy)* Draw a quick box around a visible utensil on **Frame 1** (like her *steel katori* or *kadhai*) to lock `px_per_cm` scale, and optionally enter starting bowl weights (e.g., `1 kg` grated *gajar*, `200 g` *cheeni*, `1 L` milk).
   - Click **Start Analysis**.
2. **Watch Live AWS Pipeline Progress:**
   - The **Live Stage Tracker** updates in real time as the backend extracts audio, detects language + timestamps, locates vague gestures & silent visual pan additions, runs 6-stage Computer Vision math, and synthesizes the Hinglish recipe.
3. **Inspect Video Insights & Visual Proof:**
   - As soon as processing completes, the app opens the **Analysis Dashboard**—click any spoken phrase (like *"ek mutthi cheeni"* or *"thoda sa ghee"*) or timeline marker to jump the video player to that exact second.
   - Switch image tabs between **Landmarks + Mask**, **Raw Frame**, and **ROI Telemetry** to see *how* each measurement range was calculated.
   - Review any flagged speech-vs-video mismatches or `"Ask Dadi"` camera-blind sensory cues (*"khushboo aaye"*), surfaced transparently without blocking your workflow.
4. **Switch to Cook-Along Mode:**
   - Click **Open Grounded Recipe** to cook from the calibrated *Gajar Ka Halwa* guide using hands-free Hinglish audio, `1x / 2x / 4x` serving scaling, built-in timers, and **Check My Pan** visual comparison.

### What You Get Back From That One Video

- **Automatically Detected Dish & Full Video Summary:** Dish title, cuisine, detected utensils, cooking stages, and detected language badge (e.g., `Detected: Hindi/Hinglish → Hinglish` or `Detected: Kannada → Hinglish`).
- **Interactive Timestamped Transcript (Trilingual Toggle):** Clickable timeline synced to the video player with instant switching between **Hinglish**, **English**, and **Original Native Script**.
- **Calibrated Ingredients Table (Honest `min–max` Ranges):** Every ingredient lists its `[min, max]` grams/ml, household equivalent (e.g., `30–45 g · ~2.5–3.5 tbsp`), calculation basis (`Hand Biometrics`, `Utensil Scale`, `Pour Physics`, `Anchor Weight`), and confidence/verification badge.
- **Visual CV Proof Per Moment:** Annotated keyframes showing hand landmarks, ingredient segmentation contours, `px_per_cm` scale bars, HSV/LAB pan browning (`ΔE`) metrics, acoustic sizzle/steam detection, and speech-vs-video mismatch alerts.
- **Beginner-Proof Published Recipe:**
  - Numbered steps quoting Dadi's exact words alongside natural Hinglish and English instructions.
  - **"Look for this"** sharpest keyframes showing how the *gajar* or *khoya* should look before moving to the next step.
  - **"Watch 6s Clip"** micro-videos for each crucial technique.
  - **"Ask Dadi"** callouts for camera-blind aroma, taste, and heat-feel cues.
- **Hands-Free Hinglish Voice Narration (`Amazon Polly` + `gTTS`):**
  - Individual **Listen** buttons per step + full recipe overview playback.
  - Bottom **Cook-Along Audio Bar** (`0.85x / 1x / 1.25x` speed, Play/Pause, Next/Repeat/Back, and optional mic voice commands) speaking measurements naturally as *"bada chamach"*, *"chota chamach"*, *"gram"*, and *"lagbhag"*.
- **Smart Kitchen Tools & Ownership Controls:**
  - **Servings Scaler (`1x` / `2x` / `4x`)** and **Auto Step Timers** extracted from video durations.
  - **Check My Pan** modal that compares your live pan photo against Dadi's target frame using Amazon Bedrock Nova Pro.
  - **Recipe Library & Side-by-Side Comparison** to compare saved family recipes.
  - **Printable Recipe Card with QR Code** + **Delete My Data** button to purge all uploaded media and records.

---

## Architecture Diagram

```mermaid
flowchart TB
    User["User / Home Cook<br/>React + Vite + Tailwind UI"] -->|"Upload Video + Frame-1 Calibration"| APIGW["Amazon API Gateway + FastAPI<br/>Cognito Auth + Cedar Policy Engine"]
    APIGW -->|"Pre-signed PUT / Media Storage"| S3["Amazon S3<br/>Raw Videos, Audio, Keyframes, Clips, Polly MP3"]
    APIGW -->|"Start Execution & SSE Live Status"| SFN["AWS Step Functions<br/>10-State Multimodal Workflow"]

    subgraph Pipeline["Serverless Media, CV & Agentic Pipeline"]
        direction TB
        Prep["1. PrepareMedia & ExtractFrames<br/>AWS Lambda + FFmpeg"]
        ASR["2. Speech & Language Detection<br/>Amazon Transcribe / Faster-Whisper (11 Languages)"]
        Detect["3. DetectMoments<br/>Speech + Silent Pan Event Timeline"]
        CV["4. Computer Vision Engine (Lambda / Container)<br/>OpenCV + MediaPipe + ONNX + Pour & Pan Physics"]
        Agents["5. Multimodal Verification & Hinglish Synthesis<br/>Strands Agents + Amazon Bedrock (Nova Pro / Lite) + Guardrails"]
        Gate{"6. ConfidenceGate<br/>Conflicts / Wide Range / Camera-Blind?"}

        Prep --> ASR --> Detect --> CV --> Agents --> Gate
    end

    SFN --> Prep
    Gate -->|"Needs Confirmation"| HITL["WaitForHumanReview<br/>Step Functions .waitForTaskToken"]
    HITL -->|"SendTaskSuccess via API Gateway"| Publish["PublishRecipe<br/>Amazon DynamoDB"]
    Gate -->|"Verified"| Publish

    Publish -->|"On-Demand / Step Audio"| Polly["Amazon Polly (Kajal / Aditi) + gTTS<br/>SSML Humanized Hinglish MP3 → S3"]
    User -->|"Check My Pan Photo"| APIGW
    APIGW -->|"Live Frame Evaluation"| Agents
```

![Andaaz Se System Architecture](docs/architecture-diagram.png)

---

## UI & Interactive Prototypes

The frontend (`React 18 + TypeScript + Tailwind CSS`) moves smoothly from upload to cooking guidance with zero login friction:

```text
[Prototype 1: Upload Studio] ──▶ [Prototype 2: Live 8-Stage Tracker] ──▶ [Prototype 3: CV Proof & Insights] ──▶ [Prototype 4: Cook-Along Recipe & Pan Check]
```

### Prototype 1 — Upload-First Video Studio (`UploadFlow.tsx`)

![Upload Any Cooking Video Prototype](docs/ui-upload.png)

- **Dropzone & Any-Language Support (`MP4` / `MOV`)** → Opens straight to a clean, upload-first workspace supporting videos up to 3 minutes in Hindi, English, Tamil, Kannada, Bengali, Urdu, or any regional dialect—no marketing clutter or login wall blocking upload.
- **Consent & Optional Calibration Bar** → Confirms family consent and reveals **Optional: Calibrate Frame-1 Utensil or Scale Weights**, letting the user click/draw a box around a utensil on Frame 1 (*steel katori*, tablespoon, *kadhai*) to lock `px_per_cm` and enter starting bowl weights.
- **Two Launch Paths** → Click **Try Sample Recipe** for an instant pre-loaded demo walkthrough, or click **Start Analysis →** to upload directly to Amazon S3 via a pre-signed PUT URL and trigger the live pipeline.

---

### Prototype 2 — Live 8-Stage Processing Tracker & Language Summary (`LiveStageTracker.tsx`)

![Live 8-Stage Pipeline Tracker Prototype](docs/ui-pipeline.png)

- **Real-Time SSE Stage Progression (`Stage 1 → Stage 8`)** → Streams live status pills across **`1. S3 Upload` → `2. Prepare Media` → `3. Speech ASR` → `4. Full-Video Timeline` → `5. Cut Keyframes & Clips` → `6. CV + Multimodal` → `7. Uncertainty Check` → `8. Grounded Recipe`** until reaching **`100% · PUBLISHED`**.
- **Automatic Dish & Language Detection Banner** → Dynamically names the dish from video evidence (never hardcoded), displays **`Detected → Converted to Hinglish`** + **`Full-Timeline CV`** badges, and lists extracted **`Ingredients`** and **`Utensils`** (`kadhai`, `steel katori`, `bowl`).
- **Instant Script Switcher & Jump Controls** → Toggle **`Hinglish | English | Original`** globally and jump directly via **`View Video Insights ↓`** or **`Open Grounded Recipe ↓`**.

---

### Prototype 3 — Deep Video Insights & CV Proof Explorer (`AnalysisDashboard.tsx`)

![Deep Video Insights and CV Proof Explorer Prototype](docs/ui-insights.png)

- **Video Player + Timeline Markers → Synced Transcript** → Interactive green dots along the video scrubber map directly to cooking events; clicking any timestamped phrase in **`SYNCED TRANSCRIPT`** (`Click phrase to seek`) seeks the video player straight to that second while showing both Hinglish and original text.
- **Moment Deep-Dive Header (`0:15–0:18` + Confidence Badge)** → Displays the exact moment window, honest confidence tag (**`High` / `Medium` / `Low Confidence`**), Hinglish phrase, English equivalent, and original transcript/visual observation.
- **Visual Proof Layer Switcher (`Landmarks + Mask` → `Raw Frame` → `ROI Telemetry`)** → Toggle between annotated CV overlays (bounding boxes, hand landmarks, segmented ingredient masks), clean raw frames, and pixel/ROI metrics, paired with **`Watch 6s Clip`** and a 4-frame keyframe burst strip beneath the main preview.
- **Calibrated Range & Scale Basis Pill** → Shows honest `[min, max]` grams + household equivalents (e.g., `2–10.5 g ≈ 0.2–1.0 tbsp`) alongside the exact scale anchor used (`Adult Palm Width · 16.711 px/cm`), expandable **`Show Technical CV & Audio Telemetry`**, and the floating **`Cook-Along Audio Bar`** at the bottom.

---

### Prototype 4 — Published Cook-Along Recipe & Check My Pan (`PublishedRecipeView.tsx`, `PollyPlayer.tsx`, `PanCheckModal.tsx`)

![Published Cook-Along Recipe Step Prototype](docs/ui-recipe.png)

- **Humanized Hinglish Step Card → `Listen` Voice Trigger** → Each numbered step (`01 Add spices / browned masala`) pairs clear Hinglish instructions (*"Ab 2 se 10.5 gram, 0.2 se 1.0 bada chamach..."*) with a **`Listen`** button powered by Amazon Polly (`Kajal` / `Aditi`) + `gTTS`, highlighting the quoted moment and exact CV measurement basis (`segmented pour area 83.63 cm², spoon_mound · tilt 29.6°`).
- **`LOOK FOR THIS` Reference Frame** → Surfaces the sharpest CV-selected frame (`best_frame_index`) so beginners can visually match color, texture, and oil/masala state before moving on.
- **Hands-Free Kitchen Controls (`0:05 ▶` → `Watch 6s Clip` → `Check My Pan`)** → Click the timestamp chip to jump back to the source moment, play the 6-second demonstration clip, or tap **`Check My Pan`** to upload a live stove photo for Amazon Bedrock Nova Pro comparison—alongside **`1x / 2x / 4x`** servings scaling, parsed step timers, **`Cook-Along Audio Bar`** playback (`0.85x / 1x / 1.25x` + Web Speech voice commands), QR print cards, and **`Recipe Library`** comparison.

---

## AWS Services Used

### Live AWS Cloud Services

| AWS Service | How Andaaz Se Uses It |
| :--- | :--- |
| **AWS Step Functions** | Orchestrates the 10-state end-to-end video pipeline (`PrepareMedia` → `TranscribeAudio` → `DetectMoments` → `ExtractFrames` → `VisionReadMap` (`MaxConcurrency: 2`) → `ConfidenceGate` → `NeedsHumanChoice` → `WaitForHumanReview` → `GenerateRecipe` → `PublishRecipe`), including native Human-in-the-Loop pauses via `.waitForTaskToken`. |
| **Amazon Bedrock & Guardrails** | **Amazon Nova Pro** (`apac.amazon.nova-pro-v1:0`) verifies raw + CV-annotated keyframes and powers live **Check My Pan** photo feedback; **Amazon Nova Lite** (`apac.amazon.nova-lite-v1:0`) handles multilingual Hinglish normalization and grounded recipe synthesis; **Bedrock Guardrails** enforces contextual grounding (`0.7`) and blocks medical/health advice. |
| **Amazon Polly** | Generates SSML-paced neural Hinglish and English audio (`Kajal` Neural voice with automatic `Aditi` Standard fallback) for full recipe overviews, individual steps, and review prompts, caching synthesized MP3 files in S3. |
| **Amazon Transcribe** | Produces word-level timestamps with `IdentifyLanguage=True` across 11 regional/English options and a culinary Hinglish custom vocabulary (`andaaz-se-hinglish-vocab`), paired with Faster-Whisper local/free-tier ASR support. |
| **AWS Lambda** | Runs lightweight Python 3.12 API/orchestration handlers (via SAM Zip/Layer packages) and containerized CV/FFmpeg workers executing OpenCV, MediaPipe, ONNX inference, and audio-visual analysis. |
| **Amazon S3** | Private SSE-S3 encrypted bucket storing uploaded cooking videos, extracted `.wav` audio, keyframes, CV-annotated proof images, 6-second reference clips, and cached Polly MP3s served over short-lived pre-signed URLs (plus static frontend hosting). |
| **Amazon DynamoDB** | Persists recipe metadata, pipeline stages, aligned moments, CV telemetry, Step Functions `taskToken` state, and reusable household calibration values across `RecipesTable`, `MomentsTable`, and `DadiUnitsTable`. |
| **Amazon API Gateway** | Exposes REST endpoints for pre-signed S3 uploads, workflow start, recipe/status polling, HITL confirmation callbacks (`SendTaskSuccess`), Pan-Check, step audio, and full **Delete My Data** purges. |
| **Amazon Cognito** | Authenticates private family accounts for uploading personal videos, managing `DadiUnits`, submitting HITL confirmations, and deleting private recipe data, while allowing zero-friction public demo access. |

### AWS Open-Source Stack

| Open-Source Tool | How Andaaz Se Uses It |
| :--- | :--- |
| **Strands Agents SDK (`strands-agents`)** | Powers `VisionAnalyzerAgent`, `HinglishNormalizer`, and `RecipeWriterAgent` with `@tool` helpers (`lookup_anchor_weights`, `lookup_dadi_units`, `lookup_reference_object`, `verify_grounding`) and strict Pydantic structured outputs. |
| **Cedar Policy Engine (`cedarpy`)** | Enforces declarative authorization policies (`policies/family_access.cedar`) verifying guest read-only boundaries on demo recipes versus owner-only access to raw videos, HITL review, calibration units, and data deletion. |
| **AWS SAM CLI (`template.yaml` / `template-free-tier.yaml`)** | Defines, validates (`sam validate --lint`), packages, and deploys all serverless functions, Step Functions state machines, DynamoDB tables, S3 buckets, API Gateway routes, and IAM policies. |
| **LocalStack (`docker-compose.yml`)** | Emulates S3, DynamoDB, and Step Functions locally for fast offline integration testing. |

---

## Team — Team Gradient

| Team Member | Role | Core Ownership | Primary Tech Stack |
| :--- | :--- | :--- | :--- |
| **Teena** *(Member 1)* | **CV, Speech & AI Agents Lead** | Video quantification (`backend/cv/`), multilingual transcription & Hinglish normalization (`local_asr.py`, `transcribe_service.py`, `moment_detector.py`, `hinglish_normalizer.py`), Strands + Bedrock verification & Check My Pan logic (`backend/agents/`, `media_processor.py`) | OpenCV, MediaPipe, NumPy, ONNX, `faster-whisper`, FFmpeg, Strands Agents, Amazon Bedrock (Nova Pro/Lite & Guardrails) |
| **Prarit Arora** *(Member 2)* | **AWS Cloud, Backend & Security Lead** | Serverless orchestration (`pipeline.asl.json`), Step Functions workflow & Confidence Gate (`pipeline_handlers.py`, `confidence_gate.py`, `local_runner.py`), REST/SSE APIs (`api_handlers.py`), Cedar/Cognito policies (`policies/family_access.cedar`, `backend/shared/`), Polly/gTTS voice (`polly_service.py`), & SAM/LocalStack IaC (`infrastructure/`) | AWS SAM, Step Functions, Lambda + ECR, S3, DynamoDB, API Gateway, Cognito, Cedar, Amazon Polly, gTTS, LocalStack, CloudWatch |
| **Lokesh Yadav** *(Member 3)* | **Frontend, UX & Product Lead** | Upload-first flow & Frame-1 calibrator (`UploadFlow.tsx`), live SSE stage tracker (`LiveStageTracker.tsx`), interactive CV proof player (`AnalysisDashboard.tsx`), hands-free Cook-Along mode (`PublishedRecipeView.tsx`, `PollyPlayer.tsx`), Check My Pan & Library UX (`PanCheckModal.tsx`, `RecipeLibraryView.tsx`), & demo/E2E QA (`demo/`) | React 18, TypeScript, Vite, Tailwind CSS, Web Speech API fallback, Pre-signed S3 uploads, E2E QA |

---

## Repository Map

```text
andaaz-se/
├── backend/
│   ├── agents/                 # Strands VisionAnalyzerAgent, RecipeWriterAgent, & @tool lookups
│   ├── containers/media/       # Docker container image for FFmpeg + OpenCV + MediaPipe Lambda
│   ├── cv/                     # 6-stage CV engine (scale, hand tracker, ONNX detector, segmentation, pour & pan physics)
│   ├── lambdas/                # FastAPI handlers, Step Functions tasks, Hinglish normalizer, Polly/gTTS, Whisper ASR
│   └── shared/                 # Config (.env loader), Pydantic schemas, Cedar authz, DynamoDB/local store, calibration
├── demo/                       # Public Demo sample assets & pre-verified Gajar Ka Halwa fixture
├── docs/                       # System architecture diagram (architecture-diagram.png)
├── frontend/
│   └── src/
│       ├── components/         # UploadFlow, LiveStageTracker, AnalysisDashboard, PublishedRecipeView, PollyPlayer, PanCheckModal, RecipeLibraryView
│       ├── api.ts              # Typed REST & SSE client
│       └── types.ts            # Shared TypeScript interfaces
├── infrastructure/
│   ├── statemachine/           # pipeline.asl.json (10-state Step Functions definition)
│   ├── template.yaml           # Full AWS SAM serverless IaC template
│   ├── template-free-tier.yaml # AWS Free Tier Lambda + S3 website deployment template
│   ├── docker-compose.yml      # LocalStack S3 / DynamoDB / Step Functions setup
│   └── localstack_bootstrap.py
├── policies/
│   └── family_access.cedar     # Cedar authorization policies (Guest vs. FamilyMember)
├── tests/                      # 46 pytest unit & integration tests
├── .env.example                # Environment configuration template
├── AGENTS.md                   # Epistemic honesty & engineering design principles
├── pyproject.toml              # Package metadata & pytest config
└── requirements.txt            # Python runtime dependencies
```

---

## Local Development & Verification

```powershell
# 1. Configure local environment
Copy-Item .env.example .env

# 2. Run full backend, CV, agent, and SAM test suite (46 tests)
.\.venv\Scripts\pytest.exe tests -v

# 3. Start FastAPI backend (loads .env automatically)
.\.venv\Scripts\python.exe -m uvicorn backend.lambdas.api_handlers:app --reload --host 127.0.0.1 --port 8001

# 4. Start React + Vite frontend
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## License & Hackathon

- **Built For:** AWS Hackathon — **Andaaz Se** (*Winter Recipes & Culinary Multimodal AI*)
- **Team:** **Team Gradient** (Teena, Prarit Arora, Lokesh Yadav)
- **AWS Open-Source Stack:** Built using Strands Agents SDK (`strands-agents`), Cedar Policy Engine (`cedarpy`), AWS SAM CLI, and LocalStack.
