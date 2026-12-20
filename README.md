# Andaaz Se — Dadi’s Intuition, Zero Guesswork

**Andaaz Se** turns unscripted home cooking videos of any dish into calibrated, beginner-proof recipes backed by real Computer Vision proof instead of AI guesswork. When a cook speaks in intuition—saying phrases like *"ek mutthi pyaaz"* or *"thoda sa ghee"* across regional languages—the system aligns timestamped speech with synchronized video keyframes, hand/utensil spatial scale math, and pan-state analysis. Instead of hallucinating fake exact numbers, it outputs honest `min–max` quantity ranges, annotated visual evidence, and hands-free Hinglish voice guidance powered by AWS serverless and agentic workflows.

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
