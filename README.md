# Andaaz Se — Winter Recipes from Dadi

> Turn a video of your grandmother making gajar ka halwa into a grounded, beginner-proof winter recipe—matching word-level Hinglish speech timestamps to video keyframes and gating uncertainty with Human-in-the-Loop review.

## Non-Negotiable Principles (see `AGENTS.md`)

1. **Never silently invent a quantity** — every quantity carries `min`, `max`, `unit`, `source` (`spoken | seen | weighed | human_confirmed`), and `confidence` (`high | medium | low`).
2. **Human-in-the-loop over guessing** — low confidence, visual/speech contradiction, wide ranges (`(max - min) / max > 0.6`), or camera-blind cues pause AWS Step Functions via `.waitForTaskToken`.
3. **Strict grounding & traceability** — every ingredient and step traces back to a `moment_id`, transcript snippet, and video timestamp/clip.
4. **Camera-blind cues tagged `"Ask dadi"`** — aroma, taste, and heat-feel cues surface `"Ask dadi"` for family notes.
5. **Winter Recipes from Dadi** — Cognito auth for private family uploads + one-click **Public Demo Mode**.

## Local Development & Verification

```powershell
# 1. Backend tests (schemas, Cedar, calibration, Strands agents, pipeline, SAM/ASL)
.\.venv\Scripts\pytest.exe tests -v

# 2. Run local FastAPI backend (with Public Demo Mode + local mock toggle)
.\.venv\Scripts\uvicorn.exe backend.lambdas.api_handlers:app --reload --port 8001

# 3. Run React + Tailwind frontend
cd frontend
npm run dev
```

## AWS SAM Validation & Deployment (`ap-south-1`)

```powershell
$env:SAM_CLI_TELEMETRY = "0"
.\.tools-venv\Scripts\sam.exe validate --lint -t infrastructure\template.yaml
.\.tools-venv\Scripts\sam.exe build -t infrastructure\template.yaml
.\.tools-venv\Scripts\sam.exe deploy --guided --region ap-south-1
```
