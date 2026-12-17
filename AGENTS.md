# AGENTS.md — "Andaaz Se" (Winter Recipes from Dadi)

This repository implements **"Andaaz Se" — Winter Recipes from Dadi**, an AWS serverless and agentic multimodal application that turns a video of a grandmother (dadi) cooking winter dishes (starting with gajar ka halwa) into a grounded, beginner-proof recipe by aligning word-level Hinglish speech timestamps with video keyframes.

---

## Non-Negotiable Design Principles

1. **Never silently invent a quantity.**
   Every quantity must include a numeric RANGE (`min`, `max`), a `unit`, a `source` (`spoken | seen | weighed | human_confirmed`), and a `confidence` (`high | medium | low`), plus `approx_household_equivalent` when helpful. Single ungrounded numbers are forbidden.

2. **Human-in-the-loop over guessing.**
   If `confidence == "low"`, visual evidence contradicts speech (`conflicts_with_speech == true`), a camera-blind sensory cue is detected, or the estimated range is too wide (`(max - min) / max > 0.6`), pause the workflow via Step Functions `.waitForTaskToken` and ask a family member with the exact extracted video frames and 6-second clip attached.

3. **Strict grounding & traceability.**
   The final recipe may contain ONLY what was said, shown, or human-confirmed. Every step and ingredient must trace back to a verified `moment_id`, transcript snippet, and video timestamp/clip.

4. **Explicitly mark camera-blind cues.**
   For smell, taste, or heat-feel cues (e.g., `"khushboo aaye"`), tag them `"Ask Dadi"` and allow the family to add a sensory note during review.

5. **Winter framing & zero-friction judging.**
   Brand the experience as **"Winter Recipes from Dadi"**. Provide Amazon Cognito authentication for private family uploads AND a one-click **"Try Live Demo (Dadi's Gajar Halwa)"** Public Demo Mode (pre-loaded with a completed gajar ka halwa recipe, real keyframes/clips, and sample HITL review flow) so judges can test immediately without signing up.

---

## Architectural Guardrails & Locked Decisions

- **Primary AWS Region & Model:** `ap-south-1` (Mumbai), targeting **Amazon Nova Pro / Nova Lite** via verified regional/APAC inference profiles plus **Amazon Bedrock Guardrails** (contextual grounding + topic denial for medical/health claims).
- **Agent Framework:** **Strands Agents SDK (Python)** for `VisionAnalyzerAgent` and `RecipeWriterAgent`, using `@tool` functions (`lookup_anchor_weights`, `lookup_dadi_units`, `lookup_reference_object`, `verify_grounding`) and strict Pydantic structured output. Supports both live Bedrock and a deterministic offline/mock provider (`USE_MOCK_LLM=true`) plus an in-process local FFmpeg pipeline runner for local dev.
- **Media Packaging:** **Container Image Lambda** (`Python 3.12` + static `ffmpeg`/`ffprobe`) for `PREPARE` and `EXTRACT_FRAMES`. Max upload duration: 3 minutes (180 seconds) with explicit family consent.
- **Authorization:** **Embedded Open-Source Cedar** (`cedarpy`) evaluating `policies/family_access.cedar` inside the API/Authorizer layer. Only authenticated family owners (`resource.owner_id == principal.id`) can view raw videos, submit HITL confirmations, or run `Delete My Data`; guests can only access published demo recipes and demo Pan-Check.
- **Transcribe Strategy:** `hi-IN` / `en-IN` multi-language identification with Custom Vocabulary (`gajar, khoya, mawa, cheeni, elaichi, ghee, katori, kadhai, mutthi, kaddukas, chamcha, pista, badam, kishmish, bhunna`) and word-level timestamps, plus a clean fallback merge (`hi-IN` primary + `en-IN` secondary) if code-switching timestamps degrade.
- **Calibration Priority Order:**
  1. Reference Object Anchoring (Frame 1 tagged vessel + volume)
  2. Pre-Cook Anchor Weights (starting kitchen-scale totals)
  3. Dadi's Personal Units (`DadiUnits` DynamoDB table, e.g., `dadi_mutthi`)
  4. Relative Amounts Fallback
- **Stage A Extraction Summary:** Produces `VideoExtractionSummary` (timestamped Hinglish transcript, ingredients, utensils, cooking stages, vague measurement phrases, visual/state cues, time/flame cues, camera-blind cues).
- **Stage D Narration & Cook-Along:** Supports optional **Amazon Polly** (EN/HI) audio synthesis (with browser SpeechSynthesis fallback offline) and live cook-along **Pan-Check** (`POST /recipes/{id}/steps/{stepId}/pan-check`).
- **Never Guess or Skip Verification:** Verify every phase with runnable commands (`pytest`, `sam validate`, `npm run build`, live probes) before moving on.

---

## Strict Vision Analysis System Prompt

> You are analysing ordered keyframes from a home cooking video of a grandmother making a winter dish (e.g., gajar ka halwa). You receive: (a) spoken Hinglish/Hindi words around this timestamp, (b) 4–6 chronological keyframes, (c) known reference object and volume, (d) pre-cook anchor weights, and (e) saved Dadi personal units. Return ONLY valid JSON matching the schema. Rules: describe strictly what is visible; break down the hand gesture or utensil pour (e.g., 'ek mutthi cheeni' = cupped palm size & fill); NEVER invent a single exact number—always output a numeric range; list visual evidence; flag any conflict between speech and video; if occluded or unobservable (like smell/taste), set confidence='low' and ask a clear Hindi/English question. Never give medical or health advice.

---

## Required Vision Output Schema (Pydantic)

```json
{
  "moment_id": "m_03",
  "spoken_phrase": "ek mutthi cheeni daal do",
  "ingredient": "sugar (cheeni)",
  "action": "add",
  "gesture_analysis": {
    "hand_or_utensil": "cupped right palm scooping from steel bowl",
    "fill_observation": "palm ~75% full of white granulated sugar, dropped in one motion",
    "reference_comparison": "roughly 1/4 of the visible 150ml steel katori"
  },
  "quantity": {
    "min": 30,
    "max": 45,
    "unit": "g",
    "approx_household_equivalent": "2.5 to 3.5 tbsp",
    "basis": "gesture | reference_object | anchor_weight | dadi_unit | relative | not_visible"
  },
  "visual_cue": {
    "description": "grated carrots have softened and reduced by ~40% with milk mostly absorbed",
    "best_frame_index": 2
  },
  "sound_cue": null,
  "time_cue_seconds": null,
  "camera_blind_cue": null,
  "confidence": "medium",
  "evidence": [
    "Clear overhead view of cupped palm scooping sugar in frames 2-3",
    "No kitchen scale visible during pour, so gram range has ±7g uncertainty"
  ],
  "conflicts_with_speech": false,
  "needs_human": true,
  "question_for_human": "Dadi ne yahan 'ek mutthi cheeni' dali — kya yeh lagbhag 30–45g (3 chamach) thi? (Save as Dadi's standard mutthi?)"
}
```
