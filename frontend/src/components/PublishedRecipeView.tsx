import { useEffect, useState } from 'react'
import QRCode from 'qrcode'
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Clock,
  Film,
  Flame,
  MessageCircleQuestion,
  Mic,
  MicOff,
  Pause,
  Play,
  Printer,
  QrCode,
  RotateCcw,
  Users,
} from 'lucide-react'
import { resolveMediaUrl, type AuthSession } from '../api'
import type { PublishedRecipe, RecipeStep } from '../types'
import { PollyPlayer } from './PollyPlayer'

interface Props {
  session: AuthSession
  recipe: PublishedRecipe
  signedUrls?: Record<string, string>
  onOpenPanCheck: (step: RecipeStep) => void
}

const TRUST_BADGE_STYLE: Record<string, string> = {
  'Verified by Family': 'bg-purple-100 text-purple-900',
  'Anchored to Scale': 'bg-emerald-100 text-emerald-900',
  'Estimated from Video': 'bg-amber-100 text-amber-900',
}

const CONFIDENCE_BADGE: Record<string, string> = {
  high: 'bg-emerald-50 text-emerald-800 ring-1 ring-emerald-200',
  medium: 'bg-amber-50 text-amber-800 ring-1 ring-amber-200',
  low: 'bg-rose-50 text-rose-800 ring-1 ring-rose-200',
}

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

function formatTimer(sec: number): string {
  const mins = Math.floor(sec / 60)
  const rem = sec % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

function scaleNum(n: number, factor: number): string {
  const val = Math.round(n * factor * 10) / 10
  return Number.isInteger(val) ? String(val) : val.toFixed(1)
}

function scaleEquivalentText(text: string, factor: number): string {
  if (factor === 1) return text
  return text.replace(/(\d+(?:\.\d+)?)/g, (m) => scaleNum(parseFloat(m), factor))
}

function parseStepDurationSeconds(step: RecipeStep): number {
  const txt = `${step.instruction} ${step.transcript_snippet}`.toLowerCase()
  const minMatch = txt.match(/(\d+)\s*(?:min|minute|minutes)\b/)
  if (minMatch) return Math.min(3600, Math.max(10, parseInt(minMatch[1], 10) * 60))
  const secMatch = txt.match(/~?(\d+)\s*(?:s|sec|seconds)\b/)
  if (secMatch) return Math.min(600, Math.max(5, parseInt(secMatch[1], 10)))
  const spanS = Math.round(Math.max(5, (step.end_ms - step.start_ms) / 1000))
  return spanS
}

function playDoneChime() {
  try {
    const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
    const ctx = new AudioCtx()
    const osc = ctx.createOscillator()
    const gain = ctx.createGain()
    osc.type = 'sine'
    osc.frequency.setValueAtTime(880, ctx.currentTime)
    gain.gain.setValueAtTime(0.15, ctx.currentTime)
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.6)
    osc.connect(gain)
    gain.connect(ctx.destination)
    osc.start()
    osc.stop(ctx.currentTime + 0.6)
  } catch {
    // Ignore if audio context is restricted
  }
}

export function PublishedRecipeView({ session, recipe, signedUrls, onOpenPanCheck }: Props) {
  const [activeClipStepId, setActiveClipStepId] = useState<string | null>(null)
  const [scaleFactor, setScaleFactor] = useState<1 | 2 | 4>(1)
  const [cookAlongMode, setCookAlongMode] = useState(false)
  const [activeStepIdx, setActiveStepIdx] = useState(0)

  // Step Timers
  const [timers, setTimers] = useState<Record<string, { remaining: number; running: boolean }>>({})

  // Voice Control (Web Speech API EN/HI)
  const [voiceListening, setVoiceListening] = useState(false)
  const [lastVoiceCmd, setLastVoiceCmd] = useState<string | null>(null)
  const [voiceUnsupported, setVoiceUnsupported] = useState(false)

  // Printable QR Card
  const [qrDataUrl, setQrDataUrl] = useState<string | null>(null)
  const [showQrCard, setShowQrCard] = useState(false)

  const recipeShareUrl =
    typeof window !== 'undefined'
      ? `${window.location.origin}/?recipe=${encodeURIComponent(recipe.recipe_id)}`
      : `https://andaaz-se.local/?recipe=${recipe.recipe_id}`

  useEffect(() => {
    QRCode.toDataURL(recipeShareUrl, { width: 150, margin: 1 })
      .then(setQrDataUrl)
      .catch(() => setQrDataUrl(null))
  }, [recipeShareUrl])

  // Countdown tick for active timers
  useEffect(() => {
    const anyRunning = Object.values(timers).some((t) => t.running && t.remaining > 0)
    if (!anyRunning) return
    const interval = window.setInterval(() => {
      setTimers((prev) => {
        const next: typeof prev = {}
        for (const [k, v] of Object.entries(prev)) {
          if (v.running && v.remaining > 0) {
            const rem = v.remaining - 1
            if (rem === 0) playDoneChime()
            next[k] = { remaining: rem, running: rem > 0 }
          } else {
            next[k] = v
          }
        }
        return next
      })
    }, 1000)
    return () => window.clearInterval(interval)
  }, [timers])

  function toggleTimer(step: RecipeStep) {
    const defSec = parseStepDurationSeconds(step)
    setTimers((prev) => {
      const cur = prev[step.step_id]
      if (!cur) return { ...prev, [step.step_id]: { remaining: defSec, running: true } }
      return { ...prev, [step.step_id]: { ...cur, running: !cur.running } }
    })
  }

  function resetTimer(step: RecipeStep) {
    const defSec = parseStepDurationSeconds(step)
    setTimers((prev) => ({ ...prev, [step.step_id]: { remaining: defSec, running: false } }))
  }

  function speakCurrentStep(step: RecipeStep) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) return
    window.speechSynthesis.cancel()
    const utter = new SpeechSynthesisUtterance(
      `Step ${step.step_number}: ${step.title}. ${step.instruction}`
    )
    utter.lang = 'en-IN'
    window.speechSynthesis.speak(utter)
  }

  useEffect(() => {
    if (!voiceListening || typeof window === 'undefined') return
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => unknown }).SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition
    if (!SpeechRec) {
      setVoiceUnsupported(true)
      setVoiceListening(false)
      return
    }

    const rec = new SpeechRec() as {
      continuous: boolean
      interimResults: boolean
      lang: string
      onresult: ((e: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void) | null
      onerror: (() => void) | null
      onend: (() => void) | null
      start: () => void
      stop: () => void
    }
    rec.continuous = true
    rec.interimResults = false
    rec.lang = 'en-IN'

    rec.onresult = (evt) => {
      const last = evt.results[evt.results.length - 1]
      const spoken = String(last?.[0]?.transcript || '').toLowerCase().trim()
      if (!spoken) return
      setLastVoiceCmd(spoken)

      if (/\b(next|agla|aage)\b/.test(spoken)) {
        setActiveStepIdx((i) => Math.min(recipe.steps.length - 1, i + 1))
      } else if (/\b(prev|previous|back|pichla|piche)\b/.test(spoken)) {
        setActiveStepIdx((i) => Math.max(0, i - 1))
      } else if (/\b(timer|start)\b/.test(spoken)) {
        const s = recipe.steps[activeStepIdx]
        if (s) toggleTimer(s)
      } else if (/\b(pan|check|kadhai)\b/.test(spoken)) {
        const s = recipe.steps[activeStepIdx]
        if (s) onOpenPanCheck(s)
      } else if (/\b(read|speak|sunao|bol)\b/.test(spoken)) {
        const s = recipe.steps[activeStepIdx]
        if (s) speakCurrentStep(s)
      }
    }
    rec.onerror = () => setVoiceListening(false)
    rec.onend = () => setVoiceListening(false)

    try {
      rec.start()
    } catch {
      setVoiceListening(false)
    }
    return () => {
      try {
        rec.stop()
      } catch {
        // Ignore stop errors
      }
    }
  }, [voiceListening, activeStepIdx, recipe.steps])

  const activeStep = recipe.steps[activeStepIdx] || recipe.steps[0]

  return (
    <section className="space-y-6">
      <div className="rounded-2xl border border-emerald-300 bg-[#FFFDF8] p-5 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="rounded-full bg-emerald-100 px-3 py-1 text-xs font-bold text-emerald-900">
              Published Grounded Recipe
            </span>
            <h3 className="mt-2 text-2xl font-extrabold text-[#2D211B]">{recipe.title}</h3>
            {recipe.subtitle && (
              <p className="mt-0.5 text-xs text-[#6B5447]">{recipe.subtitle}</p>
            )}
          </div>

          {/* Servings Scaler + Cook-Along + Print/QR Bar */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center gap-1 rounded-xl bg-[#F4E9DA] p-1">
              <span className="inline-flex items-center gap-1 px-2 text-[11px] font-bold text-[#5B4538]">
                <Users className="h-3.5 w-3.5 text-[#9E3B1F]" />
                Scale:
              </span>
              {([1, 2, 4] as const).map((factor) => (
                <button
                  key={factor}
                  type="button"
                  onClick={() => setScaleFactor(factor)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-bold transition ${
                    scaleFactor === factor
                      ? 'bg-[#9E3B1F] text-white'
                      : 'text-[#5B4538] hover:bg-white'
                  }`}
                >
                  {factor}x
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => {
                setCookAlongMode((v) => !v)
                setActiveStepIdx(0)
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-bold transition ${
                cookAlongMode
                  ? 'bg-[#2D211B] text-white'
                  : 'bg-[#9E3B1F] text-white hover:bg-[#822F17]'
              }`}
            >
              <Flame className="h-3.5 w-3.5" />
              {cookAlongMode ? 'Exit Cook-Along' : 'Live Cook-Along Mode'}
            </button>

            <button
              type="button"
              onClick={() => setShowQrCard((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3 py-2 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
            >
              <QrCode className="h-3.5 w-3.5 text-[#9E3B1F]" />
              {showQrCard ? 'Hide QR Card' : 'Print / QR Card'}
            </button>
          </div>
        </div>

        {/* Printable Recipe Card with Scannable QR Link */}
        {showQrCard && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#D8BE9F] bg-[#FBF6EE] p-4">
            <div className="flex items-center gap-4">
              {qrDataUrl && (
                <img
                  src={qrDataUrl}
                  alt="QR code linking back to Dadi's video clips"
                  className="h-24 w-24 rounded-lg border border-[#DEC9B2] bg-white p-1"
                />
              )}
              <div className="text-xs text-[#4A382E]">
                <p className="font-extrabold text-[#2D211B]">
                  Printable Kitchen Card · {recipe.title} ({scaleFactor}x)
                </p>
                <p className="mt-0.5 text-[#6B5447]">
                  Scan this QR code anytime from your phone on the fridge to replay the 6-second
                  video clips &amp; visual cues.
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#9E3B1F]">{recipeShareUrl}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#9E3B1F] px-4 py-2 text-xs font-bold text-white hover:bg-[#822F17]"
            >
              <Printer className="h-3.5 w-3.5" />
              Print / Save PDF
            </button>
          </div>
        )}
      </div>

      {/* Live Cook-Along Guided Wizard + Hindi/English Voice Commands */}
      {cookAlongMode && activeStep && (
        <section className="rounded-2xl border-2 border-[#9E3B1F] bg-[#2D211B] p-5 text-[#FFFDF8] shadow-md">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-amber-300">
                Hands-Free Cook-Along · Step {activeStepIdx + 1} of {recipe.steps.length}
              </p>
              <h4 className="mt-0.5 text-xl font-extrabold">{activeStep.title}</h4>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => setVoiceListening((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-bold ${
                  voiceListening
                    ? 'bg-emerald-500 text-white'
                    : 'bg-white/15 text-amber-100 hover:bg-white/25'
                }`}
              >
                {voiceListening ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                {voiceListening ? 'Listening ("Next / Agla / Timer")' : 'Enable Voice Control'}
              </button>
              <button
                type="button"
                onClick={() => speakCurrentStep(activeStep)}
                className="rounded-xl bg-white/15 px-3 py-1.5 text-xs font-semibold text-white hover:bg-white/25"
              >
                Read Step
              </button>
            </div>
          </div>

          {voiceUnsupported && (
            <p className="mt-2 text-xs text-amber-200">
              Web Speech API is not supported in this browser; use Next/Previous buttons below.
            </p>
          )}
          {lastVoiceCmd && (
            <p className="mt-1 font-mono text-[11px] text-emerald-300">
              Heard: “{lastVoiceCmd}”
            </p>
          )}

          <p className="mt-3 text-base leading-relaxed text-amber-50">{activeStep.instruction}</p>
          <p className="mt-2 text-xs italic text-amber-200">
            Visual cue: {activeStep.visual_cue_description}
          </p>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-white/15 pt-3">
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={activeStepIdx === 0}
                onClick={() => setActiveStepIdx((i) => Math.max(0, i - 1))}
                className="inline-flex items-center gap-1 rounded-xl bg-white/15 px-3.5 py-2 text-xs font-bold disabled:opacity-40"
              >
                <ChevronLeft className="h-4 w-4" /> Previous / Pichla
              </button>
              <button
                type="button"
                disabled={activeStepIdx >= recipe.steps.length - 1}
                onClick={() => setActiveStepIdx((i) => Math.min(recipe.steps.length - 1, i + 1))}
                className="inline-flex items-center gap-1 rounded-xl bg-[#9E3B1F] px-3.5 py-2 text-xs font-bold text-white disabled:opacity-40"
              >
                Next / Agla <ChevronRight className="h-4 w-4" />
              </button>
            </div>
            <button
              type="button"
              onClick={() => onOpenPanCheck(activeStep)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-400 px-3.5 py-2 text-xs font-extrabold text-[#2D211B] hover:bg-amber-300"
            >
              <Camera className="h-3.5 w-3.5" />
              Pan-Check Now
            </button>
          </div>
        </section>
      )}

      <PollyPlayer session={session} recipeId={recipe.recipe_id} isDemo={recipe.is_demo} />

      <div className="grid gap-8 lg:grid-cols-3">
        <aside className="rounded-2xl border border-[#E5C9A8] bg-[#FFFDF8] p-5 shadow-sm lg:col-span-1">
          <div className="flex items-center justify-between gap-2">
            <h4 className="text-lg font-bold text-[#2D211B]">Calibrated Ingredients</h4>
            {scaleFactor > 1 && (
              <span className="rounded-full bg-[#9E3B1F] px-2.5 py-0.5 text-[11px] font-bold text-white">
                {scaleFactor}x Scaled
              </span>
            )}
          </div>
          <p className="mt-1 text-xs text-[#6B5447]">
            Numeric ranges scaled proportionally with transcript proof.
          </p>
          <ul className="mt-4 space-y-3">
            {recipe.ingredients.map((ing, idx) => (
              <li key={idx} className="rounded-xl border border-[#EFE3D2] bg-[#FBF6EE] p-3">
                <div className="flex items-baseline justify-between gap-2">
                  <span className="font-semibold capitalize text-[#2D211B]">{ing.name}</span>
                  <span className="font-mono text-sm font-bold text-[#9E3B1F]">
                    {ing.quantity.min === ing.quantity.max
                      ? scaleNum(ing.quantity.min, scaleFactor)
                      : `${scaleNum(ing.quantity.min, scaleFactor)}–${scaleNum(
                          ing.quantity.max,
                          scaleFactor
                        )}`}{' '}
                    {ing.quantity.unit}
                  </span>
                </div>
                {ing.quantity.approx_household_equivalent && (
                  <p className="mt-0.5 text-xs text-[#5B4538]">
                    ≈ {scaleEquivalentText(ing.quantity.approx_household_equivalent, scaleFactor)}
                  </p>
                )}
                <div className="mt-2 flex flex-wrap gap-1.5 text-[11px] font-semibold">
                  <span
                    className={`rounded-full px-2 py-0.5 ${
                      TRUST_BADGE_STYLE[ing.quantity.trust_badge || 'Estimated from Video'] ||
                      'bg-stone-100'
                    }`}
                  >
                    {ing.quantity.trust_badge || ing.quantity.source}
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 ${
                      CONFIDENCE_BADGE[ing.quantity.confidence] || ''
                    }`}
                  >
                    {ing.quantity.confidence}
                  </span>
                </div>
                <p className="mt-1.5 text-[11px] italic text-[#6B5447]">
                  “{ing.transcript_snippet}” ({formatMs(ing.start_ms)})
                </p>
              </li>
            ))}
          </ul>
        </aside>

        <div className="space-y-4 lg:col-span-2">
          <h4 className="text-lg font-bold text-[#2D211B]">
            Steps · Timers · “Look for this” &amp; “Watch Dadi do it”
          </h4>
          {recipe.steps.map((step, idx) => {
            const bestKey =
              step.keyframe_keys[step.best_frame_index ?? 0] || step.keyframe_keys[0]
            const frameUrl = resolveMediaUrl(bestKey, signedUrls)
            const clipUrl = resolveMediaUrl(step.clip_key, signedUrls)
            const showClip = activeClipStepId === step.step_id
            const defaultSec = parseStepDurationSeconds(step)
            const timerState = timers[step.step_id]
            const isCookFocus = cookAlongMode && idx === activeStepIdx

            return (
              <article
                key={step.step_id}
                className={`rounded-2xl border p-5 shadow-sm transition ${
                  isCookFocus
                    ? 'border-[#9E3B1F] bg-[#FFFDF8] ring-2 ring-[#9E3B1F]/30'
                    : 'border-[#E5C9A8] bg-[#FFFDF8]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-7 w-7 items-center justify-center rounded-full bg-[#9E3B1F] text-xs font-bold text-white">
                      {step.step_number}
                    </span>
                    <h5 className="text-base font-bold text-[#2D211B]">{step.title}</h5>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    {/* Interactive Step Timer */}
                    <div className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-1 text-xs font-bold text-[#9E3B1F] ring-1 ring-amber-200">
                      <Clock className="h-3.5 w-3.5" />
                      <span className="font-mono">
                        {formatTimer(timerState ? timerState.remaining : defaultSec)}
                      </span>
                      <button
                        type="button"
                        onClick={() => toggleTimer(step)}
                        title={timerState?.running ? 'Pause timer' : 'Start step timer'}
                        className="ml-1 rounded bg-[#9E3B1F] px-1.5 py-0.5 text-[10px] text-white"
                      >
                        {timerState?.running ? (
                          <Pause className="h-3 w-3" />
                        ) : (
                          <Play className="h-3 w-3" />
                        )}
                      </button>
                      {timerState && (
                        <button
                          type="button"
                          onClick={() => resetTimer(step)}
                          title="Reset timer"
                          className="rounded p-0.5 text-[#6B5447] hover:bg-amber-100"
                        >
                          <RotateCcw className="h-3 w-3" />
                        </button>
                      )}
                    </div>

                    {step.trust_badge && (
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-[11px] font-bold ${
                          TRUST_BADGE_STYLE[step.trust_badge] || 'bg-stone-100'
                        }`}
                      >
                        {step.trust_badge}
                      </span>
                    )}
                    <span className="rounded-full bg-[#F4E9DA] px-2.5 py-1 font-mono text-xs text-[#5B4538]">
                      {formatMs(step.start_ms)}–{formatMs(step.end_ms)}
                    </span>
                  </div>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-[#3E2F27]">{step.instruction}</p>

                <div className="mt-3 rounded-xl bg-[#FBF6EE] p-3 text-xs text-[#5B4538] ring-1 ring-[#EFE3D2]">
                  <span className="font-semibold text-[#9E3B1F]">
                    Original Hinglish Cue:{' '}
                  </span>
                  “{step.transcript_snippet}”
                </div>

                <div className="mt-3 grid gap-3 rounded-xl border border-[#EFE3D2] bg-white p-3 sm:grid-cols-3">
                  {frameUrl && (
                    <img
                      src={frameUrl}
                      alt={`Look for this: ${step.title}`}
                      className="h-24 w-full rounded-lg object-cover sm:col-span-1"
                    />
                  )}
                  <div className="sm:col-span-2">
                    <p className="text-xs font-bold uppercase text-[#9E3B1F]">Look for this</p>
                    <p className="mt-1 text-xs text-[#3E2F27]">{step.visual_cue_description}</p>
                  </div>
                </div>

                {showClip && clipUrl && (
                  <video
                    controls
                    autoPlay
                    src={clipUrl}
                    className="mt-3 h-44 w-full rounded-xl bg-black object-cover"
                  />
                )}

                {step.ask_dadi_cue && (
                  <div className="mt-3 rounded-xl bg-amber-50 p-3 text-xs text-amber-950 ring-1 ring-amber-200">
                    <div className="flex items-center gap-1.5 font-bold">
                      <MessageCircleQuestion className="h-4 w-4 text-amber-700" />
                      {step.ask_dadi_cue}
                    </div>
                    {step.family_note && (
                      <p className="mt-1 text-[#4A382E]">
                        <span className="font-semibold">Family Note: </span>
                        {step.family_note}
                      </p>
                    )}
                  </div>
                )}

                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-[#F0E4D4] pt-3">
                  <div>
                    {clipUrl && (
                      <button
                        type="button"
                        onClick={() => setActiveClipStepId(showClip ? null : step.step_id)}
                        className="inline-flex items-center gap-1.5 rounded-xl bg-[#F4E9DA] px-3.5 py-1.5 text-xs font-semibold text-[#3E2F27] hover:bg-[#EAD9C3]"
                      >
                        <Film className="h-3.5 w-3.5 text-[#9E3B1F]" />
                        {showClip ? 'Hide Clip' : 'Watch Dadi do it (6s)'}
                      </button>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => onOpenPanCheck(step)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#9E3B1F] hover:bg-[#FBF6EE]"
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Pan-Check My Kadhai
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      </div>
    </section>
  )
}
