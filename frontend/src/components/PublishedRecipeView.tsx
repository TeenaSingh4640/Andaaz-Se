import { useEffect, useRef, useState } from 'react'
import QRCode from 'qrcode'
import {
  Camera,
  ChevronLeft,
  ChevronRight,
  Clock,
  Film,
  Flame,
  Loader2,
  MessageCircleQuestion,
  Mic,
  MicOff,
  Pause,
  Play,
  Printer,
  QrCode,
  RotateCcw,
  SkipBack,
  SkipForward,
  Volume2,
  X,
} from 'lucide-react'
import {
  requestRecipeAudio,
  requestStepAudio,
  resolveMediaUrl,
  type AuthSession,
} from '../api'
import type { PollyAudioResponse, PublishedRecipe, RecipeStep } from '../types'
import { PollyPlayer } from './PollyPlayer'

interface Props {
  session: AuthSession
  recipe: PublishedRecipe
  signedUrls?: Record<string, string>
  onOpenPanCheck: (step: RecipeStep) => void
}

type DisplayMode = 'hinglish' | 'english' | 'original'
type PlaybackSpeed = 0.85 | 1 | 1.25

function formatMs(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000))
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
  return Math.round(Math.max(5, (step.end_ms - step.start_ms) / 1000))
}

function playDoneChime() {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext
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
    // Ignore when Web Audio is unavailable
  }
}

export function PublishedRecipeView({ session, recipe, signedUrls, onOpenPanCheck }: Props) {
  const [activeClipStepId, setActiveClipStepId] = useState<string | null>(null)
  const [scaleFactor, setScaleFactor] = useState<1 | 2 | 4>(1)
  const [displayMode, setDisplayMode] = useState<DisplayMode>('hinglish')
  const [checkedIngredients, setCheckedIngredients] = useState<Record<number, boolean>>({})
  const [cookAlongMode, setCookAlongMode] = useState(false)
  const [activeStepIdx, setActiveStepIdx] = useState(0)

  const [timers, setTimers] = useState<Record<string, { remaining: number; running: boolean }>>({})
  const [voiceListening, setVoiceListening] = useState(false)
  const [lastVoiceCmd, setLastVoiceCmd] = useState<string | null>(null)
  const [speechSupported, setSpeechSupported] = useState(false)

  // Cook-Along Voice Player & Per-Step / Ingredients Polly state
  const [audioBarVisible, setAudioBarVisible] = useState(false)
  const [spokenTarget, setSpokenTarget] = useState<'overview' | 'step' | null>(null)
  const [spokenStepIdx, setSpokenStepIdx] = useState<number>(0)
  const [isAudioPlaying, setIsAudioPlaying] = useState(false)
  const [isAudioLoading, setIsAudioLoading] = useState(false)
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1)
  const [activeAudioUrl, setActiveAudioUrl] = useState<string | null>(null)
  const [activeVoiceLabel, setActiveVoiceLabel] = useState<string>('Amazon Polly · Kajal')
  const [audioError, setAudioError] = useState<string | null>(null)

  const audioElRef = useRef<HTMLAudioElement | null>(null)
  const [qrDataUrl, setQrDataUrl] = useState<string | null>(null)
  const [showQrCard, setShowQrCard] = useState(false)

  const audioLang: 'hinglish' | 'english' = displayMode === 'english' ? 'english' : 'hinglish'

  const recipeShareUrl =
    typeof window !== 'undefined'
      ? `${window.location.origin}/?recipe=${encodeURIComponent(recipe.recipe_id)}`
      : `https://andaaz-se.local/?recipe=${recipe.recipe_id}`

  useEffect(() => {
    if (typeof window !== 'undefined') {
      const hasRec = Boolean(
        (window as unknown as { SpeechRecognition?: unknown }).SpeechRecognition ||
          (window as unknown as { webkitSpeechRecognition?: unknown }).webkitSpeechRecognition
      )
      setSpeechSupported(hasRec)
    }
  }, [])

  useEffect(() => {
    QRCode.toDataURL(recipeShareUrl, { width: 150, margin: 1 })
      .then(setQrDataUrl)
      .catch(() => setQrDataUrl(null))
  }, [recipeShareUrl])

  useEffect(() => {
    if (audioElRef.current) {
      audioElRef.current.playbackRate = playbackSpeed
    }
  }, [playbackSpeed, activeAudioUrl])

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

  function stopAllAudio() {
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel()
    }
    if (audioElRef.current) {
      audioElRef.current.pause()
      audioElRef.current.currentTime = 0
    }
    setIsAudioPlaying(false)
  }

  function playAudioPayload(res: PollyAudioResponse) {
    stopAllAudio()
    setActiveVoiceLabel(res.voice || 'Amazon Polly · Kajal')
    if (res.audio_url && res.mode !== 'browser_tts') {
      setActiveAudioUrl(res.audio_url)
      setIsAudioPlaying(true)
      window.setTimeout(() => {
        if (audioElRef.current) {
          audioElRef.current.playbackRate = playbackSpeed
          void audioElRef.current.play().catch(() => {})
        }
      }, 40)
    } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      setActiveAudioUrl(null)
      const utter = new SpeechSynthesisUtterance(res.script)
      utter.lang = audioLang === 'hinglish' ? 'hi-IN' : 'en-IN'
      utter.rate = playbackSpeed
      utter.onend = () => setIsAudioPlaying(false)
      utter.onerror = () => setIsAudioPlaying(false)
      setIsAudioPlaying(true)
      window.speechSynthesis.speak(utter)
    }
  }

  async function handleListenIngredients() {
    setAudioBarVisible(true)
    setSpokenTarget('overview')
    setAudioError(null)
    setIsAudioLoading(true)
    try {
      const res = await requestRecipeAudio(
        session,
        recipe.recipe_id,
        audioLang,
        recipe.is_demo,
        { scope: 'overview', speed: playbackSpeed }
      )
      playAudioPayload(res)
    } catch (err) {
      setAudioError(err instanceof Error ? err.message : 'Unable to play ingredients audio')
    } finally {
      setIsAudioLoading(false)
    }
  }

  async function handleListenStep(idx: number) {
    const step = recipe.steps[idx]
    if (!step) return
    setAudioBarVisible(true)
    setSpokenTarget('step')
    setSpokenStepIdx(idx)
    setActiveStepIdx(idx)
    setAudioError(null)
    setIsAudioLoading(true)
    document
      .getElementById(`recipe-step-${step.step_id}`)
      ?.scrollIntoView({ behavior: 'smooth', block: 'center' })
    try {
      const res = await requestStepAudio(
        session,
        recipe.recipe_id,
        step.step_number,
        audioLang,
        playbackSpeed
      )
      playAudioPayload(res)
    } catch (err) {
      setAudioError(err instanceof Error ? err.message : 'Unable to play step audio')
    } finally {
      setIsAudioLoading(false)
    }
  }

  function handleTogglePlayPause() {
    if (isAudioPlaying) {
      if (audioElRef.current && activeAudioUrl) {
        audioElRef.current.pause()
      } else if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel()
      }
      setIsAudioPlaying(false)
      return
    }
    if (audioElRef.current && activeAudioUrl) {
      audioElRef.current.playbackRate = playbackSpeed
      void audioElRef.current.play().catch(() => {})
      setIsAudioPlaying(true)
      return
    }
    if (spokenTarget === 'overview') {
      void handleListenIngredients()
    } else {
      void handleListenStep(spokenStepIdx)
    }
  }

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

  useEffect(() => {
    if (!voiceListening || typeof window === 'undefined') return
    const SpeechRec =
      (window as unknown as { SpeechRecognition?: new () => unknown }).SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => unknown }).webkitSpeechRecognition
    if (!SpeechRec) {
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
        const nextIdx = Math.min(recipe.steps.length - 1, spokenStepIdx + 1)
        void handleListenStep(nextIdx)
      } else if (/\b(prev|previous|back|pichla|piche)\b/.test(spoken)) {
        const prevIdx = Math.max(0, spokenStepIdx - 1)
        void handleListenStep(prevIdx)
      } else if (/\b(repeat|again|dobara)\b/.test(spoken)) {
        void handleListenStep(spokenStepIdx)
      } else if (/\b(pause|stop|ruko)\b/.test(spoken)) {
        stopAllAudio()
      } else if (/\b(play|start|read|speak|sunao|bol)\b/.test(spoken)) {
        void handleListenStep(spokenStepIdx)
      } else if (/\b(timer)\b/.test(spoken)) {
        const s = recipe.steps[activeStepIdx]
        if (s) toggleTimer(s)
      } else if (/\b(pan|check|kadhai)\b/.test(spoken)) {
        const s = recipe.steps[activeStepIdx]
        if (s) onOpenPanCheck(s)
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
  }, [voiceListening, spokenStepIdx, activeStepIdx, recipe.steps])

  function getStepDisplayText(step: RecipeStep): string {
    if (displayMode === 'english') {
      return step.english_text || step.instruction
    }
    if (displayMode === 'original') {
      return step.original_text || step.transcript_snippet
    }
    return step.hinglish_instruction || step.hinglish_text || step.instruction
  }

  const activeStep = recipe.steps[activeStepIdx] || recipe.steps[0]
  const spokenStepObj = recipe.steps[spokenStepIdx]

  return (
    <section id="grounded-recipe-section" className="space-y-6 pb-20">
      {/* Hidden shared MP3 element for Amazon Polly playback */}
      {activeAudioUrl && (
        <audio
          ref={audioElRef}
          src={activeAudioUrl}
          onEnded={() => setIsAudioPlaying(false)}
          className="hidden"
        />
      )}

      {/* Clean Studio Recipe Header + Language Badge + Display Mode + Controls */}
      <div className="rounded-2xl border border-[#E8DDD0] bg-white p-5 shadow-[0_4px_20px_rgb(35,25,21,0.03)]">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h2 className="text-xl font-extrabold tracking-tight text-[#231915] sm:text-2xl">
                {recipe.title}
              </h2>
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-[#EDF7F2] px-2.5 py-0.5 text-[11px] font-bold text-[#1F6E52]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#1F6E52]" />
                Detected: {recipe.detected_language || 'Hinglish'} → Converted to Hinglish
              </span>
            </div>
            <p className="mt-1 text-xs text-[#6D594D]">
              {recipe.subtitle || `Grounded from ${recipe.moments_count} analyzed video moments`}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 print:hidden">
            {/* Hinglish (Default) | English | Original Native Script */}
            <div
              role="group"
              aria-label="Recipe language mode"
              className="inline-flex rounded-xl bg-[#FAF6F0] p-1 ring-1 ring-[#E8DDD0]"
            >
              {(
                [
                  ['hinglish', 'Hinglish'],
                  ['english', 'English'],
                  ['original', 'Original'],
                ] as const
              ).map(([modeKey, label]) => (
                <button
                  key={modeKey}
                  type="button"
                  onClick={() => setDisplayMode(modeKey)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-bold transition ${
                    displayMode === modeKey
                      ? 'bg-white text-[#A83B1E] shadow-2xs ring-1 ring-[#E8DDD0]'
                      : 'text-[#6D594D] hover:text-[#231915]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>

            <div className="inline-flex rounded-xl bg-[#FAF6F0] p-1 ring-1 ring-[#E8DDD0]">
              {([1, 2, 4] as const).map((factor) => (
                <button
                  key={factor}
                  type="button"
                  onClick={() => setScaleFactor(factor)}
                  className={`rounded-lg px-2.5 py-1 font-mono text-xs font-bold transition ${
                    scaleFactor === factor
                      ? 'bg-white text-[#231915] shadow-2xs ring-1 ring-[#E8DDD0]'
                      : 'text-[#6D594D] hover:text-[#231915]'
                  }`}
                >
                  {factor}x
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setShowQrCard((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-xs font-semibold text-[#231915] hover:border-[#A83B1E]/40"
            >
              <QrCode className="h-3.5 w-3.5 text-[#6D594D]" />
              Print / QR Card
            </button>

            <button
              type="button"
              onClick={() => {
                setCookAlongMode((v) => !v)
                setActiveStepIdx(0)
                setAudioBarVisible(true)
              }}
              className={`inline-flex items-center gap-1.5 rounded-xl px-4 py-1.5 text-xs font-bold transition ${
                cookAlongMode
                  ? 'bg-[#231915] text-white'
                  : 'bg-[#A83B1E] text-white shadow-xs hover:bg-[#8E3016]'
              }`}
            >
              <Flame className="h-3.5 w-3.5" />
              {cookAlongMode ? 'Exit Cook-Along' : 'Live Cook-Along Mode'}
            </button>
          </div>
        </div>

        {/* Integrated Full Recipe Read Aloud Strip */}
        <PollyPlayer session={session} recipeId={recipe.recipe_id} isDemo={recipe.is_demo} />

        {/* Printable Recipe Card with QR Code */}
        {showQrCard && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4 rounded-xl border border-[#E8DDD0] bg-[#FAF6F0] p-4">
            <div className="flex items-center gap-4">
              {qrDataUrl && (
                <img
                  src={qrDataUrl}
                  alt="QR code linking back to video clips"
                  className="h-24 w-24 rounded-lg border border-[#E2D5C5] bg-white p-1"
                />
              )}
              <div className="text-xs text-[#6D594D]">
                <p className="font-extrabold text-[#231915]">
                  Printable Kitchen Card · {recipe.title} ({scaleFactor}x)
                </p>
                <p className="mt-0.5">
                  Scan this QR code from your phone anytime to jump back to step clips and visual
                  cues.
                </p>
                <p className="mt-1 font-mono text-[10px] text-[#A83B1E]">{recipeShareUrl}</p>
              </div>
            </div>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white hover:bg-[#8E3016] print:hidden"
            >
              <Printer className="h-3.5 w-3.5" />
              Print / Save PDF
            </button>
          </div>
        )}
      </div>

      {/* Live Hands-Free Cook-Along Focus Card */}
      {cookAlongMode && activeStep && (
        <section className="rounded-2xl border border-[#3B2B23] bg-[#231915] p-6 text-[#FAF6F0] shadow-lg print:hidden">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="font-mono text-xs font-bold uppercase tracking-wider text-amber-300">
                Live Cook-Along · Step {activeStepIdx + 1} of {recipe.steps.length}
              </p>
              <h4 className="mt-1 text-xl font-extrabold">{activeStep.title}</h4>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              {speechSupported && (
                <button
                  type="button"
                  onClick={() => setVoiceListening((v) => !v)}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-bold transition ${
                    voiceListening
                      ? 'bg-[#1F6E52] text-white'
                      : 'bg-white/10 text-amber-100 hover:bg-white/20'
                  }`}
                >
                  {voiceListening ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                  {voiceListening ? 'Listening ("Next / Repeat / Pause")' : 'Hands-Free Mic'}
                </button>
              )}
              <button
                type="button"
                onClick={() => void handleListenStep(activeStepIdx)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-white/10 px-3 py-1.5 text-xs font-semibold text-white hover:bg-white/20"
              >
                <Volume2 className="h-3.5 w-3.5" />
                Listen Step
              </button>
            </div>
          </div>

          {lastVoiceCmd && (
            <p className="mt-1 font-mono text-[11px] text-emerald-300">Heard: “{lastVoiceCmd}”</p>
          )}

          <p className="mt-4 text-base leading-relaxed text-amber-50">
            {getStepDisplayText(activeStep)}
          </p>
          <p className="mt-2 text-xs italic text-amber-200/90">
            Look for this: {activeStep.visual_cue_description}
          </p>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-white/15 pt-4">
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={activeStepIdx === 0}
                onClick={() => setActiveStepIdx((i) => Math.max(0, i - 1))}
                className="inline-flex items-center gap-1 rounded-xl bg-white/10 px-4 py-2 text-xs font-bold disabled:opacity-40"
              >
                <ChevronLeft className="h-4 w-4" /> Previous / Pichla
              </button>
              <button
                type="button"
                disabled={activeStepIdx >= recipe.steps.length - 1}
                onClick={() => setActiveStepIdx((i) => Math.min(recipe.steps.length - 1, i + 1))}
                className="inline-flex items-center gap-1 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white disabled:opacity-40"
              >
                Next / Agla <ChevronRight className="h-4 w-4" />
              </button>
            </div>
            <button
              type="button"
              onClick={() => onOpenPanCheck(activeStep)}
              className="inline-flex items-center gap-1.5 rounded-xl bg-amber-300 px-4 py-2 text-xs font-extrabold text-[#231915] hover:bg-amber-200"
            >
              <Camera className="h-3.5 w-3.5" />
              Check My Pan
            </button>
          </div>
        </section>
      )}

      {/* 2-Column Editorial Recipe Split: Left Sticky Checklist (4 cols), Right Clean Steps (8 cols) */}
      <div className="grid items-start gap-6 lg:grid-cols-12">
        <aside className="rounded-2xl border border-[#E8DDD0] bg-white p-5 shadow-[0_4px_20px_rgb(35,25,21,0.03)] lg:sticky lg:top-20 lg:col-span-4">
          <div className="flex items-center justify-between pb-3">
            <div>
              <h3 className="text-base font-extrabold text-[#231915]">Ingredients</h3>
              <span className="font-mono text-[11px] font-semibold text-[#6D594D]">
                {scaleFactor > 1 ? `${scaleFactor}x scaled` : '1x servings'}
              </span>
            </div>
            <button
              type="button"
              onClick={() => void handleListenIngredients()}
              title="Listen to calibrated ingredients summary (Amazon Polly)"
              className={`inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-bold transition print:hidden ${
                spokenTarget === 'overview' && isAudioPlaying
                  ? 'border-[#A83B1E] bg-[#FDF3EF] text-[#A83B1E]'
                  : 'border-[#E2D5C5] bg-[#FAF6F0] text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E]'
              }`}
            >
              {isAudioLoading && spokenTarget === 'overview' ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Volume2 className="h-3.5 w-3.5" />
              )}
              Listen
            </button>
          </div>

          <ul className="divide-y divide-[#F2EAE0]">
            {recipe.ingredients.map((ing, idx) => {
              const checked = Boolean(checkedIngredients[idx])
              const dotClass =
                ing.quantity.confidence === 'high'
                  ? 'bg-[#1F6E52]'
                  : ing.quantity.confidence === 'medium'
                  ? 'bg-amber-500'
                  : 'bg-rose-500'

              return (
                <li key={idx} className="py-3 first:pt-1 last:pb-1">
                  <label className="flex cursor-pointer items-start justify-between gap-3">
                    <div className="flex items-start gap-2.5">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() =>
                          setCheckedIngredients((prev) => ({ ...prev, [idx]: !prev[idx] }))
                        }
                        className="mt-1 h-3.5 w-3.5 rounded accent-[#A83B1E]"
                      />
                      <div>
                        <p
                          className={`text-sm font-semibold capitalize ${
                            checked ? 'text-[#6D594D] line-through' : 'text-[#231915]'
                          }`}
                        >
                          {ing.name}
                        </p>
                        {ing.quantity.approx_household_equivalent && (
                          <p className="text-[11px] text-[#6D594D]">
                            ≈ {scaleEquivalentText(ing.quantity.approx_household_equivalent, scaleFactor)}
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="text-right">
                      <span className="font-mono text-xs font-bold text-[#231915]">
                        {ing.quantity.min === ing.quantity.max
                          ? scaleNum(ing.quantity.min, scaleFactor)
                          : `${scaleNum(ing.quantity.min, scaleFactor)}–${scaleNum(
                              ing.quantity.max,
                              scaleFactor
                            )}`}{' '}
                        {ing.quantity.unit}
                      </span>
                      <div className="mt-0.5 flex items-center justify-end gap-1 font-mono text-[10px] text-[#6D594D]">
                        <span className={`h-1.5 w-1.5 rounded-full ${dotClass}`} />
                        {formatMs(ing.start_ms)}
                      </div>
                    </div>
                  </label>
                </li>
              )
            })}
          </ul>
        </aside>

        <div className="space-y-4 lg:col-span-8">
          {recipe.steps.map((step, idx) => {
            const bestKey =
              step.keyframe_keys[step.best_frame_index ?? 0] || step.keyframe_keys[0]
            const frameUrl = resolveMediaUrl(bestKey, signedUrls)
            const clipUrl = resolveMediaUrl(step.clip_key, signedUrls)
            const showClip = activeClipStepId === step.step_id
            const defaultSec = parseStepDurationSeconds(step)
            const timerState = timers[step.step_id]
            const isVoiceHighlight =
              spokenTarget === 'step' && spokenStepIdx === idx && (isAudioPlaying || audioBarVisible)
            const isCookFocus = (cookAlongMode && idx === activeStepIdx) || isVoiceHighlight

            const stepBody = getStepDisplayText(step)
            const cueDisplay =
              displayMode === 'original'
                ? step.original_text || step.transcript_snippet
                : displayMode === 'english'
                ? step.english_translation || step.transcript_snippet
                : step.hinglish_cue || step.transcript_snippet

            return (
              <article
                id={`recipe-step-${step.step_id}`}
                key={step.step_id}
                className={`rounded-2xl border bg-white p-5 transition ${
                  isCookFocus
                    ? 'border-[#A83B1E] ring-2 ring-[#A83B1E]/25 shadow-[0_8px_28px_rgb(168,59,30,0.10)]'
                    : 'border-[#E8DDD0] shadow-[0_4px_16px_rgb(35,25,21,0.02)]'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#FDF3EF] font-mono text-xs font-extrabold text-[#A83B1E]">
                      {String(step.step_number).padStart(2, '0')}
                    </span>
                    <h4 className="text-base font-extrabold text-[#231915]">{step.title}</h4>
                    {isVoiceHighlight && isAudioPlaying && (
                      <span className="rounded-full bg-[#A83B1E] px-2 py-0.5 text-[10px] font-bold text-white">
                        Speaking Now
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-2">
                    {step.heat_flame_level && (
                      <span className="rounded-full border border-[#E8DDD0] bg-[#FAF6F0] px-2.5 py-0.5 text-[11px] font-semibold text-[#6D594D]">
                        {step.heat_flame_level}
                      </span>
                    )}
                    <button
                      type="button"
                      onClick={() => void handleListenStep(idx)}
                      title={`Listen to Step ${step.step_number} (Amazon Polly)`}
                      className={`inline-flex items-center gap-1 rounded-xl border px-2.5 py-1 text-xs font-bold transition print:hidden ${
                        isVoiceHighlight && isAudioPlaying
                          ? 'border-[#A83B1E] bg-[#FDF3EF] text-[#A83B1E]'
                          : 'border-[#E2D5C5] bg-[#FAF6F0] text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E]'
                      }`}
                    >
                      {isAudioLoading && spokenTarget === 'step' && spokenStepIdx === idx ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Volume2 className="h-3.5 w-3.5" />
                      )}
                      Listen
                    </button>
                  </div>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-[#231915]">{stepBody}</p>

                <div className="mt-3 rounded-xl bg-[#FAF6F0] px-3.5 py-2.5 text-xs text-[#6D594D] ring-1 ring-[#EFE6DA]">
                  <span className="font-semibold text-[#231915]">“{cueDisplay}”</span>
                  {displayMode === 'hinglish' &&
                    step.english_translation &&
                    step.english_translation !== cueDisplay && (
                      <span> — {step.english_translation}</span>
                    )}
                  {displayMode === 'english' && step.hinglish_instruction && (
                    <span> · Hinglish: {step.hinglish_instruction}</span>
                  )}
                </div>

                {(frameUrl || step.visual_cue_description) && (
                  <div className="mt-3.5 space-y-2">
                    <p
                      className={`text-[11px] font-bold uppercase tracking-wider ${
                        isVoiceHighlight ? 'text-[#A83B1E]' : 'text-[#6D594D]'
                      }`}
                    >
                      Look for this · {step.visual_cue_description}
                    </p>
                    {frameUrl && (
                      <img
                        src={frameUrl}
                        alt={`Visual reference: ${step.title}`}
                        className={`h-52 w-full rounded-xl object-cover transition ${
                          isVoiceHighlight
                            ? 'border-2 border-[#A83B1E] ring-4 ring-[#A83B1E]/15'
                            : 'border border-[#E8DDD0]'
                        }`}
                      />
                    )}
                  </div>
                )}

                {showClip && clipUrl && (
                  <video
                    controls
                    autoPlay
                    src={clipUrl}
                    className="mt-3 h-48 w-full rounded-xl bg-[#14100E] object-cover"
                  />
                )}

                {step.ask_dadi_cue && (
                  <div className="mt-3.5 rounded-xl border border-amber-200 bg-amber-50/70 px-3.5 py-2.5 text-xs text-amber-950">
                    <div className="flex items-center gap-1.5 font-bold">
                      <MessageCircleQuestion className="h-3.5 w-3.5 text-amber-700" />
                      {step.ask_dadi_cue}
                    </div>
                    {step.family_note && <p className="mt-1 text-[#6D594D]">{step.family_note}</p>}
                  </div>
                )}

                <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[#F2EAE0] pt-3 print:hidden">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="inline-flex items-center gap-1 rounded-xl bg-[#FDF3EF] px-2.5 py-1 text-xs font-bold text-[#A83B1E]">
                      <Clock className="h-3.5 w-3.5" />
                      <span className="font-mono">
                        {formatTimer(timerState ? timerState.remaining : defaultSec)}
                      </span>
                      <button
                        type="button"
                        onClick={() => toggleTimer(step)}
                        className="ml-1 rounded-md bg-[#A83B1E] p-1 text-white"
                      >
                        {timerState?.running ? (
                          <Pause className="h-2.5 w-2.5" />
                        ) : (
                          <Play className="h-2.5 w-2.5 fill-current" />
                        )}
                      </button>
                      {timerState && (
                        <button
                          type="button"
                          onClick={() => resetTimer(step)}
                          className="rounded p-0.5 text-[#6D594D] hover:text-[#231915]"
                        >
                          <RotateCcw className="h-3 w-3" />
                        </button>
                      )}
                    </div>

                    {clipUrl && (
                      <button
                        type="button"
                        onClick={() => setActiveClipStepId(showClip ? null : step.step_id)}
                        className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-xs font-semibold text-[#231915] hover:border-[#A83B1E]/40"
                      >
                        <Film className="h-3.5 w-3.5 text-[#6D594D]" />
                        {showClip ? 'Hide 6s Clip' : 'Watch 6s Clip'}
                      </button>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => onOpenPanCheck(step)}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-[#CBEAD9] bg-[#EDF7F2] px-3 py-1.5 text-xs font-bold text-[#1F6E52] hover:bg-[#E1F2EA]"
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Check My Pan
                  </button>
                </div>
              </article>
            )
          })}
        </div>
      </div>

      {/* Compact Bottom "Cook-Along Audio Bar" */}
      <div className="fixed inset-x-0 bottom-3 z-40 mx-auto max-w-4xl px-4 print:hidden">
        {audioBarVisible ? (
          <div className="rounded-2xl border border-[#E2D5C5] bg-white/95 px-4 py-3 shadow-[0_12px_40px_rgb(35,25,21,0.14)] backdrop-blur-md">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="min-w-0 flex-1">
                <div className="flex items-center gap-2">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#A83B1E] text-white">
                    <Volume2 className="h-3 w-3" />
                  </span>
                  <p className="truncate text-xs font-extrabold text-[#231915]">
                    {spokenTarget === 'overview'
                      ? `Ingredients Summary · ${recipe.title}`
                      : spokenStepObj
                      ? `Step ${spokenStepObj.step_number} of ${recipe.steps.length}: ${spokenStepObj.title}`
                      : 'Cook-Along Audio Bar'}
                  </p>
                </div>
                <p className="mt-0.5 truncate pl-8 text-[11px] text-[#6D594D]">
                  {audioError || activeVoiceLabel}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  type="button"
                  disabled={spokenStepIdx === 0 || isAudioLoading}
                  onClick={() => void handleListenStep(Math.max(0, spokenStepIdx - 1))}
                  title="Previous Step"
                  className="rounded-lg border border-[#E2D5C5] bg-[#FAF6F0] p-2 text-[#231915] hover:border-[#A83B1E]/40 disabled:opacity-40"
                >
                  <SkipBack className="h-3.5 w-3.5" />
                </button>

                <button
                  type="button"
                  disabled={isAudioLoading}
                  onClick={handleTogglePlayPause}
                  title={isAudioPlaying ? 'Pause' : 'Play'}
                  className="inline-flex items-center gap-1 rounded-xl bg-[#A83B1E] px-3 py-1.5 text-xs font-bold text-white hover:bg-[#8E3016] disabled:opacity-60"
                >
                  {isAudioLoading ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : isAudioPlaying ? (
                    <Pause className="h-3.5 w-3.5" />
                  ) : (
                    <Play className="h-3.5 w-3.5 fill-current" />
                  )}
                  {isAudioPlaying ? 'Pause' : 'Play'}
                </button>

                <button
                  type="button"
                  disabled={isAudioLoading}
                  onClick={() =>
                    spokenTarget === 'overview'
                      ? void handleListenIngredients()
                      : void handleListenStep(spokenStepIdx)
                  }
                  title="Repeat Current Step"
                  className="rounded-lg border border-[#E2D5C5] bg-[#FAF6F0] p-2 text-[#231915] hover:border-[#A83B1E]/40 disabled:opacity-40"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>

                <button
                  type="button"
                  disabled={spokenStepIdx >= recipe.steps.length - 1 || isAudioLoading}
                  onClick={() =>
                    void handleListenStep(Math.min(recipe.steps.length - 1, spokenStepIdx + 1))
                  }
                  title="Next Step"
                  className="rounded-lg border border-[#E2D5C5] bg-[#FAF6F0] p-2 text-[#231915] hover:border-[#A83B1E]/40 disabled:opacity-40"
                >
                  <SkipForward className="h-3.5 w-3.5" />
                </button>

                <div className="ml-1 inline-flex rounded-lg bg-[#FAF6F0] p-0.5 ring-1 ring-[#E8DDD0]">
                  {([0.85, 1, 1.25] as const).map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      onClick={() => setPlaybackSpeed(spd)}
                      className={`rounded-md px-2 py-1 font-mono text-[11px] font-bold transition ${
                        playbackSpeed === spd
                          ? 'bg-white text-[#A83B1E] shadow-2xs ring-1 ring-[#E8DDD0]'
                          : 'text-[#6D594D] hover:text-[#231915]'
                      }`}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>

                {speechSupported && (
                  <button
                    type="button"
                    onClick={() => setVoiceListening((v) => !v)}
                    title='Hands-free commands: "Next", "Repeat", "Back", "Pause"'
                    className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] font-bold transition ${
                      voiceListening
                        ? 'bg-[#1F6E52] text-white'
                        : 'border border-[#E2D5C5] bg-white text-[#231915] hover:border-[#A83B1E]/40'
                    }`}
                  >
                    {voiceListening ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
                    {voiceListening ? 'Listening' : 'Mic'}
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => {
                    stopAllAudio()
                    setAudioBarVisible(false)
                  }}
                  title="Close audio bar"
                  className="rounded-lg p-1.5 text-[#6D594D] hover:bg-[#FAF6F0] hover:text-[#231915]"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          </div>
        ) : (
          <div className="flex justify-end">
            <button
              type="button"
              onClick={() => {
                setAudioBarVisible(true)
                void handleListenStep(activeStepIdx)
              }}
              className="inline-flex items-center gap-2 rounded-full border border-[#E2D5C5] bg-[#231915] px-4 py-2 text-xs font-bold text-white shadow-lg transition hover:bg-[#A83B1E]"
            >
              <Volume2 className="h-3.5 w-3.5" />
              Cook-Along Audio Bar
            </button>
          </div>
        )}
      </div>
    </section>
  )
}
