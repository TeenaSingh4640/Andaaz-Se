import { useState } from 'react'
import { Loader2, Play } from 'lucide-react'
import { resolveMediaUrl, submitHitlConfirmation, type AuthSession } from '../api'
import type { MomentAnalysisCard } from '../types'

interface Props {
  session: AuthSession
  recipeId: string
  recipeTitle: string
  totalMoments: number
  pendingMoments: MomentAnalysisCard[]
  signedUrls?: Record<string, string>
  onConfirmed: () => void
}

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

const PROGRESS_STEPS = [
  'Prepare',
  'Transcribe',
  'Moments',
  'Vision',
  'Confidence gate',
  'Recipe',
  'Publish',
]

export function AskDadiHitlView({
  session,
  recipeId,
  recipeTitle,
  totalMoments,
  pendingMoments,
  signedUrls,
  onConfirmed,
}: Props) {
  const [activeIdx, setActiveIdx] = useState(0)
  const [selectedChoice, setSelectedChoice] = useState<string>('opt_2')
  const [sensoryChoice, setSensoryChoice] = useState<string>('Yes, looks & smells right')
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [playingClip, setPlayingClip] = useState(false)
  const [selectedFrameIdx, setSelectedFrameIdx] = useState(0)

  const current = pendingMoments[activeIdx] || pendingMoments[0]
  if (!current) return null

  const keyframes = current.moment.keyframe_keys || []
  const activeFrameUrl = resolveMediaUrl(
    keyframes[selectedFrameIdx] || keyframes[0],
    signedUrls
  )
  const clipUrl = resolveMediaUrl(current.moment.clip_key, signedUrls)

  const qMin = current.vision.quantity.min || 1
  const qMax = current.vision.quantity.max || 3
  const unit = current.vision.quantity.unit || 'tbsp'
  const mid = Math.round(((qMin + qMax) / 2) * 10) / 10

  const options = [
    { id: 'opt_1', label: `About ${qMin} ${unit}`, min: qMin * 0.85, max: qMin * 1.15 },
    { id: 'opt_2', label: `About ${mid} ${unit}`, min: qMin, max: qMax },
    { id: 'opt_3', label: `About ${qMax} ${unit}`, min: qMax * 0.9, max: qMax * 1.2 },
    { id: 'opt_unsure', label: "I'm not sure — keep estimate", min: qMin, max: qMax },
  ]

  async function handleConfirm(skipToTaste = false) {
    setSubmitting(true)
    setError(null)
    const chosen = options.find((o) => o.id === selectedChoice) || options[1]
    try {
      await submitHitlConfirmation(session, recipeId, current.moment.moment_id, {
        moment_id: current.moment.moment_id,
        confirmed_min: Math.round(chosen.min * 10) / 10,
        confirmed_max: Math.round(chosen.max * 10) / 10,
        unit,
        ask_dadi_note: skipToTaste
          ? 'Marked as to taste'
          : current.moment.is_camera_blind
          ? sensoryChoice
          : `Confirmed ${chosen.label}`,
        confirmed_by: session.userId || 'Family',
      })
      setPlayingClip(false)
      setSelectedFrameIdx(0)
      if (activeIdx + 1 < pendingMoments.length) {
        setActiveIdx(activeIdx + 1)
      }
      onConfirmed()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to save confirmation')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F5E6CD] px-3 py-1 text-[11px] font-bold uppercase tracking-wider text-[#9A5B13]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#DF861D]" />
            Paused · {recipeTitle}
          </span>
          <h2 className="font-display mt-3 text-3xl font-bold leading-tight text-[#251811] sm:text-4xl">
            Dadi mumbled. Help us get this one right.
          </h2>
          <p className="mt-1.5 text-sm text-[#6F5A4B]">
            We stopped at moment {activeIdx + 1} of {totalMoments || pendingMoments.length} because
            we want to be sure. Nothing gets guessed, so the recipe waits for you.
          </p>
        </div>

        <div className="rounded-2xl border border-[#E8DBC8] bg-white px-5 py-3.5 shadow-xs">
          <p className="text-[10px] font-bold uppercase tracking-wider text-[#8B7361]">
            Questions left
          </p>
          <p className="font-display mt-0.5 text-3xl font-bold text-[#251811]">
            {pendingMoments.length - activeIdx}
          </p>
          <p className="text-[11px] text-[#8B7361]">About 30 seconds</p>
        </div>
      </div>

      {/* Horizontal 7-step bar */}
      <div className="rounded-2xl border border-[#E8DBC8] bg-white px-4 py-3">
        <div className="grid grid-cols-7 gap-2">
          {PROGRESS_STEPS.map((label, idx) => {
            const isDone = idx < 4
            const isActive = idx === 4
            return (
              <div key={label} className="space-y-1.5">
                <div
                  className={`h-1.5 rounded-full ${
                    isDone
                      ? 'bg-[#244232]'
                      : isActive
                      ? 'bg-[#DF861D]'
                      : 'bg-[#EDE3D4]'
                  }`}
                />
                <p
                  className={`truncate text-[11px] ${
                    isActive
                      ? 'font-bold text-[#251811]'
                      : isDone
                      ? 'font-medium text-[#5C483A]'
                      : 'text-[#9C8878]'
                  }`}
                >
                  {label}
                </p>
              </div>
            )
          })}
        </div>
      </div>

      {/* Split Panel */}
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Video / Keyframes + Transcript */}
        <div className="rounded-3xl border border-[#E8DBC8] bg-white p-5 shadow-xs lg:col-span-6">
          <div className="flex items-center justify-between">
            <h3 className="font-display text-lg font-bold text-[#251811]">
              What we saw at {formatMs(current.moment.start_ms)}
            </h3>
            <span className="text-xs text-[#8B7361]">
              {keyframes.length} keyframes · 6s clip
            </span>
          </div>

          <div className="relative mt-3 overflow-hidden rounded-2xl bg-[#244232]">
            {playingClip && clipUrl ? (
              <video
                src={clipUrl}
                controls
                autoPlay
                className="h-56 w-full object-cover"
              />
            ) : activeFrameUrl ? (
              <img
                src={activeFrameUrl}
                alt="Moment keyframe"
                className="h-56 w-full object-cover"
              />
            ) : (
              <div className="flex h-56 items-center justify-center text-xs text-white/70">
                Frame preview
              </div>
            )}
            <span className="absolute left-3 top-3 rounded-full bg-black/60 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-white">
              {formatMs(current.moment.start_ms)} – {formatMs(current.moment.end_ms)}
            </span>
            {clipUrl && !playingClip && (
              <button
                type="button"
                onClick={() => setPlayingClip(true)}
                className="absolute inset-0 m-auto flex h-12 w-12 items-center justify-center rounded-full bg-white text-[#251811] shadow-lg transition hover:scale-105"
              >
                <Play className="ml-0.5 h-5 w-5 fill-current" />
              </button>
            )}
          </div>

          {/* Keyframe Filmstrip */}
          {keyframes.length > 0 && (
            <div className="mt-3 flex gap-1.5 overflow-x-auto pb-1">
              {keyframes.slice(0, 10).map((k, idx) => {
                const url = resolveMediaUrl(k, signedUrls)
                return (
                  <button
                    key={k}
                    type="button"
                    onClick={() => {
                      setPlayingClip(false)
                      setSelectedFrameIdx(idx)
                    }}
                    className={`h-10 w-12 shrink-0 overflow-hidden rounded-lg border-2 transition ${
                      selectedFrameIdx === idx
                        ? 'border-[#DF861D]'
                        : 'border-transparent opacity-75 hover:opacity-100'
                    }`}
                  >
                    {url ? (
                      <img src={url} alt={`Frame ${idx + 1}`} className="h-full w-full object-cover" />
                    ) : (
                      <div className="h-full w-full bg-[#3A5A46]" />
                    )}
                  </button>
                )
              })}
            </div>
          )}

          {/* Transcript Quote */}
          <div className="mt-4 rounded-2xl border border-[#EFE3D2] bg-[#FAF5ED] p-4">
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#8B7361]">
              What Dadi said
            </p>
            <p className="mt-1 text-sm font-semibold text-[#251811]">
              “{current.moment.spoken_text}”
            </p>
          </div>
        </div>

        {/* Right: Dark Espresso Question Card */}
        <div className="flex flex-col justify-between rounded-3xl bg-[#251811] p-6 text-white shadow-sm lg:col-span-6">
          <div>
            <p className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-[#DF861D]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#DF861D]" />
              Question {activeIdx + 1} of {pendingMoments.length}
            </p>
            <h3 className="font-display mt-2 text-2xl font-bold leading-snug text-white">
              {current.gate.question_for_human ||
                `How much ${current.vision.ingredient} went in here?`}
            </h3>

            <div className="mt-3 flex flex-wrap gap-1.5 text-[11px]">
              {current.gate.reasons.map((r) => (
                <span
                  key={r}
                  className="rounded-full bg-[#3A281E] px-2.5 py-0.5 font-medium text-[#E8DBC8]"
                >
                  {r.replace(/_/g, ' ')}
                </span>
              ))}
            </div>

            <div className="mt-5 space-y-2.5">
              {options.map((opt) => {
                const active = selectedChoice === opt.id
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setSelectedChoice(opt.id)}
                    className={`flex w-full items-center gap-3 rounded-xl px-4 py-3 text-left text-sm font-semibold transition ${
                      active
                        ? 'bg-[#F5E6CD] text-[#251811]'
                        : 'bg-white text-[#251811] hover:bg-[#FAF5ED]'
                    }`}
                  >
                    <span
                      className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-full border ${
                        active ? 'border-[#DF861D] bg-[#DF861D]' : 'border-[#C6B099]'
                      }`}
                    >
                      {active && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                    </span>
                    {opt.label}
                  </button>
                )
              })}
            </div>

            {current.moment.is_camera_blind && (
              <div className="mt-5 border-t border-[#3E2B20] pt-4">
                <p className="text-[10px] font-bold uppercase tracking-wider text-[#C7B29F]">
                  Sensory check · camera can&apos;t smell or taste
                </p>
                <div className="mt-2.5 flex flex-wrap gap-2">
                  {['Yes, looks & smells right', 'Not yet — needs more time'].map((s) => (
                    <button
                      key={s}
                      type="button"
                      onClick={() => setSensoryChoice(s)}
                      className={`rounded-full px-3.5 py-1.5 text-xs font-semibold transition ${
                        sensoryChoice === s
                          ? 'bg-[#F5E6CD] text-[#251811]'
                          : 'border border-[#4F392C] text-[#E8DBC8] hover:border-[#DF861D]'
                      }`}
                    >
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {error && (
              <p className="mt-3 rounded-xl bg-rose-900/60 px-3 py-2 text-xs text-rose-100">
                {error}
              </p>
            )}
          </div>

          <div className="mt-6">
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleConfirm(false)}
                className="inline-flex items-center gap-2 rounded-full bg-[#DF861D] px-6 py-2.5 text-sm font-bold text-white transition hover:bg-[#C97514] disabled:opacity-60"
              >
                {submitting && <Loader2 className="h-4 w-4 animate-spin" />}
                Confirm and resume
              </button>
              <button
                type="button"
                disabled={submitting}
                onClick={() => void handleConfirm(true)}
                className="text-xs font-semibold text-[#C7B29F] underline underline-offset-4 hover:text-white"
              >
                Skip, mark as &ldquo;to taste&rdquo;
              </button>
            </div>
            <p className="mt-3 text-[11px] text-[#9C8878]">
              Your answer is saved on this step as &ldquo;Confirmed by cook&rdquo;.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
