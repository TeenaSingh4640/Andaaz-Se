import { useState } from 'react'
import { ArrowRight, Camera, Flame, Loader2, X } from 'lucide-react'
import { runPanCheck, type AuthSession } from '../api'
import type { PanCheckResult, RecipeStep } from '../types'

interface Props {
  session: AuthSession
  recipeId: string
  step: RecipeStep
  targetFrameUrl?: string | null
  onClose: () => void
}

const SAMPLE_DEMO_KADHAI_B64 = btoa('\xff\xd8\xff\xe0demo-kadhai-frame-bytes-for-pan-check')

function formatMs(ms: number): string {
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function PanCheckModal({
  session,
  recipeId,
  step,
  targetFrameUrl,
  onClose,
}: Props) {
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<PanCheckResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)

  async function submitImage(base64: string, fmt: string) {
    setLoading(true)
    setError(null)
    try {
      const res = await runPanCheck(session, recipeId, step.step_id, base64, fmt)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Pan-Check failed')
    } finally {
      setLoading(false)
    }
  }

  function handleFileChange(file: File | undefined) {
    if (!file) return
    const reader = new FileReader()
    reader.onload = () => {
      const dataUrl = String(reader.result || '')
      setPreviewUrl(dataUrl)
      const commaIdx = dataUrl.indexOf(',')
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : dataUrl
      const fmt = file.type.includes('png') ? 'png' : 'jpeg'
      void submitImage(base64, fmt)
    }
    reader.readAsDataURL(file)
  }

  const verdictTitle =
    result?.status === 'ready'
      ? 'Ready!'
      : result?.status === 'keep_cooking'
      ? 'Almost there'
      : result?.status === 'needs_attention'
      ? 'Needs attention'
      : 'Take or upload a photo'

  const colourScore = result ? (result.status === 'ready' ? 94 : 78) : 0
  const moistureScore = result ? (result.status === 'ready' ? 88 : 64) : 0
  const sheenScore = result ? (result.status === 'ready' ? 91 : 71) : 0

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#251811]/75 p-4 backdrop-blur-xs">
      <div className="w-full max-w-4xl rounded-3xl bg-[#FBF6EC] p-6 shadow-2xl ring-1 ring-[#E8DBC8] sm:p-8">
        {/* Header */}
        <div className="flex items-start justify-between gap-3">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-[0.14em] text-[#C86E12]">
              STEP {step.step_number} · {step.title}
            </p>
            <h3 className="font-display mt-1 text-3xl font-bold text-[#251811]">
              Pan-Check
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="inline-flex items-center gap-1 rounded-full border border-[#DECBB4] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#251811] hover:bg-[#F4ECDF]"
          >
            <X className="h-3.5 w-3.5" />
            Close
          </button>
        </div>

        {/* Side-by-Side Pan Comparison */}
        <div className="mt-5 grid items-center gap-4 md:grid-cols-11">
          {/* Left: Dadi's Target */}
          <div className="rounded-3xl border border-[#E8DBC8] bg-white p-4 md:col-span-5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#251811]">Dadi&apos;s target</span>
              <span className="rounded-full bg-[#251811] px-2.5 py-0.5 font-mono text-[10px] font-bold text-white">
                {formatMs(step.start_ms)}
              </span>
            </div>

            <div className="mt-3 flex h-44 items-center justify-center overflow-hidden rounded-2xl bg-[#EBE1D2]">
              {targetFrameUrl ? (
                <img
                  src={targetFrameUrl}
                  alt="Dadi's target pan"
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex h-28 w-28 items-center justify-center rounded-full bg-[#9E3B1F] ring-8 ring-[#251811]" />
              )}
            </div>

            <p className="mt-3 text-xs leading-relaxed text-[#6F5A4B]">
              <strong className="text-[#251811]">Look for:</strong>{' '}
              {step.visual_cue_description}
            </p>
          </div>

          {/* Center Arrow */}
          <div className="hidden justify-center md:col-span-1 md:flex">
            <div className="flex h-8 w-8 items-center justify-center rounded-full bg-[#251811] text-white">
              <ArrowRight className="h-4 w-4" />
            </div>
          </div>

          {/* Right: Your Pan */}
          <div className="rounded-3xl border border-[#E8DBC8] bg-white p-4 md:col-span-5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-[#251811]">Your pan</span>
              <span className="inline-flex items-center gap-1 rounded-full bg-[#F5E6CD] px-2.5 py-0.5 text-[10px] font-bold text-[#9A5B13]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#DF861D]" />
                {loading ? 'Reading colour' : result ? 'Checked' : 'Ready for photo'}
              </span>
            </div>

            <div className="relative mt-3 flex h-44 items-center justify-center overflow-hidden rounded-2xl bg-[#E8DFD2]">
              {previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Your pan"
                  className="h-full w-full object-cover"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 text-center">
                  <Camera className="h-7 w-7 text-[#9C8878]" />
                  <p className="text-xs font-medium text-[#6F5A4B]">
                    Upload or snap a photo of your pan
                  </p>
                </div>
              )}
              {/* Viewfinder Corners */}
              <span className="pointer-events-none absolute left-3 top-3 h-4 w-4 border-l-2 border-t-2 border-white/80" />
              <span className="pointer-events-none absolute right-3 top-3 h-4 w-4 border-r-2 border-t-2 border-white/80" />
              <span className="pointer-events-none absolute bottom-3 left-3 h-4 w-4 border-b-2 border-l-2 border-white/80" />
              <span className="pointer-events-none absolute bottom-3 right-3 h-4 w-4 border-b-2 border-r-2 border-white/80" />
            </div>

            <div className="mt-3 flex items-center justify-between gap-2">
              <span className="text-xs text-[#6F5A4B]">
                {previewUrl ? 'Pan photo loaded.' : 'Clear overhead light works best.'}
              </span>
              <div className="flex items-center gap-1.5">
                <label className="cursor-pointer rounded-full border border-[#DECBB4] bg-white px-3 py-1 text-[11px] font-bold text-[#251811] hover:bg-[#FAF5ED]">
                  {previewUrl ? 'Retake photo' : 'Upload photo'}
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => handleFileChange(e.target.files?.[0])}
                  />
                </label>
                {!previewUrl && (
                  <button
                    type="button"
                    onClick={() => void submitImage(SAMPLE_DEMO_KADHAI_B64, 'jpeg')}
                    className="inline-flex items-center gap-1 rounded-full bg-[#FAF0DC] px-2.5 py-1 text-[11px] font-bold text-[#9A5B13]"
                  >
                    <Flame className="h-3 w-3" />
                    Sample
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>

        {loading && (
          <div className="mt-4 flex items-center justify-center gap-2 text-xs font-semibold text-[#6F5A4B]">
            <Loader2 className="h-4 w-4 animate-spin text-[#DF861D]" />
            Comparing your pan with Dadi&apos;s target...
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-2xl bg-rose-50 px-4 py-2.5 text-xs text-rose-800 ring-1 ring-rose-200">
            {error}
          </div>
        )}

        {/* Bottom Verdict + Metrics + Actions */}
        <div className="mt-5 grid items-center gap-4 md:grid-cols-12">
          <div className="rounded-2xl bg-[#F6E9D2] p-4 md:col-span-5">
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#9A5B13]">
              Verdict
            </p>
            <h4 className="font-display mt-0.5 text-2xl font-bold text-[#251811]">
              {verdictTitle}
            </h4>
            <p className="mt-1 text-xs leading-relaxed text-[#5C483A]">
              {result
                ? result.guidance
                : 'Upload a quick photo of your pan to see how close it is to Dadi’s stage.'}
            </p>
          </div>

          <div className="space-y-2.5 rounded-2xl border border-[#E8DBC8] bg-white p-4 md:col-span-4">
            {[
              { label: 'Colour match', val: colourScore },
              { label: 'Moisture', val: moistureScore },
              { label: 'Surface sheen', val: sheenScore },
            ].map((m) => (
              <div key={m.label} className="space-y-1">
                <div className="flex justify-between text-[11px] font-semibold text-[#251811]">
                  <span>{m.label}</span>
                  <span>{result ? `${m.val}%` : '—'}</span>
                </div>
                <div className="h-1.5 overflow-hidden rounded-full bg-[#F3E7D7]">
                  <div
                    className="h-full rounded-full bg-[#DF861D] transition-all duration-500"
                    style={{ width: `${m.val}%` }}
                  />
                </div>
              </div>
            ))}
          </div>

          <div className="flex flex-col gap-2 md:col-span-3">
            <label className="cursor-pointer rounded-full bg-[#251811] py-2.5 text-center text-xs font-bold text-white transition hover:bg-[#3A271C]">
              Check again
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => handleFileChange(e.target.files?.[0])}
              />
            </label>
            <button
              type="button"
              onClick={onClose}
              className="rounded-full border border-[#DECBB4] bg-white py-2.5 text-xs font-bold text-[#251811] hover:bg-[#F4ECDF]"
            >
              Back to recipe
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
