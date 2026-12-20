import { useState } from 'react'
import { Camera, CheckCircle2, Flame, Loader2, X } from 'lucide-react'
import { runPanCheck, type AuthSession } from '../api'
import type { PanCheckResult, RecipeStep } from '../types'

interface Props {
  session: AuthSession
  recipeId: string
  step: RecipeStep
  onClose: () => void
}

// Tiny valid sample JPEG payload header + bytes for instant demo testing
const SAMPLE_DEMO_KADHAI_B64 = btoa('\xff\xd8\xff\xe0demo-kadhai-frame-bytes-for-pan-check')

export function PanCheckModal({ session, recipeId, step, onClose }: Props) {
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

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#231915]/55 p-4 backdrop-blur-xs">
      <div className="w-full max-w-lg rounded-2xl border border-[#E8DDD0] bg-white p-6 shadow-xl">
        <div className="flex items-start justify-between gap-3">
          <div>
            <span className="text-xs font-bold uppercase tracking-wide text-[#A83B1E]">
              Live Cook-Along Pan-Check · Step {step.step_number}
            </span>
            <h3 className="mt-1 text-lg font-extrabold text-[#231915]">{step.title}</h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1.5 text-[#6D594D] hover:bg-[#FAF6F0]"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="mt-3 rounded-xl border border-[#EFE6DA] bg-[#FAF6F0] p-3 text-xs text-[#6D594D]">
          <span className="font-bold text-[#231915]">Target cue: </span>
          {step.visual_cue_description}
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white hover:bg-[#8E3016]">
            <Camera className="h-4 w-4" />
            Upload Pan Photo
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => handleFileChange(e.target.files?.[0])}
            />
          </label>
          <button
            type="button"
            onClick={() => void submitImage(SAMPLE_DEMO_KADHAI_B64, 'jpeg')}
            className="inline-flex items-center gap-2 rounded-xl border border-[#E2D5C5] bg-white px-4 py-2 text-xs font-semibold text-[#231915] hover:bg-[#FAF6F0]"
          >
            <Flame className="h-4 w-4 text-amber-600" />
            Test Sample Pan Snap
          </button>
        </div>

        {previewUrl && (
          <img
            src={previewUrl}
            alt="Your kadhai"
            className="mt-4 h-40 w-full rounded-xl object-cover ring-1 ring-[#E5D4C0]"
          />
        )}

        {loading && (
          <div className="mt-4 flex items-center gap-2 text-sm text-[#6B5447]">
            <Loader2 className="h-4 w-4 animate-spin text-[#9E3B1F]" />
            Comparing your pan texture &amp; colour against Dadi&apos;s visual cue...
          </div>
        )}

        {error && (
          <div className="mt-4 rounded-xl bg-red-50 p-3 text-sm text-red-800 ring-1 ring-red-200">
            {error}
          </div>
        )}

        {result && (
          <div className="mt-4 rounded-xl border border-[#E2CBB2] bg-white p-4">
            <div className="flex items-center justify-between">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-bold uppercase ${
                  result.status === 'ready'
                    ? 'bg-emerald-100 text-emerald-900'
                    : result.status === 'keep_cooking'
                    ? 'bg-amber-100 text-amber-900'
                    : 'bg-stone-100 text-stone-800'
                }`}
              >
                <CheckCircle2 className="h-3.5 w-3.5" />
                {result.status.replace('_', ' ')}
              </span>
              <span className="text-xs text-[#6B5447]">Confidence: {result.confidence}</span>
            </div>
            <p className="mt-2 text-sm font-medium text-[#2D211B]">{result.visual_assessment}</p>
            <p className="mt-1 text-sm text-[#9E3B1F]">{result.guidance}</p>
            <ul className="mt-2 list-disc pl-5 text-xs text-[#6B5447]">
              {result.evidence.map((ev, i) => (
                <li key={i}>{ev}</li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  )
}
