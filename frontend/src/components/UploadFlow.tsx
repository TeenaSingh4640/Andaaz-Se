import { useEffect, useRef, useState } from 'react'
import { Film, RotateCcw, Scale, SlidersHorizontal, Trash2, UploadCloud } from 'lucide-react'
import {
  createUploadPresign,
  deleteRecipeData,
  fetchRecipeStatus,
  startRecipePipeline,
  uploadVideoToUrl,
  type AuthSession,
  type RecipeStatusResponse,
} from '../api'
import type { PipelineStage, PublishedRecipe, RecipeStep } from '../types'
import { AnalysisDashboard } from './AnalysisDashboard'
import { LiveStageTracker } from './LiveStageTracker'
import { PublishedRecipeView } from './PublishedRecipeView'

interface Props {
  session: AuthSession
  onOpenPanCheck: (recipeId: string, step: RecipeStep) => void
}

const TERMINAL_STATUSES = new Set(['AWAITING_HUMAN_REVIEW', 'PUBLISHED', 'FAILED'])

export function UploadFlow({ session, onOpenPanCheck }: Props) {
  const [title, setTitle] = useState('')
  const [refName, setRefName] = useState('Medium Steel Katori')
  const [refVolume, setRefVolume] = useState(150)
  const [useScaleWeights, setUseScaleWeights] = useState(false)
  const [mainItemName, setMainItemName] = useState('Primary Ingredient')
  const [carrotGrams, setCarrotGrams] = useState(500)
  const [milkMl, setMilkMl] = useState(500)
  const [sugarGrams, setSugarGrams] = useState(100)
  const [showCalibration, setShowCalibration] = useState(false)
  const [consentGiven, setConsentGiven] = useState(true)
  const [dragActive, setDragActive] = useState(false)

  const [activeRecipeId, setActiveRecipeId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [liveStages, setLiveStages] = useState<PipelineStage[]>([])
  const [recipeState, setRecipeState] = useState<RecipeStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    if (!activeRecipeId) return
    const currentStatus = recipeState?.status
    if (currentStatus && TERMINAL_STATUSES.has(currentStatus)) return

    let cancelled = false
    const timer = window.setInterval(async () => {
      try {
        const next = await fetchRecipeStatus(session, activeRecipeId)
        if (!cancelled) {
          setRecipeState(next)
          if (next.stages?.length) {
            setLiveStages(next.stages)
          }
          if (next.status && TERMINAL_STATUSES.has(next.status)) {
            window.clearInterval(timer)
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Status polling error')
        }
      }
    }, 450)

    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [activeRecipeId, recipeState?.status, session])

  async function processFile(selectedFile: File) {
    if (!consentGiven) {
      setError('Please confirm family recording consent before uploading.')
      return
    }
    const inferredTitle =
      title.trim() ||
      selectedFile.name
        .replace(/\.[^.]+$/, '')
        .replace(/[_-]+/g, ' ')
        .trim() ||
      'Home Cooking Recipe'
    setTitle(inferredTitle)
    setUploading(true)
    setError(null)
    setRecipeState(null)
    setLiveStages([
      {
        id: 'UPLOAD',
        label: 'S3 Upload',
        service: 'Amazon S3',
        status: 'running',
        detail: `Uploading ${selectedFile.name}...`,
      },
    ])

    try {
      const presign = await createUploadPresign(session, {
        title: inferredTitle,
        filename: selectedFile.name,
        content_type: selectedFile.type || 'video/mp4',
        consent_given: consentGiven,
        reference_object: showCalibration
          ? {
              name: refName,
              volume_ml: refVolume,
              notes: 'Tagged in Frame 1',
            }
          : undefined,
        anchor_weights: useScaleWeights
          ? [
              { ingredient: mainItemName, total_amount: carrotGrams, unit: 'g' },
              { ingredient: 'liquid base', total_amount: milkMl, unit: 'ml' },
              { ingredient: 'seasoning/sugar', total_amount: sugarGrams, unit: 'g' },
            ]
          : [],
      })

      await uploadVideoToUrl(session, presign.upload_url, selectedFile)
      setActiveRecipeId(presign.recipe_id)

      const started = await startRecipePipeline(session, presign.recipe_id, true)
      if (started.stages?.length) {
        setLiveStages(started.stages)
      }
      const initial = await fetchRecipeStatus(session, presign.recipe_id)
      setRecipeState(initial)
      if (initial.stages?.length) {
        setLiveStages(initial.stages)
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Upload failed')
    } finally {
      setUploading(false)
    }
  }

  async function handleDelete() {
    if (!activeRecipeId) return
    try {
      await deleteRecipeData(session, activeRecipeId)
      resetUpload()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Delete failed')
    }
  }

  function resetUpload() {
    setActiveRecipeId(null)
    setRecipeState(null)
    setLiveStages([])
    setError(null)
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const isProcessingOrDone = Boolean(activeRecipeId || uploading)
  const publishedRecipe =
    recipeState?.status === 'PUBLISHED' ? (recipeState.recipe as PublishedRecipe) : null

  return (
    <div className="space-y-6">
      {/* Clean Upload-First Home Screen */}
      {!isProcessingOrDone && (
        <section className="mx-auto max-w-3xl rounded-3xl border border-[#E5C9A8] bg-[#FFFDF8] p-6 shadow-sm sm:p-8">
          <div className="text-center">
            <h2 className="text-2xl font-extrabold tracking-tight text-[#2D211B] sm:text-3xl">
              Upload Any Recipe Video
            </h2>
            <p className="mx-auto mt-1.5 max-w-xl text-sm text-[#6B5447]">
              Drop any home cooking video (e.g. <em>Gajar Ka Halwa</em>, <em>Dal Tadka</em>,{' '}
              <em>Paneer Bhurji</em>, <em>Sarson Ka Saag</em> — MP4/MOV, up to 3 mins). Real
              Computer Vision tracks hand landmarks, segments ingredients, and computes calibrated
              gram ranges for phrases like{' '}
              <span className="font-semibold italic text-[#9E3B1F]">“ek mutthi pyaaz”</span> or{' '}
              <span className="font-semibold italic text-[#9E3B1F]">“thoda sa namak”</span>.
            </p>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragActive(true)
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragActive(false)
              const dropped = e.dataTransfer.files?.[0]
              if (dropped) void processFile(dropped)
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`mt-6 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition ${
              dragActive
                ? 'border-[#9E3B1F] bg-amber-50/70'
                : 'border-[#D9C0A3] bg-[#FBF6EE] hover:border-[#9E3B1F] hover:bg-[#F7EFE2]'
            }`}
          >
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-[#9E3B1F] text-white shadow-sm">
              <UploadCloud className="h-7 w-7" />
            </div>
            <p className="mt-4 text-base font-bold text-[#2D211B]">
              Drop Dadi&apos;s video here, or click to browse
            </p>
            <p className="mt-1 flex items-center gap-1.5 text-xs text-[#6B5447]">
              <Film className="h-3.5 w-3.5 text-[#9E3B1F]" />
              MP4 or MOV · Up to 3 minutes · Processing starts automatically on upload
            </p>
            <input
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/quicktime,video/*"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0]
                if (f) void processFile(f)
              }}
            />
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 text-xs text-[#5B4538]">
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={consentGiven}
                onChange={(e) => setConsentGiven(e.target.checked)}
              />
              <span>Family consent confirmed for private processing (Delete anytime)</span>
            </label>

            <button
              type="button"
              onClick={() => setShowCalibration((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DEC9B2] bg-white px-3 py-1.5 font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#9E3B1F]" />
              {showCalibration ? 'Hide Optional Scale Calibration' : 'Optional: Reference Object & Scale Weights'}
            </button>
          </div>

          {showCalibration && (
            <div className="mt-4 grid gap-3 rounded-2xl border border-[#EFE3D2] bg-[#FBF6EE] p-4 sm:grid-cols-2">
              <label className="block text-xs font-semibold text-[#5B4538] sm:col-span-2">
                Recipe Title
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-3 py-2 text-sm"
                />
              </label>
              <label className="block text-xs font-semibold text-[#5B4538]">
                Frame-1 Reference Object
                <input
                  type="text"
                  value={refName}
                  onChange={(e) => setRefName(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-3 py-2 text-sm"
                />
              </label>
              <label className="block text-xs font-semibold text-[#5B4538]">
                Reference Volume (ml)
                <input
                  type="number"
                  value={refVolume}
                  onChange={(e) => setRefVolume(Number(e.target.value))}
                  className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-3 py-2 text-sm"
                />
              </label>
              <div className="grid grid-cols-3 gap-2 sm:col-span-2">
                <label className="col-span-3 flex items-center gap-2 text-xs font-semibold text-[#5B4538]">
                  <input
                    type="checkbox"
                    checked={useScaleWeights}
                    onChange={(e) => setUseScaleWeights(e.target.checked)}
                  />
                  Include optional pre-cook kitchen-scale totals
                </label>
                {useScaleWeights && (
                  <>
                    <label className="block text-xs font-semibold text-[#5B4538]">
                      <span className="inline-flex items-center gap-1">
                        <Scale className="h-3 w-3 text-[#9E3B1F]" /> Main Ingredient (g)
                      </span>
                      <input
                        type="text"
                        value={mainItemName}
                        onChange={(e) => setMainItemName(e.target.value)}
                        className="mt-1 mb-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-2.5 py-1 text-xs"
                      />
                      <input
                        type="number"
                        value={carrotGrams}
                        onChange={(e) => setCarrotGrams(Number(e.target.value))}
                        className="w-full rounded-xl border border-[#DEC9B2] bg-white px-2.5 py-1.5 text-sm"
                      />
                    </label>
                    <label className="block text-xs font-semibold text-[#5B4538]">
                      Liquid / Water (ml)
                      <input
                        type="number"
                        value={milkMl}
                        onChange={(e) => setMilkMl(Number(e.target.value))}
                        className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-2.5 py-1.5 text-sm"
                      />
                    </label>
                    <label className="block text-xs font-semibold text-[#5B4538]">
                      Spice / Seasoning (g)
                      <input
                        type="number"
                        value={sugarGrams}
                        onChange={(e) => setSugarGrams(Number(e.target.value))}
                        className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-2.5 py-1.5 text-sm"
                      />
                    </label>
                  </>
                )}
              </div>
            </div>
          )}

          {error && (
            <p className="mt-4 rounded-xl bg-red-50 p-3 text-xs font-medium text-red-800 ring-1 ring-red-200">
              {error}
            </p>
          )}
        </section>
      )}

      {/* Automatic Transition Straight Into Live Extraction & Deep Details */}
      {isProcessingOrDone && (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-[#9E3B1F]">
                Processing Recipe {activeRecipeId || ''}
              </p>
              <h2 className="text-2xl font-extrabold text-[#2D211B]">
                {recipeState?.extraction_summary?.dish_name || title || 'Analyzing Video...'}
              </h2>
              {recipeState?.extraction_summary?.cooking_method && (
                <p className="mt-0.5 text-xs text-[#6B5447]">
                  {recipeState.extraction_summary.cooking_method}
                </p>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={resetUpload}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#DEC9B2] bg-white px-3.5 py-2 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Upload Another Video
              </button>
              {activeRecipeId && (
                <button
                  type="button"
                  onClick={() => void handleDelete()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-red-300 bg-red-50 px-3.5 py-2 text-xs font-semibold text-red-800 hover:bg-red-100"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Delete My Data
                </button>
              )}
            </div>
          </div>

          <LiveStageTracker
            stages={liveStages}
            overallStatus={recipeState?.status || (uploading ? 'UPLOADING' : 'STARTING')}
            error={error || recipeState?.error}
          />

          {(recipeState?.extraction_summary || (recipeState?.moments?.length ?? 0) > 0) &&
            activeRecipeId && (
              <AnalysisDashboard
                summary={recipeState?.extraction_summary}
                moments={recipeState?.moments || []}
                signedUrls={recipeState?.signed_urls}
              />
            )}

          {publishedRecipe && (
            <PublishedRecipeView
              session={session}
              recipe={publishedRecipe}
              signedUrls={recipeState?.signed_urls}
              onOpenPanCheck={(step) => onOpenPanCheck(publishedRecipe.recipe_id, step)}
            />
          )}
        </div>
      )}
    </div>
  )
}
