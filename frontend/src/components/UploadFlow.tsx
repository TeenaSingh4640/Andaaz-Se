import { useEffect, useRef, useState } from 'react'
import {
  Crosshair,
  Film,
  Play,
  RotateCcw,
  Scale,
  SlidersHorizontal,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import {
  createUploadPresign,
  deleteRecipeData,
  fetchRecipeStatus,
  resolveMediaUrl,
  startRecipePipeline,
  subscribeToRecipeStream,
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

const UTENSIL_PRESETS: Array<{ label: string; cm: number; ml: number }> = [
  { label: 'Medium Steel Katori', cm: 9.5, ml: 150 },
  { label: 'Kadhai Rim', cm: 24.0, ml: 2000 },
  { label: 'Flat Tawa', cm: 26.0, ml: 0 },
  { label: 'Tablespoon', cm: 4.5, ml: 15 },
  { label: 'Tadka Pan', cm: 11.5, ml: 250 },
]

export function UploadFlow({ session, onOpenPanCheck }: Props) {
  const [title, setTitle] = useState('')
  const [refName, setRefName] = useState('Medium Steel Katori')
  const [refVolume, setRefVolume] = useState(150)
  const [refCm, setRefCm] = useState(9.5)
  const [useScaleWeights, setUseScaleWeights] = useState(false)
  const [mainItemName, setMainItemName] = useState('Primary Ingredient')
  const [carrotGrams, setCarrotGrams] = useState(500)
  const [milkMl, setMilkMl] = useState(500)
  const [sugarGrams, setSugarGrams] = useState(100)
  const [showCalibration, setShowCalibration] = useState(false)
  const [lockFrame1First, setLockFrame1First] = useState(false)
  const [consentGiven, setConsentGiven] = useState(true)
  const [dragActive, setDragActive] = useState(false)

  // Frame-1 Interactive Calibration State
  const [pendingFile, setPendingFile] = useState<File | null>(null)
  const [frame1DataUrl, setFrame1DataUrl] = useState<string | null>(null)
  const [frame1Dims, setFrame1Dims] = useState<{ w: number; h: number }>({ w: 640, h: 360 })
  const [bboxNorm, setBboxNorm] = useState<[number, number, number, number] | null>(null)
  const [dragStartNorm, setDragStartNorm] = useState<[number, number] | null>(null)
  const frameImgRef = useRef<HTMLImageElement | null>(null)

  const [activeRecipeId, setActiveRecipeId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [liveStages, setLiveStages] = useState<PipelineStage[]>([])
  const [recipeState, setRecipeState] = useState<RecipeStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  // Real-time Server-Sent Events (SSE) stream subscription
  useEffect(() => {
    if (!activeRecipeId) return
    const currentStatus = recipeState?.status
    if (currentStatus && TERMINAL_STATUSES.has(currentStatus)) return

    return subscribeToRecipeStream(
      session,
      activeRecipeId,
      (next) => {
        setRecipeState(next)
        if (next.stages?.length) {
          setLiveStages(next.stages)
        }
      },
      (msg) => setError(msg)
    )
  }, [activeRecipeId, recipeState?.status, session])

  function extractFrame1ForCalibration(file: File) {
    const objectUrl = URL.createObjectURL(file)
    const video = document.createElement('video')
    video.muted = true
    video.playsInline = true
    video.preload = 'auto'
    video.src = objectUrl

    const cleanup = () => URL.revokeObjectURL(objectUrl)
    video.onloadeddata = () => {
      video.currentTime = Math.min(0.2, Math.max(0, (video.duration || 1) * 0.05))
    }
    video.onseeked = () => {
      const vw = video.videoWidth || 640
      const vh = video.videoHeight || 360
      const canvas = document.createElement('canvas')
      canvas.width = vw
      canvas.height = vh
      const ctx = canvas.getContext('2d')
      if (ctx) {
        ctx.drawImage(video, 0, 0, vw, vh)
        setFrame1DataUrl(canvas.toDataURL('image/jpeg', 0.85))
        setFrame1Dims({ w: vw, h: vh })
      }
      cleanup()
    }
    video.onerror = cleanup
  }

  function handleSelectedFile(selectedFile: File) {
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
    setError(null)

    if (lockFrame1First || showCalibration) {
      setPendingFile(selectedFile)
      setBboxNorm(null)
      extractFrame1ForCalibration(selectedFile)
      return
    }
    void processFile(selectedFile, null)
  }

  async function processFile(
    selectedFile: File,
    lockedBox: [number, number, number, number] | null
  ) {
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
      const useRef = Boolean(showCalibration || lockedBox)
      const presign = await createUploadPresign(session, {
        title: inferredTitle,
        filename: selectedFile.name,
        content_type: selectedFile.type || 'video/mp4',
        consent_given: consentGiven,
        reference_object: useRef
          ? {
              name: refName,
              volume_ml: refVolume > 0 ? refVolume : undefined,
              expected_cm: refCm > 0 ? refCm : undefined,
              bbox_norm: lockedBox || undefined,
              notes: lockedBox ? 'User calibrated box in Frame 1' : 'Tagged in Frame 1',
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
      setPendingFile(null)
      setFrame1DataUrl(null)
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

  function pointerToNorm(clientX: number, clientY: number): [number, number] {
    const rect = frameImgRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0 || rect.height <= 0) return [0.5, 0.5]
    const x = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width))
    const y = Math.min(1, Math.max(0, (clientY - rect.top) / rect.height))
    return [Number(x.toFixed(4)), Number(y.toFixed(4))]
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
    setPendingFile(null)
    setFrame1DataUrl(null)
    setBboxNorm(null)
    setError(null)
    if (fileInputRef.current) {
      fileInputRef.current.value = ''
    }
  }

  const isProcessingOrDone = Boolean(activeRecipeId || uploading)
  const publishedRecipe =
    recipeState?.status === 'PUBLISHED' ? (recipeState.recipe as PublishedRecipe) : null
  const rawVideoUrl = resolveMediaUrl(recipeState?.video_key, recipeState?.signed_urls)

  const livePxSpan = bboxNorm
    ? Math.round(
        Math.max(
          Math.abs(bboxNorm[2] - bboxNorm[0]) * frame1Dims.w,
          Math.abs(bboxNorm[3] - bboxNorm[1]) * frame1Dims.h
        )
      )
    : 0
  const livePxPerCm = livePxSpan > 0 && refCm > 0 ? (livePxSpan / refCm).toFixed(2) : null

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
              Drop any home cooking video in any cuisine or language (MP4/MOV, up to 3 mins).
              Full-timeline Computer Vision &amp; Multimodal AI detect utensils, segment visual
              portions, and extract calibrated recipe steps with honest uncertainty ranges.
            </p>
          </div>

          {!pendingFile ? (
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
                if (dropped) handleSelectedFile(dropped)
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
                MP4 or MOV · Up to 3 minutes · Real-time SSE CV streaming
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept="video/mp4,video/quicktime,video/*"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleSelectedFile(f)
                }}
              />
            </div>
          ) : (
            /* Interactive "Click / Draw Utensil in Frame 1" Visual Scale Tool */
            <div className="mt-6 rounded-2xl border border-[#D8BE9F] bg-[#FBF6EE] p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Crosshair className="h-4 w-4 text-[#9E3B1F]" />
                  <div>
                    <h3 className="text-sm font-bold text-[#2D211B]">
                      Frame-1 Visual Utensil Scale Calibrator
                    </h3>
                    <p className="text-[11px] text-[#6B5447]">
                      Drag a box (or click center) over the {refName} in Frame 1 to lock exact
                      px/cm before processing.
                    </p>
                  </div>
                </div>
                {livePxPerCm && (
                  <span className="rounded-full bg-emerald-100 px-3 py-1 font-mono text-xs font-bold text-emerald-900">
                    Locked: {livePxSpan}px / {refCm}cm = {livePxPerCm} px/cm
                  </span>
                )}
              </div>

              <div className="mt-3 flex flex-wrap gap-1.5">
                {UTENSIL_PRESETS.map((preset) => (
                  <button
                    key={preset.label}
                    type="button"
                    onClick={() => {
                      setRefName(preset.label)
                      setRefCm(preset.cm)
                      if (preset.ml > 0) setRefVolume(preset.ml)
                    }}
                    className={`rounded-lg px-2.5 py-1 text-xs font-semibold transition ${
                      refName === preset.label
                        ? 'bg-[#9E3B1F] text-white'
                        : 'bg-white text-[#5B4538] ring-1 ring-[#DEC9B2] hover:bg-amber-50'
                    }`}
                  >
                    {preset.label} ({preset.cm}cm)
                  </button>
                ))}
              </div>

              {frame1DataUrl && (
                <div className="relative mt-3 select-none overflow-hidden rounded-xl border border-[#D8BE9F] bg-black">
                  <img
                    ref={frameImgRef}
                    src={frame1DataUrl}
                    alt="Frame 1 preview for utensil calibration"
                    draggable={false}
                    onMouseDown={(e) => {
                      const pt = pointerToNorm(e.clientX, e.clientY)
                      setDragStartNorm(pt)
                      setBboxNorm([pt[0], pt[1], pt[0], pt[1]])
                    }}
                    onMouseMove={(e) => {
                      if (!dragStartNorm) return
                      const pt = pointerToNorm(e.clientX, e.clientY)
                      setBboxNorm([
                        Math.min(dragStartNorm[0], pt[0]),
                        Math.min(dragStartNorm[1], pt[1]),
                        Math.max(dragStartNorm[0], pt[0]),
                        Math.max(dragStartNorm[1], pt[1]),
                      ])
                    }}
                    onMouseUp={(e) => {
                      if (!dragStartNorm) return
                      const pt = pointerToNorm(e.clientX, e.clientY)
                      const dx = Math.abs(pt[0] - dragStartNorm[0])
                      const dy = Math.abs(pt[1] - dragStartNorm[1])
                      if (dx < 0.025 && dy < 0.025) {
                        // Single click convenience: center a clean square around click point
                        const half = 0.1
                        setBboxNorm([
                          Math.max(0, pt[0] - half),
                          Math.max(0, pt[1] - half),
                          Math.min(1, pt[0] + half),
                          Math.min(1, pt[1] + half),
                        ])
                      }
                      setDragStartNorm(null)
                    }}
                    className="max-h-72 w-full cursor-crosshair object-contain"
                  />
                  {bboxNorm && (
                    <div
                      className="pointer-events-none absolute border-2 border-sky-400 bg-sky-400/20"
                      style={{
                        left: `${bboxNorm[0] * 100}%`,
                        top: `${bboxNorm[1] * 100}%`,
                        width: `${(bboxNorm[2] - bboxNorm[0]) * 100}%`,
                        height: `${(bboxNorm[3] - bboxNorm[1]) * 100}%`,
                      }}
                    >
                      <span className="absolute -top-5 left-0 rounded bg-sky-500 px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                        {refName} ({refCm}cm)
                      </span>
                    </div>
                  )}
                </div>
              )}

              <div className="mt-4 flex flex-wrap items-center justify-between gap-2">
                <button
                  type="button"
                  onClick={resetUpload}
                  className="rounded-xl border border-[#DEC9B2] bg-white px-3.5 py-2 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
                >
                  Choose Different Video
                </button>
                <button
                  type="button"
                  onClick={() => void processFile(pendingFile, bboxNorm)}
                  className="inline-flex items-center gap-2 rounded-xl bg-[#9E3B1F] px-5 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-[#822F17]"
                >
                  <Play className="h-4 w-4" />
                  {bboxNorm ? 'Start Analysis with Frame-1 Lock' : 'Start Analysis Now'}
                </button>
              </div>
            </div>
          )}

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 text-xs text-[#5B4538]">
            <div className="flex flex-wrap items-center gap-4">
              <label className="flex items-center gap-2">
                <input
                  type="checkbox"
                  checked={consentGiven}
                  onChange={(e) => setConsentGiven(e.target.checked)}
                />
                <span>Family consent confirmed</span>
              </label>
              <label className="flex items-center gap-1.5 font-semibold text-[#9E3B1F]">
                <input
                  type="checkbox"
                  checked={lockFrame1First}
                  onChange={(e) => setLockFrame1First(e.target.checked)}
                />
                <Crosshair className="h-3.5 w-3.5" />
                <span>Preview Frame 1 to calibrate utensil first</span>
              </label>
            </div>

            <button
              type="button"
              onClick={() => setShowCalibration((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[#DEC9B2] bg-white px-3 py-1.5 font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[#9E3B1F]" />
              {showCalibration ? 'Hide Scale Options' : 'Optional: Title & Scale Weights'}
            </button>
          </div>

          {showCalibration && (
            <div className="mt-4 grid gap-3 rounded-2xl border border-[#EFE3D2] bg-[#FBF6EE] p-4 sm:grid-cols-3">
              <label className="block text-xs font-semibold text-[#5B4538] sm:col-span-3">
                Recipe Title
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-3 py-2 text-sm"
                />
              </label>
              <label className="block text-xs font-semibold text-[#5B4538]">
                Frame-1 Reference Utensil
                <input
                  type="text"
                  value={refName}
                  onChange={(e) => setRefName(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DEC9B2] bg-white px-3 py-2 text-sm"
                />
              </label>
              <label className="block text-xs font-semibold text-[#5B4538]">
                Utensil Span (cm)
                <input
                  type="number"
                  step="0.5"
                  value={refCm}
                  onChange={(e) => setRefCm(Number(e.target.value))}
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
              <div className="grid grid-cols-3 gap-2 sm:col-span-3">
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

      {/* Automatic Transition Straight Into Live SSE Extraction & Deep Details */}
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
                videoUrl={rawVideoUrl}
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
