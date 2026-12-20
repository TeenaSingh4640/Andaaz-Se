import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  CheckCircle2,
  Crosshair,
  FileVideo,
  Flame,
  Languages,
  Play,
  RotateCcw,
  Scale,
  SlidersHorizontal,
  Trash2,
  Upload,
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
  onOpenSample?: () => void
  onOpenPanCheck: (recipeId: string, step: RecipeStep) => void
}

const TERMINAL_STATUSES = new Set(['AWAITING_HUMAN_REVIEW', 'PUBLISHED', 'FAILED'])

const UTENSIL_PRESETS: Array<{ label: string; cm: number; ml: number }> = [
  { label: 'Steel Katori', cm: 9.5, ml: 150 },
  { label: 'Kadhai Rim', cm: 24.0, ml: 2000 },
  { label: 'Flat Tawa', cm: 26.0, ml: 0 },
  { label: 'Tablespoon', cm: 4.5, ml: 15 },
  { label: 'Tadka Pan', cm: 11.5, ml: 250 },
]

export function UploadFlow({ session, onOpenSample, onOpenPanCheck }: Props) {
  const [title, setTitle] = useState('')
  const [refName, setRefName] = useState('Steel Katori')
  const [refVolume, setRefVolume] = useState(150)
  const [refCm, setRefCm] = useState(9.5)
  const [useScaleWeights, setUseScaleWeights] = useState(false)
  const [mainItemName, setMainItemName] = useState('Primary Ingredient')
  const [mainGrams, setMainGrams] = useState(500)
  const [liquidMl, setLiquidMl] = useState(500)
  const [seasoningGrams, setSeasoningGrams] = useState(50)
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
  const insightsRef = useRef<HTMLDivElement | null>(null)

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
      setError('Please confirm family consent before uploading.')
      return
    }
    const inferredTitle =
      title.trim() ||
      selectedFile.name
        .replace(/\.[^.]+$/, '')
        .replace(/[_-]+/g, ' ')
        .trim() ||
      'Uploaded Cooking Recipe'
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
      setError('Please confirm family consent before uploading.')
      return
    }
    const inferredTitle =
      title.trim() ||
      selectedFile.name
        .replace(/\.[^.]+$/, '')
        .replace(/[_-]+/g, ' ')
        .trim() ||
      'Uploaded Cooking Recipe'
    setTitle(inferredTitle)
    setUploading(true)
    setError(null)
    setRecipeState(null)
    setLiveStages([
      {
        id: 'UPLOAD',
        label: '1. Upload',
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
              { ingredient: mainItemName, total_amount: mainGrams, unit: 'g' },
              { ingredient: 'liquid base', total_amount: liquidMl, unit: 'ml' },
              { ingredient: 'seasoning', total_amount: seasoningGrams, unit: 'g' },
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
    <div className="space-y-8">
      {/* Screen 1 — Airy Centered Upload-First Home */}
      {!isProcessingOrDone && (
        <div className="mx-auto max-w-2xl pt-4 sm:pt-8">
          <section className="rounded-3xl border border-[#E8DDD0] bg-white p-7 shadow-[0_8px_32px_rgb(35,25,21,0.04)] sm:p-10">
            <div className="text-center">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EDF7F2] px-3 py-1 text-[11px] font-bold text-[#1F6E52]">
                <span className="h-1.5 w-1.5 rounded-full bg-[#1F6E52]" />
                Recipe-Agnostic · Any Language
              </span>
              <h2 className="mt-4 text-3xl font-extrabold tracking-tight text-[#231915]">
                Upload Any Cooking Video
              </h2>
              <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-[#6D594D]">
                Turn any home kitchen video into calibrated, beginner-proof measurements synced to
                every moment.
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
                className={`mt-7 flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed px-6 py-11 text-center transition ${
                  dragActive
                    ? 'border-[#A83B1E] bg-[#FDF3EF]'
                    : 'border-[#DFD1C1] bg-[#FAF6F0]/75 hover:border-[#A83B1E]/60 hover:bg-[#F7EFE6]/70'
                }`}
              >
                <div className="flex h-12 w-12 items-center justify-center rounded-full bg-[#F7ECE8] text-[#A83B1E]">
                  <FileVideo className="h-5 w-5" />
                </div>
                <p className="mt-4 text-sm font-bold text-[#231915]">
                  Drop your cooking video here
                </p>
                <p className="mt-1 text-xs text-[#6D594D]">
                  MP4 or MOV up to 3 minutes · Hindi, English, Tamil, or any regional dialect
                </p>
                <span className="mt-4 inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-4 py-2 text-xs font-semibold text-[#231915] shadow-2xs">
                  <Upload className="h-3.5 w-3.5 text-[#6D594D]" />
                  Browse Video File
                </span>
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
              <div className="mt-7 rounded-2xl border border-[#E2D5C5] bg-[#FAF6F0] p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Crosshair className="h-4 w-4 text-[#A83B1E]" />
                    <div>
                      <h3 className="text-xs font-bold text-[#231915]">
                        Frame-1 Utensil Scale Calibration
                      </h3>
                      <p className="text-[11px] text-[#6D594D]">
                        Click or drag a box over the {refName} in Frame 1 to lock px/cm.
                      </p>
                    </div>
                  </div>
                  {livePxPerCm && (
                    <span className="rounded-full bg-[#EDF7F2] px-2.5 py-1 font-mono text-[11px] font-bold text-[#1F6E52]">
                      {livePxSpan}px · {livePxPerCm} px/cm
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
                      className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
                        refName === preset.label
                          ? 'bg-[#A83B1E] text-white'
                          : 'border border-[#E2D5C5] bg-white text-[#6D594D] hover:text-[#231915]'
                      }`}
                    >
                      {preset.label} ({preset.cm}cm)
                    </button>
                  ))}
                </div>

                {frame1DataUrl && (
                  <div className="relative mt-3 select-none overflow-hidden rounded-xl border border-[#E2D5C5] bg-[#14100E]">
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
                        <span className="absolute -top-5 left-0 rounded bg-sky-600 px-1.5 py-0.5 font-mono text-[10px] font-bold text-white">
                          {refName} ({refCm}cm)
                        </span>
                      </div>
                    )}
                  </div>
                )}

                <div className="mt-3 flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={resetUpload}
                    className="rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-xs font-semibold text-[#6D594D] hover:text-[#231915]"
                  >
                    Choose Different Video
                  </button>
                  <button
                    type="button"
                    onClick={() => void processFile(pendingFile, bboxNorm)}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#A83B1E] px-4 py-2 text-xs font-bold text-white hover:bg-[#8E3016]"
                  >
                    <Play className="h-3.5 w-3.5" />
                    {bboxNorm ? 'Start with Frame-1 Lock' : 'Start Analysis Now'}
                  </button>
                </div>
              </div>
            )}

            {/* Slim Consent & Optional Calibration Strip */}
            <div className="mt-5 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#EFE6DA] bg-[#FAF6F0] px-4 py-2.5 text-xs">
              <label className="flex cursor-pointer items-center gap-2 font-medium text-[#231915]">
                <input
                  type="checkbox"
                  checked={consentGiven}
                  onChange={(e) => setConsentGiven(e.target.checked)}
                  className="h-3.5 w-3.5 accent-[#A83B1E]"
                />
                <span>Family consent confirmed</span>
              </label>

              <button
                type="button"
                onClick={() => setShowCalibration((v) => !v)}
                className="inline-flex items-center gap-1.5 font-semibold text-[#A83B1E] hover:underline"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" />
                {showCalibration
                  ? 'Hide calibration options'
                  : 'Optional: Calibrate Frame-1 Utensil or Scale Weights'}
              </button>
            </div>

            {showCalibration && (
              <div className="mt-4 grid gap-3 rounded-2xl border border-[#EFE6DA] bg-[#FAF6F0] p-4 sm:grid-cols-3">
                <label className="block text-xs font-semibold text-[#6D594D] sm:col-span-3">
                  Recipe Title (optional — inferred automatically if left blank)
                  <input
                    type="text"
                    placeholder="e.g. Homemade Pasta / Dal Tadka"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-3 py-2 text-sm text-[#231915]"
                  />
                </label>
                <label className="flex items-center gap-2 text-xs font-semibold text-[#A83B1E] sm:col-span-3">
                  <input
                    type="checkbox"
                    checked={lockFrame1First}
                    onChange={(e) => setLockFrame1First(e.target.checked)}
                    className="accent-[#A83B1E]"
                  />
                  Open Frame-1 visual calibrator before starting upload
                </label>
                <label className="block text-xs font-semibold text-[#6D594D]">
                  Reference Utensil
                  <input
                    type="text"
                    value={refName}
                    onChange={(e) => setRefName(e.target.value)}
                    className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-sm text-[#231915]"
                  />
                </label>
                <label className="block text-xs font-semibold text-[#6D594D]">
                  Utensil Span (cm)
                  <input
                    type="number"
                    step="0.5"
                    value={refCm}
                    onChange={(e) => setRefCm(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-sm text-[#231915]"
                  />
                </label>
                <label className="block text-xs font-semibold text-[#6D594D]">
                  Reference Volume (ml)
                  <input
                    type="number"
                    value={refVolume}
                    onChange={(e) => setRefVolume(Number(e.target.value))}
                    className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-3 py-1.5 text-sm text-[#231915]"
                  />
                </label>

                <div className="grid grid-cols-3 gap-2 sm:col-span-3">
                  <label className="col-span-3 flex items-center gap-2 text-xs font-semibold text-[#6D594D]">
                    <input
                      type="checkbox"
                      checked={useScaleWeights}
                      onChange={(e) => setUseScaleWeights(e.target.checked)}
                      className="accent-[#A83B1E]"
                    />
                    Include pre-cook kitchen-scale totals
                  </label>
                  {useScaleWeights && (
                    <>
                      <label className="block text-xs font-semibold text-[#6D594D]">
                        <span className="inline-flex items-center gap-1">
                          <Scale className="h-3 w-3 text-[#A83B1E]" /> Main (g)
                        </span>
                        <input
                          type="text"
                          value={mainItemName}
                          onChange={(e) => setMainItemName(e.target.value)}
                          className="mt-1 mb-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-2.5 py-1 text-xs"
                        />
                        <input
                          type="number"
                          value={mainGrams}
                          onChange={(e) => setMainGrams(Number(e.target.value))}
                          className="w-full rounded-xl border border-[#E2D5C5] bg-white px-2.5 py-1.5 text-sm"
                        />
                      </label>
                      <label className="block text-xs font-semibold text-[#6D594D]">
                        Liquid (ml)
                        <input
                          type="number"
                          value={liquidMl}
                          onChange={(e) => setLiquidMl(Number(e.target.value))}
                          className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-2.5 py-1.5 text-sm"
                        />
                      </label>
                      <label className="block text-xs font-semibold text-[#6D594D]">
                        Seasoning (g)
                        <input
                          type="number"
                          value={seasoningGrams}
                          onChange={(e) => setSeasoningGrams(Number(e.target.value))}
                          className="mt-1 w-full rounded-xl border border-[#E2D5C5] bg-white px-2.5 py-1.5 text-sm"
                        />
                      </label>
                    </>
                  )}
                </div>
              </div>
            )}

            {/* Clean Bottom CTA Bar */}
            {!pendingFile && (
              <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-xs text-[#6D594D]">
                  <span>Quick demo:</span>
                  {onOpenSample && (
                    <button
                      type="button"
                      onClick={onOpenSample}
                      className="rounded-full border border-[#E8DDD0] bg-[#FAF6F0] px-3 py-1 font-semibold text-[#231915] hover:border-[#A83B1E]/40 hover:text-[#A83B1E]"
                    >
                      Try Sample Recipe
                    </button>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-[#A83B1E] px-5 py-2.5 text-xs font-bold text-white shadow-xs transition hover:bg-[#8E3016]"
                >
                  Start Analysis
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {error && (
              <p className="mt-4 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs font-medium text-rose-800">
                {error}
              </p>
            )}
          </section>

          {/* Subtle Studio Trust Footer */}
          <div className="mt-5 flex flex-wrap items-center justify-center gap-6 text-xs font-medium text-[#6D594D]">
            <span className="inline-flex items-center gap-1.5">
              <CheckCircle2 className="h-3.5 w-3.5 text-[#1F6E52]" />
              Scale-locked gram ranges
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Languages className="h-3.5 w-3.5 text-[#A83B1E]" />
              Synced bilingual transcript
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Flame className="h-3.5 w-3.5 text-[#B45309]" />
              Hands-free Cook-Along
            </span>
          </div>
        </div>
      )}

      {/* Screen 2 & Beyond — SSE Live Tracker -> Split Video Insights -> Grounded Recipe */}
      {isProcessingOrDone && (
        <div className="space-y-8">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="font-mono text-xs font-semibold text-[#6D594D]">
              Session ID: {activeRecipeId || 'initializing'}
            </p>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={resetUpload}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#231915] hover:border-[#A83B1E]/40"
              >
                <RotateCcw className="h-3.5 w-3.5 text-[#6D594D]" />
                Upload Another Video
              </button>
              {activeRecipeId && (
                <button
                  type="button"
                  onClick={() => void handleDelete()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-1.5 text-xs font-semibold text-rose-800 hover:bg-rose-100"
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
            dishName={recipeState?.extraction_summary?.dish_name || title || undefined}
            cuisine={recipeState?.extraction_summary?.cuisine}
            momentsCount={recipeState?.moments?.length}
            error={error || recipeState?.error}
            onJumpToInsights={() =>
              insightsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
            }
          />

          <div ref={insightsRef} className="space-y-8">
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
        </div>
      )}
    </div>
  )
}
