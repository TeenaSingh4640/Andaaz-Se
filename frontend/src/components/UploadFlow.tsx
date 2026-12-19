import { useCallback, useEffect, useRef, useState } from 'react'
import {
  ArrowRight,
  Clock,
  FolderPlus,
  MessageCircle,
  Play,
  RotateCcw,
  Ruler,
  SlidersHorizontal,
  Trash2,
  UploadCloud,
} from 'lucide-react'
import {
  createCustomFolder,
  createUploadPresign,
  deleteRecipeData,
  fetchRecipeStatus,
  fetchRecipesLibrary,
  startRecipePipeline,
  uploadVideoToUrl,
  type AuthSession,
  type RecipeStatusResponse,
} from '../api'
import type {
  PipelineStage,
  PublishedRecipe,
  RecipeLibraryItem,
  RecipeStep,
} from '../types'
import { AskDadiHitlView } from './AskDadiHitlView'
import { LiveStageTracker } from './LiveStageTracker'
import { PublishedRecipeView } from './PublishedRecipeView'

interface Props {
  session: AuthSession
  onOpenDemo: () => void
  onOpenFolder: (
    tab: 'dish_type' | 'cooking_time' | 'custom_folders',
    folder: string
  ) => void
  onOpenPublishedList: () => void
  onOpenPanCheck: (
    recipeId: string,
    step: RecipeStep,
    targetFrameUrl?: string | null
  ) => void
}

const TERMINAL_STATUSES = new Set(['AWAITING_HUMAN_REVIEW', 'PUBLISHED', 'FAILED'])

const SEGMENTS = [
  { id: 'PREPARE', label: 'Prepare' },
  { id: 'TRANSCRIBE', label: 'Transcribe' },
  { id: 'DETECT_MOMENTS', label: 'Moments' },
  { id: 'VISION_READ', label: 'Vision' },
  { id: 'CONFIDENCE_GATE', label: 'Confidence' },
  { id: 'PUBLISH', label: 'Recipe' },
  { id: 'DONE', label: 'Publish' },
]

function formatDurationMs(ms?: number): string {
  if (!ms) return 'Video'
  const s = Math.floor(ms / 1000)
  const mins = Math.floor(s / 60)
  const rem = s % 60
  return `${mins}:${rem.toString().padStart(2, '0')}`
}

export function UploadFlow({
  session,
  onOpenDemo,
  onOpenFolder,
  onOpenPublishedList,
  onOpenPanCheck,
}: Props) {
  const [title, setTitle] = useState('')
  const [refName, setRefName] = useState('Medium Steel Katori')
  const [refVolume, setRefVolume] = useState(150)
  const [useScaleWeights, setUseScaleWeights] = useState(false)
  const [mainItemName, setMainItemName] = useState('Primary Ingredient')
  const [carrotGrams, setCarrotGrams] = useState(500)
  const [milkMl, setMilkMl] = useState(500)
  const [sugarGrams, setSugarGrams] = useState(100)
  const [showCalibration, setShowCalibration] = useState(false)
  const [dragActive, setDragActive] = useState(false)

  const [activeRecipeId, setActiveRecipeId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [liveStages, setLiveStages] = useState<PipelineStage[]>([])
  const [recipeState, setRecipeState] = useState<RecipeStatusResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [libraryRecipes, setLibraryRecipes] = useState<RecipeLibraryItem[]>([])
  const [customFolders, setCustomFolders] = useState<string[]>([])
  const [batchProgress, setBatchProgress] = useState<string | null>(null)
  const [addingFolder, setAddingFolder] = useState(false)
  const [newFolderName, setNewFolderName] = useState('')
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const refreshLibrary = useCallback(async () => {
    try {
      const data = await fetchRecipesLibrary(session)
      setLibraryRecipes(data.recipes || [])
      setCustomFolders(data.custom_folders || [])
    } catch {
      // Non-fatal
    }
  }, [session])

  useEffect(() => {
    void refreshLibrary()
  }, [refreshLibrary])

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
            void refreshLibrary()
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
  }, [activeRecipeId, recipeState?.status, session, refreshLibrary])

  async function uploadSingleFile(
    selectedFile: File,
    useCustomTitle: boolean
  ): Promise<string> {
    const inferredTitle =
      (useCustomTitle ? title.trim() : '') ||
      selectedFile.name
        .replace(/\.[^.]+$/, '')
        .replace(/[_-]+/g, ' ')
        .trim() ||
      'Home Cooking Recipe'

    const presign = await createUploadPresign(session, {
      title: inferredTitle,
      filename: selectedFile.name,
      content_type: selectedFile.type || 'video/mp4',
      consent_given: true,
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
    const started = await startRecipePipeline(session, presign.recipe_id, true)
    if (useCustomTitle) {
      setTitle(inferredTitle)
      setActiveRecipeId(presign.recipe_id)
      if (started.stages?.length) {
        setLiveStages(started.stages)
      }
      const initial = await fetchRecipeStatus(session, presign.recipe_id)
      setRecipeState(initial)
      if (initial.stages?.length) {
        setLiveStages(initial.stages)
      }
    }
    return presign.recipe_id
  }

  async function processFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return
    const files = Array.from(fileList)
    setUploading(true)
    setError(null)
    setBatchProgress(null)

    if (files.length === 1) {
      setRecipeState(null)
      setLiveStages([
        {
          id: 'UPLOAD',
          label: 'Video uploaded',
          service: 'Storage',
          status: 'running',
          detail: `Uploading ${files[0].name}...`,
        },
      ])
      try {
        await uploadSingleFile(files[0], true)
        void refreshLibrary()
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Upload failed')
      } finally {
        setUploading(false)
      }
      return
    }

    try {
      for (let i = 0; i < files.length; i++) {
        setBatchProgress(
          `Uploading & starting ${i + 1} of ${files.length}: ${files[i].name}...`
        )
        await uploadSingleFile(files[i], false)
      }
      setBatchProgress(
        `Started ${files.length} videos — track them under Cooking now below.`
      )
      await refreshLibrary()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch upload failed')
    } finally {
      setUploading(false)
    }
  }

  async function openRecipeFromLibrary(recipeId: string) {
    setError(null)
    setActiveRecipeId(recipeId)
    try {
      const state = await fetchRecipeStatus(session, recipeId)
      setRecipeState(state)
      setLiveStages(state.stages || [])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load recipe')
    }
  }

  async function handleCreateFolder() {
    const trimmed = newFolderName.trim()
    if (!trimmed) return
    try {
      await createCustomFolder(session, trimmed)
      setNewFolderName('')
      setAddingFolder(false)
      await refreshLibrary()
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to create folder')
    }
  }

  async function handleDelete() {
    if (!activeRecipeId) return
    try {
      await deleteRecipeData(session, activeRecipeId)
      resetUpload()
      void refreshLibrary()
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

  const publishedRecipe =
    recipeState?.status === 'PUBLISHED' ? (recipeState.recipe as PublishedRecipe) : null

  const pendingMoments = (recipeState?.moments || []).filter(
    (m) =>
      recipeState?.pending_moment_ids?.includes(m.moment.moment_id) ||
      m.gate?.status === 'NEEDS_HUMAN'
  )

  if (activeRecipeId) {
    if (recipeState?.status === 'AWAITING_HUMAN_REVIEW' && pendingMoments.length > 0) {
      return (
        <div className="space-y-4">
          <div className="flex justify-between">
            <button
              type="button"
              onClick={resetUpload}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#DECBB4] bg-white px-4 py-1.5 text-xs font-semibold text-[#5C483A] hover:bg-[#F4ECDF]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Back to upload
            </button>
          </div>
          <AskDadiHitlView
            session={session}
            recipeId={activeRecipeId}
            recipeTitle={
              recipeState.extraction_summary?.dish_name || title || 'Your Recipe'
            }
            totalMoments={recipeState.moments?.length || pendingMoments.length}
            pendingMoments={pendingMoments}
            signedUrls={recipeState.signed_urls}
            onConfirmed={() => void openRecipeFromLibrary(activeRecipeId)}
          />
        </div>
      )
    }

    if (publishedRecipe) {
      return (
        <PublishedRecipeView
          session={session}
          recipe={publishedRecipe}
          signedUrls={recipeState?.signed_urls}
          classification={recipeState?.classification}
          onBack={resetUpload}
          backLabel="Upload"
          onDelete={() => void handleDelete()}
          onOpenPanCheck={(step, targetFrameUrl) =>
            onOpenPanCheck(publishedRecipe.recipe_id, step, targetFrameUrl)
          }
        />
      )
    }

    return (
      <div className="space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-[11px] font-bold uppercase tracking-wider text-[#DF861D]">
              Preparing Recipe
            </p>
            <h2 className="font-display text-3xl font-bold text-[#251811]">
              {recipeState?.extraction_summary?.dish_name || title || 'Analyzing video...'}
            </h2>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={resetUpload}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#DECBB4] bg-white px-4 py-2 text-xs font-semibold text-[#5C483A] hover:bg-[#F4ECDF]"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Upload another
            </button>
            <button
              type="button"
              onClick={() => void handleDelete()}
              className="inline-flex items-center gap-1.5 rounded-full border border-rose-200 bg-rose-50 px-4 py-2 text-xs font-semibold text-rose-800 hover:bg-rose-100"
            >
              <Trash2 className="h-3.5 w-3.5" />
              Delete
            </button>
          </div>
        </div>

        <LiveStageTracker
          stages={liveStages}
          overallStatus={recipeState?.status || (uploading ? 'UPLOADING' : 'STARTING')}
          error={error || recipeState?.error}
        />
      </div>
    )
  }

  // Library counts
  const publishedItems = libraryRecipes.filter(
    (r) => r.status === 'PUBLISHED' || r.is_published
  )
  const activeCookingItems = libraryRecipes.filter(
    (r) => r.status !== 'PUBLISHED' && !r.is_published && r.status !== 'FAILED'
  )

  const sweetCount = publishedItems.filter(
    (r) => (r.classification?.dish_type || 'savory') === 'sweet'
  ).length
  const savoryCount = publishedItems.filter(
    (r) => (r.classification?.dish_type || 'savory') === 'savory'
  ).length
  const quickCount = publishedItems.filter(
    (r) => r.classification?.cooking_time_bucket === 'Quick (Under 15 min)'
  ).length
  const medCount = publishedItems.filter(
    (r) => (r.classification?.cooking_time_bucket || 'Medium (15-30 min)') === 'Medium (15-30 min)'
  ).length
  const slowCount = publishedItems.filter(
    (r) => r.classification?.cooking_time_bucket === 'Slow Cook (30+ min)'
  ).length

  const folderTiles = Array.from(
    new Set([
      ...customFolders,
      ...publishedItems
        .map((r) => r.classification?.custom_folder)
        .filter((x): x is string => Boolean(x)),
    ])
  )

  return (
    <div className="space-y-10">
      {/* Hero Split */}
      <section className="grid items-center gap-8 lg:grid-cols-12">
        <div className="lg:col-span-6">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F5E6CD] px-3 py-1 text-[11px] font-bold uppercase tracking-[0.12em] text-[#9A5B13]">
            ✻ Winter kitchen · Hinglish · हिन्दी · English
          </span>
          <h2 className="font-display mt-4 text-4xl font-bold leading-[1.08] text-[#251811] sm:text-5xl">
            Dadi cooks by <em className="italic text-[#C86E12]">andaaz</em>. We write it all
            down.
          </h2>
          <p className="mt-4 max-w-md text-sm leading-relaxed text-[#6F5A4B]">
            Drop a cooking video and get a beginner-friendly recipe, grounded in timestamps,
            keyframes and 6-second clips. Never a made-up quantity.
          </p>
          <div className="mt-5 flex flex-wrap gap-2 text-xs font-medium text-[#5C483A]">
            <span className="rounded-full border border-[#E5D6C3] bg-white px-3.5 py-1.5">
              Up to 60 min per video
            </span>
            <span className="rounded-full border border-[#E5D6C3] bg-white px-3.5 py-1.5">
              Single or batch
            </span>
            <span className="rounded-full border border-[#E5D6C3] bg-white px-3.5 py-1.5">
              Auto-sorted library
            </span>
          </div>
        </div>

        {/* Right Dropzone Card */}
        <div className="lg:col-span-6">
          <div
            onDragOver={(e) => {
              e.preventDefault()
              setDragActive(true)
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault()
              setDragActive(false)
              const dropped = e.dataTransfer.files
              if (dropped?.length) void processFiles(dropped)
            }}
            className={`rounded-3xl border-2 border-dashed bg-[#FDF9F2] p-8 text-center transition ${
              dragActive
                ? 'border-[#DF861D] bg-[#FAF0DF]'
                : 'border-[#D9C6AE] hover:border-[#DF861D]'
            }`}
          >
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-[#DF861D] text-white shadow-xs ring-8 ring-[#F5E6CD]/80">
              <UploadCloud className="h-5 w-5" />
            </div>
            <h3 className="font-display mt-4 text-xl font-bold text-[#251811]">
              Drop your cooking videos here
            </h3>
            <p className="mt-1 text-xs text-[#6F5A4B]">
              MP4 or MOV · one video or a whole batch
            </p>

            <div className="mt-5 flex flex-wrap items-center justify-center gap-2.5">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded-full bg-[#251811] px-5 py-2.5 text-xs font-bold text-white transition hover:bg-[#3A271C]"
              >
                Choose videos
              </button>
              <button
                type="button"
                onClick={onOpenDemo}
                className="rounded-full border border-[#D9C6AE] bg-white px-5 py-2.5 text-xs font-bold text-[#251811] transition hover:bg-[#F4ECDF]"
              >
                Try the demo
              </button>
            </div>

            <p className="mt-4 text-[11px] text-[#8B7361]">
              Your videos stay private to your family folder.
            </p>

            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="video/mp4,video/quicktime,video/*"
              className="hidden"
              onChange={(e) => {
                if (e.target.files?.length) void processFiles(e.target.files)
              }}
            />
          </div>

          <div className="mt-2.5 flex justify-end">
            <button
              type="button"
              onClick={() => setShowCalibration((v) => !v)}
              className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#8B7361] hover:text-[#251811]"
            >
              <SlidersHorizontal className="h-3 w-3" />
              {showCalibration ? 'Hide calibration' : 'Optional: utensil & scale calibration'}
            </button>
          </div>

          {showCalibration && (
            <div className="mt-2 grid gap-3 rounded-2xl border border-[#E5D6C3] bg-white p-4 text-xs sm:grid-cols-2">
              <label className="block font-semibold text-[#5C483A] sm:col-span-2">
                Recipe title (optional)
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DECBB4] px-3 py-1.5"
                />
              </label>
              <label className="block font-semibold text-[#5C483A]">
                Reference utensil
                <input
                  type="text"
                  value={refName}
                  onChange={(e) => setRefName(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-[#DECBB4] px-3 py-1.5"
                />
              </label>
              <label className="block font-semibold text-[#5C483A]">
                Volume (ml)
                <input
                  type="number"
                  value={refVolume}
                  onChange={(e) => setRefVolume(Number(e.target.value))}
                  className="mt-1 w-full rounded-xl border border-[#DECBB4] px-3 py-1.5"
                />
              </label>
              <label className="col-span-2 flex items-center gap-2 font-semibold text-[#5C483A]">
                <input
                  type="checkbox"
                  checked={useScaleWeights}
                  onChange={(e) => setUseScaleWeights(e.target.checked)}
                />
                Include kitchen-scale anchor weights
              </label>
              {useScaleWeights && (
                <div className="col-span-2 grid grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={mainItemName}
                    onChange={(e) => setMainItemName(e.target.value)}
                    className="rounded-xl border border-[#DECBB4] px-2.5 py-1"
                  />
                  <input
                    type="number"
                    value={carrotGrams}
                    onChange={(e) => setCarrotGrams(Number(e.target.value))}
                    className="rounded-xl border border-[#DECBB4] px-2.5 py-1"
                  />
                  <input
                    type="number"
                    value={milkMl}
                    onChange={(e) => setMilkMl(Number(e.target.value))}
                    className="rounded-xl border border-[#DECBB4] px-2.5 py-1"
                  />
                  <input
                    type="number"
                    value={sugarGrams}
                    onChange={(e) => setSugarGrams(Number(e.target.value))}
                    className="hidden"
                  />
                </div>
              )}
            </div>
          )}

          {batchProgress && (
            <p className="mt-3 rounded-2xl bg-[#F5E6CD] px-4 py-2.5 text-xs font-semibold text-[#9A5B13]">
              {batchProgress}
            </p>
          )}
          {error && (
            <p className="mt-3 rounded-2xl bg-rose-50 px-4 py-2.5 text-xs font-medium text-rose-800 ring-1 ring-rose-200">
              {error}
            </p>
          )}
        </div>
      </section>

      {/* Cooking Now */}
      {activeCookingItems.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-baseline justify-between">
            <h3 className="font-display text-2xl font-bold text-[#251811]">Cooking now</h3>
            <span className="text-xs text-[#8B7361]">
              {activeCookingItems.length} in progress
            </span>
          </div>

          <div className="divide-y divide-[#EFE3D2] overflow-hidden rounded-3xl border border-[#E8DBC8] bg-white shadow-2xs">
            {activeCookingItems.map((item) => {
              const needsHuman = item.status === 'AWAITING_HUMAN_REVIEW'
              const doneIdx = needsHuman ? 4 : item.status === 'ANALYZING' ? 3 : 1
              return (
                <div
                  key={item.recipe_id}
                  onClick={() => void openRecipeFromLibrary(item.recipe_id)}
                  className={`grid cursor-pointer grid-cols-1 items-center gap-4 px-5 py-4 transition md:grid-cols-[minmax(200px,240px)_1fr_130px] ${
                    needsHuman ? 'bg-[#FDF6EA] hover:bg-[#FAF0DC]' : 'hover:bg-[#FAF5ED]/60'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-3.5">
                    <div
                      className={`flex h-12 w-16 shrink-0 items-center justify-center rounded-xl text-white ${
                        needsHuman
                          ? 'bg-gradient-to-br from-[#5B8E55] to-[#244232]'
                          : 'bg-gradient-to-br from-[#DF861D] to-[#9E3B1F]'
                      }`}
                    >
                      <Play className="h-4 w-4 fill-current" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-sm font-bold text-[#251811]" title={item.title}>
                        {item.title}
                      </p>
                      <p className="text-xs text-[#8B7361]">
                        {formatDurationMs(item.extraction_summary?.duration_ms)}
                      </p>
                    </div>
                  </div>

                  {/* 7-segment progress */}
                  <div className="hidden min-w-0 grid-cols-7 gap-2 md:grid">
                    {SEGMENTS.map((seg, idx) => (
                      <div key={seg.id} className="min-w-0 space-y-1">
                        <div
                          className={`h-1.5 rounded-full ${
                            idx < doneIdx
                              ? 'bg-[#244232]'
                              : idx === doneIdx
                              ? 'bg-[#DF861D]'
                              : 'bg-[#EDE3D4]'
                          }`}
                        />
                        <p
                          className={`truncate text-[10px] ${
                            idx === doneIdx
                              ? 'font-bold text-[#9A5B13]'
                              : 'text-[#9C8878]'
                          }`}
                        >
                          {seg.label}
                        </p>
                      </div>
                    ))}
                  </div>

                  <div className="text-right">
                    {needsHuman ? (
                      <span className="inline-flex items-center gap-1 rounded-full bg-[#251811] px-4 py-1.5 text-xs font-bold text-white">
                        Ask Dadi <ArrowRight className="h-3 w-3" />
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1.5 rounded-full bg-[#F5E6CD] px-3 py-1 text-xs font-semibold text-[#9A5B13]">
                        <span className="h-1.5 w-1.5 rounded-full bg-[#DF861D]" />
                        {item.status.replace(/_/g, ' ').toLowerCase()}
                      </span>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        </section>
      )}

      {/* Your library, sorted for you */}
      <section className="space-y-4">
        <div className="flex items-baseline justify-between">
          <h3 className="font-display text-2xl font-bold text-[#251811]">
            Your library, sorted for you
          </h3>
          <button
            type="button"
            onClick={onOpenPublishedList}
            className="text-xs font-semibold text-[#C86E12] underline underline-offset-4 hover:text-[#251811]"
          >
            Open published videos
          </button>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
          <button
            type="button"
            onClick={() => onOpenFolder('dish_type', 'sweet')}
            className="rounded-2xl border border-[#EFE0C9] bg-[#FAF0DC] p-4 text-left transition hover:border-[#DF861D]"
          >
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#9A5B13]">Taste</p>
            <p className="font-display mt-1 text-xl font-bold text-[#251811]">Sweet</p>
            <p className="mt-2 text-xs text-[#6F5A4B]">{sweetCount} recipes</p>
          </button>

          <button
            type="button"
            onClick={() => onOpenFolder('dish_type', 'savory')}
            className="rounded-2xl border border-[#D4E3D8] bg-[#E3EFE6] p-4 text-left transition hover:border-[#244232]"
          >
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#244232]">Taste</p>
            <p className="font-display mt-1 text-xl font-bold text-[#251811]">Savory</p>
            <p className="mt-2 text-xs text-[#516859]">{savoryCount} recipes</p>
          </button>

          <button
            type="button"
            onClick={() => onOpenFolder('cooking_time', 'Quick (Under 15 min)')}
            className="rounded-2xl border border-[#E8DBC8] bg-white p-4 text-left transition hover:border-[#DF861D]"
          >
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#8B7361]">Time</p>
            <p className="font-display mt-1 text-xl font-bold text-[#251811]">Quick</p>
            <p className="mt-2 text-xs text-[#6F5A4B]">{quickCount} recipes</p>
          </button>

          <button
            type="button"
            onClick={() => onOpenFolder('cooking_time', 'Medium (15-30 min)')}
            className="rounded-2xl border border-[#E8DBC8] bg-white p-4 text-left transition hover:border-[#DF861D]"
          >
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#8B7361]">Time</p>
            <p className="font-display mt-1 text-xl font-bold text-[#251811]">Medium</p>
            <p className="mt-2 text-xs text-[#6F5A4B]">{medCount} recipes</p>
          </button>

          <button
            type="button"
            onClick={() => onOpenFolder('cooking_time', 'Slow Cook (30+ min)')}
            className="rounded-2xl border border-[#E8DBC8] bg-white p-4 text-left transition hover:border-[#DF861D]"
          >
            <p className="text-[10px] font-bold uppercase tracking-wider text-[#8B7361]">Time</p>
            <p className="font-display mt-1 text-xl font-bold text-[#251811]">Slow Cook</p>
            <p className="mt-2 text-xs text-[#6F5A4B]">{slowCount} recipes</p>
          </button>
        </div>

        {/* Custom Folders Row */}
        <div className="grid gap-3 sm:grid-cols-3">
          {folderTiles.map((fn) => {
            const cnt = publishedItems.filter(
              (r) => r.classification?.custom_folder === fn
            ).length
            return (
              <button
                key={fn}
                type="button"
                onClick={() => onOpenFolder('custom_folders', fn)}
                className="rounded-2xl bg-[#251811] p-5 text-left text-white transition hover:bg-[#36241A]"
              >
                <p className="text-[10px] font-bold uppercase tracking-wider text-[#C7B29F]">
                  Your folder
                </p>
                <p className="font-display mt-1 text-xl font-bold">{fn}</p>
                <p className="mt-2 text-xs text-[#C7B29F]">{cnt} recipes</p>
              </button>
            )
          })}

          {addingFolder ? (
            <div className="flex items-center gap-2 rounded-2xl border-2 border-dashed border-[#DF861D] bg-white p-4">
              <input
                type="text"
                autoFocus
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') void handleCreateFolder()
                }}
                placeholder="Folder name..."
                className="w-full text-sm font-medium text-[#251811] focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void handleCreateFolder()}
                className="rounded-full bg-[#251811] px-3 py-1.5 text-xs font-bold text-white"
              >
                Add
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setAddingFolder(true)}
              className="flex items-center justify-center gap-1.5 rounded-2xl border-2 border-dashed border-[#D9C6AE] bg-[#FDF9F2] p-5 text-xs font-semibold text-[#6F5A4B] transition hover:border-[#DF861D] hover:text-[#251811]"
            >
              <FolderPlus className="h-4 w-4" />
              New folder
            </button>
          )}
        </div>
      </section>

      {/* Why you can trust the recipe */}
      <section className="space-y-4 pb-4">
        <h3 className="font-display text-2xl font-bold text-[#251811]">
          Why you can trust the recipe
        </h3>
        <div className="grid gap-4 sm:grid-cols-3">
          <div className="rounded-2xl border border-[#E8DBC8] bg-white p-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#FAF0DC] text-[#C86E12]">
              <Clock className="h-4 w-4" />
            </div>
            <h4 className="mt-3 text-sm font-bold text-[#251811]">Grounded in the video</h4>
            <p className="mt-1 text-xs leading-relaxed text-[#6F5A4B]">
              Every ingredient and step links back to a timestamp, 10 keyframes and a 6-second
              clip.
            </p>
          </div>

          <div className="rounded-2xl border border-[#E8DBC8] bg-white p-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#E3EFE6] text-[#244232]">
              <Ruler className="h-4 w-4" />
            </div>
            <h4 className="mt-3 text-sm font-bold text-[#251811]">Ranges, never guesses</h4>
            <p className="mt-1 text-xs leading-relaxed text-[#6F5A4B]">
              Quantities arrive as honest ranges, measured from the pan, the hands and the scale in
              frame.
            </p>
          </div>

          <div className="rounded-2xl border border-[#E8DBC8] bg-white p-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#FCEAE6] text-[#9E3B1F]">
              <MessageCircle className="h-4 w-4" />
            </div>
            <h4 className="mt-3 text-sm font-bold text-[#251811]">Asks Dadi when unsure</h4>
            <p className="mt-1 text-xs leading-relaxed text-[#6F5A4B]">
              Muffled speech, wide ranges, or smell, taste and heat a camera can&apos;t see: we
              pause and ask you.
            </p>
          </div>
        </div>
      </section>
    </div>
  )
}
