import { useEffect, useState } from 'react'
import { ArrowLeft, BookOpen, Flame, Loader2, Sparkles } from 'lucide-react'
import {
  fetchDemoBundle,
  fetchRecipeStatus,
  getDefaultUploadSession,
  resolveMediaUrl,
  type AuthSession,
  type RecipeStatusResponse,
} from './api'
import { AnalysisDashboard } from './components/AnalysisDashboard'
import { LiveStageTracker } from './components/LiveStageTracker'
import { PanCheckModal } from './components/PanCheckModal'
import { PublishedRecipeView } from './components/PublishedRecipeView'
import { RecipeLibraryView } from './components/RecipeLibraryView'
import { UploadFlow } from './components/UploadFlow'
import type { DemoBundle, PipelineStage, PublishedRecipe, RecipeStep } from './types'

const SAMPLE_COMPLETED_STAGES: PipelineStage[] = [
  { id: 'UPLOAD', label: 'S3 Upload', service: 'Amazon S3', status: 'done', detail: 'Sample Gajar Ka Halwa MP4' },
  { id: 'PREPARE', label: 'Prepare Media', service: 'Lambda + FFmpeg', status: 'done', detail: '48.0s · 640x360 · 24.0 fps' },
  { id: 'TRANSCRIBE', label: 'Hinglish ASR', service: 'Amazon Transcribe', status: 'done', detail: 'Word-level timestamps + custom vocabulary' },
  { id: 'DETECT_MOMENTS', label: 'Detail Extraction', service: 'Extractor Lambda', status: 'done', detail: '6 key moments · 4 vague phrases · 1 sensory cue' },
  { id: 'EXTRACT_FRAMES', label: 'Cut Keyframes & Clips', service: 'Lambda + FFmpeg', status: 'done', detail: 'Dense keyframes & 6s clips extracted' },
  { id: 'VISION_READ', label: 'CV + Multimodal', service: 'OpenCV + MediaPipe + Nova', status: 'done', detail: "Hand landmarks, segmentation & volume ('ek mutthi cheeni')" },
  { id: 'CONFIDENCE_GATE', label: 'Uncertainty Check', service: 'Calibration Engine', status: 'done', detail: 'Confidence & Ask Dadi sensory cues tagged' },
  { id: 'PUBLISH', label: 'Grounded Recipe', service: 'RecipeWriter + Guardrails', status: 'done', detail: 'Published grounded Sample Recipe' },
]

export function App() {
  const [session] = useState<AuthSession>(() => getDefaultUploadSession())
  const [viewMode, setViewMode] = useState<'upload' | 'sample' | 'library' | 'saved_recipe'>('upload')
  const [sampleBundle, setSampleBundle] = useState<DemoBundle | null>(null)
  const [savedRecipeState, setSavedRecipeState] = useState<RecipeStatusResponse | null>(null)
  const [loadingView, setLoadingView] = useState(false)
  const [viewError, setViewError] = useState<string | null>(null)
  const [panCheckTarget, setPanCheckTarget] = useState<{
    recipeId: string
    step: RecipeStep
  } | null>(null)

  async function openSampleVideo() {
    setLoadingView(true)
    setViewError(null)
    try {
      const data = await fetchDemoBundle()
      setSampleBundle(data)
      setViewMode('sample')
    } catch (err) {
      setViewError(err instanceof Error ? err.message : 'Unable to load sample video')
    } finally {
      setLoadingView(false)
    }
  }

  async function openRecipeById(recipeId: string) {
    if (recipeId === 'demo_gajar_halwa') {
      await openSampleVideo()
      return
    }
    setLoadingView(true)
    setViewError(null)
    try {
      const statusData = await fetchRecipeStatus(session, recipeId)
      setSavedRecipeState(statusData)
      setViewMode('saved_recipe')
    } catch (err) {
      setViewError(err instanceof Error ? err.message : 'Unable to load recipe')
    } finally {
      setLoadingView(false)
    }
  }

  // Deep-link support for QR code scans (?recipe=<recipe_id>)
  useEffect(() => {
    if (typeof window === 'undefined') return
    const id = new URLSearchParams(window.location.search).get('recipe')
    if (id) {
      void openRecipeById(id)
    }
  }, [])

  function goHome() {
    setViewMode('upload')
    setSampleBundle(null)
    setSavedRecipeState(null)
    setViewError(null)
  }

  const savedPublishedRecipe =
    savedRecipeState?.status === 'PUBLISHED'
      ? (savedRecipeState.recipe as PublishedRecipe)
      : null

  return (
    <div className="min-h-screen bg-[#FBF6EE] text-[#2D211B]">
      {/* Minimal Header with Upload-First Home + Library + Small Corner Sample Button */}
      <header className="border-b border-[#E7D4BC] bg-[#FFFDF8]/90 backdrop-blur print:hidden">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3.5">
          <button type="button" onClick={goHome} className="flex items-center gap-3 text-left">
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#9E3B1F] text-white shadow-sm">
              <Flame className="h-5 w-5" />
            </div>
            <div>
              <p className="text-[11px] font-bold uppercase tracking-widest text-[#9E3B1F]">
                Culinary Computer Vision Analyzer
              </p>
              <h1 className="text-lg font-extrabold tracking-tight text-[#2D211B]">Andaaz Se</h1>
            </div>
          </button>

          <div className="flex flex-wrap items-center gap-2">
            {viewMode !== 'upload' ? (
              <button
                type="button"
                onClick={goHome}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                Back to Video Upload
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => {
                    setViewError(null)
                    setViewMode('library')
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#DEC9B2] bg-white px-3 py-1.5 text-xs font-semibold text-[#6B5447] hover:border-[#9E3B1F] hover:text-[#9E3B1F]"
                >
                  <BookOpen className="h-3.5 w-3.5 text-[#9E3B1F]" />
                  Recipe Library
                </button>
                <button
                  type="button"
                  disabled={loadingView}
                  onClick={() => void openSampleVideo()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#DEC9B2] bg-white px-3 py-1.5 text-xs font-semibold text-[#6B5447] hover:border-[#9E3B1F] hover:text-[#9E3B1F] disabled:opacity-60"
                >
                  {loadingView ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5 text-[#9E3B1F]" />
                  )}
                  Try with Sample Video
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8">
        {viewError && (
          <div className="mb-6 rounded-xl bg-red-50 p-3 text-xs text-red-800 ring-1 ring-red-200">
            {viewError}
          </div>
        )}

        {viewMode === 'upload' && (
          <UploadFlow
            session={session}
            onOpenPanCheck={(recipeId, step) => setPanCheckTarget({ recipeId, step })}
          />
        )}

        {viewMode === 'library' && (
          <RecipeLibraryView
            session={session}
            onOpenRecipe={(rid) => void openRecipeById(rid)}
          />
        )}

        {viewMode === 'sample' && sampleBundle && (
          <div className="space-y-8">
            <LiveStageTracker
              stages={SAMPLE_COMPLETED_STAGES}
              overallStatus="PUBLISHED"
            />
            <AnalysisDashboard
              summary={sampleBundle.extraction_summary}
              moments={sampleBundle.moment_analyses}
            />
            <PublishedRecipeView
              session={session}
              recipe={sampleBundle.recipe}
              onOpenPanCheck={(step) =>
                setPanCheckTarget({ recipeId: sampleBundle.recipe.recipe_id, step })
              }
            />
          </div>
        )}

        {viewMode === 'saved_recipe' && savedRecipeState && (
          <div className="space-y-8">
            <LiveStageTracker
              stages={savedRecipeState.stages || []}
              overallStatus={savedRecipeState.status || 'PUBLISHED'}
              error={savedRecipeState.error}
            />
            <AnalysisDashboard
              summary={savedRecipeState.extraction_summary}
              moments={savedRecipeState.moments || []}
              signedUrls={savedRecipeState.signed_urls}
              videoUrl={resolveMediaUrl(savedRecipeState.video_key, savedRecipeState.signed_urls)}
            />
            {savedPublishedRecipe && (
              <PublishedRecipeView
                session={session}
                recipe={savedPublishedRecipe}
                signedUrls={savedRecipeState.signed_urls}
                onOpenPanCheck={(step) =>
                  setPanCheckTarget({ recipeId: savedPublishedRecipe.recipe_id, step })
                }
              />
            )}
          </div>
        )}
      </main>

      {panCheckTarget && (
        <PanCheckModal
          session={session}
          recipeId={panCheckTarget.recipeId}
          step={panCheckTarget.step}
          onClose={() => setPanCheckTarget(null)}
        />
      )}
    </div>
  )
}

export default App
