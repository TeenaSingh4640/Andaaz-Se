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
  { id: 'UPLOAD', label: '1. Upload', service: 'Amazon S3', status: 'done', detail: 'Video uploaded securely' },
  { id: 'PREPARE', label: '2. Media Prep', service: 'Lambda + FFmpeg', status: 'done', detail: '48.0s · 640x360 · 24.0 fps' },
  { id: 'TRANSCRIBE', label: '3. Speech ASR', service: 'Whisper / Transcribe', status: 'done', detail: 'Word-level timestamps extracted' },
  { id: 'DETECT_MOMENTS', label: '4. Full-Video Timeline', service: 'Semantic Extractor', status: 'done', detail: '6 culinary moments detected' },
  { id: 'EXTRACT_FRAMES', label: '5. Keyframes & Clips', service: 'Lambda + FFmpeg', status: 'done', detail: 'Keyframes & 6s clips ready' },
  { id: 'VISION_READ', label: '6. CV + Multimodal', service: 'OpenCV + Bedrock', status: 'done', detail: 'Scale-locked hand & utensil analysis' },
  { id: 'CONFIDENCE_GATE', label: '7. Uncertainty Check', service: 'Calibration Engine', status: 'done', detail: 'Sensory & uncertainty cues tagged' },
  { id: 'PUBLISH', label: '8. Grounded Recipe', service: 'RecipeWriter + Guardrails', status: 'done', detail: 'Grounded recipe published' },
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
      await openSampleVideo()//fgnhdrswaiiuwhnv9eiouwasvhbnaeiorwuavhfaerzou9fhvbaeqru9eouvhfdeuabveugh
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
    <div className="min-h-screen bg-[#FAF6F0] text-[#231915]">
      {/* Calm 64px Studio Top Bar matching Stitch design */}
      <header className="sticky top-0 z-30 border-b border-[#E8DDD0] bg-[#FAF6F0]/90 backdrop-blur-md print:hidden">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
          <button type="button" onClick={goHome} className="flex items-center gap-3 text-left">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#F7ECE8] text-[#A83B1E] ring-1 ring-[#EAD3CA]">
              <Flame className="h-4.5 w-4.5" />
            </div>
            <div className="flex items-baseline gap-2.5">
              <h1 className="text-base font-extrabold tracking-tight text-[#231915]">Andaaz Se</h1>
              <span className="hidden h-3.5 w-px bg-[#DFD1C1] sm:inline-block" />
              <p className="hidden text-xs font-medium text-[#6D594D] sm:inline-block">
                Culinary Computer Vision Analyzer
              </p>
            </div>
          </button>

          <div className="flex items-center gap-2">
            {viewMode !== 'upload' ? (
              <button
                type="button"
                onClick={goHome}
                className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#231915] shadow-2xs transition hover:border-[#A83B1E]/40 hover:bg-[#FAF6F0]"
              >
                <ArrowLeft className="h-3.5 w-3.5 text-[#6D594D]" />
                Back to Upload
              </button>
            ) : (
              <>
                <button
                  type="button"
                  onClick={() => {
                    setViewError(null)
                    setViewMode('library')
                  }}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#231915] shadow-2xs transition hover:border-[#A83B1E]/40 hover:text-[#A83B1E]"
                >
                  <BookOpen className="h-3.5 w-3.5 text-[#6D594D]" />
                  Recipe Library
                </button>
                <button
                  type="button"
                  disabled={loadingView}
                  onClick={() => void openSampleVideo()}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-[#E2D5C5] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#231915] shadow-2xs transition hover:border-[#A83B1E]/40 hover:text-[#A83B1E] disabled:opacity-60"
                >
                  {loadingView ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-[#A83B1E]" />
                  ) : (
                    <Sparkles className="h-3.5 w-3.5 text-[#A83B1E]" />
                  )}
                  Try Sample Video
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        {viewError && (
          <div className="mb-6 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs font-medium text-rose-900">
            {viewError}
          </div>
        )}

        {viewMode === 'upload' && (
          <UploadFlow
            session={session}
            onOpenSample={() => void openSampleVideo()}
            onOpenPanCheck={(recipeId, step) => setPanCheckTarget({ recipeId, step })}
          />
        )}

        {viewMode === 'library' && (
          <RecipeLibraryView
            session={session}
            onAnalyzeNew={goHome}
            onOpenRecipe={(rid) => void openRecipeById(rid)}
          />
        )}

        {viewMode === 'sample' && sampleBundle && (
          <div className="space-y-8">
            <LiveStageTracker
              stages={SAMPLE_COMPLETED_STAGES}
              overallStatus="PUBLISHED"
              dishName={sampleBundle.extraction_summary?.dish_name || sampleBundle.recipe.title}
              cuisine={sampleBundle.extraction_summary?.cuisine}
              momentsCount={sampleBundle.moment_analyses.length}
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
              dishName={savedRecipeState.extraction_summary?.dish_name || undefined}
              cuisine={savedRecipeState.extraction_summary?.cuisine}
              momentsCount={savedRecipeState.moments?.length}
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
