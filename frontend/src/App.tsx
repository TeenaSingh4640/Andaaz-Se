import { useState } from 'react'
import { ArrowLeft, Flame, Loader2, Sparkles } from 'lucide-react'
import { fetchDemoBundle, getDefaultUploadSession, type AuthSession } from './api'
import { AnalysisDashboard } from './components/AnalysisDashboard'
import { LiveStageTracker } from './components/LiveStageTracker'
import { PanCheckModal } from './components/PanCheckModal'
import { PublishedRecipeView } from './components/PublishedRecipeView'
import { UploadFlow } from './components/UploadFlow'
import type { DemoBundle, PipelineStage, RecipeStep } from './types'

const SAMPLE_COMPLETED_STAGES: PipelineStage[] = [
  { id: 'UPLOAD', label: 'S3 Upload', service: 'Amazon S3', status: 'done', detail: 'Sample Gajar Ka Halwa MP4' },
  { id: 'PREPARE', label: 'Prepare Media', service: 'Lambda + FFmpeg', status: 'done', detail: '48.0s · 640x360 · 24.0 fps' },
  { id: 'TRANSCRIBE', label: 'Hinglish ASR', service: 'Amazon Transcribe', status: 'done', detail: 'Word-level timestamps + custom vocabulary' },
  { id: 'DETECT_MOMENTS', label: 'Detail Extraction', service: 'Extractor Lambda', status: 'done', detail: '6 key moments · 4 vague phrases · 1 sensory cue' },
  { id: 'EXTRACT_FRAMES', label: 'Cut Keyframes & Clips', service: 'Lambda + FFmpeg', status: 'done', detail: 'Dense keyframes & 6s clips extracted' },
  { id: 'VISION_READ', label: 'CV + Multimodal', service: 'OpenCV + MediaPipe + Nova', status: 'done', detail: "Hand landmarks, segmentation & volume ('ek mutthi cheeni')" },
  { id: 'CONFIDENCE_GATE', label: 'Uncertainty Check', service: 'Calibration Engine', status: 'done', detail: 'Confidence & Ask Dadi sensory cues tagged' },
  { id: 'PUBLISH', label: 'Grounded Recipe', service: 'RecipeWriter + Guardrails', status: 'done', detail: 'Published grounded Winter Recipe' },
]

export function App() {
  const [session] = useState<AuthSession>(() => getDefaultUploadSession())
  const [sampleBundle, setSampleBundle] = useState<DemoBundle | null>(null)
  const [loadingSample, setLoadingSample] = useState(false)
  const [sampleError, setSampleError] = useState<string | null>(null)
  const [panCheckTarget, setPanCheckTarget] = useState<{
    recipeId: string
    step: RecipeStep
  } | null>(null)

  async function openSampleVideo() {
    setLoadingSample(true)
    setSampleError(null)
    try {
      const data = await fetchDemoBundle()
      setSampleBundle(data)
    } catch (err) {
      setSampleError(err instanceof Error ? err.message : 'Unable to load sample video')
    } finally {
      setLoadingSample(false)
    }
  }

  return (
    <div className="min-h-screen bg-[#FBF6EE] text-[#2D211B]">
      {/* Minimal Header with Upload-First Home & Small Corner Sample Button */}
      <header className="border-b border-[#E7D4BC] bg-[#FFFDF8]/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3.5">
          <button
            type="button"
            onClick={() => setSampleBundle(null)}
            className="flex items-center gap-3 text-left"
          >
            <div className="flex h-10 w-10 items-center justify-center rounded-2xl bg-[#9E3B1F] text-white shadow-sm">
              <Flame className="h-5 w-5" />
            </div>
            <div>
              <p className="text-[11px] font-bold uppercase tracking-widest text-[#9E3B1F]">
                Culinary Computer Vision Analyzer
              </p>
              <h1 className="text-lg font-extrabold tracking-tight text-[#2D211B]">
                Andaaz Se
              </h1>
            </div>
          </button>

          {sampleBundle ? (
            <button
              type="button"
              onClick={() => setSampleBundle(null)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#D8BE9F] bg-white px-3.5 py-1.5 text-xs font-semibold text-[#5B4538] hover:bg-[#FBF6EE]"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Video Upload
            </button>
          ) : (
            <button
              type="button"
              disabled={loadingSample}
              onClick={() => void openSampleVideo()}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#DEC9B2] bg-white px-3 py-1.5 text-xs font-semibold text-[#6B5447] hover:border-[#9E3B1F] hover:text-[#9E3B1F] disabled:opacity-60"
            >
              {loadingSample ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5 text-[#9E3B1F]" />
              )}
              Try with Sample Video
            </button>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-8">
        {sampleError && (
          <div className="mb-6 rounded-xl bg-red-50 p-3 text-xs text-red-800 ring-1 ring-red-200">
            {sampleError}
          </div>
        )}

        {!sampleBundle ? (
          <UploadFlow
            session={session}
            onOpenPanCheck={(recipeId, step) => setPanCheckTarget({ recipeId, step })}
          />
        ) : (
          <div className="space-y-8">
            <LiveStageTracker
              stages={SAMPLE_COMPLETED_STAGES}
              overallStatus="PUBLISHED (Sample Gajar Ka Halwa)"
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
