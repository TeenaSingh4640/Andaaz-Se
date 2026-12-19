import { AlertCircle, CheckCircle2, Circle, Loader2 } from 'lucide-react'
import type { PipelineStage } from '../types'

interface Props {
  stages: PipelineStage[]
  overallStatus: string
  error?: string | null
}

const FRIENDLY_LABELS: Record<string, string> = {
  UPLOAD: 'Video uploaded',
  PREPARE: 'Preparing audio & video',
  TRANSCRIBE: 'Listening to speech',
  DETECT_MOMENTS: 'Finding cooking moments',
  EXTRACT_FRAMES: 'Capturing key frames',
  VISION_READ: 'Analyzing ingredients & gestures',
  CONFIDENCE_GATE: 'Checking clarity',
  PUBLISH: 'Writing your recipe',
}

export function LiveStageTracker({ stages, overallStatus, error }: Props) {
  if (!stages.length) return null

  const doneCount = stages.filter((s) => s.status === 'done').length
  const pct = Math.round((doneCount / Math.max(stages.length, 1)) * 100)
  const activeStage = stages.find((s) => s.status === 'running')

  return (
    <section className="rounded-3xl border border-[#EADBC8] bg-white p-5 shadow-xs sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="font-display text-lg font-bold text-[#261B15]">
            {activeStage
              ? FRIENDLY_LABELS[activeStage.id] || activeStage.label
              : doneCount === stages.length
              ? 'Recipe Ready'
              : 'Processing Video'}
          </h3>
          <p className="mt-0.5 text-xs text-[#6B5447]">
            {activeStage?.detail || `${doneCount} of ${stages.length} steps complete`}
          </p>
        </div>
        <span className="rounded-full bg-[#FAF5ED] px-3 py-1 text-xs font-semibold text-[#5B4538] ring-1 ring-[#EADBC8]">
          {pct}% · {overallStatus.replace(/_/g, ' ')}
        </span>
      </div>

      <div className="mt-3.5 h-1.5 w-full overflow-hidden rounded-full bg-[#F3E7D7]">
        <div
          className="h-full rounded-full bg-gradient-to-r from-[#D97706] to-[#9E3B1F] transition-all duration-500"
          style={{ width: `${pct}%` }}
        />
      </div>

      {error && (
        <div className="mt-3.5 rounded-2xl bg-rose-50 px-4 py-3 text-xs font-medium text-rose-800 ring-1 ring-rose-200">
          {error}
        </div>
      )}

      <div className="mt-4 grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        {stages.map((stage) => {
          const isRunning = stage.status === 'running'
          const isDone = stage.status === 'done'
          const isFailed = stage.status === 'failed'

          return (
            <div
              key={stage.id}
              className={`flex items-center gap-2.5 rounded-2xl border px-3 py-2.5 transition ${
                isRunning
                  ? 'border-[#9E3B1F]/50 bg-amber-50/60'
                  : isDone
                  ? 'border-emerald-200/80 bg-emerald-50/40'
                  : isFailed
                  ? 'border-rose-300 bg-rose-50'
                  : 'border-[#EFE3D2] bg-[#FAF5ED]/50 opacity-60'
              }`}
            >
              {isRunning && <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[#9E3B1F]" />}
              {isDone && <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-700" />}
              {isFailed && <AlertCircle className="h-4 w-4 shrink-0 text-rose-700" />}
              {stage.status === 'pending' && (
                <Circle className="h-4 w-4 shrink-0 text-[#C6B099]" />
              )}
              <span className="truncate text-xs font-semibold text-[#261B15]">
                {FRIENDLY_LABELS[stage.id] || stage.label}
              </span>
            </div>
          )
        })}
      </div>
    </section>
  )
}
